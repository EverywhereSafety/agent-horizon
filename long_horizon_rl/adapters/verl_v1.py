from long_horizon_rl.group_selection import (
    CancellationLedger,
    select_attempts,
    valid_episode_outputs,
)
from long_horizon_rl.cancellation import cancel_aware_client

"""Thin adapter for the pinned verl V1 AgentLoop/TransferQueue interfaces."""
import asyncio
import json
import time
import logging
import uuid
import os
from dataclasses import asdict
from pathlib import Path
import ray
import torch
import transfer_queue as tq
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AgentLoopMetrics,
)
from verl.trainer.ppo.v1.agent_loop_tq import (
    AgentLoopWorkerTQ,
    AgentLoopManagerTQ,
    apply_greedy_sampling_params,
)
from verl.utils.tokenizer.continuous_token import QwenContinuousTokenBuilder
from long_horizon_rl.contracts import (
    Config,
    Generation,
    EpisodeResult,
    Segment,
    normalize_prompt_uid,
)
from long_horizon_rl.episode import EpisodeDeadlineExceeded, run_episode
from long_horizon_rl.parser import template_tools
from long_horizon_rl.environments import make_environment
from long_horizon_rl.continuation import ContinuationStore
from long_horizon_rl.timeline import record_event, timeline_enabled
from .publication_v1 import (
    _GroupPublishStatusUncertain,
    audit_root,
    clear_uncertain_publication,
    record_uncertain_publication,
)
from .qwen4_tokens import Qwen4Tokenizer, qwen4_tokenizer_identity

logger = logging.getLogger(__name__)


def _group_path(uid):
    return audit_root() / (str(uid).replace("/", "_") + ".group.json")


async def _prompt_status(partition, uid):
    partitions = await asyncio.to_thread(tq.kv_list, partition)
    return (partitions or {}).get(partition, {}).get(uid, {}).get("status")


async def _write_prompt_status(partition, prompt, status):
    uid = prompt["uid"]
    try:
        await tq.async_kv_put(key=uid, partition_id=partition, tag={"status": status})
    except (Exception, asyncio.CancelledError) as exc:
        record_uncertain_publication(
            partition,
            uid,
            prompt.get("global_steps"),
            include_pending=status == "running",
        )
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise _GroupPublishStatusUncertain(
            f"Cannot confirm {status} status for group {uid}"
        ) from exc


def recovery_uid(record, fallback):
    path = os.environ.get("LONG_HORIZON_RECOVERY_GROUPS")
    if not path:
        return fallback
    return json.loads(Path(path).read_text()).get(
        normalize_prompt_uid(record["prompt_uid"]), fallback
    )


class LongHorizonOutput(AgentLoopOutput):
    def as_dict(self):
        output = super().as_dict()
        if "rm_scores" in output:
            indices = output["response_mask"].nonzero().flatten()
            if not len(indices):
                raise ValueError("empty assistant loss mask")
            output["rm_scores"].zero_()
            output["rm_scores"][indices[-1]] = self.reward_score
        return output


class QwenTokenizer:
    def __init__(self, tokenizer, tool_schemas=None, enable_thinking=False):
        self.tokenizer = tokenizer
        self.assistant_prefix = "<|im_start|>assistant\n" + (
            "<think>\n" if enable_thinking else ""
        )
        template_kwargs = {"enable_thinking": enable_thinking}
        self.tools = template_tools(tool_schemas)
        self.builder = QwenContinuousTokenBuilder(
            tokenizer, chat_template_kwargs=template_kwargs
        )
        self.last_generated = []

    def initial(self, messages):
        return self.builder.build_initial_tokens(messages, tools=self.tools)

    def memory(self, memory):
        # A runtime context message; branch on writes so training conditioning matches.
        if not memory:
            return []
        memory = {
            k: v
            for k, v in memory.items()
            if k not in ("archival", "notes") and not k.startswith("_")
        }
        if not memory:
            return []
        return self.tokenizer.encode(
            "<|im_end|>\n<|im_start|>system\nOperational memory: "
            + json.dumps(memory, ensure_ascii=False)
            + "<|im_end|>\n"
            + self.assistant_prefix,
            add_special_tokens=False,
        )

    def observation(self, text):
        return self.observations([text])

    def observations(self, texts):
        prefix = (
            "\n"
            if self.last_generated
            and self.last_generated[-1]
            == self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            else "<|im_end|>\n"
        )
        # Match the model's native template: consecutive tool results share a user block.
        body = (
            "<|im_start|>user"
            + "".join(
                "\n<tool_response>\n" + text + "\n</tool_response>" for text in texts
            )
            + "<|im_end|>\n"
        )
        return self.tokenizer.encode(
            prefix + body + self.assistant_prefix, add_special_tokens=False
        )


class VerlBackend:
    def __init__(self, client, tokenizer, sampling_params):
        self.client = cancel_aware_client(client, on_abort=self._record_abort)
        self.tokenizer = tokenizer
        self.params = sampling_params
        self.min_versions = []
        self.max_versions = []

    def _record_abort(self, receipt):
        path = Path(os.environ.get("LONG_HORIZON_AUDIT_DIR", "outputs/episodes")) / (
            self._trajectory_uid.replace("/", "_") + ".abort.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"trajectory_uid": self._trajectory_uid, **receipt}) + "\n"
        )
        tmp.replace(path)

    async def generate(self, ids, cap, version, uid, turn):
        self._trajectory_uid = uid
        params = dict(self.params)
        params["max_new_tokens"] = cap
        params["logprobs"] = True
        output = await self.client.generate(
            request_id=uid, prompt_ids=ids, sampling_params=params
        )
        minimum = output.extra_fields.get("min_global_steps")
        maximum = output.extra_fields.get("max_global_steps")
        if minimum is None or maximum is None:
            raise ValueError("serving version lineage required")
        self.min_versions.append(int(minimum))
        self.max_versions.append(int(maximum))
        self.tokenizer.last_generated = list(output.token_ids)
        return Generation(
            list(output.token_ids),
            list(output.log_probs),
            self.tokenizer.tokenizer.decode(
                output.token_ids, skip_special_tokens=False
            ),
            int(minimum),
            int(maximum),
        )


class LongHorizonAgentLoop(AgentLoopBase):
    def __init__(self, *args, episode_config=None, hf_model_type=None, **kwargs):
        super().__init__(*args, hf_model_type=hf_model_type, **kwargs)
        self.episode_config = Config(**(episode_config or {}))
        self.tokenizer_class = (
            Qwen4Tokenizer if hf_model_type == "qwen4_moe" else QwenTokenizer
        )

    async def run(self, sampling_params, **kwargs):
        record = json.loads(kwargs["record_json"])
        uid = f"{recovery_uid(record,kwargs['uid'])}/{kwargs['session_id']}"
        ledger = CancellationLedger(
            os.environ.get("LONG_HORIZON_AUDIT_DIR", "outputs/episodes")
        )
        ledger.check(uid)
        tokenizer = self.tokenizer_class(
            self.tokenizer,
            record.get("tool_schemas"),
            enable_thinking=self.episode_config.enable_thinking,
        )
        backend = VerlBackend(self.server_manager, tokenizer, sampling_params)
        start = time.monotonic()
        audit_path = Path(
            os.environ.get("LONG_HORIZON_AUDIT_DIR", "outputs/episodes")
        ) / (uid.replace("/", "_") + ".jsonl")
        store = ContinuationStore(
            audit_path.with_suffix(".continuation.json"),
            record,
            self.episode_config,
            tokenizer_identity=(
                {
                    "protocol": "qwen4",
                    "model": self.config.actor_rollout_ref.model.path,
                    "resolved_tokenizer": kwargs["_qwen4_tokenizer_identity"],
                    "reasoning_effort": tokenizer.effort,
                }
                if self.tokenizer_class is Qwen4Tokenizer
                else None
            ),
        )
        replay_path = audit_path.with_suffix(".replay.json")
        cached = None
        attempt_versions = {}
        if replay_path.exists():
            cached = json.loads(replay_path.read_text())
            if cached["fingerprint"] != store.fingerprint:
                raise ValueError("completed replay inputs/config changed")
            state = cached["result"]
            state["segments"] = [Segment(**s) for s in state["segments"]]
            if "tool_error_count" not in state and audit_path.exists():
                with audit_path.open() as handle:
                    state["tool_error_count"] = sum(
                        bool(json.loads(line).get("observation", {}).get("error"))
                        for line in handle
                    )
            result = EpisodeResult(**state)
            if result.trajectory_uid != uid:
                raise ValueError("completed replay identity changed")
            minimum = cached["summary"]["min_served_version"]
            maximum = cached["summary"]["max_served_version"]
            logger.info(
                "Reused completed trajectory %s with original behavior versions %s..%s",
                uid,
                minimum,
                maximum,
            )
        else:
            if store.load() is None and audit_path.exists():
                audit_path.unlink()
            timings = {} if timeline_enabled() else None
            try:
                result = await run_episode(
                    record,
                    uid,
                    int(kwargs["global_steps"]),
                    backend,
                    tokenizer,
                    make_environment(record),
                    self.episode_config,
                    audit_path=audit_path,
                    continuation=store,
                    timings=timings,
                    start_environment=True,
                )
            finally:
                if timings is not None:
                    record_event(
                        "attempt_work",
                        group_uid=kwargs["uid"],
                        trajectory_uid=uid,
                        timings=timings,
                        attempt_min_version=min(backend.min_versions, default=None),
                        attempt_max_version=max(backend.max_versions, default=None),
                    )
            minimum = min(backend.min_versions + [result.min_served_version])
            maximum = max(backend.max_versions + [result.max_served_version])
            if result.timeout_assessment is not None:
                attempt_versions = {
                    "attempt_min_served_version": minimum,
                    "attempt_max_served_version": maximum,
                }
                minimum = result.min_served_version
                maximum = result.max_served_version
        ledger.check(uid)
        assessment_fields = (
            {"timeout_assessment": result.timeout_assessment}
            if result.timeout_assessment is not None
            else {}
        )
        result.terminal_metrics.setdefault("tool_error_count", result.tool_error_count)
        summary_path = audit_path.with_suffix(".result.json")
        summary_tmp = summary_path.with_suffix(".tmp")
        summary_tmp.write_text(
            json.dumps(
                {
                    "prompt_uid": normalize_prompt_uid(record["prompt_uid"]),
                    "dispatch_version": int(kwargs["global_steps"]),
                    "initial_dispatch_version": result.initial_dispatch_version,
                    "trajectory_uid": uid,
                    "termination": result.termination,
                    "reward": result.reward,
                    "terminal_metrics": result.terminal_metrics,
                    "tool_error_count": result.tool_error_count,
                    "turns": result.turns,
                    "generated_tokens": result.generated_tokens,
                    "context_clears": result.context_clears,
                    "retained_segments": len(result.segments),
                    "max_retained_sequence_tokens": max(
                        len(s.prompt_ids) + len(s.response_ids) for s in result.segments
                    ),
                    "policy_tokens_retained": sum(
                        sum(s.response_mask) for s in result.segments
                    ),
                    "min_served_version": minimum,
                    "max_served_version": maximum,
                    "version_range_complete": result.version_range_complete,
                    "elapsed_seconds": time.monotonic() - start,
                    "audit_path": str(audit_path),
                    **assessment_fields,
                    **attempt_versions,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        if cached:
            summary_tmp.unlink()
        else:
            summary_tmp.replace(summary_path)
            replay_tmp = replay_path.with_suffix(".tmp")
            state = asdict(result)
            state["audit"] = []
            if not assessment_fields:
                state.pop("timeout_assessment")
            replay_tmp.write_text(
                json.dumps(
                    {
                        "fingerprint": store.fingerprint,
                        "summary": json.loads(summary_path.read_text()),
                        "result": state,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            replay_tmp.replace(replay_path)
        if result.timeout_assessment is not None:
            # Keep the scored boundary recoverable until the replay cache exists.
            store.complete()
        outputs = []
        for i, segment in enumerate(result.segments):
            if not any(segment.response_mask):
                continue
            outputs.append(
                LongHorizonOutput(
                    prompt_ids=segment.prompt_ids,
                    response_ids=segment.response_ids,
                    response_mask=segment.response_mask,
                    response_logprobs=segment.rollout_log_probs,
                    reward_score=result.reward,
                    num_turns=result.turns,
                    metrics=AgentLoopMetrics(
                        generate_sequences=time.monotonic() - start
                    ),
                    extra_fields={
                        "trajectory_uid": uid,
                        "segment_uid": f"{uid}/turn-{segment.turn_start}",
                        "audit_path": result.audit_path,
                        "termination": result.termination,
                        "min_global_steps": minimum,
                        "max_global_steps": maximum,
                        "generation_version_ranges": segment.generation_version_ranges,
                        "version_range_complete": result.version_range_complete,
                        **assessment_fields,
                        "reward_extra_info": {
                            "context_clears": result.context_clears,
                            "terminal": result.termination == "terminal",
                            "reward": result.reward,
                            "submitted": float(result.termination == "terminal"),
                            "strict_success": result.terminal_metrics.get("solved"),
                            "placement_accuracy": result.terminal_metrics.get(
                                "placement_accuracy"
                            ),
                            "turns": result.turns,
                            "generated_tokens": result.generated_tokens,
                            "tool_errors": result.tool_error_count,
                        },
                    },
                )
            )
        if not outputs:
            raise ValueError("no policy tokens produced")
        return outputs


# Pinned upstream exposes this Ray-decorated worker class. Keep this access
# isolated here and guard it with an import test on every upstream change.
_Worker = AgentLoopWorkerTQ.__ray_metadata__.modified_class


@ray.remote
class GroupWorker(_Worker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qwen4_tokenizer_identity = (
            qwen4_tokenizer_identity(self.tokenizer, self.model_config.tokenizer_path)
            if self.hf_model_type == "qwen4_moe"
            else None
        )

    def _compute_multi_modal_inputs(self, output, input_ids):
        if not output.multi_modal_data:
            return {}
        return super()._compute_multi_modal_inputs(output, input_ids)

    def _compute_position_ids(self, input_ids, attention_mask, multi_modal_inputs):
        media_keys = (
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
            "input_features",
        )
        if not any(key in multi_modal_inputs for key in media_keys):
            # Text-only Qwen expands these positions into its rotary axes itself.
            # Avoid the upstream 3D ragged-axis workaround corrupting TQ offsets.
            return (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)
        return super()._compute_position_ids(
            input_ids, attention_mask, multi_modal_inputs
        )

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        # Defer all publication until the logical prompt group has been selected.
        return output

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        uid = prompt["uid"]
        partition = "val" if trajectory["validate"] else "train"
        if _group_path(uid).exists():
            # A retried call must not reopen the same published/consumed key.
            # Native checkpoint recovery explicitly registers pending prompts.
            try:
                status = await _prompt_status(partition, uid)
            except (Exception, asyncio.CancelledError) as exc:
                record_uncertain_publication(
                    partition, uid, prompt.get("global_steps"), include_pending=True
                )
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise _GroupPublishStatusUncertain(
                    f"Cannot confirm published group {uid} before retrying"
                ) from exc
            if status == "finished":
                return
            if status != "pending":
                record_uncertain_publication(partition, uid, prompt.get("global_steps"))
                raise _GroupPublishStatusUncertain(
                    f"Cannot reopen published group {uid} with queue status {status!r}"
                )
            clear_uncertain_publication(partition, uid)
        record_event(
            "group_started",
            group_uid=uid,
            partition=partition,
            dispatch_version=prompt.get("global_steps"),
        )
        await _write_prompt_status(partition, prompt, "running")
        try:
            return await self._run_prompt_selected(
                prompt, sampling_params, trajectory, trace
            )
        except _GroupPublishStatusUncertain:
            raise
        except Exception as exc:
            record_event(
                "group_failed",
                group_uid=uid,
                partition=partition,
                reason=type(exc).__name__,
            )
            logger.exception("Prompt preparation failed for %s", uid)
            await _write_prompt_status(partition, prompt, "failure")

    async def _run_prompt_selected(
        self, prompt, sampling_params, trajectory, trace=False
    ):
        prompt = dict(prompt)
        if self.qwen4_tokenizer_identity is not None:
            prompt["_qwen4_tokenizer_identity"] = self.qwen4_tokenizer_identity
        uid = prompt["uid"]
        record = json.loads(prompt["record_json"])
        prompt_uid = normalize_prompt_uid(record["prompt_uid"])
        validate = trajectory["validate"]
        partition = "val" if validate else "train"
        retain = prompt.pop(
            "__rollout_n__",
            (
                self.config.actor_rollout_ref.rollout.val_kwargs.n
                if validate
                else self.config.actor_rollout_ref.rollout.n
            ),
        )
        from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
        from long_horizon_rl.group_config import resolve_group_counts

        agent_name = prompt.get(
            "agent_name",
            getattr(
                getattr(self.config.actor_rollout_ref.rollout, "agent", None),
                "default_agent_loop",
                None,
            ),
        )
        agent_settings = _agent_loop_registry.get(agent_name, {}).get(
            "episode_config", {}
        )
        attempts, retain = resolve_group_counts(
            retain,
            agent_settings,
            validate=validate,
            distillation=self.config.distillation.enabled,
        )
        do_sample = prompt.pop("__do_sample__", True)
        run_sampling_params = dict(sampling_params)
        if not validate and not do_sample:
            apply_greedy_sampling_params(run_sampling_params)
        original_uid = recovery_uid(record, uid)
        previous_group = Path(
            os.environ.get("LONG_HORIZON_AUDIT_DIR", "outputs/episodes")
        ) / (str(original_uid) + ".group.json")
        sessions = list(range(attempts))
        replay_order = None
        timeout_candidates = {}
        if not previous_group.exists():
            previous_group = previous_group.with_suffix(".pending.json")
        if not validate and previous_group.exists():
            group = json.loads(previous_group.read_text())
            if (
                group["retained"] != retain
                or group["attempts"] != attempts
                or normalize_prompt_uid(group["prompt_uid"]) != prompt_uid
            ):
                raise ValueError("completed group contract changed")
            replay_order = group["selected_trajectories"]
            timeout_candidates.update(group.get("timeout_candidates", {}))
            if len(set(replay_order)) != retain or any(
                not u.startswith(str(original_uid) + "/") for u in replay_order
            ):
                raise ValueError("invalid completed group identities")
            sessions = [int(u.rsplit("/", 1)[1]) for u in replay_order]
            for session in sessions:
                cache = previous_group.parent / (
                    f"{original_uid}_{session}.replay.json"
                )
                if not cache.exists():
                    raise ValueError("selected completed trajectory cache missing")
        ledger = CancellationLedger(previous_group.parent)
        candidate_uids = [f"{original_uid}/{i}" for i in sessions]
        group_path = _group_path(uid)

        async def factory(candidate_uid):
            session = int(candidate_uid.rsplit("/", 1)[1])
            identity = {
                "group_uid": uid,
                "trajectory_uid": candidate_uid,
                "partition": partition,
            }
            record_event("attempt_started", **identity)
            try:
                outputs = await self._run_agent_loop(
                    dict(run_sampling_params),
                    trajectory=trajectory,
                    trace=trace,
                    session_id=session,
                    **prompt,
                )
            except EpisodeDeadlineExceeded as exc:
                if exc.timeout_assessment is not None:
                    timeout_candidates[candidate_uid] = exc.timeout_assessment
                record_event(
                    "attempt_finished",
                    **identity,
                    status="episode_timeout",
                    assessment=exc.timeout_assessment,
                )
                raise
            except (Exception, asyncio.CancelledError) as exc:
                record_event(
                    "attempt_finished",
                    **identity,
                    status=(
                        "cancelled"
                        if isinstance(exc, asyncio.CancelledError)
                        else "failed"
                    ),
                    reason=type(exc).__name__,
                )
                raise
            if outputs and outputs[-1].extra_fields.get("timeout_assessment"):
                timeout_candidates[candidate_uid] = {
                    **outputs[-1].extra_fields["timeout_assessment"],
                    "reward": outputs[-1].reward_score,
                }
            if outputs:
                final = outputs[-1]
                record_event(
                    "attempt_finished",
                    **identity,
                    status=final.extra_fields["termination"],
                    reward=final.reward_score,
                    assessment=final.extra_fields.get("timeout_assessment"),
                    min_version=final.extra_fields.get("min_global_steps"),
                    max_version=final.extra_fields.get("max_global_steps"),
                )
            return outputs

        def valid(outputs):
            return valid_episode_outputs(
                outputs,
                accept_scored_timeouts=(
                    not validate
                    and agent_settings.get("episode_timeout_seconds") is not None
                    and agent_settings.get("timeout_scoring_seconds") is not None
                ),
            )

        replayable_publication = False
        finish_requested = False
        try:
            selected = await select_attempts(
                factory, candidate_uids, retain, valid, ledger
            )
            if replay_order:
                selected.sort(
                    key=lambda outputs: replay_order.index(
                        outputs[-1].extra_fields["trajectory_uid"]
                    )
                )
            if self.config.distillation.enabled and not validate:
                from .opd_scoring import score_earlier_segments

                await score_earlier_segments(self, selected[:retain], prompt)
            selected_uids = [o[-1].extra_fields["trajectory_uid"] for o in selected]
            group_path.parent.mkdir(parents=True, exist_ok=True)
            group_tmp = group_path.with_suffix(".tmp")
            with group_tmp.open("w") as handle:
                json.dump(
                    {
                        "uid": uid,
                        "dispatch_version": prompt.get("global_steps"),
                        "prompt_uid": prompt_uid,
                        "trajectory_group_uid": original_uid,
                        "reused_group": replay_order is not None,
                        "attempts": attempts,
                        "dispatched_attempts": len(sessions),
                        "retained": retain,
                        "partition": partition,
                        "selected_trajectories": selected_uids,
                        "cancelled_trajectories": [
                            candidate_uid
                            for candidate_uid in candidate_uids
                            if candidate_uid not in selected_uids
                        ],
                        **(
                            {
                                "timeout_candidates": {
                                    candidate: {
                                        **assessment,
                                        "selected": candidate in selected_uids,
                                    }
                                    for candidate, assessment in timeout_candidates.items()
                                }
                            }
                            if timeout_candidates
                            else {}
                        ),
                    },
                    handle,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                handle.flush()
                os.fsync(handle.fileno())
            if not validate:
                # Reusing these session indexes also overwrites any rows from
                # an interrupted publication under their original native keys.
                pending = group_path.with_suffix(".pending.json")
                group_tmp.replace(pending)
                group_tmp = pending
                replayable_publication = True
            for session, outputs in enumerate(selected):
                ledger.check(outputs[-1].extra_fields["trajectory_uid"])
                if validate:
                    for output in outputs:
                        info = output.extra_fields.get("reward_extra_info", {})
                        # Native validation already collects rm_scores as reward.
                        output.extra_fields["reward_extra_info"] = {
                            key: value for key, value in info.items() if key != "reward"
                        }
                await super()._agent_loop_postprocess(
                    outputs, validate, session_id=session, **prompt
                )
            group_tmp.replace(group_path)
            ready_requested = time.time()
            finish_requested = True
            await tq.async_kv_put(
                key=uid, partition_id=partition, tag={"status": "finished"}
            )
            record_event(
                "group_ready",
                group_uid=uid,
                partition=partition,
                time=ready_requested,
                dispatched_attempts=len(sessions),
                selected=selected_uids,
                dispatch_version=prompt.get("global_steps"),
            )
        except (Exception, asyncio.CancelledError) as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            if finish_requested:
                # A missing acknowledgement can follow a successful write or a
                # learner claim. Even "running" may race a delayed commit.
                status = None
                status_error = None
                for attempt in range(3):
                    try:
                        status = await _prompt_status(partition, uid)
                    except Exception as error:
                        status_error = error
                    else:
                        status_error = None
                        if status == "finished":
                            break
                    if attempt < 2:
                        await asyncio.sleep(0.1)
                if status != "finished":
                    record_uncertain_publication(
                        partition, uid, prompt.get("global_steps")
                    )
                record_event(
                    "group_publish_ack_uncertain",
                    group_uid=uid,
                    partition=partition,
                    reason=type(exc).__name__,
                    queue_status=status,
                )
                logger.warning(
                    "Final acknowledgement for %s was lost; queue status is %s",
                    uid,
                    status,
                )
                if cancelled:
                    raise
                if status == "finished":
                    return
                raise _GroupPublishStatusUncertain(
                    f"Unconfirmed publication of {uid}; retained {group_path}"
                ) from (status_error or exc)
            record_event(
                "group_failed",
                group_uid=uid,
                partition=partition,
                reason=type(exc).__name__,
            )
            preserve_replay = replayable_publication and not cancelled
            if not preserve_replay:
                for candidate_uid in candidate_uids:
                    ledger.mark(candidate_uid, "group_failed_or_cancelled")
            try:
                if not preserve_replay:
                    group_path.with_suffix(".pending.json").unlink(missing_ok=True)
                if timeout_candidates:
                    failure_path = group_path.with_suffix(".failure.json")
                    failure_tmp = failure_path.with_suffix(".tmp")
                    failure_tmp.write_text(
                        json.dumps(
                            {
                                "uid": uid,
                                "partition": partition,
                                "timeout_candidates": {
                                    candidate: {**assessment, "selected": False}
                                    for candidate, assessment in timeout_candidates.items()
                                },
                            },
                            allow_nan=False,
                        )
                    )
                    failure_tmp.replace(failure_path)
            finally:
                logger.exception("Prompt group failed for %s", uid)
                await _write_prompt_status(partition, prompt, "failure")
            if cancelled:
                raise


class AgentLoopManager(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = GroupWorker
        # AgentLoopManagerTQ overwrites the worker class, so call its parent directly.
        from verl.experimental.agent_loop.agent_loop import (
            AgentLoopManager as BaseManager,
        )

        BaseManager.__init__(self, *args, **kwargs)
