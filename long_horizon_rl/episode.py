import asyncio
import hashlib
import time
import json
import math
import inspect
import os
from .parser import parse_actions
from .memory import operate, operate_notes
from .context_feedback import warning_notice, clear_notice
from pathlib import Path
from dataclasses import asdict
from .contracts import (
    MAX_TIMEOUT_REWARD,
    EpisodeCleanupError,
    EpisodeResult,
    Segment,
    normalize_prompt_uid,
)
from .diagnostics.provenance_check import FINALIZATION_RECORD, read_audit_rows
from .sandbox import (
    IsolatedEnvironment,
    SandboxInvalidTimeoutScore,
    SandboxTimeoutScoreUnavailable,
)
from .timeline import measure


def _audit_error_count(rows):
    return sum(
        bool(reply.get("error"))
        for row in rows
        for reply in row.get("observation", {}).get(
            "tool_results", [row.get("observation", {})]
        )
    )


def _validate_committed_audit(handle, state):
    count = errors = 0
    for row in read_audit_rows(handle, state["audit_offset"]):
        if row.get("turn") != count:
            raise ValueError("committed audit turns are unaligned")
        errors += _audit_error_count((row,))
        count += 1
    if count != state["next_turn"]:
        raise ValueError("committed audit is missing turns")
    return errors


async def _run_episode(
    record,
    trajectory_uid,
    dispatch_version,
    backend,
    tokenizer,
    env,
    config,
    audit_path=None,
    continuation=None,
    checkpoint_interval=10,
    restored=None,
    timings=None,
    deadline=None,
):
    """Backend generates exact IDs + probabilities; text is only a tool parser sidecar.

    Tokenizer must provide initial(messages), observation(text), memory(dict).
    Complete tool groups are removable; immutable prefix and operational memory survive.
    Every clear starts a new train segment; old tokens stay in the audit/segments.
    """
    started = time.monotonic()
    elapsed_before = 0.0
    prefix = tokenizer.initial(record["messages"])
    feedback = {"notice": "", "warning_sent": False}

    def set_notice(text):
        nonlocal prefix, segment
        messages = [dict(message) for message in record["messages"]]
        if not messages or messages[0].get("role") != "system":
            messages.insert(
                0, {"role": "system", "content": "Context management information."}
            )
        messages[0]["content"] += "\n" + text
        prefix = tokenizer.initial(messages)
        feedback["notice"] = text
        # A changed prefix is new conditioning; preserve the preceding row.
        segment = None

    memory = {}
    memory_encoder = None
    if config.memory_embedding_model:
        from .vector_memory import local_encoder

        memory_encoder = local_encoder(
            config.memory_embedding_model,
            config.memory_embedding_revision,
            config.memory_embedding_max_tokens,
        )
    groups = []
    audit = []
    segments = []
    clears = 0
    reward = 0.0
    reason = "turn_limit"
    turns = 0
    generated_tokens = 0
    tool_error_count = 0
    terminal_metrics = {}
    max_turns = record.get("agent_info", {}).get("max_turn", config.max_turns)
    if type(max_turns) is not int or max_turns <= 0:
        raise ValueError("invalid record max_turn")
    max_turns = min(max_turns, config.max_turns)

    def prompt():
        return prefix + tokenizer.memory(memory) + [t for g in groups for t in g]

    segment = None
    start_turn = 0
    initial_dispatch = dispatch_version
    if restored:
        elapsed_before = restored.get("elapsed_seconds", 0.0)
        memory = restored["memory"]
        groups = restored["groups"]
        segments = [Segment(**s) for s in restored["segments"]]
        segment = segments[-1] if restored["segment_active"] and segments else None
        audit = restored["audit"]
        clears = restored["clears"]
        turns = restored["turns"]
        generated_tokens = restored.get(
            "generated_tokens", sum(len(row["output_ids"]) for row in audit)
        )
        tool_error_count = restored.get("tool_error_count")
        start_turn = restored["next_turn"]
        initial_dispatch = restored.get("initial_dispatch_version")
        if config.context_feedback_enabled:
            feedback.update(restored.get("context_feedback", {}))
            if feedback["notice"]:
                active_segment = segment
                set_notice(feedback["notice"])
                segment = active_segment
    audit_file = None
    try:
        if audit_path is not None:
            path = Path(audit_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                audit_file = path.open("r+" if restored else "x", encoding="utf-8")
            except FileNotFoundError as exc:
                raise ValueError("committed audit file is missing") from exc
        if restored:
            if audit_file is not None:
                audited_errors = _validate_committed_audit(audit_file.buffer, restored)
            else:
                audited_errors = _audit_error_count(audit)
            if tool_error_count is None:
                tool_error_count = audited_errors
            _check_deadline(deadline)
            state_restore = env.restore(restored["environment"])
            if inspect.isawaitable(state_restore):
                await state_restore
            _check_deadline(deadline)
            if audit_file is not None:
                audit_file.seek(restored["audit_offset"])
                audit_file.truncate()
        for turn in range(start_turn, max_turns):
            _check_deadline(deadline)
            if (
                config.max_generated_tokens is not None
                and generated_tokens >= config.max_generated_tokens
            ):
                reason = "generation_limit"
                break
            ids = prompt()
            context_events = []
            if len(ids) > config.clear_trigger_tokens:
                before_tokens = len(ids)
                removed_groups = 0
                removed_tokens = 0
                while True:
                    while groups and len(prompt()) > config.clear_target_tokens:
                        removed = groups.pop(0)
                        removed_groups += 1
                        removed_tokens += len(removed)
                    if config.context_feedback_enabled:
                        set_notice(
                            clear_notice(
                                config.max_context_tokens,
                                config.clear_trigger_tokens,
                                removed_groups,
                                removed_tokens,
                                memory,
                                config.context_memory_title_limit,
                            )
                        )
                    if len(prompt()) <= config.clear_target_tokens or not groups:
                        break
                ids = prompt()
                if len(ids) > config.clear_target_tokens:
                    reason = "immutable_context_overflow"
                    break
                clears += 1
                segment = None
                feedback["warning_sent"] = False
                if config.context_feedback_enabled:
                    context_events.append(
                        {
                            "type": "clear",
                            "before_tokens": before_tokens,
                            "after_tokens": len(ids),
                            "removed_groups": removed_groups,
                            "removed_tokens": removed_tokens,
                        }
                    )
                if record.get("agent_info", {}).get(
                    "apply_context_update_friction", False
                ):
                    hook = getattr(env, "context_update", None)
                    if callable(hook):
                        update = hook()
                        if inspect.isawaitable(update):
                            await update
            margin = config.context_warning_margin_tokens or min(
                config.max_new_tokens, config.clear_trigger_tokens - 1
            )
            if (
                config.context_feedback_enabled
                and not context_events
                and not feedback["warning_sent"]
                and len(ids) >= config.clear_trigger_tokens - margin
            ):
                set_notice(
                    warning_notice(
                        config.max_context_tokens, config.clear_trigger_tokens
                    )
                )
                feedback["warning_sent"] = True
                ids = prompt()
                context_events.append({"type": "warning", "input_tokens": len(ids)})
            cap = min(config.max_new_tokens, config.max_context_tokens - len(ids))
            if config.max_generated_tokens is not None:
                cap = min(cap, config.max_generated_tokens - generated_tokens)
            if cap <= 0:
                reason = "context_overflow"
                break
            if segment is None or ids != segment.prompt_ids + segment.response_ids:
                segment = Segment(list(ids), turn_start=turn)
                segments.append(segment)
            _check_deadline(deadline)
            with measure(timings, "generation"):
                generation = await backend.generate(
                    ids, cap, dispatch_version, trajectory_uid, turn
                )
            _check_deadline(deadline)
            generation.validate(cap)
            generated_tokens += len(generation.token_ids)
            if timings is not None:
                timings["sampled_tokens"] = timings.get("sampled_tokens", 0) + len(
                    generation.token_ids
                )
            segment.append(
                generation.token_ids,
                1,
                generation.log_probs,
                generation.served_version,
                generation.max_served_version,
            )
            turns += 1
            action = {}
            actions = []
            observations = []
            memory_boundary = False
            legacy_tools = getattr(generation, "legacy_tool_protocol", False)
            try:
                actions = parse_actions(
                    generation.text, record.get("tool_schemas"), legacy=legacy_tools
                )
            except (ValueError, KeyError, TypeError) as exc:
                observations = [{"error": str(exc), "done": False}]
            terminal = None
            for action in actions:
                if terminal is not None:
                    observations.append(
                        {
                            "error": "Episode already ended; call not executed.",
                            "done": False,
                        }
                    )
                    continue
                try:
                    if action.get("tool") == "memory_write":
                        args = (
                            action if legacy_tools else action.get("arguments", action)
                        )
                        key, value = args["key"], args["value"]
                        if not isinstance(key, str) or not isinstance(value, str):
                            raise ValueError("memory strings required")
                        memory[key] = value
                        memory_boundary = True
                        reply = {"stored": key, "done": False}
                    elif action.get("tool") == "memory_read":
                        args = (
                            action if legacy_tools else action.get("arguments", action)
                        )
                        key = args["key"]
                        if not legacy_tools and not isinstance(key, str):
                            raise ValueError("memory key must be a string")
                        reply = {"value": memory.get(key), "done": False}
                    elif action.get("tool") == "memory":
                        reply = operate_notes(memory, action.get("arguments", {}))
                    elif action.get("tool") == "operational_memory":
                        reply = operate(
                            memory,
                            action.get("arguments", {}),
                            encoder=memory_encoder,
                            legacy=legacy_tools,
                        )
                        memory_boundary = True
                    else:
                        with measure(timings, "tools"):
                            reply = env.step(action)
                            if inspect.isawaitable(reply):
                                reply = await reply
                except (ValueError, KeyError, TypeError) as exc:
                    reply = {"error": str(exc), "done": False}
                _check_deadline(deadline)
                observations.append(reply)
                if reply.get("done"):
                    terminal = reply
            tool_error_count += sum(bool(reply.get("error")) for reply in observations)
            observation = dict(terminal or observations[-1])
            if len(observations) > 1:
                observation["tool_results"] = observations
            max_chars = record.get("agent_info", {}).get(
                "max_tool_response_chars", 16384
            )

            def visible_result(reply):
                text = json.dumps(reply, sort_keys=True)
                if len(text) > max_chars:
                    visible = {k: reply[k] for k in ("done",) if k in reply}
                    visible.update(truncated=True, result_excerpt=text[:max_chars])
                    text = json.dumps(visible, sort_keys=True)
                return text

            texts = [visible_result(reply) for reply in observations]
            if len(texts) > 1 and callable(getattr(tokenizer, "observations", None)):
                observation_ids = tokenizer.observations(texts)
            else:
                observation_ids = tokenizer.observation(
                    texts[0]
                    if len(texts) == 1
                    else json.dumps({"tool_results": observations}, sort_keys=True)
                )
            audit_record = {
                "turn": turn,
                "tool_protocol": 1 if legacy_tools else 2,
                "input_ids": list(ids),
                "output_ids": list(generation.token_ids),
                "log_probs": list(generation.log_probs),
                "served_version": generation.served_version,
                "action_text": generation.text,
                "observation": observation,
                "cumulative_generated_tokens": generated_tokens,
            }
            if generation.max_served_version is not None:
                audit_record["max_served_version"] = generation.max_served_version
            if config.context_feedback_enabled:
                audit_record["context_events"] = context_events
            if audit_file is None:
                audit.append(audit_record)
            else:
                audit_file.write(json.dumps(audit_record, ensure_ascii=False) + "\n")
                audit_file.flush()
            groups.append(generation.token_ids + observation_ids)
            if (
                len(ids) + len(generation.token_ids) + len(observation_ids)
                > config.max_context_tokens
            ):
                # The observation is not sampled policy data. Keep the complete
                # tool group in history/audit, close the bounded training row,
                # and compact history before the next generation. Never discard
                # the already-sampled assistant tokens or terminate the episode.
                segment = None
            else:
                segment.append(observation_ids, 0, [0.0] * len(observation_ids), -1)
            if (
                continuation is not None
                and not observation.get("done")
                and turns % checkpoint_interval == 0
            ):
                environment = env.snapshot()
                if inspect.isawaitable(environment):
                    environment = await environment
                if audit_file is not None:
                    audit_file.flush()
                    os.fsync(audit_file.fileno())
                _check_deadline(deadline)
                continuation.save(
                    {
                        "memory": memory,
                        "groups": groups,
                        "segments": [asdict(s) for s in segments],
                        "segment_active": segment is not None and not memory_boundary,
                        "audit": audit,
                        "audit_offset": audit_file.tell() if audit_file else 0,
                        "elapsed_seconds": elapsed_before + time.monotonic() - started,
                        "initial_dispatch_version": initial_dispatch,
                        "clears": clears,
                        "turns": turns,
                        "generated_tokens": generated_tokens,
                        "tool_error_count": tool_error_count,
                        "next_turn": turn + 1,
                        "environment": environment,
                        "context_feedback": dict(feedback),
                    }
                )
            if observation.get("done"):
                reward = float(observation["reward"])
                if not math.isfinite(reward):
                    raise ValueError("nonfinite reward")
                terminal_metrics = observation.get("score", {})
                reason = "terminal"
                break
            # Preserve the segment layout used by earlier operational-memory runs.
            if memory_boundary:
                segment = None
        _check_deadline(deadline)
        finalize = getattr(env, "finalize", None)
        if reason in (
            "turn_limit",
            "generation_limit",
            "context_overflow",
            "immutable_context_overflow",
        ) and callable(finalize):
            with measure(timings, "grading"):
                outcome = finalize(reason)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            _check_deadline(deadline)
            reward = float(outcome["reward"])
            if not math.isfinite(reward):
                raise ValueError("nonfinite finalization reward")
            terminal_metrics = outcome.get("score", {})
            if audit_file is not None:
                audit_file.write(
                    json.dumps(
                        {
                            "type": FINALIZATION_RECORD,
                            "termination": reason,
                            "reward": reward,
                            "score": terminal_metrics,
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
    finally:
        if audit_file is not None:
            audit_file.close()
    for s in segments:
        s.validate()
    return EpisodeResult(
        normalize_prompt_uid(record["prompt_uid"]),
        trajectory_uid,
        dispatch_version,
        segments,
        reward,
        reason,
        turns,
        clears,
        audit,
        memory,
        str(audit_path) if audit_path else None,
        generated_tokens,
        terminal_metrics,
        tool_error_count,
        initial_dispatch_version=initial_dispatch,
    )


class EpisodeDeadlineExceeded(RuntimeError):
    """Wall-clock budget exhausted without a usable committed score."""

    def __init__(self, message, timeout_assessment=None):
        super().__init__(message)
        self.timeout_assessment = timeout_assessment


class _WallClockTimeout(Exception):
    pass


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise _WallClockTimeout


async def _with_deadline(call, deadline):
    # Waiting on the task separates our timer from TimeoutError raised by an
    # environment or serving RPC. Drain cancellation before using its state.
    async def complete():
        _check_deadline(deadline)
        result = await call()
        _check_deadline(deadline)
        return result

    task = asyncio.create_task(complete())
    done = ()
    try:
        done, _ = await asyncio.wait(
            {task}, timeout=max(0.0, deadline - time.monotonic())
        )
        if done:
            return task.result()
    finally:
        if not done:
            task.cancel()
            interrupted = False
            while not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError:
                    interrupted = True
            # A second cancellation must not interrupt the child's cleanup.
            if not task.cancelled() and (error := task.exception()) is not None:
                raise error
            if interrupted:
                raise asyncio.CancelledError
    raise _WallClockTimeout


async def _score_committed_timeout(
    record, uid, dispatch_version, env, seconds, audit_path, continuation, elapsed
):
    assessment = {"reward_valid": False}

    def reject(reason, exc=None):
        assessment["failure_reason"] = reason
        raise EpisodeDeadlineExceeded(
            f"episode wall-clock deadline exceeded ({reason})", assessment
        ) from exc

    state = continuation.load() if continuation is not None else None
    if not state or state.get("environment") is None:
        reject("no_committed_state")
    # A retry after an interrupted assessment still has an exhausted execution
    # budget. The boundary and its audit offset stay unchanged.
    if state["elapsed_seconds"] < elapsed:
        state["elapsed_seconds"] = elapsed
        continuation.save(state)
    offset = state["audit_offset"]
    assessment.update(
        assessment_state_ref=hashlib.sha256(
            json.dumps(
                [
                    uid,
                    continuation.fingerprint,
                    state["next_turn"],
                    offset,
                    state["environment"],
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        committed_audit_offset=offset,
        committed_next_turn=state["next_turn"],
        committed_generated_tokens=state.get("generated_tokens"),
    )
    if "timeout_scorer_version" in record:
        assessment["scorer_version"] = record["timeout_scorer_version"]
    segments = [Segment(**s) for s in state["segments"]]
    for segment in segments:
        segment.validate()
    policy_tokens = sum(sum(segment.response_mask) for segment in segments)
    if not policy_tokens:
        reject("no_policy_targets")
    if audit_path is not None:
        try:
            with Path(audit_path).open("rb") as handle:
                _validate_committed_audit(handle, state)
        except (OSError, ValueError) as exc:
            reject("invalid_committed_audit", exc)
    # Requiring a static hook gives the scorer the committed state while
    # keeping the closed execution instance out of its inputs.
    if isinstance(env, IsolatedEnvironment):
        score = env.score_committed_timeout
    else:
        hook = inspect.getattr_static(type(env), "score_timeout", None)
        if not isinstance(hook, staticmethod) or not inspect.iscoroutinefunction(
            hook.__func__
        ):
            reject("scorer_unavailable")
        score = hook.__func__
    started = time.monotonic()
    try:
        reward = await _with_deadline(
            lambda: score(state["environment"]), started + seconds
        )
    except _WallClockTimeout as exc:
        reject("scoring_timeout", exc)
    except SandboxTimeoutScoreUnavailable as exc:
        reject("scorer_unavailable", exc)
    except SandboxInvalidTimeoutScore as exc:
        reject(str(exc), exc)
    except EpisodeCleanupError:
        raise
    except Exception as exc:
        reject("scoring_error", exc)
    finally:
        assessment["evaluation_seconds"] = time.monotonic() - started
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        reject("invalid_reward")
    try:
        reward = float(reward)
    except OverflowError:
        reject("nonfinite_reward")
    if not math.isfinite(reward):
        reject("nonfinite_reward")
    if abs(reward) > MAX_TIMEOUT_REWARD:
        reject("reward_out_of_range")
    assessment["committed_generated_tokens"] = state.get(
        "generated_tokens", policy_tokens
    )
    assessment["reward_valid"] = True
    return EpisodeResult(
        prompt_uid=normalize_prompt_uid(record["prompt_uid"]),
        trajectory_uid=uid,
        dispatch_version=dispatch_version,
        segments=segments,
        reward=reward,
        termination="episode_timeout",
        turns=state["turns"],
        context_clears=state["clears"],
        audit=state["audit"],
        memory=state["memory"],
        audit_path=str(audit_path) if audit_path else None,
        generated_tokens=assessment["committed_generated_tokens"],
        tool_error_count=state.get("tool_error_count", 0),
        timeout_assessment=assessment,
        initial_dispatch_version=state.get("initial_dispatch_version"),
    )


async def run_episode(
    record,
    trajectory_uid,
    dispatch_version,
    backend,
    tokenizer,
    env,
    config,
    audit_path=None,
    continuation=None,
    checkpoint_interval=10,
    timings=None,
    *,
    start_environment=False,
):
    limit = config.episode_timeout_seconds
    started = time.monotonic()
    elapsed = 0.0
    close_started = False
    closed = False

    async def close_environment():
        nonlocal close_started, closed
        close_started = True
        with measure(timings, "cleanup"):
            try:
                cleanup = env.close()
                if inspect.isawaitable(cleanup):
                    await cleanup
            except EpisodeCleanupError:
                raise
            except (Exception, asyncio.CancelledError) as exc:
                raise EpisodeCleanupError("environment close did not complete") from exc
        closed = True

    async def execute(previous, deadline=None):
        try:
            return await _run_episode(
                record,
                trajectory_uid,
                dispatch_version,
                backend,
                tokenizer,
                env,
                config,
                audit_path,
                continuation,
                checkpoint_interval,
                previous,
                timings,
                deadline,
            )
        finally:
            await close_environment()

    def receipt(termination, assessment=None):
        if audit_path is None:
            return
        path = Path(audit_path).with_suffix(".termination.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "trajectory_uid": trajectory_uid,
                    "termination": termination,
                    "elapsed_seconds": elapsed + time.monotonic() - started,
                    **({"timeout_assessment": assessment} if assessment else {}),
                },
                allow_nan=False,
            )
            + "\n"
        )
        tmp.replace(path)

    try:
        exhausted = None
        try:
            if start_environment:
                env = await env.start()
                # The episode execution budget begins after startup.
                started = time.monotonic()
            previous = continuation.load() if continuation is not None else None
        except BaseException:
            await close_environment()
            raise
        elapsed = previous.get("elapsed_seconds", 0.0) if previous else 0.0
        remaining = None if limit is None else limit - elapsed
        if remaining is None:
            result = await execute(previous)
        elif remaining <= 0:
            await close_environment()
            exhausted = "episode deadline exhausted before resume"
        else:
            try:
                deadline = started + remaining
                result = await _with_deadline(
                    lambda: execute(previous, deadline), deadline
                )
            except _WallClockTimeout:
                exhausted = "episode wall-clock deadline exceeded"
            finally:
                if not close_started:
                    await close_environment()
        if exhausted is not None:
            if config.timeout_scoring_seconds is None:
                raise EpisodeDeadlineExceeded(exhausted)
            with measure(timings, "grading"):
                result = await _score_committed_timeout(
                    record,
                    trajectory_uid,
                    dispatch_version,
                    env,
                    config.timeout_scoring_seconds,
                    audit_path,
                    continuation,
                    max(limit, elapsed),
                )
            receipt("episode_timeout", result.timeout_assessment)
        elif continuation is not None:
            continuation.complete()
        return result
    except EpisodeDeadlineExceeded as exc:
        receipt("episode_timeout", exc.timeout_assessment)
        raise
    except EpisodeCleanupError:
        receipt("cleanup_failed")
        raise
    except asyncio.CancelledError as exc:
        if not closed:
            receipt("cleanup_failed")
            raise EpisodeCleanupError("environment close was not confirmed") from exc
        receipt("cancelled")
        raise
