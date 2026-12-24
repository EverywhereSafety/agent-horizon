"""Fixed-partition, complete-query streaming with one FSDP2 optimizer step."""

import json
import math
import os
from pathlib import Path
from uuid import uuid4

import transfer_queue as tq
from transfer_queue import KVBatchMeta
from verl.utils.debug import marked_timer
from verl.utils.tensordict_utils import get_non_tensor_data

from long_horizon_rl.timeline import record_event
from long_horizon_rl.adapters.verl_compat_v1 import (
    ROLLOUT_DIFF_MAX,
    ROLLOUT_DIFF_MEAN,
    ROLLOUT_MISMATCH_COUNT,
    ROLLOUT_VALID_TOKENS,
)


def stream_batch_multiple(config, dp_size):
    actor, rollout = config.actor, config.rollout
    if actor.use_dynamic_bsz:
        return dp_size
    return dp_size * math.lcm(
        actor.ppo_micro_batch_size_per_gpu,
        rollout.log_prob_micro_batch_size_per_gpu,
    )


def streaming_chunk_size(config):
    size = config.trainer.get("streaming_groups_per_chunk", 0)
    if type(size) is not int or not 0 <= size <= config.data.train_batch_size:
        raise ValueError("streaming_groups_per_chunk must be in [0, train_batch_size]")
    if not size:
        return 0
    actor = config.actor_rollout_ref.actor
    separate = config.trainer.v1.separate_async
    correction = config.algorithm.get("rollout_correction") or {}
    fsdp = actor.fsdp_config
    unsupported = (
        actor.strategy != "fsdp2"
        or actor.get("ppo_epochs", 1) != 1
        or actor.policy_loss.get("loss_mode", "vanilla") != "vanilla"
        or config.algorithm.use_kl_in_reward
        or config.distillation.enabled
        or separate.parameter_sync_step != 1
        or (separate.get("hybrid_rollout") or {}).get("enable_switch", False)
        or fsdp.param_offload
        or fsdp.optimizer_offload
        or fsdp.get("offload_policy", False)
        or (not actor.use_dynamic_bsz and not actor.ppo_micro_batch_size_per_gpu)
        or config.trainer.get("critic_warmup", 0)
        or config.trainer.get("model_aware_microbatching", False)
        or correction.get("rollout_is_batch_normalize", False)
        or correction.get("bypass_mode", False)
    )
    if unsupported:
        raise ValueError(
            "streaming requires fixed resident FSDP2 actors, one epoch and sync step, "
            "vanilla GRPO token-sum, and per-row rollout correction"
        )
    return size


class UpdateJournal:
    def __init__(self, directory, step, sample_count):
        self.uid = f"{step}-{uuid4().hex}"
        self.path = Path(directory) / "streaming" / f"{self.uid}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = {
            "update_uid": self.uid,
            "step": step,
            "old_policy_optimizer_step": step - 1,
            "expected_groups": sample_count,
            "chunks": [],
        }

    def write(self, status, **fields):
        self.state.update(status=status, **fields)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w") as handle:
            json.dump(self.state, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(self.path)

    def claim(self, groups, batch):
        self.state["chunks"].append(
            {
                "groups": groups,
                "keys": list(batch.keys),
                "versions": [
                    {
                        name: tag.get(name)
                        for name in (
                            "global_steps",
                            "min_global_steps",
                            "max_global_steps",
                        )
                    }
                    for tag in batch.tags
                ],
            }
        )
        self.write("accumulating")


def _merge_lineage(lineages):
    merged = {
        **{
            key: sorted({v for lineage in lineages for v in lineage.get(key, ())})
            for key in ("native_prompt_uids", "prompt_uids", "episode_uids")
        },
        "policy_tokens": sum(item["policy_tokens"] for item in lineages),
        "policy_trajectories": sum(item["policy_trajectories"] for item in lineages),
        "policy_segments": {
            key: count
            for item in lineages
            for key, count in item["policy_segments"].items()
        },
    }
    timeout_segments = {
        key: assessment
        for item in lineages
        for key, assessment in item.get("timeout_segments", {}).items()
    }
    if timeout_segments:
        merged["timeout_segments"] = timeout_segments
    return merged


def stream_step(trainer, metrics, timing_raw, group_count):
    """Prepare/backward each ready chunk in sequence; leave native sync to on_step_end."""
    step = trainer.global_steps
    rollout = trainer.config.actor_rollout_ref.rollout
    prefetch_only = trainer.config.trainer.get("streaming_prefetch_only", False)
    expected_sessions = group_count * rollout.n
    correction = trainer.config.algorithm.get("rollout_correction") or {}
    save_masks = correction.get("rollout_rs") is not None
    replay = trainer.replay_buffer
    actor = trainer.actor_rollout_wg
    journal = UpdateJournal(trainer.config.trainer.default_local_dir, step, group_count)
    keys, tags, padding_keys = [], [], []
    actor_chunks, summed_loss, admitted = 0, 0.0, 0
    prepared = []
    original_masks = []
    mismatch_count = scored_tokens = 0
    difference_sum = difference_max = 0.0
    finishing = False
    opened = False
    trainer._last_batch_lineage_step = None
    trainer._streaming_expected_sessions = expected_sessions

    def accumulate(batch):
        nonlocal opened, actor_chunks, summed_loss
        if not opened:
            opened = True
            actor.begin_stream_update(journal.uid)
        batch.fields = None
        batch.extra_info.update(
            stream_update_uid=journal.uid,
            stream_chunk=actor_chunks,
            global_batch_size=expected_sessions,
            temperature=rollout.temperature,
            calculate_entropy=False,
        )
        with marked_timer("update_actor", timing_raw, color="red"):
            output = trainer._stage_call(
                "stream_backward", actor.accumulate_stream_chunk, batch
            )
        values = get_non_tensor_data(output, "stream_loss", None)
        if hasattr(values, "tolist"):
            values = values.tolist()
        if isinstance(values, (int, float)):
            values = [values]
        values = list(values or [])
        if not values or any(not math.isfinite(value) for value in values):
            raise RuntimeError("nonfinite or missing streamed policy loss")
        summed_loss += values[0]
        actor_chunks += 1

    try:
        journal.write("waiting")
        while admitted < group_count:
            count = min(trainer._streaming_chunk_size, group_count - admitted)
            with marked_timer("gen", timing_raw, color="red"):
                trainer.on_sample_begin()
                try:
                    batch, groups, eviction_metrics = replay.reserve_ready(step, count)
                finally:
                    trainer.on_sample_end()
            journal.claim(groups, batch)
            for uid in groups:
                record_event(
                    "group_admitted",
                    group_uid=uid,
                    partition="train",
                    step=step,
                    dispatch_version=replay.prompt_global_steps["train"].get(uid),
                )
            admitted += len(groups)
            replay.accumulate_eviction_metrics(metrics, eviction_metrics)
            sessions_by_group = {uid: set() for uid in groups}
            for key in batch.keys:
                uid, session, _ = key.rsplit("_", 2)
                sessions_by_group[uid].add(session)
            if any(
                len(sessions) != rollout.n for sessions in sessions_by_group.values()
            ):
                raise RuntimeError("streaming requires complete native query groups")
            batch.extra_info["temperature"] = rollout.temperature
            if trainer.reward_loop_manager.reward_loop_worker_handles is None:
                with marked_timer("reward", timing_raw, color="yellow"):
                    batch = trainer._compute_reward_colocate(batch, metrics=metrics)
            batch = trainer._stage_call(
                "stream_pack", trainer._balance_batch, batch, metrics=metrics
            )
            padding_keys.extend(
                key for key, tag in zip(batch.keys, batch.tags) if tag.get("is_padding")
            )
            with marked_timer("old_log_prob", timing_raw, color="blue"):
                chunk_metrics = {}
                batch = trainer._compute_old_log_prob(batch, metrics=chunk_metrics)
                metrics.update(chunk_metrics)
                if ROLLOUT_MISMATCH_COUNT in chunk_metrics:
                    count = chunk_metrics[ROLLOUT_VALID_TOKENS]
                    mismatch_count += chunk_metrics[ROLLOUT_MISMATCH_COUNT]
                    scored_tokens += count
                    if count:
                        difference_sum += chunk_metrics[ROLLOUT_DIFF_MEAN] * count
                        difference_max = max(
                            difference_max, chunk_metrics[ROLLOUT_DIFF_MAX]
                        )
                    metrics[ROLLOUT_MISMATCH_COUNT] = mismatch_count
                    metrics[ROLLOUT_VALID_TOKENS] = scored_tokens
                    metrics[ROLLOUT_DIFF_MAX] = (
                        difference_max if scored_tokens else math.nan
                    )
                    metrics[ROLLOUT_DIFF_MEAN] = (
                        difference_sum / scored_tokens if scored_tokens else math.nan
                    )
            if save_masks:
                train_keys = [
                    key
                    for key, tag in zip(batch.keys, batch.tags)
                    if not tag.get("is_padding")
                ]
                original_masks.append(
                    (
                        train_keys,
                        tq.kv_batch_get(
                            keys=train_keys,
                            partition_id="train",
                            select_fields=["response_mask"],
                        ),
                    )
                )
            with marked_timer("adv", timing_raw, color="brown"):
                batch = trainer._compute_advantage(batch, metrics=metrics)
            keys.extend(batch.keys)
            tags.extend(batch.tags)
            lineage = trainer._last_batch_lineage[-1]
            journal.state["chunks"][-1]["lineage"] = lineage
            if not lineage["policy_trajectories"]:
                continue
            if prefetch_only:
                prepared.append(batch)
            else:
                accumulate(batch)

        for batch in prepared:
            accumulate(batch)

        lineage = _merge_lineage(trainer._last_batch_lineage)
        sessions = lineage["policy_trajectories"]
        if not sessions:
            raise RuntimeError("streaming update has no trainable trajectories")
        scale = expected_sessions / sessions
        journal.write("finalizing", lineage=lineage)
        finishing = True
        with marked_timer("update_actor", timing_raw, color="red"):
            actor_metrics = trainer._stage_call(
                "stream_optimizer",
                actor.finish_stream_update,
                journal.uid,
                actor_chunks,
                scale,
            )
        actor_result = actor_metrics[0]
        metrics.update(
            {
                "actor/grad_norm": actor_result["grad_norm"],
                "actor/lr": actor_result["lr"],
                "actor/loss": summed_loss * scale,
                "long_horizon/stream_chunks": actor_chunks,
                "long_horizon/actor_rows": len(keys),
                "long_horizon/optimizer_minibatches_per_epoch": 1,
            }
        )
        replay.commit_reservations()
        journal.write("committed", lineage=lineage, actor_chunks=actor_chunks)
        record_event(
            "actor_consumed",
            step=step,
            trigger=trainer.local_trigger_step,
            lineage=lineage,
        )
        return KVBatchMeta(partition_id="train", keys=keys, tags=tags)
    except BaseException as exc:
        # Once the finalize RPC starts, an optimizer mutation is possible even
        # when its caller sees an error. Resume from a native full checkpoint.
        try:
            journal.write(
                "finalize_uncertain" if finishing else "aborted",
                error=type(exc).__name__,
            )
        finally:
            try:
                if opened:
                    actor.abort_stream_update(journal.uid)
            finally:
                if not finishing:
                    for train_keys, masks in original_masks:
                        tq.kv_batch_put(
                            keys=train_keys, partition_id="train", fields=masks
                        )
                    if padding_keys:
                        tq.kv_clear(partition_id="train", keys=padding_keys)
        raise
    finally:
        replay.reserved.clear()
        trainer._streaming_expected_sessions = 0
