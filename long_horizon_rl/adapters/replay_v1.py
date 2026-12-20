"""Observe native replay decisions and reserve ready groups for one actor update."""

import math

import transfer_queue as tq
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1.replay_buffer import (
    ReplayBufferAsync,
    _accumulate_eviction_metrics,
)

from long_horizon_rl.timeline import record_event, timeline_enabled


class HorizonReplayBuffer(ReplayBufferAsync):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reserved = set()
        self._reported_depths = {}

    def _sync_metadata_from_transfer_queue(self):
        super()._sync_metadata_from_transfer_queue()
        if not timeline_enabled():
            return
        for partition in self.prompt_global_steps.keys() | self._reported_depths.keys():
            depths = {
                "pending": len(self.pending_keys[partition]),
                "running": len(self.running_keys[partition]),
                "ready": len(self.finished_keys[partition] - self.reserved),
                "failed": len(self.failure_keys[partition]),
                "reserved": len(self.finished_keys[partition] & self.reserved),
            }
            if depths != self._reported_depths.get(partition):
                record_event("queue_depth", partition=partition, **depths)
                self._reported_depths[partition] = depths

    def _evict_terminal_groups(self, global_steps, partition_id, eviction_reasons):
        if timeline_enabled():
            stale, filtered, failed, _ = eviction_reasons
            versions = self.prompt_global_steps[partition_id]
            for uid in stale | filtered | failed:
                record_event(
                    "group_dropped",
                    group_uid=uid,
                    partition=partition_id,
                    step=global_steps,
                    dispatch_version=versions.get(uid),
                    reasons=[
                        reason
                        for reason, members in (
                            ("stale", stale),
                            ("filtered", filtered),
                            ("rollout_failure", failed),
                        )
                        if uid in members
                    ],
                )
        return super()._evict_terminal_groups(
            global_steps, partition_id, eviction_reasons
        )

    def _materialize_batch(
        self, partition_id, selected_prompt_uids, partition_snapshot
    ):
        batch = super()._materialize_batch(
            partition_id, selected_prompt_uids, partition_snapshot
        )
        for uid in selected_prompt_uids:
            record_event(
                "group_admitted",
                group_uid=uid,
                partition=partition_id,
                dispatch_version=self.prompt_global_steps[partition_id].get(uid),
            )
        return batch

    def _sampleable_terminal_keys(self, partition_id, eviction_reasons):
        ready = super()._sampleable_terminal_keys(partition_id, eviction_reasons)
        return ready - self.reserved if partition_id == "train" else ready

    def reserve_ready(self, step, count):
        """Keep the native prompt keys until the update has completed.

        Old-policy reads and backward use the immutable finished rows. A failed
        update releases its in-memory selection without deleting queue prompts.
        """
        ready, metrics = self.wait_for_sampleable(step, "train", count)
        versions = self.prompt_global_steps["train"]
        selected = sorted(ready, key=lambda uid: (versions.get(uid, 0), uid))[:count]
        keys, tags = [], []
        members = set(selected)
        for key, tag in self.partitions["train"].items():
            if key.rsplit("_", 2)[0] in members:
                keys.append(key)
                tags.append(tag)
        if {key.rsplit("_", 2)[0] for key in keys} != members:
            raise RuntimeError("a finished prompt group has no trajectory rows")
        self.reserved.update(selected)
        return (
            KVBatchMeta(partition_id="train", keys=keys, tags=tags),
            selected,
            metrics,
        )

    def commit_reservations(self):
        tq.kv_clear(partition_id="train", keys=sorted(self.reserved))
        self.reserved.clear()

    def accumulate_eviction_metrics(self, metrics, current):
        stale_count = current.get(
            f"{self._metrics_prefix('train')}/off_policy/evicted_samples", 0
        )
        _accumulate_eviction_metrics(metrics, current, stale_count)


def build_horizon_replay(trainer):
    config = trainer.config.trainer.v1
    sampler = config.sampler
    if (sampler.get("custom_sampler") or {}).get("path"):
        raise ValueError("Horizon timeline/streaming requires the native async sampler")
    poll_interval = float(sampler.get("poll_interval", 2.0))
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("sampler poll_interval must be finite and positive")
    return HorizonReplayBuffer(
        trainer_mode=trainer.trainer_mode,
        trainer_config=config.get(trainer.trainer_mode, {}),
        max_off_policy_threshold=sampler.max_off_policy_threshold,
        max_off_policy_strategy=sampler.max_off_policy_strategy,
        sampler_kwargs=sampler.sampler_kwargs,
        refill_fn=trainer._add_prompts_to_generate,
        filter_groups_metric=trainer._resolve_filter_groups_metric(),
        sync_refill_failed_groups=bool(sampler.get("sync_refill_failed_groups", False)),
        poll_interval=poll_interval,
    )
