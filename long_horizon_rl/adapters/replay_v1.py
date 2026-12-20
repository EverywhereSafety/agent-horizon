"""Record native replay admission, eviction and queue depth."""

import math

from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync

from long_horizon_rl.timeline import record_event, timeline_enabled


class HorizonReplayBuffer(ReplayBufferAsync):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._reported_depths = {}

    def _sync_metadata_from_transfer_queue(self):
        super()._sync_metadata_from_transfer_queue()
        if not timeline_enabled():
            return
        for partition in self.prompt_global_steps.keys() | self._reported_depths.keys():
            depths = {
                "pending": len(self.pending_keys[partition]),
                "running": len(self.running_keys[partition]),
                "ready": len(self.finished_keys[partition]),
                "failed": len(self.failure_keys[partition]),
                "reserved": 0,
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


def build_horizon_replay(trainer):
    config = trainer.config.trainer.v1
    sampler = config.sampler
    if (sampler.get("custom_sampler") or {}).get("path"):
        raise ValueError("Horizon timeline requires the native async sampler")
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
