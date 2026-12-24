"""Emit stage boundaries while retaining upstream computation and timing."""

import logging
import os
import time
from long_horizon_rl.timeline import record_event

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class ProgressMixin:
    def _stage_call(self, stage, call, *args, **kwargs):
        start = time.monotonic()
        logger.info(
            "LONG_HORIZON_STAGE start step=%s stage=%s wall_time=%.6f",
            self.global_steps,
            stage,
            time.time(),
        )
        try:
            record_event(
                "learner_stage_started",
                step=self.global_steps,
                stage=stage,
                trigger=getattr(self, "local_trigger_step", 0),
            )
            result = call(*args, **kwargs)
        except BaseException:
            record_event(
                "learner_stage_failed",
                step=self.global_steps,
                stage=stage,
                trigger=getattr(self, "local_trigger_step", 0),
            )
            logger.exception(
                "LONG_HORIZON_STAGE failed step=%s stage=%s", self.global_steps, stage
            )
            raise
        logger.info(
            "LONG_HORIZON_STAGE end step=%s stage=%s seconds=%.3f wall_time=%.6f",
            self.global_steps,
            stage,
            time.monotonic() - start,
            time.time(),
        )
        record_event(
            "learner_stage_finished",
            step=self.global_steps,
            stage=stage,
            trigger=getattr(self, "local_trigger_step", 0),
            seconds=time.monotonic() - start,
        )
        return result

    def _compute_old_log_prob(self, batch, metrics):
        if self.config.trainer.get("verify_rollout_provenance", False):
            from .verify_queue_v1 import verify_queue_batch

            self._stage_call("queue_provenance", verify_queue_batch, batch)
        return self._stage_call(
            "old_log_prob", super()._compute_old_log_prob, batch, metrics
        )

    def _update_actor(self, batch, metrics):
        rows = len(batch.keys)
        minibatch_rows = (
            self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            * self.config.actor_rollout_ref.rollout.n
        )
        metrics["long_horizon/actor_rows"] = rows
        metrics["long_horizon/optimizer_minibatches_per_epoch"] = rows // minibatch_rows
        logger.info(
            "Actor batch contains %s emitted rows; %s rows per optimizer minibatch",
            rows,
            minibatch_rows,
        )
        result = self._stage_call("update_actor", super()._update_actor, batch, metrics)
        if getattr(self, "_last_batch_lineage_step", None) == self.global_steps:
            record_event(
                "actor_consumed",
                step=self.global_steps,
                trigger=getattr(self, "local_trigger_step", 0),
                lineage=self._last_batch_lineage[-1],
            )
        return result

    def _save_checkpoint(self):
        from omegaconf import open_dict

        trainer = self.config.trainer
        minimum = trainer.get("checkpoint_min_free_bytes", 0)
        if minimum:
            from long_horizon_rl.storage_budget import checkpoint_space

            budget = checkpoint_space(trainer.default_local_dir, minimum)
            logger.info("CHECKPOINT_SPACE %s", budget)
        callback = trainer.get("checkpoint_callback_class")
        if (
            callback
            != "long_horizon_rl.adapters.checkpoint_v1.PersistentRetentionCallback"
        ):
            return self._stage_call("save_checkpoint", super()._save_checkpoint)
        # Native rank-level pruning precedes the full trainer/queue commit.
        # Delegate all deletion to our post-commit persistent callback instead.
        keep = (
            1
            if trainer.get("remove_previous_ckpt_in_save", False)
            else trainer.get("max_actor_ckpt_to_keep", 2)
        )
        overrides = {
            "checkpoint_retention_count": keep,
            "max_actor_ckpt_to_keep": None,
            "max_critic_ckpt_to_keep": None,
            "remove_previous_ckpt_in_save": False,
        }
        original = {key: trainer.get(key) for key in overrides if key in trainer}
        with open_dict(trainer):
            trainer.update(overrides)
        try:
            return self._stage_call("save_checkpoint", super()._save_checkpoint)
        finally:
            with open_dict(trainer):
                for key in overrides:
                    if key in original:
                        trainer[key] = original[key]
                    else:
                        del trainer[key]
