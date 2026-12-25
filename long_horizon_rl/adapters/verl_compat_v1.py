"""Adapt the pinned trainer's rollout publication, GRPO and diagnostics."""

from functools import wraps
from .publication_v1 import check_uncertain_publications, clear_uncertain_publication

ROLLOUT_MISMATCH_COUNT = "training/rollout_logprobs_mismatch_count"
ROLLOUT_DIFF_MAX = "training/rollout_logprobs_diff_max"
ROLLOUT_DIFF_MEAN = "training/rollout_logprobs_diff_mean"
ROLLOUT_VALID_TOKENS = "training/rollout_logprobs_valid_token_count"


def _preserve_trajectory_advantage(native, grpo):
    @wraps(native)
    def compute(data, batch_keys, adv_estimator, *args, **kwargs):
        if adv_estimator != grpo:
            return native(data, batch_keys, adv_estimator, *args, **kwargs)
        mask = data.batch["response_mask"]
        empty = ~mask.bool().any(dim=-1)
        if not mask.shape[-1] or not empty.any():
            return native(data, batch_keys, adv_estimator, *args, **kwargs)

        # The pinned multi-segment GRPO helper reads the scalar advantage from
        # the last row after masking. Give its scalar computation a place to
        # store the value even when the last row has no policy tokens.
        scalar_mask = mask.clone()
        scalar_mask[empty, 0] = 1
        data.batch["response_mask"] = scalar_mask
        try:
            result = native(data, batch_keys, adv_estimator, *args, **kwargs)
        finally:
            data.batch["response_mask"] = mask
        result.batch["response_mask"] = mask
        result.batch["advantages"] = result.batch["advantages"] * mask
        result.batch["returns"] = result.batch["returns"] * mask
        return result

    return compute


def _count_rollout_tokens(native):
    @wraps(native)
    def calculate(data):
        metrics = native(data)
        batch = data.batch
        responses = batch["responses"]
        mask = batch.get("response_mask", batch.get("attention_mask"))
        metrics[ROLLOUT_VALID_TOKENS] = (
            int(mask[:, -responses.shape[-1] :].bool().sum().item())
            if mask is not None
            else responses.numel()
        )
        return metrics

    return calculate


def install(*, streaming=False):
    import transfer_queue as tq
    from verl.trainer.ppo.core_algos import AdvantageEstimator
    from verl.trainer.ppo.v1 import trainer_base
    from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer

    if not getattr(ReplayBuffer, "_horizon_publication_guard", False):
        sync = ReplayBuffer._sync_metadata_from_transfer_queue

        @wraps(sync)
        def sync_with_publication_check(buffer):
            sync(buffer)
            check_uncertain_publications(buffer, tq.kv_list)

        ReplayBuffer._sync_metadata_from_transfer_queue = sync_with_publication_check
        ReplayBuffer._horizon_publication_guard = True

    trainer_class = trainer_base.PPOTrainer
    if not getattr(trainer_class, "_horizon_redispatch_guard", False):
        reissue = trainer_class._reissue_inflight_prompts

        @wraps(reissue)
        def reissue_after_clearing_receipts(trainer, partition_id="train"):
            if trainer.trainer_mode != "sync" and trainer._restored_tq_prompt_count:
                queue = tq.kv_list(partition_id) or {}
                for uid, tag in queue.get(partition_id, {}).items():
                    if tag.get("is_prompt") and tag.get("status") in (
                        "pending",
                        "running",
                    ):
                        # A restart from the same checkpoint can reuse both the
                        # UID and dispatch step before the worker is scheduled.
                        clear_uncertain_publication(partition_id, uid)
            return reissue(trainer, partition_id)

        trainer_class._reissue_inflight_prompts = reissue_after_clearing_receipts
        trainer_class._horizon_redispatch_guard = True

    # Patch the actual call sites of the pinned trainer in the TaskRunner process.
    if not getattr(trainer_base, "_horizon_segmented_grpo", False):
        trainer_base.compute_advantage_for_multi_trajectories = (
            _preserve_trajectory_advantage(
                trainer_base.compute_advantage_for_multi_trajectories,
                AdvantageEstimator.GRPO,
            )
        )
        trainer_base._horizon_segmented_grpo = True
    if streaming and not getattr(trainer_base, "_horizon_rollout_token_count", False):
        trainer_base.calculate_debug_metrics = _count_rollout_tokens(
            trainer_base.calculate_debug_metrics
        )
        trainer_base._horizon_rollout_token_count = True
