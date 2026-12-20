# Measure long-horizon training throughput

Use one timeline directory per run. The trainer and rollout workers must be able to write to it. On a multi-node run, propagate the variable to the Ray workers and use a shared directory. Clock synchronization is necessary for comparing events from different hosts.

```bash
export LONG_HORIZON_TIMELINE_DIR="$PWD/outputs/timeline-e0"
bash scripts/train_long_horizon.sh
python -m long_horizon_rl.diagnostics.lifecycle_report "$LONG_HORIZON_TIMELINE_DIR" \
  --gpu-hours 4.0 --output outputs/timeline-e0-report.json
```

Pass the actual allocated GPU-hours for both pools. Omit `--gpu-hours` to report counts and durations only. The report joins native prompt UIDs, trajectory UIDs, learner steps and selected sessions. It includes generation, environment RPC, timeout grading, cancellation cleanup, group admission, drop reasons, queue depth and consumption. Tool timings include any synchronous terminal scoring done by the environment's tool handler. Dispatch version is the queue's scheduling version. Actual serving versions come from the trajectory rows. Upstream drop mode compares `step - dispatch_version + 1` to the configured threshold.

Record GPU utilization with `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1` and use [summarize_infra_overlap.py](../../scripts/checks/summarize_infra_overlap.py) to align it with old-policy scoring, actor backward, optimizer and sync stages. Pass `--trainer-index` once for each trainer device to distinguish the trainer and rollout pools. Queue-parity checks can be enabled for a short run with `+trainer.verify_rollout_provenance=true`. They verify the cached segments against the audit and compare the learner's TransferQueue rows before rollout correction changes the policy mask. This diagnostic rereads the saved artifacts.

## One streamed optimizer update

The experimental path uses the dedicated FSDP2 actor pool with resident parameters and optimizer state. It requires one PPO epoch and one local update per weight publication, actor-only vanilla GRPO, and native token-sum loss. Enable streaming explicitly and disable the GRPO launcher's default hybrid switch so the actor GPUs stay in training mode. Use rollout correction without batch-wide IS normalization.

```bash
bash scripts/train_long_horizon.sh \
  trainer.v1.separate_async.hybrid_rollout.enable_switch=false \
  +trainer.streaming_groups_per_chunk=4 \
  actor_rollout_ref.actor.fsdp_config.param_offload=false \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
  actor_rollout_ref.actor.ppo_epochs=1
```

This reserves complete native query groups as they become ready. The normal version-window, filtering and refill rules apply to unreserved groups. The trainer computes old log-probabilities and native GRPO per chunk. It runs each backward on unchanged model parameters and normalizes by the number of nonempty executions across the update before one global gradient clip and optimizer step. Both modes keep native weight publication at the usual step boundary. Set `+trainer.streaming_prefetch_only=true` with the same chunk size to overlap old-policy scoring and defer backward until all groups are prepared. Use a chunk size equal to the training batch size for a whole-batch, single-step reference with the same objective and actor hooks, including multisegment episodes.

Each update records the claimed group and row identities, dispatch/serving versions, the old-policy optimizer step, and its outcome under the checkpoint directory's `streaming/` subdirectory. Before finalization, a failure discards the accumulated gradients, restores masks changed by rejection sampling and leaves the original prompt keys in TransferQueue. A failure after finalization starts is recorded as `finalize_uncertain`. Restart failed training from a native full checkpoint to restore the model, optimizer and queue together.

The deterministic saved-rollout test compares full, streaming and scoring-only execution with fixed log-probabilities, masks, initial weights and optimizer. It checks policy loss, gradients before clipping, gradient norm, updated parameters, group and token counts, and aborted or uncertain finalization. The suite also compares global gradient accumulation and one optimizer step on two CPU ranks using Gloo. Use a fixed GPU allocation and identical data, versions and launch settings for an online comparison.

```bash
python -m pytest tests/test_streaming_update.py -q
```

## Compare experiment arms

| Arm | Change to make | Compare |
| --- | --- | --- |
| E0 | Default long-horizon launcher with the timeline enabled | Ready-group tail, scoring time, GPU activity, optimizer wall time and tokens per GPU-hour |
| E1 | Add [committed timeout scores](environments.md#score-committed-progress-at-the-wall-clock-deadline) to the same workload | Valid partial rewards, admitted and consumed executions, complete submission and strict success on validation |
| E2 | Compare whole-batch reference, scoring-only prefetch and early backward | Group membership and version distribution first, then GPU idle time and effective throughput |
| E3 | Compare the default native hybrid switch with `trainer.v1.separate_async.hybrid_rollout.enable_switch=false` on the same workload | Net utilization and throughput after drain and synchronization costs |
| E4 | On a harness with shared generations, vary its path budget | Policy targets retained by role, packed tokens, forward/backward time and fixed validation |

Keep the run manifest, model and dataset revisions, exact selected samples, allocation, timelines and validation metrics for each arm. A stream can reserve a newer ready group before an older group finishes. Compare this admission difference explicitly when the online arms do not select the same rows. Native hybrid switching has its own resource requirements and metrics. A multi-island comparison additionally needs sufficient separate trainer and rollout capacity.

## Pack branches from an external harness

Pass the original sampling records as `long_horizon_rl.branch_packing.GenerationEvent` objects to `pack_branches(events, paths, max_paths=...)`. Supply the exact prompt and output IDs, behavior log-probabilities, serving range, execution and generation IDs, parent and role. The packer verifies recorded ancestry and keeps each selected generation's sampled offsets once, including across paths. Independently sampled generations with identical token IDs remain separate samples when their generation identities differ. One segment per kept generation preserves its conditioning. The receipt describes selected paths, policy targets by role and packed tokens. Keep the segments within one native session so GRPO uses its reward once.
