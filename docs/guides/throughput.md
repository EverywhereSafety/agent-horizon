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
