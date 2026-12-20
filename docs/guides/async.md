# Asynchronous execution

`separate_async` provides separate rollout resources, a versioned TransferQueue,
checkpointed in-flight prompts and weight synchronization. Prefetch supplies work to overlap generation with actor updates.

The native trainer submits one batch in `prepare_step`, waits for a completed
batch, then computes old log-probabilities and updates the actor. With
`num_warmup_batches=0`, it has no extra batch to generate during the actor update.
The ordinary long-horizon launcher now requests one warmup batch. Native warmup
counts restored queue groups before adding prompts, so resume does not blindly
duplicate an already populated prefetch window. The current batch is submitted
in addition to this window; while the trainer consumes one, another can run.

The inclusive version span stays four (`current - dispatch + 1`), permitting
at most three versions of dispatch lag. The project validates that span exceeds
the configured warmup batch count. Slow episodes can exceed the admission window and be evicted.
Native admission, eviction and behavior-probability correction remain active.
Changing version lag can change the learning distribution and requires a
controlled comparison; it is not solely a throughput setting.

`single_pass_unique_queries` rejects warmup above zero because the upstream
prefetch path can fetch beyond that experiment's fixed dataset boundary.
Drain-only recovery also retains its no-refill contract. Strict-version OPD
keeps warmup zero.

The GRPO launcher enables native hybrid switching by default. Dedicated rollout GPUs keep serving throughout training. While the actor waits for ready groups, the native policy can lend its GPUs to rollout and then reclaim them for the update. Budget memory on the actor GPUs for the colocated vLLM replicas and keep `actor_rollout_ref.rollout.free_cache_engine=true` so the replicas release memory during training. The actor GPU count must be divisible by the product of rollout tensor, data and pipeline parallel sizes. The launcher enables FSDP parameter and optimizer offload to make room when vLLM wakes again after an update. This trades host transfers for GPU memory.

To use a fixed partition with resident actor state, pass these overrides.

```bash
bash scripts/train_long_horizon.sh \
  trainer.v1.separate_async.hybrid_rollout.enable_switch=false \
  actor_rollout_ref.actor.fsdp_config.param_offload=false \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=false
```

The smoke and OPD launchers use dedicated rollout GPUs by default.

Student vLLM async scheduling and CUDA graphs are separate from this training
prefetch mechanism. The ordinary launcher enables both; the bounded smoke
launcher remains a conservative diagnostic baseline. Offload and model/kernel
backend decisions remain explicit overrides, not an automatic capacity policy.

## Measure overlap

Use stage logs and GPU activity on the same time axis. Compare rollout activity
with old-policy scoring, actor updates and checkpoint saves. The
`summarize_infra_overlap.py` utility aggregates recorded activity. Track dispatch,
served and current policy versions alongside queue depth and stale-group drops.

Enable vLLM async scheduling and CUDA graphs independently of training prefetch.
Choose actor precision, offload and kernels from the model and hardware profile.
[Runtime checks](../reference/runtime-checks.md) and [capacity planning](context.md)
provide the validation entry points.
