# Runtime checks

Use the pinned versions in [runtime.json](../../configs/runtime.json). Validate the
model, serving backend and tool runtime for the context and batch configuration
used by your deployment.

## Runtime setup

Distributed training uses Linux, Python 3.12, NVIDIA GPUs and a compatible CUDA runtime. `scripts/bootstrap.sh` prepares the pinned veRL, PyTorch, vLLM, Transformers and TransferQueue environment plus an isolated tool runtime. Bootstrap the pinned veRL v0.10.0 release in a fresh checkout. Its lockfile resolves the default FSDP and optional Megatron environments against the same vLLM release. On hosts whose glibc is too old for the locked Transformer Engine wheel, use `LONG_HORIZON_FSDP_SKIP_TE=1 bash scripts/bootstrap.sh` for dense FSDP models that run without Transformer Engine. Megatron still uses the lockfile wheel. Isolated task execution requires Linux bubblewrap. See [backend compatibility](architecture.md#backend-compatibility) for the current model and input adapter.

GPU layout, precision, offload and batching are training configuration choices.
The default launcher uses four GPUs; choose capacity for your model and context.

## Model qualification

| Model | Agent Horizon text rollout | GPU training status on this branch |
| --- | --- | --- |
| Qwen3.5-4B | Existing tool and thinking format | Verified short-context FSDP2 updates and checkpoint resume on four H100 GPUs |
| Qwen3 and Qwen3.8 families | Check the chosen checkpoint's tokenizer and tool format with its task | Qualify per checkpoint and engine |

Set `LONG_HORIZON_MODEL_PATH` to the selected checkpoint. Its text chat template must support the tool schema used by the task. For base checkpoints that ship without a chat template, `actor_rollout_ref.model.custom_chat_template` accepts a template that matches the selected adapter's tool protocol. Use separate run outputs when qualifying a new checkpoint, and verify both rollout token lineage and sampled-token log-probabilities across a weight update before enabling resume.

## Qualify your configuration

| Check | Entry point |
|---|---|
| CPU episode, clear and recovery example | `python examples/smoke.py --output outputs/cpu-smoke` |
| Environment records | `scripts/prepare_queries.py` |
| Reward and backend field alignment | `scripts/checks/check_adapter_contract.py` |
| Rollout inputs versus training segments | `scripts/checks/check_rollout_provenance.py` |
| Context-clear policy coverage | `scripts/checks/verify_context_clear.py` |
| Generation/update overlap | `scripts/checks/summarize_infra_overlap.py` |

CPU contract tests exercise state, token masks and recovery logic. GPU checks
exercise the actual serving and training configuration. Keep model identity,
runtime configuration, resource layout and check results with the run artifacts.

The Agent Horizon V1 launcher reports raw rollout/actor log-probability mismatch count, maximum absolute difference and mean absolute difference when rollout log-probabilities are enabled and the actor recomputes its old log-probabilities. Only tokens in the response loss mask contribute. The mismatch count sums across the weight-sync interval. When validating numerical alignment, compare rollout and actor scores at the same policy version. An async run can also register differences from policy lag.

[Context](../guides/context.md) · [Async execution](../guides/async.md) ·
[Recovery](../guides/recovery.md) · [Capacity](../guides/context.md)

## Local regression tests

```bash
python -m pip install -e '.[test]'
python -m pytest tests -q
```

The test extra supplies CPU tensor and configuration dependencies. Tests needing
Linux bubblewrap skip when it is unavailable; GPU/backend checks in the table
run separately in the pinned training runtime.

## Directory conventions

Training launchers stay in `scripts/`; qualification commands live in `scripts/checks/`. Optional Megatron environment preparation uses `scripts/backends/bootstrap_megatron.sh`. Activate the installed Agent Horizon runtime before running Python checks. These checks use compute resources supplied by your deployment.

Use an absolute `LONG_HORIZON_MEGATRON_ENV` to choose the Megatron environment path. Relative overrides are resolved from `vendor/verl`. The historical `fetch_megatron_wheels.py` helper targets Torch 2.11.0. The current bootstrap uses the veRL lockfile and Torch 2.14.0.

Megatron bootstrap installs the training environment only. To provision the shared tool environment for tasks that use sandboxed Python packages, run the default bootstrap.
