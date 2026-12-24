# Runtime checks

Use the pinned versions in [runtime.json](../../configs/runtime.json). Validate the model, serving backend and tool runtime for the context and batch configuration used by your deployment.

## Runtime setup

Distributed training uses Linux, Python 3.12, NVIDIA GPUs and a compatible CUDA runtime. `scripts/bootstrap.sh` prepares the pinned veRL, PyTorch, vLLM, Transformers and TransferQueue environment plus an isolated tool runtime. Bootstrap the pinned veRL v0.10.0 release in a fresh checkout. Its lockfile resolves the default FSDP and optional Megatron environments against the same vLLM release. On hosts whose glibc is too old for the locked Transformer Engine wheel, use `LONG_HORIZON_FSDP_SKIP_TE=1 bash scripts/bootstrap.sh` for dense FSDP models that run without Transformer Engine. Megatron still uses the lockfile wheel. Isolated task execution requires Linux bubblewrap. See [backend compatibility](architecture.md#backend-compatibility) for the current model and input adapter.

GPU layout, precision, offload and batching are training configuration choices. The default launcher uses four GPUs; choose capacity for your model and context.

## Model qualification

| Model | Agent Horizon text rollout | GPU training status on this branch |
| --- | --- | --- |
| Qwen3.5-4B | Existing tool and thinking format | Verified short-context FSDP2 updates and checkpoint resume on four H100 GPUs |
| Qwen3 and Qwen3.8 families | Check the chosen checkpoint's tokenizer and tool format with its task | Qualify per checkpoint and engine |
| Qwen4-35B-A3B | Native text tool turns and reasoning prompts | Use the separate Qwen4 runtime for qualification |

Set `LONG_HORIZON_MODEL_PATH` to the selected checkpoint. Its text chat template must support the tool schema used by the task. For base checkpoints that ship without a chat template, `actor_rollout_ref.model.custom_chat_template` accepts a template that matches the selected adapter's tool protocol. Use separate run outputs when qualifying a new checkpoint, and verify both rollout token lineage and sampled-token log-probabilities across a weight update before enabling resume.

## Qwen4 runtime

On Linux x86-64 with a driver compatible with CUDA 13.2, run `bash scripts/bootstrap.sh qwen4` to create `.venv-qwen4`. Its [lockfile](../../configs/qwen4-runtime/uv.lock) pins Transformers 5.27.1 and a vLLM 0.36 pre-release wheel that registers the released `qwen4_moe` model. Select it for the shared launcher with `LONG_HORIZON_RUNTIME_PROFILE=qwen4`. The run manifest records the selected lock and actual runtime versions. If your tasks use sandboxed Python packages, provision `.sandbox-env` separately with `bash scripts/bootstrap.sh`.

Qwen4 text rollout uses the checkpoint's native tokenizer code for literal tool results and reasoning controls. For a checkpoint you trust, explicitly enable code loading for the model and dataset tokenizer paths.

```bash
LONG_HORIZON_RUNTIME_PROFILE=qwen4 LONG_HORIZON_MODEL_PATH=/path/to/qwen4 \
  bash scripts/train_smoke.sh \
    actor_rollout_ref.model.trust_remote_code=true \
    data.trust_remote_code=true
```

Append `--cfg job --resolve` to print the resolved training configuration. The launcher sets `USE_HUB_KERNELS=0` so you can qualify a cached checkpoint without fetching additional kernels. Qwen4 continuation and completed replay use the worker's tokenizer path and an asset fingerprint. Use a new output directory when changing the tokenizer or upgrading from an earlier Qwen4 nightly run that lacks this fingerprint.

The [BF16 35B checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) completed a short rank-4 LoRA update on `q_proj` and `o_proj` using one H200, with about 105 GiB peak allocated memory. A separate vLLM process on one H200 loaded the exported adapter and changed the token log-probabilities on the same prompt. Qualify optimizer recovery and live actor-to-rollout updates for the intended topology before scaling training.

For native async GRPO, the default FSDP2 wrapping order in veRL v0.10.0 can wrap both a Qwen4 decoder layer and its nested n-gram embedding, triggering an overlapping-mesh error with two actor GPUs. A fixed-prompt BF16 probe scored seven identical continuation tokens in Transformers and vLLM. The base models had a mean absolute log-probability difference of 0.39 and a maximum of 1.58. Distributed initialization and actor-to-rollout score alignment still need qualification on the training path.

## Qualify your configuration

| Check | Entry point |
|---|---|
| CPU episode, clear and recovery example | `python examples/smoke.py --output outputs/cpu-smoke` |
| Environment records | `scripts/prepare_queries.py` |
| Reward and backend field alignment | `scripts/checks/check_adapter_contract.py` |
| Rollout inputs versus training segments | `scripts/checks/check_rollout_provenance.py` |
| Context-clear policy coverage | `scripts/checks/verify_context_clear.py` |
| Generation/update overlap | `scripts/checks/summarize_infra_overlap.py` |

CPU contract tests exercise state, token masks and recovery logic. GPU checks exercise the actual serving and training configuration. Keep model identity, runtime configuration, resource layout and check results with the run artifacts.

The Agent Horizon V1 launcher reports raw rollout/actor log-probability mismatch count, maximum absolute difference and mean absolute difference when rollout log-probabilities are enabled and the actor recomputes its old log-probabilities. Only tokens in the response loss mask contribute. The mismatch count sums across the weight-sync interval. When validating numerical alignment, compare rollout and actor scores at the same policy version. An async run can also register differences from policy lag.

[Context](../guides/context.md) · [Async execution](../guides/async.md) · [Recovery](../guides/recovery.md) · [Capacity](../guides/context.md)

## Local regression tests

```bash
python -m pip install -e '.[test]'
python -m pytest tests -q
```

The test extra supplies CPU tensor and configuration dependencies. Tests needing Linux bubblewrap skip when it is unavailable; GPU/backend checks in the table run separately in the pinned training runtime.

## Directory conventions

Training launchers stay in `scripts/`; qualification commands live in `scripts/checks/`. Optional Megatron environment preparation uses `scripts/backends/bootstrap_megatron.sh`. Activate the installed Agent Horizon runtime before running Python checks. These checks use compute resources supplied by your deployment.

Use an absolute `LONG_HORIZON_MEGATRON_ENV` to choose the Megatron environment path. Relative overrides are resolved from `vendor/verl`. The historical `fetch_megatron_wheels.py` helper targets Torch 2.11.0. The current bootstrap uses the veRL lockfile and Torch 2.14.0.

Megatron bootstrap installs the training environment only. To provision the shared tool environment for tasks that use sandboxed Python packages, run the default bootstrap.
