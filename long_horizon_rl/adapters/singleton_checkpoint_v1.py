"""Use an in-process rendezvous for single-rank vLLM checkpoint workers."""

import os


def initialize_singleton_group():
    import torch.distributed as dist

    if (
        int(os.environ.get("WORLD_SIZE", "1")) == 1
        and int(os.environ.get("RANK", "0")) == 0
        and not dist.is_initialized()
    ):
        dist.init_process_group(
            backend="cpu:gloo", store=dist.HashStore(), rank=0, world_size=1
        )


def install():
    from verl.checkpoint_engine import base

    if getattr(base.CheckpointEngineWorker, "_long_horizon_singleton_store", False):
        return

    class CheckpointEngineWorker(base.CheckpointEngineWorker):
        _long_horizon_singleton_store = True

        def __init__(self, rollout_config, *args, **kwargs):
            if rollout_config.name == "vllm":
                initialize_singleton_group()
            super().__init__(rollout_config, *args, **kwargs)

    base.CheckpointEngineWorker = CheckpointEngineWorker
