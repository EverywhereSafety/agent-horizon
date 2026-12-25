"""FSDP2 actor operations for a single optimizer transaction across ready groups."""

import math
import torch
from tensordict import TensorDict
from verl.experimental.separation.engine_workers import DetachActorWorker
from verl.single_controller.base.decorator import (
    Dispatch,
    make_nd_compute_dataproto_dispatch_fn,
    register,
)
from verl.utils import tensordict_utils as tu
from verl.workers.engine_workers import _with_routing_replay_flag


class StreamingActorWorker(DetachActorWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def begin_stream_update(self, update_uid):
        if getattr(self, "_stream_update_uid", None) is not None:
            raise RuntimeError("an actor update is already open")
        engine = self.actor.engine
        engine.optimizer_zero_grad()
        self._stream_update_uid = update_uid
        self._stream_chunks = 0

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @_with_routing_replay_flag(enabled=True)
    def accumulate_stream_chunk(self, data: TensorDict):
        update_uid = tu.get_non_tensor_data(data, key="stream_update_uid", default=None)
        chunk = tu.get_non_tensor_data(data, key="stream_chunk", default=None)
        if update_uid != self._stream_update_uid or chunk != self._stream_chunks:
            raise RuntimeError("stale or duplicate actor stream chunk")
        actor = self.actor
        engine = actor.engine
        tu.maybe_fix_3d_position_ids(data)
        defaults = {
            "use_remove_padding": actor.model_config.get("use_remove_padding", False),
            "use_dynamic_bsz": actor.engine_config.use_dynamic_bsz,
            "max_token_len_per_gpu": actor.engine_config.max_token_len_per_gpu,
            "micro_batch_size_per_gpu": actor.engine_config.micro_batch_size_per_gpu,
            "use_fused_kernels": actor.engine_config.use_fused_kernels,
        }
        for key, value in defaults.items():
            if key not in data:
                tu.assign_non_tensor(data, **{key: value})
        with engine.train_mode(disable_auto_offload=True, zero_grad_on_exit=False):
            outputs = engine.forward_backward_batch(
                data, actor.loss_fn, forward_only=False
            )
        self._stream_chunks += 1
        loss = torch.tensor(outputs["loss"], device=actor.device_name).sum()
        group = engine.get_data_parallel_group()
        if group is not None:
            torch.distributed.all_reduce(loss, group=group)
            loss /= engine.get_data_parallel_size()
        if engine.is_mp_src_rank_with_outputs():
            return tu.get_tensordict(
                tensor_dict={}, non_tensor_dict={"stream_loss": float(loss.item())}
            ).cpu()
        return None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def finish_stream_update(self, update_uid, chunks, scale):
        if (
            self._stream_update_uid != update_uid
            or self._stream_chunks != chunks
            or not chunks
        ):
            raise RuntimeError("incomplete actor stream")
        engine = self.actor.engine
        with engine.train_mode(disable_auto_offload=True):
            with torch.no_grad():
                for parameter in engine.module.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(scale)
            grad_norm = engine.optimizer_step()
            if not math.isfinite(float(grad_norm)):
                raise RuntimeError("nonfinite streamed gradient norm")
            lr = engine.lr_scheduler_step()
        self._stream_update_uid = None
        return {"grad_norm": float(grad_norm), "lr": float(lr)}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def abort_stream_update(self, update_uid):
        if getattr(self, "_stream_update_uid", None) == update_uid:
            self.actor.engine.optimizer_zero_grad()
            self._stream_update_uid = None
