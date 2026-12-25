"""Compare one whole update and one streamed update with frozen saved rollouts."""

from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

import pytest
import torch

from long_horizon_rl.training_lineage import training_lineage
from long_horizon_rl.trajectory_weighting import trajectory_weights
from long_horizon_rl.adapters.verl_compat_v1 import (
    ROLLOUT_DIFF_MAX,
    ROLLOUT_DIFF_MEAN,
    ROLLOUT_MISMATCH_COUNT,
    ROLLOUT_VALID_TOKENS,
)


@pytest.fixture
def streaming(monkeypatch):
    class Batch:
        partition_id = "train"

        def __init__(self, keys, tags, partition_id="train"):
            self.keys, self.tags, self.partition_id = keys, tags, partition_id
            self.extra_info = {}

    queue = ModuleType("transfer_queue")
    queue.KVBatchMeta = Batch
    queue.kv_clear = lambda **kwargs: None
    debug = ModuleType("verl.utils.debug")
    debug.marked_timer = lambda *args, **kwargs: nullcontext()
    utils = ModuleType("verl.utils.tensordict_utils")
    utils.get_non_tensor_data = lambda data, key, default: data.get(key, default)
    monkeypatch.setitem(sys.modules, queue.__name__, queue)
    monkeypatch.setitem(sys.modules, debug.__name__, debug)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    path = (
        Path(__file__).resolve().parents[1] / "long_horizon_rl/adapters/streaming_v1.py"
    )
    spec = importlib.util.spec_from_file_location("test_streaming_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def saved_rollouts(tmp_path):
    sample = {}
    for prompt in ("a", "b", "c"):
        for session in range(2):
            for segment in range(2 if session else 1):
                key = f"{prompt}_{session}_{segment}"
                sample[key] = {
                    "reward": [1.0, 0.25][session],
                    "features": [[0.8, -0.7], [0.3, 0.4], [0.5, 1.1]],
                    "mask": [prompt != "c", segment == 0 and prompt != "c", False],
                    "old": [-0.35, -0.7, -0.1],
                    "behavior": [-0.3, -0.8, -0.05],
                    "version": 6 if prompt == "a" else 7,
                }
    path = tmp_path / "saved_rollouts.json"
    path.write_text(json.dumps(sample))
    return json.loads(path.read_text())


def run_fixture(
    module,
    rollouts,
    output,
    chunk_size,
    *,
    prefetch=False,
    fail=False,
    uncertain=False,
    rejection_sampling=False,
):
    trace = []
    actor_model = torch.nn.Linear(2, 1, dtype=torch.float64)
    with torch.no_grad():
        actor_model.weight.copy_(torch.tensor([[0.1, -0.2]], dtype=torch.float64))
        actor_model.bias.fill_(0.05)
    optimizer = torch.optim.AdamW(actor_model.parameters(), lr=0.01)
    prepared = {}
    gradients = []
    original = [p.detach().clone() for p in actor_model.parameters()]
    masks = {key: tuple(row["mask"]) for key, row in rollouts.items()}
    if rejection_sampling:
        module.tq.kv_batch_get = lambda keys, **_: {key: masks[key] for key in keys}
        module.tq.kv_batch_put = lambda fields, **_: masks.update(fields)

    class Replay:
        def __init__(self):
            self.reserved = set()
            self.prompt_global_steps = {"train": {"a": 6, "b": 7, "c": 7}}

        def reserve_ready(self, step, count):
            trace.append("reserve")
            if fail and self.reserved:
                raise TimeoutError("source failed")
            uids = sorted({"a", "b", "c"} - self.reserved)[:count]
            self.reserved.update(uids)
            keys = [key for key in rollouts if key[0] in uids]
            tags = [
                {
                    "global_steps": rollouts[key]["version"],
                    "min_global_steps": 6,
                    "max_global_steps": 7,
                }
                for key in keys
            ]
            return module.KVBatchMeta(keys, tags), uids, {"evicted": 2}

        def accumulate_eviction_metrics(self, metrics, current):
            metrics["evicted"] = metrics.get("evicted", 0) + current["evicted"]

        def commit_reservations(self):
            assert self.reserved == {"a", "b", "c"}
            trace.append("commit")
            self.reserved.clear()

    class Actor:
        def begin_stream_update(self, uid):
            trace.append("begin")
            optimizer.zero_grad()

        def accumulate_stream_chunk(self, batch):
            trace.append("backward")
            loss = torch.zeros((), dtype=torch.float64)
            for key in batch.keys:
                row = rollouts[key]
                features = torch.tensor(row["features"], dtype=torch.float64)
                current = torch.nn.functional.logsigmoid(
                    actor_model(features).squeeze(-1)
                )
                old = torch.tensor(row["old"], dtype=torch.float64)
                behavior = torch.tensor(row["behavior"], dtype=torch.float64)
                ratio = torch.exp(current - old)
                advantage = prepared[key]
                surrogate = torch.minimum(
                    ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                )
                loss = (
                    loss
                    - (
                        surrogate
                        * (old - behavior).exp().clamp(max=2.0)
                        * torch.tensor(row["mask"])
                    ).sum()
                )
            loss.backward()
            return {"stream_loss": [loss.item()]}

        def finish_stream_update(self, uid, chunks, scale):
            trace.append("optimizer")
            for parameter in actor_model.parameters():
                parameter.grad.mul_(scale)
                gradients.append(parameter.grad.detach().clone())
            norm = torch.nn.utils.clip_grad_norm_(actor_model.parameters(), 0.02)
            optimizer.step()
            if uncertain:
                raise RuntimeError("finalize result lost")
            return [{"grad_norm": norm.item(), "lr": 0.01}]

        def abort_stream_update(self, uid):
            trace.append("abort")
            optimizer.zero_grad()

    replay = Replay()
    lineages = []

    class Trainer:
        global_steps = 8
        local_trigger_step = 0
        replay_buffer = replay
        actor_rollout_wg = Actor()
        reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=[])
        _streaming_chunk_size = chunk_size
        _last_batch_lineage = lineages
        config = SimpleNamespace(
            algorithm=(
                {"rollout_correction": {"rollout_rs": "token"}}
                if rejection_sampling
                else {}
            ),
            trainer=SimpleNamespace(
                default_local_dir=str(output), get=lambda key, default: prefetch
            ),
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(n=2, temperature=1.0)
            ),
        )

        def on_sample_begin(self):
            pass

        def on_sample_end(self):
            pass

        def _balance_batch(self, batch, metrics):
            return batch

        def _compute_old_log_prob(self, batch, metrics):
            trace.append("old_log_prob")
            for before, after in zip(original, actor_model.parameters()):
                torch.testing.assert_close(before, after)
            diffs = [
                abs(old - rollout)
                for key in batch.keys
                for old, rollout, use in zip(
                    rollouts[key]["old"],
                    rollouts[key]["behavior"],
                    rollouts[key]["mask"],
                )
                if use
            ]
            metrics.update(
                {
                    ROLLOUT_VALID_TOKENS: len(diffs),
                    ROLLOUT_MISMATCH_COUNT: sum(diff != 0 for diff in diffs),
                    ROLLOUT_DIFF_MAX: max(diffs, default=float("nan")),
                    ROLLOUT_DIFF_MEAN: (
                        sum(diffs) / len(diffs) if diffs else float("nan")
                    ),
                }
            )
            return batch

        def _stage_call(self, stage, function, *args, **kwargs):
            return function(*args, **kwargs)

        def _compute_advantage(self, batch, metrics):
            keys = batch.keys
            counts = [sum(rollouts[key]["mask"]) for key in keys]
            records = [json.dumps({"prompt_uid": key[0]}) for key in keys]
            extras = []
            for key in keys:
                uid, session, _ = key.rsplit("_", 2)
                extras.append(
                    {
                        "trajectory_uid": f"{uid}/{session}",
                        "segment_uid": key,
                        "audit_path": f"{uid}_{session}.jsonl",
                        "timeout_assessment": (
                            {
                                "reward_valid": True,
                                "reward": rollouts[key]["reward"],
                                "committed_audit_offset": 32,
                            }
                            if session == "1"
                            else None
                        ),
                    }
                )
            lineage = training_lineage(keys, counts, records, extras)
            lineages.append(lineage)
            if rejection_sampling:
                masks.update({key: (False,) * len(masks[key]) for key in keys})
            if lineage["policy_trajectories"]:
                weights = trajectory_weights(
                    keys,
                    counts,
                    normalization_sessions=self._streaming_expected_sessions,
                )
                scores = {}
                for key in keys:
                    group, session, _ = key.rsplit("_", 2)
                    scores.setdefault(group, {})[session] = rollouts[key]["reward"]
                for key, weight in zip(keys, weights):
                    group, session, _ = key.rsplit("_", 2)
                    group_scores = scores[group]
                    prepared[key] = weight * (
                        group_scores[session]
                        - sum(group_scores.values()) / len(group_scores)
                    )
            return batch

    metrics = {}
    trainer = Trainer()
    if fail or uncertain:
        with pytest.raises(
            (TimeoutError, RuntimeError), match="source failed|result lost"
        ):
            module.stream_step(trainer, metrics, {}, 3)
    else:
        module.stream_step(trainer, metrics, {}, 3)
    (path,) = (output / "streaming").glob("*.json")
    journal = json.loads(path.read_text())
    assert not replay.reserved
    assert trainer._streaming_expected_sessions == 0
    if rejection_sampling:
        assert masks == {key: tuple(row["mask"]) for key, row in rollouts.items()}
    return (
        trace,
        metrics,
        gradients,
        [p.detach() for p in actor_model.parameters()],
        journal,
        original,
    )


def test_full_update_matches_streaming_and_old_policy_prefetch(
    streaming, saved_rollouts, tmp_path
):
    full = run_fixture(streaming, saved_rollouts, tmp_path / "full", 3)
    stream = run_fixture(streaming, saved_rollouts, tmp_path / "stream", 1)
    prefetch = run_fixture(
        streaming, saved_rollouts, tmp_path / "prefetch", 1, prefetch=True
    )
    assessments = full[4]["lineage"]["timeout_segments"]
    assert set(assessments) == {"a_1_0", "a_1_1", "b_1_0", "b_1_1"}
    assert full[1]["evicted"] == 2
    for arm in (stream, prefetch):
        trace, metrics, grads, weights, journal, _ = arm
        assert trace.count("optimizer") == 1
        assert journal["status"] == "committed"
        assert journal["lineage"]["policy_trajectories"] == 4
        assert journal["lineage"]["policy_tokens"] == 10
        assert journal["lineage"]["timeout_segments"] == assessments
        assert metrics["evicted"] == 6
        assert metrics[ROLLOUT_MISMATCH_COUNT] == metrics[ROLLOUT_VALID_TOKENS] == 10
        for name in (ROLLOUT_DIFF_MAX, ROLLOUT_DIFF_MEAN):
            assert metrics[name] == pytest.approx(full[1][name])
        assert metrics["actor/loss"] == pytest.approx(
            full[1]["actor/loss"], rel=1e-10, abs=1e-12
        )
        assert metrics["actor/grad_norm"] == pytest.approx(
            full[1]["actor/grad_norm"], rel=1e-10, abs=1e-12
        )
        for actual, reference in zip(grads + weights, full[2] + full[3]):
            torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-12)
    assert stream[0].index("backward") < stream[0].index("reserve", 1)
    assert prefetch[0].index("backward") > max(
        i for i, item in enumerate(prefetch[0]) if item == "old_log_prob"
    )


def test_batch_multiple_covers_fixed_scoring_and_actor_microbatches(streaming):
    config = SimpleNamespace(
        actor=SimpleNamespace(use_dynamic_bsz=False, ppo_micro_batch_size_per_gpu=1),
        rollout=SimpleNamespace(log_prob_micro_batch_size_per_gpu=2),
    )
    assert streaming.stream_batch_multiple(config, dp_size=2) == 4
    config.actor.ppo_micro_batch_size_per_gpu = 3
    assert streaming.stream_batch_multiple(config, dp_size=2) == 12
    config.actor.use_dynamic_bsz = True
    assert streaming.stream_batch_multiple(config, dp_size=2) == 2


def test_aborted_chunk_restores_masks_before_rejection_sampling(
    streaming, saved_rollouts, tmp_path
):
    run_fixture(
        streaming,
        saved_rollouts,
        tmp_path,
        1,
        fail=True,
        rejection_sampling=True,
    )


@pytest.mark.parametrize("uncertain", [False, True])
def test_partial_update_is_journaled_and_never_acknowledges_groups(
    streaming,
    saved_rollouts,
    tmp_path,
    uncertain,
):
    trace, _, _, weights, journal, original = run_fixture(
        streaming, saved_rollouts, tmp_path, 1, fail=not uncertain, uncertain=uncertain
    )
    assert "commit" not in trace and "abort" in trace
    assert journal["chunks"][0]["groups"] == ["a"]
    if uncertain:
        assert journal["status"] == "finalize_uncertain"
    else:
        assert journal["status"] == "aborted"
        assert "optimizer" not in trace
        for actual, before in zip(weights, original):
            torch.testing.assert_close(actual, before)


def test_actor_keeps_accumulated_gradients_until_a_single_finalize(monkeypatch):
    decorator = ModuleType("verl.single_controller.base.decorator")
    decorator.Dispatch = SimpleNamespace(ONE_TO_ALL="everyone")
    decorator.make_nd_compute_dataproto_dispatch_fn = lambda **kwargs: "actor"
    decorator.register = lambda **kwargs: lambda fn: fn
    workers = ModuleType("verl.experimental.separation.engine_workers")
    workers.DetachActorWorker = object
    training = ModuleType("verl.workers.engine_workers")
    training._with_routing_replay_flag = lambda **kwargs: lambda fn: fn
    dictionaries = ModuleType("tensordict")
    dictionaries.TensorDict = dict
    utils = ModuleType("verl.utils")
    utils.tensordict_utils = SimpleNamespace(
        get_non_tensor_data=lambda data, key, default: data.get(key, default),
        maybe_fix_3d_position_ids=lambda data: None,
        assign_non_tensor=lambda data, **values: data.update(values),
        get_tensordict=lambda tensor_dict, non_tensor_dict: SimpleNamespace(
            cpu=lambda: non_tensor_dict
        ),
    )
    for module in (decorator, workers, training, dictionaries, utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    path = (
        Path(__file__).resolve().parents[1]
        / "long_horizon_rl/adapters/stream_actor_v1.py"
    )
    spec = importlib.util.spec_from_file_location("test_stream_actor", path)
    actor_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor_module)

    from contextlib import contextmanager

    class Engine:
        def __init__(self):
            self.module = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            self.module.weight.data.fill_(1)
            self.optimizer = torch.optim.SGD(self.module.parameters(), lr=0.2)
            self.optimizer_calls = 0
            self.scheduler_calls = 0

        @contextmanager
        def train_mode(self, disable_auto_offload, zero_grad_on_exit=True):
            try:
                yield
            finally:
                if zero_grad_on_exit:
                    self.optimizer_zero_grad()

        def optimizer_zero_grad(self):
            self.optimizer.zero_grad()

        def forward_backward_batch(self, data, loss_fn, forward_only):
            loss = self.module.weight.sum() * data["coefficient"]
            loss.backward()
            return {"loss": [loss.detach()]}

        def get_data_parallel_group(self):
            return None

        def is_mp_src_rank_with_outputs(self):
            return True

        def optimizer_step(self):
            self.optimizer_calls += 1
            norm = self.module.weight.grad.norm()
            self.optimizer.step()
            return norm

        def lr_scheduler_step(self):
            self.scheduler_calls += 1
            return 0.2

    engine = Engine()
    actor = actor_module.StreamingActorWorker()
    actor.actor = SimpleNamespace(
        engine=engine,
        model_config={},
        loss_fn=None,
        device_name="cpu",
        engine_config=SimpleNamespace(
            use_dynamic_bsz=False,
            max_token_len_per_gpu=1024,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        ),
    )
    actor.begin_stream_update("step")
    actor.accumulate_stream_chunk(
        {"stream_update_uid": "step", "stream_chunk": 0, "coefficient": 1}
    )
    with pytest.raises(RuntimeError, match="duplicate"):
        actor.accumulate_stream_chunk({"stream_update_uid": "step", "stream_chunk": 0})
    actor.accumulate_stream_chunk(
        {"stream_update_uid": "step", "stream_chunk": 1, "coefficient": 2}
    )
    assert engine.module.weight.item() == 1
    assert engine.module.weight.grad.item() == 3
    assert actor.finish_stream_update("step", 2, 0.5) == {"grad_norm": 1.5, "lr": 0.2}
    assert engine.module.weight.item() == pytest.approx(0.7)
    assert engine.optimizer_calls == engine.scheduler_calls == 1
    actor.begin_stream_update("next")
    actor.accumulate_stream_chunk(
        {"stream_update_uid": "next", "stream_chunk": 0, "coefficient": 1}
    )
    actor.abort_stream_update("next")
    assert engine.module.weight.grad is None
    assert engine.optimizer_calls == 1


def test_replay_reservations_hold_native_prompt_keys_until_commit(monkeypatch):
    removed = []
    queue = ModuleType("transfer_queue")
    queue.kv_batch_clear = lambda **kwargs: removed.extend(kwargs["keys"])
    queue.kv_clear = queue.kv_batch_clear
    queue.KVBatchMeta = lambda **kwargs: SimpleNamespace(**kwargs)

    class NativeReplay:
        def __init__(self, **kwargs):
            self.prompt_global_steps = {"train": {"new": 7, "old": 4, "stale": 1}}
            self.partitions = {
                "train": {
                    f"{uid}_0_0": {"global_steps": version}
                    for uid, version in self.prompt_global_steps["train"].items()
                }
            }

        def _sampleable_terminal_keys(self, partition, eviction_reasons):
            return set(self.prompt_global_steps[partition]) - eviction_reasons

        def wait_for_sampleable(self, step, partition, count):
            # Stand in for the pinned sampler's native stale filter.
            stale = {
                uid
                for uid, version in self.prompt_global_steps[partition].items()
                if step - version + 1 > 4
            }
            ready = self._sampleable_terminal_keys(partition, stale)
            assert len(ready) >= count
            return ready, {"native_stale": len(stale)}

    native = ModuleType("verl.trainer.ppo.v1.replay_buffer")
    native.ReplayBufferAsync = NativeReplay
    native._accumulate_eviction_metrics = lambda acc, new, count: acc.update(new)
    monkeypatch.setitem(sys.modules, native.__name__, native)
    monkeypatch.setitem(sys.modules, queue.__name__, queue)
    path = Path(__file__).resolve().parents[1] / "long_horizon_rl/adapters/replay_v1.py"
    spec = importlib.util.spec_from_file_location("test_stream_replay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    replay = module.HorizonReplayBuffer()
    first, selected, metrics = replay.reserve_ready(7, 1)
    assert selected == ["old"] and first.keys == ["old_0_0"]
    assert metrics == {"native_stale": 1}
    next_batch, selected, _ = replay.reserve_ready(7, 1)
    assert selected == ["new"] and next_batch.keys == ["new_0_0"]
    assert removed == []
    replay.commit_reservations()
    assert removed == ["new", "old"]
    assert not replay.reserved


def _check_distributed_update(rank, directory):
    from datetime import timedelta
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    world_size = 2
    root = Path(directory)
    groups = [
        [("a_0_0", 2, 1.0), ("a_0_1", 1, 2.0), ("a_1_0", 4, -1.0)],
        [("b_0_0", 3, 2.5), ("b_1_0", 1, -0.5), ("b_1_1", 2, 0.75)],
    ]
    dist.init_process_group(
        backend="gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=25),
    )
    try:

        def update(chunks):
            model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                model.weight.fill_(0.2)
            wrapped = DistributedDataParallel(model)
            optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
            optimizer.zero_grad()
            for rows in chunks:
                weights = trajectory_weights(
                    [row[0] for row in rows],
                    [row[1] for row in rows],
                    normalization_sessions=4,
                )
                local = list(zip(rows, weights))[rank::world_size]
                features = torch.tensor(
                    [[row[2]] for row, weight in local], dtype=torch.float64
                )
                coefficients = torch.tensor(
                    [row[1] * weight for row, weight in local], dtype=torch.float64
                )
                values = wrapped(features).squeeze(-1)
                # The native token-sum loss multiplies the local sum by DP size
                # so averaging synchronized gradients yields a global sum.
                (values.square() * coefficients).sum().mul(world_size).backward()
            before_clip = model.weight.grad.item()
            norm = torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 0.08).item()
            optimizer.step()
            return {
                "gradient": before_clip,
                "norm": norm,
                "parameter": model.weight.item(),
            }

        whole = update([groups[0] + groups[1]])
        streamed = update(groups)
        for key in whole:
            assert streamed[key] == pytest.approx(whole[key], rel=1e-10, abs=1e-12)
        (root / f"rank-{rank}.json").write_text(
            json.dumps({"whole": whole, "streamed": streamed})
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="CPU Gloo unavailable"
)
def test_streamed_gradient_matches_whole_update_with_two_cpu_ranks(tmp_path):
    torch.multiprocessing.spawn(
        _check_distributed_update, args=(str(tmp_path),), nprocs=2
    )
    first, second = [
        json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)
    ]
    assert first == second
