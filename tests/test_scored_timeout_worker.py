"""Production worker, episode, native veRL publication and GRPO on CPU."""

import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from examples.smoke import FixtureTokenizer
from long_horizon_rl.training_lineage import training_lineage


@pytest.mark.parametrize(
    "state",
    [
        "finished",
        "consumed",
        "running",
        "read_failed",
        "retry_read_failed",
        "start_write_failed",
    ],
)
def test_regular_group_does_not_roll_back_an_unacknowledged_publish(
    monkeypatch, tmp_path, state
):
    pytest.importorskip("verl")
    tq = pytest.importorskip("transfer_queue")
    from long_horizon_rl.adapters import verl_v1
    from verl.experimental.agent_loop.agent_loop import _agent_loop_registry

    monkeypatch.setenv("LONG_HORIZON_AUDIT_DIR", str(tmp_path))
    monkeypatch.delenv("LONG_HORIZON_RECOVERY_GROUPS", raising=False)
    monkeypatch.setitem(
        _agent_loop_registry, "review", {"episode_config": {"attempt_n": 1}}
    )
    writes, published = [], []
    startup_fault = state in ("retry_read_failed", "start_write_failed")
    group_path = tmp_path / "p.group.json"
    if state == "retry_read_failed":
        group_path.write_text("{}")

    async def status(*, key, partition_id, tag):
        writes.append(tag["status"])
        if tag["status"] == "running" and state == "start_write_failed":
            raise TimeoutError("injected lost start acknowledgement")
        if tag["status"] == "finished":
            raise TimeoutError("injected lost finish acknowledgement")

    def read(partition=None):
        if state in ("read_failed", "retry_read_failed"):
            raise OSError("queue read failed")
        return {
            partition
            or "train": (
                {}
                if state == "consumed"
                else {"p": {"is_prompt": True, "status": state, "global_steps": 0}}
            )
        }

    async def rows(**kwargs):
        published.extend(kwargs["keys"])

    async def noop(*args, **kwargs):
        pass

    async def candidate(*args, **kwargs):
        return [
            verl_v1.LongHorizonOutput(
                prompt_ids=[1],
                response_ids=[2],
                response_mask=[1],
                response_logprobs=[-0.5],
                reward_score=1.0,
                metrics=verl_v1.AgentLoopMetrics(),
                extra_fields={
                    "trajectory_uid": "p/0",
                    "termination": "terminal",
                    "reward_extra_info": {"reward": 1.0},
                },
            )
        ]

    worker = object.__new__(verl_v1.GroupWorker.__ray_metadata__.modified_class)
    worker.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=1)),
        distillation=SimpleNamespace(enabled=False),
    )
    worker.qwen4_tokenizer_identity = None
    worker._run_agent_loop = candidate
    worker._compute_score = noop
    worker._compute_teacher_logprobs = noop
    monkeypatch.setattr(tq, "async_kv_put", status)
    monkeypatch.setattr(tq, "kv_list", read)
    monkeypatch.setattr(tq, "async_kv_batch_put", rows)

    async def run():
        prompt = {
            "uid": "p",
            "agent_name": "review",
            "global_steps": 0,
            "record_json": json.dumps({"prompt_uid": "p"}),
        }
        expected = (
            nullcontext()
            if state == "finished"
            else pytest.raises(verl_v1._GroupPublishStatusUncertain)
        )
        with expected:
            await worker._run_prompt(prompt, {}, {"validate": False})
        if startup_fault:
            assert published == []
            assert writes == (["running"] if state == "start_write_failed" else [])
            assert not (tmp_path / "p_0.cancelled.json").exists()
            return
        assert published == ["p_0_0"]
        assert writes == ["running", "finished"]
        assert group_path.exists()
        assert not (tmp_path / "p_0.cancelled.json").exists()
        if state != "read_failed":
            with expected:
                await worker._run_prompt(prompt, {}, {"validate": False})
            assert published == ["p_0_0"]
            assert writes == ["running", "finished"]

    asyncio.run(run())

    if state == "running" or startup_fault:
        from omegaconf import OmegaConf
        from verl.trainer.ppo.v1 import trainer_base
        from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync
        from long_horizon_rl.adapters import verl_compat_v1

        for module, name in (
            (ReplayBuffer, "_sync_metadata_from_transfer_queue"),
            (ReplayBuffer, "_horizon_publication_guard"),
            (trainer_base, "compute_advantage_for_multi_trajectories"),
            (trainer_base, "_horizon_segmented_grpo"),
        ):
            monkeypatch.setattr(
                module, name, getattr(module, name, False), raising=False
            )
        verl_compat_v1.install()
        replay = ReplayBufferAsync(
            trainer_mode="separate_async",
            trainer_config=OmegaConf.create({}),
            max_off_policy_threshold=2,
            max_off_policy_strategy="drop",
            sampler_kwargs=OmegaConf.create({}),
        )
        if startup_fault:
            state = "pending"
        with pytest.raises(
            verl_v1._GroupPublishStatusUncertain, match="retained recovery receipt"
        ):
            replay.get_sampleable_count(0, "train")
        if not startup_fault:
            state = "pending"
            assert replay.get_sampleable_count(0, "train") == 0
        state = "finished"
        assert replay.get_sampleable_count(0, "train") == 1


def test_native_grpo_preserves_earlier_segments_after_final_row_rejection(monkeypatch):
    pytest.importorskip("verl")
    pytest.importorskip("transfer_queue")
    import numpy as np
    import torch
    from verl.protocol import DataProto
    from verl.trainer.ppo.v1 import trainer_base
    from long_horizon_rl.adapters import verl_compat_v1

    for name in ("compute_advantage_for_multi_trajectories", "calculate_debug_metrics"):
        monkeypatch.setattr(trainer_base, name, getattr(trainer_base, name))
    monkeypatch.setattr(trainer_base, "_horizon_segmented_grpo", False, raising=False)
    monkeypatch.setattr(
        trainer_base, "_horizon_rollout_token_count", False, raising=False
    )
    verl_compat_v1.install(streaming=True)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        for rows, expected in (
            ([1, 1, 1], [0.5, 0.5, -0.5]),
            ([0, 1, 1], [0.0, 0.5, -0.5]),
            ([1, 0, 1], [0.5, 0.0, -0.5]),
            ([0, 0, 1], [0.0, 0.0, -0.5]),
        ):
            mask = torch.tensor(rows, device=device)[:, None]
            data = DataProto.from_dict(
                tensors={
                    "response_mask": mask,
                    "token_level_rewards": torch.tensor(
                        [[1.0], [1.0], [0.0]], device=device
                    ),
                },
                non_tensors={"uid": np.array(["p", "p", "p"], dtype=object)},
            )
            result = trainer_base.compute_advantage_for_multi_trajectories(
                data,
                ["p_0_0", "p_0_1", "p_1_0"],
                "grpo",
                norm_adv_by_std_in_grpo=False,
            )
            torch.testing.assert_close(result.batch["response_mask"], mask)
            torch.testing.assert_close(
                result.batch["advantages"],
                torch.tensor(expected, device=device)[:, None],
            )


def test_native_same_checkpoint_redispatch_removes_old_start_receipt(
    monkeypatch, tmp_path
):
    pytest.importorskip("verl")
    tq = pytest.importorskip("transfer_queue")
    from omegaconf import OmegaConf
    from tensordict import TensorDict
    from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from long_horizon_rl.adapters import verl_compat_v1
    from long_horizon_rl.adapters.publication_v1 import (
        _GroupPublishStatusUncertain,
        record_uncertain_publication,
    )

    monkeypatch.setenv("LONG_HORIZON_AUDIT_DIR", str(tmp_path))
    record_uncertain_publication("train", "p", 4, include_pending=True)
    tag = {"is_prompt": True, "status": "pending", "global_steps": 4}
    monkeypatch.setattr(tq, "kv_list", lambda partition_id=None: {"train": {"p": tag}})
    monkeypatch.setattr(
        tq, "kv_batch_get", lambda **kwargs: TensorDict({}, batch_size=[1])
    )
    monkeypatch.setattr(
        tq, "kv_batch_put", lambda **kwargs: tag.update(kwargs["tags"][0])
    )
    verl_compat_v1.install()
    replay = ReplayBufferAsync(
        trainer_mode="separate_async",
        trainer_config=OmegaConf.create({}),
        max_off_policy_threshold=2,
        max_off_policy_strategy="drop",
        sampler_kwargs=OmegaConf.create({}),
    )
    with pytest.raises(_GroupPublishStatusUncertain):
        replay.get_sampleable_count(4, "train")

    def dispatch(batch):
        assert replay.get_sampleable_count(4, "train") == 0

    trainer = SimpleNamespace(
        trainer_mode="separate_async",
        global_steps=4,
        _restored_tq_prompt_count=1,
        agent_loop_manager=SimpleNamespace(generate_sequences=dispatch),
    )
    assert PPOTrainer._reissue_inflight_prompts(trainer) == 1


@pytest.mark.parametrize("close_fails", [False, True])
def test_group_waits_for_cleanup_when_environment_start_is_cancelled(
    monkeypatch, tmp_path, close_fails
):
    pytest.importorskip("verl")
    pytest.importorskip("transfer_queue")
    from long_horizon_rl.adapters import verl_v1
    from long_horizon_rl.group_selection import CancellationLedger, select_attempts

    monkeypatch.setenv("LONG_HORIZON_AUDIT_DIR", str(tmp_path))
    monkeypatch.delenv("LONG_HORIZON_RECOVERY_GROUPS", raising=False)
    monkeypatch.setattr(verl_v1.AgentLoopBase, "__init__", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        verl_v1, "QwenTokenizer", lambda *args, **kwargs: FixtureTokenizer()
    )
    loop = verl_v1.LongHorizonAgentLoop()
    loop.server_manager = SimpleNamespace(_long_horizon_cancel_aware=True)
    loop.tokenizer = None
    record = json.dumps({"prompt_uid": "startup", "messages": []})
    ledger = CancellationLedger(tmp_path)

    async def exercise():
        starting = asyncio.Event()

        class Environment:
            resource_open = False
            close_calls = 0

            async def start(self):
                self.resource_open = True
                starting.set()
                await asyncio.Event().wait()

            async def close(self):
                self.close_calls += 1
                await asyncio.sleep(0)
                if close_fails:
                    raise OSError("could not release startup resource")
                self.resource_open = False

        env = Environment()
        monkeypatch.setattr(verl_v1, "make_environment", lambda _: env)

        async def factory(uid):
            if uid == "group/0":
                await asyncio.wait_for(starting.wait(), timeout=5)
                return "winner"
            return await loop.run(
                {}, record_json=record, uid="group", session_id=1, global_steps=0
            )

        selection = select_attempts(factory, ["group/0", "group/1"], 1, bool, ledger)
        if close_fails:
            with pytest.raises(RuntimeError, match="trajectory cancellation failed"):
                await selection
        else:
            assert await selection == ["winner"]
        assert env.close_calls == 1
        assert env.resource_open is close_fails
        receipt = json.loads(ledger.path("group/1").read_text())
        termination = json.loads((tmp_path / "group_1.termination.json").read_text())
        if close_fails:
            assert "cleanup_acknowledgement" not in receipt
            assert termination["termination"] == "cleanup_failed"
        else:
            assert receipt["cleanup_acknowledgement"] == "cancelled_and_cleaned"
            assert termination["termination"] == "cancelled"

    asyncio.run(exercise())


@pytest.mark.parametrize("final_ack_error", [TimeoutError, asyncio.CancelledError])
def test_scored_timeouts_through_native_worker(monkeypatch, tmp_path, final_ack_error):
    pytest.importorskip("verl")
    tq = pytest.importorskip("transfer_queue")
    import numpy as np
    import torch
    from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
    from verl.protocol import DataProto
    from verl.trainer.ppo.core_algos import AdvantageEstimator
    from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
    from verl.utils.tensordict_utils import get_non_tensor_data

    from long_horizon_rl.adapters import verl_v1

    settings = {
        "episode_timeout_seconds": 0.3,
        "timeout_scoring_seconds": 0.6,
        "attempt_n": 5,
    }
    monkeypatch.setitem(_agent_loop_registry, "fixture", {"episode_config": settings})
    monkeypatch.setenv("LONG_HORIZON_AUDIT_DIR", str(tmp_path))
    monkeypatch.delenv("LONG_HORIZON_RECOVERY_GROUPS", raising=False)
    record = {"prompt_uid": "counter", "messages": []}
    fake_config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(n=3, val_kwargs=SimpleNamespace(n=1))
        ),
        distillation=SimpleNamespace(enabled=False),
    )
    worker_type = verl_v1.GroupWorker.__ray_metadata__.modified_class

    async def exercise():
        closed, started = set(), []
        late = asyncio.Event()
        calls = {}
        events = []
        payloads = []
        queue_tags = {"train": {}, "val": {}}
        fail_row = True
        lose_finished_ack = False
        status_reads = 0

        class Counter:
            def __init__(self, session):
                self.session = session
                self.calls = 0

            async def start(self):
                started.append(self.session)
                return self

            def snapshot(self):
                return {"session": self.session, "calls": self.calls}

            async def step(self, action):
                self.calls += 1
                if self.session == 3 or self.calls == 11:
                    await asyncio.Event().wait()
                if self.session == 0:
                    return {"done": True, "reward": 1.0, "score": {"solved": 1.0}}
                return {"done": False, "count": self.calls}

            def close(self):
                closed.add(self.session)

            @staticmethod
            async def score_timeout(snapshot):
                session = snapshot["session"]
                assert snapshot["calls"] == 9
                assert session in closed
                if session == 4:
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        late.set()
                        return 0.5
                await asyncio.sleep(0.035 if session == 1 else 0.05)
                return 0.75 if session == 1 else 0.0

        class Tokenizer(FixtureTokenizer):
            def __init__(self, tokenizer, *args, **kwargs):
                self.tokenizer = self

            def decode(self, ids, **kwargs):
                if ids[-1] == 105:
                    return '{"tool":"memory_write","key":"goal","value":"nine"}'
                return '{"tool":"advance"}'

        class NativeClient:
            async def generate(self, request_id, **kwargs):
                turn = calls.get(request_id, 0)
                calls[request_id] = turn + 1
                return SimpleNamespace(
                    token_ids=[100 + turn],
                    log_probs=[-0.5],
                    extra_fields={
                        "min_global_steps": 3 if turn < 10 else 42,
                        "max_global_steps": 4 if turn < 10 else 43,
                    },
                )

        async def status(**kwargs):
            events.append((kwargs["key"], kwargs["tag"]["status"]))
            queue_tags[kwargs["partition_id"]][kwargs["key"]] = kwargs["tag"]
            if lose_finished_ack and kwargs["tag"]["status"] == "finished":
                raise final_ack_error("lost queue acknowledgement")

        def list_status(_):
            nonlocal status_reads
            status_reads += 1
            if status_reads == 1:
                raise OSError("temporary queue read failure")
            return queue_tags

        async def batch_put(**kwargs):
            nonlocal fail_row
            # The real worker may publish only after the losing grader settles.
            if kwargs["keys"][0].startswith("train_"):
                assert late.is_set()
                assert (tmp_path / "train.group.pending.json").exists()
            events.append((kwargs["keys"][0], "batch"))
            payloads.append(kwargs)
            if fail_row and len(payloads) == 2:
                fail_row = False
                raise OSError("second queue write failed")

        monkeypatch.setattr(tq, "async_kv_put", status)
        monkeypatch.setattr(tq, "async_kv_batch_put", batch_put)
        monkeypatch.setattr(tq, "kv_list", list_status)
        monkeypatch.setattr(verl_v1.LongHorizonAgentLoop, "__init__", lambda self: None)

        session = 0
        monkeypatch.setattr(verl_v1, "make_environment", lambda _: Counter(session))

        class Worker(worker_type):
            def __init__(self):
                self.config = fake_config
                self.reward_loop_worker_handles = None
                self.qwen4_tokenizer_identity = None

            async def _run_agent_loop(self, params, trajectory, trace, **kwargs):
                nonlocal session
                session = kwargs["session_id"]
                agent = verl_v1.LongHorizonAgentLoop()
                agent.episode_config = verl_v1.Config(**settings)
                agent.server_manager = NativeClient()
                agent.tokenizer_class = Tokenizer
                agent.tokenizer = None
                output = await agent.run(params, **kwargs)
                return await self._agent_loop_postprocess(
                    output, trajectory["validate"], **kwargs
                )

            async def _compute_teacher_logprobs(self, *args, **kwargs):
                pass

        worker = Worker()
        prompt = {
            "uid": "train",
            "global_steps": 8,
            "record_json": json.dumps(record),
            "agent_name": "fixture",
        }
        await worker._run_prompt(prompt, {}, {"validate": False})
        assert events[-1] == ("train", "failure")
        assert (tmp_path / "train.group.pending.json").exists()
        assert not any(
            (tmp_path / f"train_{session}.cancelled.json").exists()
            for session in range(3)
        )
        failed_keys = [batch["keys"] for batch in payloads]
        events.clear()
        payloads.clear()
        await worker._run_prompt(prompt, {}, {"validate": False})
        assert events[0] == ("train", "running")
        assert events[-1] == ("train", "finished")
        assert len(payloads) == 3
        assert [batch["keys"] for batch in payloads[:2]] == failed_keys
        receipt = json.loads((tmp_path / "train.group.json").read_text())
        assert receipt["selected_trajectories"] == ["train/0", "train/1", "train/2"]
        assert receipt["timeout_candidates"]["train/2"]["reward"] == 0.0
        assert receipt["timeout_candidates"]["train/2"]["selected"]
        failed = receipt["timeout_candidates"]["train/3"]
        assert (
            not failed["selected"] and failed["failure_reason"] == "no_committed_state"
        )
        assert closed == set(range(5))
        assert (tmp_path / "train_4.cancelled.json").exists()
        assert not (tmp_path / "train_4.replay.json").exists()

        all_keys, all_masks, all_scores, all_extras = [], [], [], []
        for batch, score, row_count in zip(payloads, [1.0, 0.75, 0.0], [1, 2, 2]):
            assert batch["partition_id"] == "train"
            assert len(batch["keys"]) == row_count
            assert all(
                (tag["min_global_steps"], tag["max_global_steps"]) == (3, 4)
                for tag in batch["tags"]
            )
            fields = batch["fields"]
            extras = get_non_tensor_data(fields, "extra_fields", []).tolist()
            for mask, reward, extra in zip(
                fields["response_mask"].unbind(), fields["rm_scores"].unbind(), extras
            ):
                last_target = mask.nonzero()[-1].item()
                assert mask[-1] == 0
                assert reward[last_target].item() == score
                assert torch.count_nonzero(reward[mask == 0]).item() == 0
                assert reward.sum().item() == score
                assert extra["reward_extra_info"]["submitted"] == (row_count == 1)
                if row_count == 2:
                    assert extra["timeout_assessment"]["reward_valid"]
                    assert extra["reward_extra_info"]["strict_success"] is None
                all_masks.append(mask)
                all_scores.append(reward)
                all_extras.append(extra)
            all_keys.extend(batch["keys"])

        lineage = training_lineage(
            all_keys,
            [int(m.sum()) for m in all_masks],
            [prompt["record_json"]] * 5,
            all_extras,
        )
        assert lineage["policy_trajectories"] == 3
        assert len(lineage["timeout_segments"]) == 4
        train_timeout = json.loads((tmp_path / "train_1.replay.json").read_text())
        assert train_timeout["summary"]["attempt_max_served_version"] == 43
        assert train_timeout["summary"]["max_served_version"] == 4
        assert train_timeout["result"]["generated_tokens"] == 10
        assert len((tmp_path / "train_1.jsonl").read_text().splitlines()) == 11

        masks = torch.nn.utils.rnn.pad_sequence(all_masks, batch_first=True)
        scores = torch.nn.utils.rnn.pad_sequence(all_scores, batch_first=True)
        data = DataProto.from_dict(
            tensors={"response_mask": masks, "token_level_rewards": scores},
            non_tensors={"uid": np.array(["train"] * len(all_keys), dtype=object)},
        )
        result = compute_advantage_for_multi_trajectories(
            data, all_keys, AdvantageEstimator.GRPO, norm_adv_by_std_in_grpo=False
        )
        expected = torch.tensor([1.0, 0.75, 0.75, 0.0, 0.0]) - (1.75 / 3)
        torch.testing.assert_close(
            result.batch["advantages"], masks * expected[:, None]
        )

        # The CLI sees only committed generations even with the original tail present.
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts/checks/check_rollout_provenance.py"
        )
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--audit-dir",
                str(tmp_path),
                "--out",
                str(tmp_path / "provenance.json"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # The completed terminal row still loads with the old result schema.
        cached_terminal = json.loads((tmp_path / "train_0.replay.json").read_text())
        assert "timeout_assessment" not in cached_terminal["result"]

        # An interrupted publisher left a pending receipt and some native keys.
        completed = tmp_path / "train.group.json"
        completed.replace(tmp_path / "train.group.pending.json")
        lose_finished_ack = True
        expected = (
            pytest.raises(asyncio.CancelledError)
            if final_ack_error is asyncio.CancelledError
            else nullcontext()
        )
        with expected:
            await worker._run_prompt(
                {**prompt, "global_steps": 30}, {}, {"validate": False}
            )
        lose_finished_ack = False
        assert status_reads == 2
        assert events[-1] == ("train", "finished")
        assert json.loads(completed.read_text())["reused_group"]
        assert started == list(range(5))
        for original, replayed in zip(payloads[:3], payloads[3:]):
            assert original["keys"] == replayed["keys"]
            for a, b in zip(original["tags"], replayed["tags"]):
                assert a["min_global_steps"] == b["min_global_steps"]
                assert a["max_global_steps"] == b["max_global_steps"]
            original_fields = original["fields"]
            replayed_fields = replayed["fields"]
            assert (
                get_non_tensor_data(original_fields, "extra_fields", []).tolist()
                == get_non_tensor_data(replayed_fields, "extra_fields", []).tolist()
            )
            for a, b in zip(
                original_fields["rm_scores"].unbind(),
                replayed_fields["rm_scores"].unbind(),
            ):
                torch.testing.assert_close(a, b)

        await worker._run_prompt(
            {**prompt, "uid": "val_complete"}, {}, {"validate": True}
        )
        assert events[-1] == ("val_complete", "finished")
        info = get_non_tensor_data(payloads[-1]["fields"], "extra_fields", []).tolist()[
            0
        ]["reward_extra_info"]
        assert payloads[-1]["partition_id"] == "val"
        assert "reward" not in info
        assert (info["submitted"], info["strict_success"]) == (1.0, 1.0)

        await worker._run_prompt(
            {**prompt, "uid": "val_partial", "__rollout_n__": 2}, {}, {"validate": True}
        )
        assert events[-1] == ("val_partial", "failure")
        assert len(payloads) == 7
        val_failure = json.loads(
            (tmp_path / "val_partial.group.failure.json").read_text()
        )
        val_score = val_failure["timeout_candidates"]["val_partial/1"]
        assert val_score["reward_valid"] and not val_score["selected"]

    asyncio.run(exercise())
