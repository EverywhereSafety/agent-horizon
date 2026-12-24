import json
import asyncio
import tempfile
import unittest
from types import SimpleNamespace
from examples.smoke import CounterEnvironment, FixtureTokenizer
from long_horizon_rl.contracts import Config, Generation
from long_horizon_rl.episode import run_episode
from long_horizon_rl.group_selection import (
    CancellationLedger,
    CancelledTrajectory,
    select_attempts,
    valid_episode_outputs,
)


class SelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_recovered_tombstones_do_not_cancel_available_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = CancellationLedger(directory)
            ledger.mark("old", "prior attempt")
            before = ledger.path("old").read_bytes()
            started = []

            async def factory(uid):
                started.append(uid)
                return uid

            candidates = ["old", "available"]
            with self.assertRaisesRegex(
                RuntimeError, "insufficient valid trajectories"
            ):
                await select_attempts(factory, candidates, 2, bool, ledger)
            self.assertEqual(started, [])
            self.assertEqual(
                await select_attempts(factory, candidates, 1, bool, ledger),
                ["available"],
            )
            self.assertEqual(started, ["available"])
            self.assertEqual(ledger.path("old").read_bytes(), before)
            ledger.check("available")

    async def test_exact_group_cancels_losers_and_persists_tombstones(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = CancellationLedger(d)
            started = asyncio.Queue()
            finish = {str(i): asyncio.Event() for i in range(18)}
            closed = set()

            async def factory(uid):
                try:
                    await started.put(uid)
                    await finish[uid].wait()
                    return uid
                finally:
                    closed.add(uid)

            selection = asyncio.create_task(
                select_attempts(factory, list(finish), 16, lambda x: True, ledger)
            )
            for _ in range(18):
                await started.get()
            for i in range(16):
                finish[str(i)].set()
            result = await selection
            self.assertEqual(result, [str(i) for i in range(16)])
            self.assertEqual(closed, set(finish))
            for i in (16, 17):
                self.assertEqual(
                    json.loads(ledger.path(str(i)).read_text())[
                        "cleanup_acknowledgement"
                    ],
                    "cancelled_and_cleaned",
                )
                with self.assertRaises(CancelledTrajectory):
                    CancellationLedger(d).check(str(i))
            for uid in result:
                ledger.check(uid)

    async def test_cancel_ack_failure_prevents_publication(self):
        with tempfile.TemporaryDirectory() as d:
            started = asyncio.Event()

            async def factory(uid):
                if uid == "good":
                    await started.wait()
                    return uid
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    raise RuntimeError("server abort failed")

            with self.assertRaisesRegex(RuntimeError, "cancellation failed"):
                await select_attempts(
                    factory, ["good", "bad"], 1, lambda x: True, CancellationLedger(d)
                )

    async def test_cancel_during_episode_close_cannot_acknowledge_cleanup(self):
        for limit in (None, 5):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as d:
                closing = asyncio.Event()
                ledger = CancellationLedger(d)

                class CloseWaits(CounterEnvironment):
                    async def close(self):
                        closing.set()
                        await asyncio.Event().wait()
                        super().close()

                class Backend:
                    async def generate(self, *args):
                        return Generation([1], [-0.1], '{"tool":"advance"}', 0)

                env = CloseWaits(1)

                async def factory(uid):
                    if uid == "winner":
                        await closing.wait()
                        return uid
                    return await run_episode(
                        {"prompt_uid": "p", "messages": []},
                        uid,
                        0,
                        Backend(),
                        FixtureTokenizer(),
                        env,
                        Config(episode_timeout_seconds=limit),
                    )

                with self.assertRaisesRegex(RuntimeError, "cancellation failed"):
                    await select_attempts(
                        factory, ["winner", "loser"], 1, lambda x: x == "winner", ledger
                    )
                self.assertFalse(env.closed)
                self.assertNotIn(
                    "cleanup_acknowledgement",
                    json.loads(ledger.path("loser").read_text()),
                )

    async def test_attempt_with_earlier_close_failure_blocks_publication(self):
        from long_horizon_rl.contracts import EpisodeCleanupError

        with tempfile.TemporaryDirectory() as d:
            failed = asyncio.Event()
            ledger = CancellationLedger(d)

            async def factory(uid):
                if uid == "winner":
                    await failed.wait()
                    return uid
                failed.set()
                raise EpisodeCleanupError("environment close failed")

            with self.assertRaisesRegex(RuntimeError, "cancellation failed"):
                await select_attempts(factory, ["loser", "winner"], 1, bool, ledger)
            self.assertNotIn(
                "cleanup_acknowledgement", json.loads(ledger.path("loser").read_text())
            )

    async def test_shortage_settles_tasks_and_no_valid_group(self):
        with tempfile.TemporaryDirectory() as d:

            async def factory(uid):
                return uid

            with self.assertRaisesRegex(RuntimeError, "insufficient"):
                await select_attempts(
                    factory, ["a", "b"], 2, lambda x: x == "a", CancellationLedger(d)
                )
            for uid in ["a", "b"]:
                with self.assertRaises(CancelledTrajectory):
                    CancellationLedger(d).check(uid)

    async def test_external_group_cancel_cleans_every_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            started = asyncio.Queue()
            closed = set()

            async def factory(uid):
                try:
                    await started.put(uid)
                    await asyncio.Event().wait()
                finally:
                    closed.add(uid)

            task = asyncio.create_task(
                select_attempts(
                    factory, ["a", "b"], 1, lambda x: True, CancellationLedger(d)
                )
            )
            await started.get()
            await started.get()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(closed, {"a", "b"})


def test_insufficient_group_surfaces_candidate_error(tmp_path):
    import asyncio, json, pytest
    from long_horizon_rl.group_selection import CancellationLedger, select_attempts

    async def fail(uid):
        raise TypeError("duplicate tools argument")

    with pytest.raises(RuntimeError, match="duplicate tools argument") as caught:
        asyncio.run(
            select_attempts(
                fail, ["a", "b"], 2, lambda value: True, CancellationLedger(tmp_path)
            )
        )
    assert isinstance(caught.value.__cause__, TypeError)
    receipt = json.loads((tmp_path / "a.failure.json").read_text())
    assert "TypeError: duplicate tools argument" in receipt["traceback"]


def test_timeout_admission_requires_opt_in_score_and_policy_targets():
    output = SimpleNamespace(
        extra_fields={
            "termination": "episode_timeout",
            "timeout_assessment": {
                "reward_valid": True,
                "assessment_state_ref": "committed-state",
                "committed_audit_offset": 8,
            },
        },
        reward_score=0.0,
        response_mask=[1, 0],
    )
    assert not valid_episode_outputs([output])
    assert valid_episode_outputs([output], accept_scored_timeouts=True)
    for reward in (None, float("nan"), float("inf"), 1e100, -1e100):
        output.reward_score = reward
        assert not valid_episode_outputs([output], accept_scored_timeouts=True)
    output.reward_score = 0.5
    output.response_mask = [0]
    assert not valid_episode_outputs([output], accept_scored_timeouts=True)
    output.response_mask = [1]
    output.extra_fields["timeout_assessment"]["reward_valid"] = False
    assert not valid_episode_outputs([output], accept_scored_timeouts=True)
