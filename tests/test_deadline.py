import asyncio
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from long_horizon_rl.contracts import Config, EpisodeCleanupError, Generation
from long_horizon_rl.continuation import ContinuationStore
from long_horizon_rl.diagnostics.provenance_check import check_segments, read_audit_rows
from long_horizon_rl.episode import run_episode, EpisodeDeadlineExceeded
from long_horizon_rl.sandbox import SandboxRPCDeadlineExceeded
from examples.smoke import CounterEnvironment
from examples.smoke import FixtureTokenizer


class DeadlineTests(unittest.IsolatedAsyncioTestCase):
    async def test_blocking_terminal_result_is_rejected_after_deadline(self):
        class Blocks(CounterEnvironment):
            def step(self, action):
                time.sleep(0.06)
                return super().step(action)

        env = Blocks(1)
        with self.assertRaisesRegex(EpisodeDeadlineExceeded, "deadline exceeded"):
            await run_episode(
                {"prompt_uid": "p", "messages": []},
                "p/0",
                0,
                AdvanceBackend(),
                FixtureTokenizer(),
                env,
                Config(episode_timeout_seconds=0.02),
            )
        self.assertTrue(env.closed)

    async def test_deadline_reports_interrupted_cleanup(self):
        class SlowClose(CounterEnvironment):
            async def close(self):
                try:
                    await asyncio.Event().wait()
                finally:
                    super().close()

        env = SlowClose(1)
        with self.assertRaisesRegex(EpisodeCleanupError, "close did not complete"):
            await asyncio.wait_for(
                run_episode(
                    {"prompt_uid": "p", "messages": []},
                    "p/1",
                    0,
                    AdvanceBackend(),
                    FixtureTokenizer(),
                    env,
                    Config(episode_timeout_seconds=0.05),
                ),
                timeout=1,
            )
        self.assertTrue(env.closed)

    async def test_deadline_closes_environment_and_emits_typed_record(self):
        class Backend:
            cancelled = False

            async def generate(self, *args):
                try:
                    await asyncio.Event().wait()
                finally:
                    self.cancelled = True

        with tempfile.TemporaryDirectory() as d:
            backend = Backend()
            env = CounterEnvironment(3)
            audit = Path(d) / "audit.jsonl"
            with self.assertRaises(EpisodeDeadlineExceeded):
                await run_episode(
                    {"prompt_uid": "p", "messages": []},
                    "p/1",
                    0,
                    backend,
                    FixtureTokenizer(),
                    env,
                    Config(episode_timeout_seconds=0.05),
                    audit_path=audit,
                )
            self.assertTrue(backend.cancelled)
            self.assertTrue(env.closed)
            self.assertIn(
                "episode_timeout", audit.with_suffix(".termination.json").read_text()
            )

    async def test_resume_deadline_cannot_reset_budget(self):
        with tempfile.TemporaryDirectory() as d:
            config = Config(episode_timeout_seconds=1)
            record = {"prompt_uid": "p", "messages": []}
            store = ContinuationStore(Path(d) / "continue.json", record, config)
            store.save({"elapsed_seconds": 2})
            env = CounterEnvironment(3)
            with self.assertRaises(EpisodeDeadlineExceeded):
                await run_episode(
                    record,
                    "p/1",
                    0,
                    None,
                    FixtureTokenizer(),
                    env,
                    config,
                    continuation=store,
                )
            self.assertTrue(env.closed)

    def test_invalid_deadline(self):
        for value in [0, -1, float("nan"), float("inf"), True]:
            with self.assertRaises(ValueError):
                Config(episode_timeout_seconds=value)
            with self.assertRaises(ValueError):
                Config(timeout_scoring_seconds=value)


class ScoreableCounter(CounterEnvironment):
    @staticmethod
    async def score_timeout(snapshot):
        return snapshot["value"] / snapshot["target"]


class AdvanceBackend:
    async def generate(self, ids, cap, version, uid, turn):
        return Generation(
            [101 + turn],
            [-0.25],
            '{"tool":"advance"}',
            version + turn,
            version + turn + 1,
        )


class ScoredDeadlineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.audit = Path(directory.name) / "counter.jsonl"
        self.config = Config(episode_timeout_seconds=0.08, timeout_scoring_seconds=0.02)
        self.record = {"prompt_uid": "p", "messages": []}
        self.store = ContinuationStore(
            self.audit.with_suffix(".continuation.json"), self.record, self.config
        )

    async def run_counter(self, env, backend=None, config=None, checkpoint_interval=2):
        return await run_episode(
            self.record,
            "p/1",
            4,
            backend if backend is not None else AdvanceBackend(),
            FixtureTokenizer(),
            env,
            config or self.config,
            audit_path=self.audit,
            continuation=self.store,
            checkpoint_interval=checkpoint_interval,
        )

    def receipt(self):
        return json.loads(self.audit.with_suffix(".termination.json").read_text())

    def exhausted(self, segments=()):
        self.audit.write_text('{"turn": 0}\n{"turn": 1}\n')
        self.store.save(
            {
                "elapsed_seconds": 1,
                "environment": {"value": 0, "target": 8},
                "audit_offset": self.audit.stat().st_size,
                "segments": list(segments),
                "next_turn": 2,
                "turns": 2,
                "clears": 0,
                "audit": [],
                "memory": {},
            }
        )

    async def test_tool_timeout_scores_committed_state_and_preserves_audit_tail(self):
        class InterruptedCounter(ScoreableCounter):
            async def step(self, action):
                result = super().step(action)
                if self.value == 4:
                    await asyncio.Event().wait()
                return result

        env = InterruptedCounter(8)
        result = await self.run_counter(env)
        self.assertTrue(env.closed)
        self.assertEqual(env.value, 4)
        self.assertEqual(result.termination, "episode_timeout")
        self.assertEqual(result.reward, 0.25)
        self.assertEqual((result.turns, result.generated_tokens), (2, 2))
        self.assertEqual((result.min_served_version, result.max_served_version), (4, 6))
        assessment = result.timeout_assessment
        self.assertTrue(assessment["reward_valid"])
        self.assertEqual(assessment["committed_next_turn"], 2)
        self.assertEqual(self.receipt()["timeout_assessment"], assessment)
        with self.audit.open() as handle:
            retained = list(
                read_audit_rows(handle, assessment["committed_audit_offset"])
            )
            self.assertEqual(
                check_segments(retained, result.segments)["policy_tokens"], 2
            )
            self.assertEqual(json.loads(handle.readline())["turn"], 2)
        original_audit = self.audit.read_bytes()

        class UnusedBackend:
            async def generate(self, *args):
                raise AssertionError("an exhausted resume must not generate")

        resumed = await self.run_counter(InterruptedCounter(8), UnusedBackend())
        self.assertEqual(resumed.reward, result.reward)
        self.assertEqual(
            resumed.timeout_assessment["assessment_state_ref"],
            assessment["assessment_state_ref"],
        )
        self.assertEqual(resumed.segments, result.segments)
        self.assertEqual(self.audit.read_bytes(), original_audit)

    async def test_normal_exit_and_no_wall_clock_limit_skip_scoring(self):
        class UnusedScorer(ScoreableCounter):
            @staticmethod
            async def score_timeout(snapshot):
                raise AssertionError("normal exit must not score a timeout")

        result = await self.run_counter(UnusedScorer(1))
        self.assertEqual((result.termination, result.reward), ("terminal", 1.0))
        self.assertIsNone(result.timeout_assessment)
        self.audit.unlink()
        result = await self.run_counter(
            UnusedScorer(1), config=replace(self.config, episode_timeout_seconds=None)
        )
        self.assertEqual(result.termination, "terminal")
        self.assertIsNone(result.timeout_assessment)

    async def test_missing_boundary_and_policy_targets_have_distinct_failures(self):
        class WaitingBackend:
            async def generate(self, *args):
                await asyncio.Event().wait()

        with self.assertRaisesRegex(EpisodeDeadlineExceeded, "no_committed_state"):
            await self.run_counter(ScoreableCounter(8), WaitingBackend())
        self.assertFalse(self.receipt()["timeout_assessment"]["reward_valid"])
        self.exhausted()
        with self.assertRaisesRegex(EpisodeDeadlineExceeded, "no_policy_targets"):
            await self.run_counter(ScoreableCounter(8))
        self.assertEqual(
            self.receipt()["timeout_assessment"]["failure_reason"], "no_policy_targets"
        )

    async def test_exhausted_boundary_zero_and_scorer_failures(self):
        self.exhausted(
            segments=[
                {
                    "prompt_ids": [1],
                    "response_ids": [2],
                    "response_mask": [1],
                    "rollout_log_probs": [-0.5],
                    "served_versions": [4],
                }
            ]
        )
        self.assertEqual((await self.run_counter(ScoreableCounter(8))).reward, 0.0)
        cases = [
            (CounterEnvironment, "scorer_unavailable"),
            (TimeoutError("grader RPC"), "scoring_error"),
            (float("nan"), "nonfinite_reward"),
            (float("inf"), "nonfinite_reward"),
            (1e100, "reward_out_of_range"),
            (1e30, "reward_out_of_range"),
            (None, "invalid_reward"),
            ("hang", "scoring_timeout"),
            ("blocks", "scoring_timeout"),
        ]
        for response, failure in cases:

            class TestScorer(CounterEnvironment):
                @staticmethod
                async def score_timeout(snapshot):
                    if isinstance(response, Exception):
                        raise response
                    if response == "hang":
                        await asyncio.Event().wait()
                    if response == "blocks":
                        time.sleep(0.06)
                        return 0.75
                    return response

            with self.subTest(failure=failure):
                env = (
                    CounterEnvironment(8)
                    if response is CounterEnvironment
                    else TestScorer(8)
                )
                with self.assertRaisesRegex(EpisodeDeadlineExceeded, failure):
                    await self.run_counter(env)
                self.assertTrue(env.closed)
                assessment = self.receipt()["timeout_assessment"]
                self.assertFalse(assessment["reward_valid"])
                self.assertEqual(assessment["failure_reason"], failure)
                self.assertNotIn("reward", self.receipt())

    async def test_tool_rpc_deadline_and_external_cancel_keep_their_identity(self):
        entered = asyncio.Event()

        class DisruptedCounter(ScoreableCounter):
            async def step(self, action):
                result = super().step(action)
                if self.value == 3:
                    entered.set()
                    raise SandboxRPCDeadlineExceeded("tool request timed out")
                return result

        with self.assertRaises(SandboxRPCDeadlineExceeded):
            await self.run_counter(DisruptedCounter(8))
        self.assertTrue(entered.is_set())
        self.assertFalse(self.audit.with_suffix(".termination.json").exists())

        class WaitingCounter(ScoreableCounter):
            async def step(self, action):
                entered.set()
                await asyncio.Event().wait()

        entered.clear()
        env = WaitingCounter(8)
        task = asyncio.create_task(self.run_counter(env))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(env.closed)
        self.assertEqual(self.receipt()["termination"], "cancelled")
        self.assertNotIn("timeout_assessment", self.receipt())
