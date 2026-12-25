import json
import tempfile
from pathlib import Path
import unittest
from long_horizon_rl.continuation import ContinuationStore
from long_horizon_rl.contracts import Config
from examples.smoke import CounterEnvironment
from long_horizon_rl.episode import run_episode
from examples.smoke import FixtureBackend, FixtureTokenizer
from long_horizon_rl.replay import VersionedReplay


class ContinuationTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_preserves_environment_memory_and_exact_audit(self):
        cfg = Config(
            max_context_tokens=2048,
            clear_trigger_tokens=300,
            clear_target_tokens=180,
            max_new_tokens=128,
        )
        record = {"prompt_uid": "p", "messages": []}

        class Interrupted(FixtureBackend):
            async def generate(self, ids, cap, version, uid, turn):
                if turn == 5:
                    raise RuntimeError("injected interruption")
                return await super().generate(ids, cap, version, uid, turn)

        with tempfile.TemporaryDirectory() as d:
            store = ContinuationStore(Path(d) / "continuation.json", record, cfg)
            audit = Path(d) / "audit.jsonl"
            with self.assertRaises(RuntimeError):
                await run_episode(
                    record,
                    "a-0",
                    0,
                    Interrupted(),
                    FixtureTokenizer(),
                    CounterEnvironment(9),
                    cfg,
                    audit_path=audit,
                    continuation=store,
                    checkpoint_interval=2,
                )
            self.assertIsNotNone(store.load())
            resumed = await run_episode(
                record,
                "a-0",
                0,
                FixtureBackend(),
                FixtureTokenizer(),
                CounterEnvironment(9),
                cfg,
                audit_path=audit,
                continuation=store,
                checkpoint_interval=2,
            )
            reference = await run_episode(
                record,
                "a-0",
                0,
                FixtureBackend(),
                FixtureTokenizer(),
                CounterEnvironment(9),
                cfg,
            )
            records = [json.loads(line) for line in audit.read_text().splitlines()]
            self.assertEqual(records, reference.audit)
            self.assertEqual(
                (resumed.reward, resumed.turns, resumed.memory),
                (reference.reward, reference.turns, reference.memory),
            )
            self.assertIsNone(store.load())

    async def test_changed_input_rejected(self):
        cfg = Config()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "r.json"
            ContinuationStore(path, {"x": 1}, cfg).save({"next_turn": 3})
            with self.assertRaises(ValueError):
                ContinuationStore(path, {"x": 2}, cfg).load()

    async def test_corrupt_audit_preserves_boundary_and_redispatch_uses_new_version(
        self,
    ):
        class Interrupted(FixtureBackend):
            async def generate(self, ids, cap, version, uid, turn):
                if turn == 2:
                    raise RuntimeError("interrupted")
                return await super().generate(ids, cap, version, uid, turn)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            record = {"prompt_uid": "p", "messages": []}
            config = Config()
            audit = path / "audit.jsonl"
            store = ContinuationStore(path / "state.json", record, config)

            async def run(backend, version):
                return await run_episode(
                    record,
                    "p-0",
                    version,
                    backend,
                    FixtureTokenizer(),
                    CounterEnvironment(1),
                    config,
                    audit_path=audit,
                    continuation=store,
                    checkpoint_interval=1,
                )

            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                await run(Interrupted(), 1)
            original = audit.read_bytes()
            state = store.path.read_bytes()
            audit.write_bytes(original[:12])
            with self.assertRaisesRegex(ValueError, "committed audit"):
                await run(FixtureBackend(), 7)
            self.assertEqual(audit.read_bytes(), original[:12])
            self.assertEqual(store.path.read_bytes(), state)
            audit.unlink()
            with self.assertRaisesRegex(ValueError, "committed audit"):
                await run(FixtureBackend(), 7)
            self.assertEqual(store.path.read_bytes(), state)

            audit.write_bytes(original + b"uncommitted tail \xff")
            resumed = await run(FixtureBackend(), 7)
            self.assertEqual(resumed.initial_dispatch_version, 1)
            self.assertEqual(resumed.dispatch_version, 7)
            self.assertEqual(
                (resumed.min_served_version, resumed.max_served_version), (1, 7)
            )
            self.assertNotIn(b"uncommitted tail", audit.read_bytes())
            self.assertIsNone(store.load())
            replay = VersionedReplay(max_lag=1)
            replay.version = 7
            replay.add([resumed])
            self.assertEqual(replay.take(), [resumed])
