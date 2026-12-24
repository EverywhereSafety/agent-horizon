import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from long_horizon_rl.diagnostics.audit_replay import rebuild_completed
from long_horizon_rl.diagnostics.provenance_check import check_segments, read_audit_rows
from long_horizon_rl.contracts import Config, Generation
from long_horizon_rl.episode import run_episode
from examples.smoke import CounterEnvironment
from examples.smoke import FixtureBackend, FixtureTokenizer


class AuditReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay_keeps_legacy_tool_semantics_and_segments(self):
        record = {
            "prompt_uid": "p",
            "messages": [],
            "tool_schemas": [
                {"name": "operational_memory"},
                {"name": "memory_write"},
                {
                    "name": "memory",
                    "parameters": {
                        "properties": {
                            "title": {"type": "string"},
                            "content": {"type": "string"},
                        }
                    },
                },
                {"name": "advance"},
            ],
        }
        actions = [
            json.dumps(
                {
                    "tool": "operational_memory",
                    "arguments": {
                        "operate": "core_memory_add",
                        "key": "goal",
                        "value": "one",
                    },
                }
            ),
            json.dumps(
                {
                    "tool": "operational_memory",
                    "arguments": {
                        "operate": "core_memory_retrieve",
                        "key": "goal",
                    },
                }
            ),
            json.dumps(
                {
                    "tool": "memory_write",
                    "arguments": {"key": "nested", "value": "note"},
                }
            ),
            "<function=memory><parameter=action>write</parameter>"
            '<parameter=title>"123"</parameter><parameter=content>"true"</parameter></function>',
            '{"tool":"advance"}',
        ]
        config = Config()

        class Tokenizer(FixtureTokenizer):
            def memory(self, memory):
                return super().memory(
                    {key: value for key, value in memory.items() if key != "notes"}
                )

        for legacy in (True, False):
            with (
                self.subTest(legacy=legacy),
                tempfile.TemporaryDirectory() as directory,
            ):

                class Backend:
                    async def generate(self, ids, cap, version, uid, turn):
                        return Generation(
                            [turn + 1],
                            [-0.3],
                            actions[turn],
                            version,
                            legacy_tool_protocol=legacy,
                        )

                audit = Path(directory) / "audit.jsonl"
                original = await run_episode(
                    record,
                    "p-0",
                    0,
                    Backend(),
                    Tokenizer(),
                    CounterEnvironment(1),
                    config,
                    audit_path=audit,
                )
                if legacy:
                    rows = [json.loads(line) for line in audit.read_text().splitlines()]
                    for row in rows:
                        del row["tool_protocol"]
                    audit.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    self.assertNotIn("nested", original.memory)
                    self.assertEqual(original.memory["notes"], {"123": "true"})
                    self.assertEqual(len(original.segments), 3)
                else:
                    self.assertEqual(original.memory["nested"], "note")
                    self.assertEqual(original.memory["notes"], {'"123"': '"true"'})
                summary = {
                    **asdict(original),
                    "min_served_version": original.min_served_version,
                    "retained_segments": len(original.segments),
                }
                restored = await rebuild_completed(
                    record, config, Tokenizer(), audit, summary
                )
                self.assertEqual(restored.memory, original.memory)
                self.assertEqual(restored.segments, original.segments)

    async def test_limited_finalization_reward_is_replayed_and_checked(self):
        class Graded(CounterEnvironment):
            def finalize(self, reason):
                return {"reward": 0.5, "score": {"partial": True}}

        record = {"prompt_uid": "p", "messages": []}
        first_call = json.dumps(
            {"tool": "memory_write", "key": "goal", "value": "nine"}
        )
        for limit, config in (
            ("turn_limit", Config(max_turns=1)),
            ("generation_limit", Config(max_generated_tokens=len(first_call))),
        ):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as directory:
                audit = Path(directory) / "audit.jsonl"
                original = await run_episode(
                    record,
                    "p-0",
                    0,
                    FixtureBackend(),
                    FixtureTokenizer(),
                    Graded(9),
                    config,
                    audit_path=audit,
                )
                summary = {
                    **asdict(original),
                    "min_served_version": original.min_served_version,
                    "retained_segments": len(original.segments),
                }
                replayed = await rebuild_completed(
                    record, config, FixtureTokenizer(), audit, summary
                )
                self.assertEqual((replayed.termination, replayed.reward), (limit, 0.5))
                self.assertEqual(replayed.terminal_metrics, {"partial": True})
                with audit.open() as handle:
                    check_segments(read_audit_rows(handle), replayed.segments)
                with self.assertRaisesRegex(RuntimeError, "differs in reward"):
                    await rebuild_completed(
                        record,
                        config,
                        FixtureTokenizer(),
                        audit,
                        dict(summary, reward=0.25),
                    )

    async def test_exact_segments_after_compaction_and_memory(self):
        config = Config(
            max_context_tokens=2048,
            clear_trigger_tokens=300,
            clear_target_tokens=180,
            max_new_tokens=128,
        )
        record = {"prompt_uid": "p", "messages": []}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "audit.jsonl"
            original = await run_episode(
                record,
                "p-1",
                2,
                FixtureBackend(),
                FixtureTokenizer(),
                CounterEnvironment(30),
                config,
                audit_path=path,
            )
            summary = {
                k: getattr(original, k)
                for k in (
                    "trajectory_uid",
                    "reward",
                    "termination",
                    "turns",
                    "generated_tokens",
                    "context_clears",
                )
            }
            summary.update(
                min_served_version=original.min_served_version,
                retained_segments=len(original.segments),
            )
            replayed = await rebuild_completed(
                record, config, FixtureTokenizer(), path, summary
            )
            self.assertEqual(
                [asdict(s) for s in original.segments],
                [asdict(s) for s in replayed.segments],
            )
            self.assertEqual(original.memory, replayed.memory)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[1]["input_ids"].append(99)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                await rebuild_completed(
                    record, config, FixtureTokenizer(), path, summary
                )
