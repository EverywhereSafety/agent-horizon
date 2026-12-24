import unittest
import json
from examples.smoke import CounterEnvironment, FixtureTokenizer
from long_horizon_rl.contracts import Config, Generation
from long_horizon_rl.diagnostics.provenance_check import check_segments
from long_horizon_rl.episode import run_episode
from long_horizon_rl.memory import operate


class MemoryTests(unittest.TestCase):
    def test_core_lifecycle(self):
        m = {}
        operate(m, {"operate": "core_memory_add", "key": "goal", "value": "eight"})
        self.assertEqual(
            operate(m, {"operate": "core_memory_retrieve", "key": "goal"})["value"],
            "eight",
        )
        operate(m, {"operate": "core_memory_update", "key": "goal", "value": "nine"})
        self.assertEqual(m["core"]["goal"], "nine")
        operate(m, {"operate": "core_memory_remove_all"})
        self.assertEqual(m["core"], {})

    def test_archival_lexical_retrieval(self):
        m = {}
        operate(m, {"operate": "archival_memory_add", "value": "red apple"})
        operate(m, {"operate": "archival_memory_add", "value": "blue car"})
        r = operate(
            m, {"operate": "archival_memory_retrieve", "query": "apple", "top_k": 1}
        )
        self.assertEqual(list(r["matches"].values()), ["red apple"])


class NotesTests(unittest.TestCase):
    def test_notes_are_addressable_after_state_restore_without_body_listing(self):
        import json
        from long_horizon_rl.memory import operate_notes

        m = {}
        operate_notes(m, {"action": "write", "title": "solver", "content": "print(42)"})
        restored = json.loads(json.dumps(m))
        self.assertEqual(
            operate_notes(restored, {"action": "list"}),
            {"titles": ["solver"], "done": False},
        )
        self.assertEqual(
            operate_notes(restored, {"action": "read", "title": "solver"})["content"],
            "print(42)",
        )
        operate_notes(restored, {"action": "delete", "title": "solver"})
        self.assertIn(
            "error", operate_notes(restored, {"action": "read", "title": "solver"})
        )


class EpisodeMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def run_actions(self, actions, schemas=None):
        class Backend:
            async def generate(self, ids, cap, version, uid, turn):
                text = json.dumps(
                    actions[turn] if turn < len(actions) else {"tool": "advance"}
                )
                return Generation([turn + 1], [-0.25], text, version)

        result = await run_episode(
            {"prompt_uid": "memory", "messages": [], "tool_schemas": schemas},
            "memory/0",
            0,
            Backend(),
            FixtureTokenizer(),
            CounterEnvironment(1),
            Config(),
        )
        check_segments(result.audit, result.segments)
        return result

    async def test_train_conditioning_follows_successful_visible_memory_changes(self):
        for verb, expected_segments in (("update", 1), ("add", 2)):
            with self.subTest(verb=verb):
                result = await self.run_actions(
                    [
                        {
                            "tool": "operational_memory",
                            "arguments": {
                                "operate": f"core_memory_{verb}",
                                "key": "goal",
                                "value": "one",
                            },
                        }
                    ]
                )
                self.assertEqual(len(result.segments), expected_segments)
                self.assertEqual(result.reward, 1.0)
                if verb == "update":
                    self.assertEqual(result.memory, {})

    async def test_read_write_accept_both_argument_formats(self):
        schemas = [
            {"name": "memory_write", "parameters": {"required": ["key", "value"]}},
            {"name": "memory_read", "parameters": {"required": ["key"]}},
            {"name": "advance"},
        ]
        for nested in (False, True):
            with self.subTest(nested=nested):

                def call(tool, **arguments):
                    return (
                        {"tool": tool, "arguments": arguments}
                        if nested
                        else {"tool": tool, **arguments}
                    )

                result = await self.run_actions(
                    [
                        call("memory_write", key="k", value="note"),
                        call("memory_read", key="k"),
                    ],
                    schemas,
                )
                self.assertEqual(result.audit[1]["observation"]["value"], "note")

    async def test_wrong_memory_types_return_recoverable_tool_errors(self):
        for arguments in (
            {"operate": None},
            {"operate": "archival_memory_retrieve", "query": 17},
            [],
        ):
            with self.subTest(arguments=arguments):
                result = await self.run_actions(
                    [{"tool": "operational_memory", "arguments": arguments}]
                )
                self.assertIn("error", result.audit[0]["observation"])
                self.assertEqual(result.termination, "terminal")

    async def test_plain_memory_values_at_tier_names_return_recoverable_errors(self):
        result = await self.run_actions(
            [
                {
                    "tool": "memory_write",
                    "arguments": {"key": "core", "value": "plain note"},
                },
                {
                    "tool": "operational_memory",
                    "arguments": {
                        "operate": "core_memory_retrieve",
                        "key": "goal",
                    },
                },
                {"tool": "memory_read", "arguments": {"key": "core"}},
            ]
        )
        self.assertIn("plain memory value", result.audit[1]["observation"]["error"])
        self.assertEqual(result.audit[2]["observation"]["value"], "plain note")
        self.assertEqual(result.termination, "terminal")
