import tempfile
import json
from pathlib import Path
import unittest
import pytest
from long_horizon_rl.parser import parse_action
from long_horizon_rl.queries import load_queries
from long_horizon_rl.training_lineage import training_lineage


def test_numeric_ids_are_canonical_and_mixed_type_collisions_fail(tmp_path):
    example = json.loads(Path("examples/dynamic_counter.jsonl").read_text())
    del example["prompt_uid"]
    path = tmp_path / "queries.jsonl"

    def write(*ids):
        path.write_text(
            "".join(json.dumps(dict(example, id=value)) + "\n" for value in ids)
        )

    write(0, 42)
    records, _ = load_queries(path)
    assert [record["prompt_uid"] for record in records] == ["0", "42"]
    assert training_lineage(["p_0_0"], [1], ['{"prompt_uid":42}'])["prompt_uids"] == [
        "42"
    ]
    write(42, "42")
    with pytest.raises(ValueError, match="numeric and string IDs collide"):
        load_queries(path)


@pytest.mark.parametrize("content", ["123", "true", "null", " padded text "])
def test_xml_preserves_declared_strings_and_converts_typed_scalars(content):
    schema = {
        "name": "note",
        "parameters": {
            "properties": {
                "content": {"type": "string"},
                "count": {"type": "integer"},
                "visible": {"type": "boolean"},
            }
        },
    }
    arguments = {"content": content, "count": 2, "visible": True}
    xml = (
        f"<function=note><parameter=content>{content}</parameter>"
        "<parameter=count>2</parameter><parameter=visible>true</parameter></function>"
    )
    assert (
        parse_action(xml, [{"type": "function", "function": schema}])["arguments"]
        == arguments
    )
    assert (
        parse_action(json.dumps({"name": "note", "arguments": arguments}), [schema])[
            "arguments"
        ]
        == arguments
    )


class QueryTests(unittest.TestCase):
    def test_qwen_xml_and_json(self):
        expected = {"tool": "advance", "arguments": {"amount": 2}}
        self.assertEqual(
            parse_action(
                "<think>x</think><tool_call><function=advance><parameter=amount>2</parameter></function></tool_call>"
            ),
            expected,
        )
        self.assertEqual(
            parse_action(
                '<tool_call>{"name":"advance","arguments":{"amount":2}}</tool_call>'
            ),
            expected,
        )

    def test_fenced_json(self):
        text = '```json\n{"name":"wait_for_next_day","arguments":{}}\n```<|im_end|>'
        self.assertEqual(
            parse_action(text), {"tool": "wait_for_next_day", "arguments": {}}
        )

    def test_schema_required_arguments(self):
        schema = [{"name": "wait_for_next_day", "parameters": {"required": []}}]
        self.assertEqual(
            parse_action('{"name":"WaitForNextDay","arguments":{}}', schema)["tool"],
            "wait_for_next_day",
        )

    def test_external_records_are_deferred(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "q.jsonl"
            p.write_text(json.dumps({"messages": [], "env_name": "External"}) + "\n")
            supported, deferred = load_queries(p)
            self.assertEqual(supported, [])
            self.assertEqual(len(deferred), 1)


def test_nested_query_split_can_be_omitted_but_must_never_conflict():
    import pytest
    from long_horizon_rl.queries import query_from_row

    query = {"prompt_uid": "one", "split": "train", "messages": []}
    legacy = {"prompt_uid": "one", "query": query, "rollout": None}
    assert query_from_row(legacy) is query
    assert "split" not in legacy
    for changed in [{"split": "validation"}, {"split": None}, {"prompt_uid": "other"}]:
        with pytest.raises(ValueError, match="identity/split mismatch"):
            query_from_row(dict(legacy, **changed))
