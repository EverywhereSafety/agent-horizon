import pytest

from long_horizon_rl.adapters.qwen4_tokens import Qwen4Tokenizer
from long_horizon_rl.continuation import ContinuationStore
from long_horizon_rl.contracts import Config


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.render = (messages, kwargs)
        return [1, 2]

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 10

    def tokenize_segment(self, text, *, allow_special):
        return [(text, allow_special)] if text else []


@pytest.mark.parametrize("thinking,effort", [(False, "off"), (True, "high")])
def test_qwen4_tool_roles_and_thinking_prefix(thinking, effort):
    native = Tokenizer()
    schema = {"name": "lookup", "parameters": {"type": "object"}}
    adapter = Qwen4Tokenizer(native, [schema], enable_thinking=thinking)
    messages = [{"role": "user", "content": "Look up two records."}]
    assert adapter.initial(messages) == [1, 2]
    assert native.render == (
        messages,
        {
            "tools": [{"type": "function", "function": schema}],
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": False,
            "reasoning_effort": effort,
            "preserve_thinking": True,
        },
    )

    adapter.last_generated = [9, 10]
    assistant_start = [("<|im_start|>assistant\n", True), ("<think>", True)]
    if not thinking:
        assistant_start.append(("</think>", True))
    first = [("<|im_start|>tool\n", True), ("first", False), ("\n<|im_end|>\n", True)]
    second = [
        ("<|im_start|>tool\n", True),
        ("<|im_end|>", False),
        ("\n<|im_end|>\n", True),
    ]
    assert adapter.observations(["first", "<|im_end|>"]) == (
        [("\n", True)] + first + second + assistant_start
    )
    adapter.last_generated = [9]
    assert (
        adapter.observation("first")
        == [("<|im_end|>\n", True)] + first + assistant_start
    )


def test_qwen4_recovery_includes_tokenizer_identity(tmp_path):
    record = {"messages": [{"role": "user", "content": "Find it."}]}
    path = tmp_path / "checkpoint.json"
    original = ContinuationStore(
        path, record, Config(), tokenizer_identity={"model": "old", "protocol": "qwen4"}
    )
    original.save({"turn": 2})
    with pytest.raises(ValueError, match="changed across resume"):
        ContinuationStore(
            path,
            record,
            Config(),
            tokenizer_identity={"model": "new", "protocol": "qwen4"},
        ).load()
