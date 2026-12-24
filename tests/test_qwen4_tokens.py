import pytest

from long_horizon_rl.adapters.qwen4_tokens import (
    Qwen4Tokenizer,
    qwen4_tokenizer_identity,
)
from long_horizon_rl.continuation import ContinuationStore
from long_horizon_rl.contracts import Config


class Tokenizer:
    chat_template = None

    def apply_chat_template(self, messages, **kwargs):
        self.render = (messages, kwargs)
        return [1, 2]

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 10

    def tokenize_segment(self, text, *, allow_special):
        return [(text, allow_special)] if text else []


@pytest.mark.parametrize("thinking,effort", [(False, "off"), (True, "high")])
@pytest.mark.parametrize("wrapped", [False, True])
def test_qwen4_tool_roles_and_thinking_prefix(thinking, effort, wrapped):
    native = Tokenizer()
    schema = {"name": "lookup", "parameters": {"type": "object"}}
    supplied = {"type": "function", "function": schema} if wrapped else schema
    adapter = Qwen4Tokenizer(native, [supplied], enable_thinking=thinking)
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


def test_qwen4_non_native_tokenizer_error_names_trust_override():
    with pytest.raises(
        TypeError, match=r"actor_rollout_ref.model.trust_remote_code=true"
    ):
        Qwen4Tokenizer(object())


def test_qwen4_recovery_includes_tokenizer_identity(tmp_path):
    record = {"messages": [{"role": "user", "content": "Find it."}]}
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    blob = tmp_path / "vocabulary-blob"
    blob.write_bytes(b"original vocabulary")
    native = Tokenizer()
    native.vocab_file = snapshot / "tiktoken.model"
    native.vocab_file.symlink_to(blob)
    config = snapshot / "tokenizer_config.json"
    config.write_text("{}")

    def store(tokenizer_path):
        return ContinuationStore(
            tmp_path / "checkpoint.json",
            record,
            Config(),
            tokenizer_identity=qwen4_tokenizer_identity(native, tokenizer_path),
        )

    original = store("/models/tokenizer-a")
    original.save({"turn": 2})
    assert store("/models/tokenizer-a").load() == {"turn": 2}
    with pytest.raises(ValueError, match="changed across resume"):
        store("/models/tokenizer-b").load()
    config.write_text('{"eos_token":"<|im_end|>"}')
    with pytest.raises(ValueError, match="changed across resume"):
        store("/models/tokenizer-a").load()
    config.write_text("{}")
    blob.write_bytes(b"replacement vocabulary")
    with pytest.raises(ValueError, match="changed across resume"):
        store("/models/tokenizer-a").load()
