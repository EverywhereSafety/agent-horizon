"""Text-only boundaries for Qwen4 native tool turns."""

import hashlib
import inspect
import json
from pathlib import Path


def _require_native_tokenizer(tokenizer):
    if not callable(getattr(tokenizer, "tokenize_segment", None)):
        raise TypeError(
            "Qwen4 text rollout requires the native Qwen4 tokenizer. "
            "For a trusted checkpoint, set actor_rollout_ref.model.trust_remote_code=true."
        )


def qwen4_tokenizer_identity(tokenizer, tokenizer_path):
    _require_native_tokenizer(tokenizer)
    vocab = Path(tokenizer.vocab_file)
    implementation = Path(inspect.getfile(type(tokenizer)))
    # Snapshot files may be symlinks into the Hub cache. Look for companion
    # assets next to the snapshot vocabulary before following those links.
    assets = {
        "vocabulary": vocab,
        "implementation": implementation,
    }
    for asset in (
        vocab.with_name("tokenizer_config.json"),
        vocab.with_name("special_tokens_map.json"),
        vocab.with_name("added_tokens.json"),
        vocab.with_name("chat_template.jinja"),
        implementation.with_name("encoding_qwen4.py"),
    ):
        if asset.is_file():
            assets[asset.name] = asset
    return {
        "path": str(tokenizer_path),
        "assets": {
            name: hashlib.sha256(asset.read_bytes()).hexdigest()
            for name, asset in assets.items()
        },
        "chat_template": tokenizer.chat_template,
    }


class Qwen4Tokenizer:
    def __init__(self, tokenizer, tool_schemas=None, enable_thinking=False):
        _require_native_tokenizer(tokenizer)
        self.tokenizer = tokenizer
        self.effort = "high" if enable_thinking else "off"
        self.tools = (
            [{"type": "function", "function": schema} for schema in tool_schemas]
            if tool_schemas
            else None
        )
        self.assistant_prefix = self._control("<|im_start|>assistant\n")
        self.assistant_prefix += self._control("<think>")
        if not enable_thinking:
            self.assistant_prefix += self._control("</think>")
        self.end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.last_generated = []

    def initial(self, messages):
        return self.tokenizer.apply_chat_template(
            messages,
            tools=self.tools,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            reasoning_effort=self.effort,
            preserve_thinking=True,
        )

    def _control(self, text):
        return self.tokenizer.tokenize_segment(text, allow_special=True)

    def _text(self, text):
        return self.tokenizer.tokenize_segment(text, allow_special=False)

    def memory(self, memory):
        memory = {
            key: value
            for key, value in memory.items()
            if key not in ("archival", "notes") and not key.startswith("_")
        }
        if not memory:
            return []
        closing_think = "</think>" if self.effort == "high" else ""
        return (
            self._control(closing_think)
            + self._control("<|im_end|>\n")
            + self._control("<|im_start|>system\n")
            + self._text(
                "Operational memory: " + json.dumps(memory, ensure_ascii=False)
            )
            + self._control("<|im_end|>\n")
            + self.assistant_prefix
        )

    def observation(self, text):
        return self.observations([text])

    def observations(self, texts):
        suffix = "\n"
        if not self.last_generated or self.last_generated[-1] != self.end_token:
            suffix = "<|im_end|>\n"
        tokens = self._control(suffix)
        for text in texts:
            tokens.extend(self._control("<|im_start|>tool\n"))
            tokens.extend(self._text(text))
            tokens.extend(self._control("\n<|im_end|>\n"))
        return tokens + self.assistant_prefix
