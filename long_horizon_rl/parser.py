import difflib
import json
import re


def function_schema(schema):
    return schema if "name" in schema else schema.get("function", schema)


def template_tools(schemas):
    if not schemas:
        return None
    return [
        {"type": "function", "function": function_schema(schema)} for schema in schemas
    ]


def parse_action(text, schemas=None, *, legacy=False):
    """Parse JSON tool calls and Qwen XML calls; ignore the reasoning prefix."""
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    match = re.search(r"<tool_call>(.*?)</tool_call>", text, re.S)
    if match:
        text = match.group(1).strip()
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    xml = re.fullmatch(r"<function=([^>]+)>(.*?)</function>", text, re.S)
    if xml:
        args = dict(
            re.findall(r"<parameter=([^>]+)>(.*?)</parameter>", xml.group(2), re.S)
        )
        action = {"tool": xml.group(1), "arguments": args}
    else:
        action = json.loads(text)
        if not isinstance(action, dict):
            raise ValueError("tool call must be an object")
        if "name" in action:
            action = {"tool": action["name"], "arguments": action.get("arguments", {})}
        if isinstance(action.get("arguments"), str):
            action["arguments"] = json.loads(action["arguments"])
    if not isinstance(action.get("tool"), str):
        raise ValueError("tool name required")
    args = action.get("arguments", {})
    if (schemas or not legacy) and not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    properties = {}
    if schemas:
        definitions = [function_schema(schema) for schema in schemas]
        names = [definition["name"] for definition in definitions]
        name = action["tool"]
        if name not in names:
            normalize = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
            matches = [n for n in names if normalize(n) == normalize(name)]
            if len(matches) != 1:
                matches = difflib.get_close_matches(name, names, n=1, cutoff=0.85)
            if not matches:
                raise ValueError("unknown tool name")
            action["tool"] = matches[0]
        if (
            not legacy
            and action["tool"] in ("memory_read", "memory_write")
            and "arguments" not in action
        ):
            args = action
        schema = definitions[names.index(action["tool"])].get("parameters", {})
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in args:
                raise ValueError(f"missing argument {key}")
    if xml:
        for key, value in action["arguments"].items():
            kind = None if legacy else properties.get(key, {}).get("type")
            if kind == "string":
                continue
            try:
                parsed = json.loads(value)
            except ValueError:
                parsed = value.strip()
            if (kind == "integer" and type(parsed) is not int) or (
                kind == "boolean" and type(parsed) is not bool
            ):
                raise ValueError(f"argument {key} must be {kind}")
            action["arguments"][key] = parsed
    return action


def parse_actions(text, schemas=None, *, legacy=False):
    """Parse every native call in order, validating the whole batch before execution."""
    visible = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
    calls = re.findall(r"<tool_call>(.*?)</tool_call>", visible, re.S)
    if not calls:
        return [parse_action(visible, schemas, legacy=legacy)]
    if visible.count("<tool_call>") != len(calls) or visible.count(
        "</tool_call>"
    ) != len(calls):
        raise ValueError("incomplete tool call batch")
    return [parse_action(call, schemas, legacy=legacy) for call in calls]
