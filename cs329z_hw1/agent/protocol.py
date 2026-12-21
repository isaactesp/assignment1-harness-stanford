"""Tool-call protocol (Problem tool_protocol).

The model has no native tool calling, so a call is written as text. A reply
holds at most one call, at the end, in this format:

    Optional text for the user.

    <tool_call>
    {"name": "add", "args": {"a": 17, "b": 25}}
    </tool_call>

The payload is one JSON object, so argument types survive (1, 1.0, true and
"1" stay different) and any string can be an argument. The parser finds the
opening tag and decodes the JSON right after it with ``raw_decode``: the JSON
decoder, not a regex, decides where the call ends, so braces, quotes or tags
inside a string argument can never end it early. A reply cut off inside the
JSON fails to decode and becomes an error, never a different call.

``format_tool_call`` also writes every "<" in the payload as the JSON escape
\\u003c, so a call it writes contains the opening tag exactly once even when an
argument quotes another formatted call.
"""

from __future__ import annotations

import json
import re
from typing import Any

from cs329z_hw1.types import ParsedResponse, ToolCall

OPEN = "<tool_call>"
CLOSE = "</tool_call>"

_DECODER = json.JSONDecoder()
# The keys a model may use for the arguments, in order of preference.
_ARG_KEYS = ("args", "arguments", "parameters", "input")
_FENCE_BEFORE = re.compile(r"```[A-Za-z]*\s*$")
_FENCE_AFTER = re.compile(r"^\s*```")


# ------------------------------------------------------------- render ----


def render_tools(schemas: list[dict]) -> str:
    """The prompt text that lists the tools and explains how to call them."""
    blocks = [_render_one(schema) for schema in schemas]
    example = _example_call(schemas)
    return (
        "# Tools\n\n"
        "You can call the tools below. Each tool lists its parameters with their JSON "
        "types; parameters marked required must always be given.\n\n"
        + "\n\n".join(blocks)
        + "\n\n# How to call a tool\n\n"
        "To call a tool, end your reply with exactly one block in this format:\n\n"
        f"{OPEN}\n"
        '{"name": "<tool name>", "args": {<parameter name>: <value>, ...}}\n'
        f"{CLOSE}\n\n"
        "For example:\n\n"
        f"{example}\n\n"
        "Rules:\n"
        f"- The text between {OPEN} and {CLOSE} is one JSON object with exactly two keys: "
        '"name" (the tool name, exactly as listed) and "args" (an object with the '
        "parameters). Use {} as args when the tool takes no parameters.\n"
        "- Write valid JSON: double quotes around keys and strings, numbers and "
        "true/false/null without quotes, and escape quotes, backslashes and newlines "
        "inside strings (\\\", \\\\, \\n).\n"
        "- Give every required parameter, use only the listed parameter names, and use "
        "the listed type (a number is 3 or 2.5, not \"3\"). For a parameter with a fixed "
        "set of values, use one of those values exactly.\n"
        "- At most ONE tool call per reply. You may write a short sentence before it, but "
        "nothing after it. Then stop and wait: the tool result comes in the next message.\n"
        f"- Do not put the {OPEN} block inside a code fence.\n"
        "- When you need no tool, reply with plain text only. That reply is your final "
        "answer to the user."
    )


def _render_one(schema: dict) -> str:
    name = schema.get("name", "")
    description = (schema.get("description") or "").strip()
    params = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else {}
    properties = params.get("properties") or {}
    required = set(params.get("required") or [])
    lines = [f"## {name}"]
    if description:
        lines.append(description)
    if not properties:
        lines.append("Parameters: none (call it with args {}).")
        return "\n".join(lines)
    lines.append("Parameters:")
    for pname, pschema in properties.items():
        lines.append(f"- {pname} ({_describe_type(pschema)}, "
                     f"{'required' if pname in required else 'optional'})"
                     + _describe_rest(pschema))
    return "\n".join(lines)


def _describe_type(pschema: Any) -> str:
    if not isinstance(pschema, dict):
        return "any"
    if "enum" in pschema:
        return "one of " + ", ".join(json.dumps(v, ensure_ascii=False) for v in pschema["enum"])
    ptype = pschema.get("type", "any")
    if isinstance(ptype, list):
        ptype = " or ".join(str(t) for t in ptype)
    if ptype == "array" and isinstance(pschema.get("items"), dict):
        ptype = f"array of {_describe_type(pschema['items'])}"
    return str(ptype)


def _describe_rest(pschema: Any) -> str:
    """Description, bounds and, for nested objects, the sub-schema."""
    if not isinstance(pschema, dict):
        return ""
    parts = []
    if pschema.get("description"):
        parts.append(str(pschema["description"]).strip())
    bounds = [f"{key} {pschema[key]}" for key in ("minimum", "maximum", "minLength", "maxLength")
              if key in pschema]
    if bounds:
        parts.append("(" + ", ".join(bounds) + ")")
    if pschema.get("type") == "object" and pschema.get("properties"):
        parts.append("Schema: " + json.dumps(pschema, ensure_ascii=False))
    return (": " + " ".join(parts)) if parts else ""


def _example_call(schemas: list[dict]) -> str:
    """A call to the first tool with placeholder values of the right types."""
    if not schemas:
        return format_tool_call("", ToolCall("tool_name", {}))
    schema = schemas[0]
    params = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else {}
    properties = params.get("properties") or {}
    required = params.get("required") or list(properties)
    args = {p: _placeholder(properties.get(p)) for p in required if p in properties}
    return format_tool_call("", ToolCall(str(schema.get("name", "tool_name")), args))


def _placeholder(pschema: Any) -> Any:
    if not isinstance(pschema, dict):
        return "..."
    if pschema.get("enum"):
        return pschema["enum"][0]
    return {"integer": 1, "number": 1, "boolean": True, "array": [], "object": {}}.get(
        pschema.get("type"), "..."
    )


# ------------------------------------------------------------- format ----


def format_tool_call(text: str, call: ToolCall) -> str:
    """An assistant reply with ``text`` followed by ``call``. Does not modify
    ``call``."""
    payload = json.dumps({"name": call.name, "args": call.args}, ensure_ascii=False)
    # "<" only occurs inside JSON strings, where \u003c decodes to the same text.
    payload = payload.replace("<", "\\u003c")
    block = f"{OPEN}\n{payload}\n{CLOSE}"
    text = (text or "").strip()
    return f"{text}\n\n{block}" if text else block


# -------------------------------------------------------------- parse ----


def parse_response(reply: str) -> ParsedResponse:
    """Parse one model reply. Never raises."""
    if not isinstance(reply, str):
        reply = "" if reply is None else str(reply)
    try:
        return _parse(reply)
    except Exception as exc:  # e.g. RecursionError on absurdly nested JSON
        return ParsedResponse(
            text=reply.strip(),
            error=f"Could not read the tool call: {type(exc).__name__}. {_HOW}",
        )


_HOW = (
    f'Write exactly one call as {OPEN}{{"name": "<tool>", "args": {{...}}}}{CLOSE} '
    "with valid JSON, or reply with plain text only."
)


def _parse(reply: str) -> ParsedResponse:
    spans: list[tuple[int, int, Any]] = []  # (start, end, decoded payload)
    pos = 0
    while True:
        start = reply.find(OPEN, pos)
        if start < 0:
            break
        at = _skip_space(reply, start + len(OPEN))
        try:
            payload, end = _DECODER.raw_decode(reply, at)
        except json.JSONDecodeError as exc:
            return ParsedResponse(
                text=reply[:start].strip(),
                error=(
                    "The tool call is not valid JSON or was cut off "
                    f"({exc.msg} at character {exc.pos - at} of the call). {_HOW}"
                ),
            )
        end = _skip_close(reply, end)
        spans.append((start, end, payload))
        pos = end

    if not spans:
        fallback = _bare_json_call(reply)
        if fallback is not None:
            return fallback
        if _ends_with_partial_open(reply):
            return ParsedResponse(
                text=reply.strip(),
                error=f"The reply was cut off at the start of a tool call. {_HOW}",
            )
        return ParsedResponse(text=reply.strip())

    text = _remove_spans(reply, spans)
    if len(spans) > 1:
        return ParsedResponse(
            text=text,
            error=(
                f"The reply contains {len(spans)} tool calls; only one call per reply is "
                "allowed. None of them was run. Make one call, wait for its result, then "
                "make the next."
            ),
        )
    call, problem = _to_call(spans[0][2])
    if problem:
        return ParsedResponse(text=text, error=f"{problem} {_HOW}")
    return ParsedResponse(text=text, tool_call=call)


def _skip_space(s: str, i: int) -> int:
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _skip_close(reply: str, end: int) -> int:
    """Index just after the closing tag. A missing tag is tolerated, and so is
    a closing tag cut off at the end of the reply."""
    after = _skip_space(reply, end)
    if reply.startswith(CLOSE, after):
        return after + len(CLOSE)
    if after < len(reply) and CLOSE.startswith(reply[after:]):
        return len(reply)
    return end


def _ends_with_partial_open(reply: str) -> bool:
    tail = reply.rstrip()
    return any(tail.endswith(OPEN[:n]) for n in range(2, len(OPEN)))


def _remove_spans(reply: str, spans: list[tuple[int, int, Any]]) -> str:
    pieces, pos = [], 0
    for start, end, _ in spans:
        before, after = reply[pos:start], reply[end:]
        # A call wrapped in a code fence: drop the fence lines too.
        fence_before, fence_after = _FENCE_BEFORE.search(before), _FENCE_AFTER.match(after)
        if fence_before and fence_after:
            before = before[: fence_before.start()]
            end += fence_after.end()
        pieces.append(before)
        pos = end
    pieces.append(reply[pos:])
    return "".join(pieces).strip()


def _to_call(payload: Any) -> tuple[ToolCall | None, str | None]:
    """Turn the decoded JSON into a ToolCall, or say what is wrong with it."""
    if not isinstance(payload, dict):
        return None, "The tool call must be a JSON object with keys \"name\" and \"args\"."
    name = payload.get("name", payload.get("tool"))
    if not isinstance(name, str) or not name.strip():
        return None, 'The tool call has no "name" (a non-empty string).'
    args: Any = {}
    for key in _ARG_KEYS:
        if key in payload:
            args = payload[key]
            break
    if isinstance(args, str):  # some models encode the arguments as a JSON string
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            pass
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None, f'The "args" of the call to {name!r} must be a JSON object.'
    return ToolCall(name=name.strip(), args=args), None


def _bare_json_call(reply: str) -> ParsedResponse | None:
    """A reply that is nothing but a JSON call object (maybe in a code fence),
    written without the tags. Anything else is not treated as a call."""
    body = reply.strip()
    fenced = re.fullmatch(r"```[A-Za-z]*\s*(.*?)\s*```", body, re.DOTALL)
    if fenced:
        body = fenced.group(1)
    if not body.startswith("{") or '"name"' not in body:
        return None
    try:
        payload, end = _DECODER.raw_decode(body)
    except (json.JSONDecodeError, RecursionError):
        return None
    if body[end:].strip() or not isinstance(payload, dict) or not (
        set(payload) & set(_ARG_KEYS)
    ):
        return None
    call, problem = _to_call(payload)
    if problem:
        return None
    return ParsedResponse(text="", tool_call=call)
