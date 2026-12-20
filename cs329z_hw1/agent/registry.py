"""Tool registry (Problem tool_registry).

The registry holds the tools in registration order. ``schemas()`` is all the
model sees of a tool. ``validate`` checks a call against the tool's JSON
Schema without running it; ``execute`` validates, then runs the function and
turns every outcome into a ToolResult, so it never raises.

Error contents are written for the model: they say what was wrong and what
the tool expects, so the next reply can correct the call.
"""

from __future__ import annotations

import copy
from typing import Any, Optional

from jsonschema import Draft202012Validator

from cs329z_hw1.types import ToolResult, ToolSpec

# At most this many schema violations are listed in one invalid_args result.
MAX_REPORTED_ERRORS = 5


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec] | None = None):
        self._tools: dict[str, ToolSpec] = {}  # dicts keep insertion order
        self._validators: dict[str, Draft202012Validator] = {}
        for spec in tools or []:
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        """Add one tool. Its schema is checked once, here, so a broken schema
        fails at startup instead of on the model's first call."""
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        Draft202012Validator.check_schema(spec.parameters)
        self._tools[spec.name] = spec
        self._validators[spec.name] = Draft202012Validator(spec.parameters)

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name) if isinstance(name, str) else None

    def schemas(self) -> list[dict]:
        """One dict per tool, in registration order. Copies, so a caller that
        edits them cannot change the registry."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": copy.deepcopy(spec.parameters),
            }
            for spec in self._tools.values()
        ]

    def validate(self, name: str, args: Any) -> Optional[ToolResult]:
        """The unknown_tool or invalid_args result ``execute`` would return,
        or None if the call can run. Never calls the tool, never raises."""
        try:
            spec = self.get(name)
            if spec is None:
                available = ", ".join(self._tools) or "(none)"
                return ToolResult(
                    "unknown_tool",
                    f"Unknown tool {name!r}. Available tools: {available}.",
                )
            errors = sorted(
                self._validators[name].iter_errors(args),
                key=lambda e: (list(e.absolute_path), e.message),
            )
            if errors:
                lines = [_describe(e) for e in errors[:MAX_REPORTED_ERRORS]]
                if len(errors) > MAX_REPORTED_ERRORS:
                    lines.append(f"... and {len(errors) - MAX_REPORTED_ERRORS} more")
                return ToolResult(
                    "invalid_args",
                    f"Invalid arguments for tool {name!r}:\n"
                    + "\n".join(f"- {line}" for line in lines)
                    + f"\nExpected parameters: {_signature(spec)}",
                )
            return None
        except Exception as exc:  # a validator bug must not crash the agent
            return ToolResult(
                "invalid_args",
                f"Could not validate the arguments for tool {name!r}: {type(exc).__name__}: {exc}",
            )

    def execute(self, name: str, args: Any) -> ToolResult:
        """Validate, then run ``fn(**args)`` once. Never raises."""
        rejected = self.validate(name, args)
        if rejected is not None:
            return rejected
        spec = self._tools[name]
        try:
            value = spec.fn(**dict(args))
        except Exception as exc:
            return ToolResult(
                "tool_error",
                f"Tool {name!r} raised {type(exc).__name__}: {exc}",
            )
        try:
            return ToolResult("ok", str(value))
        except Exception as exc:  # a return value whose __str__ raises
            return ToolResult(
                "tool_error",
                f"Tool {name!r} returned a value that could not be converted to text: "
                f"{type(exc).__name__}: {exc}",
            )


def _describe(error) -> str:
    """One schema violation, located by its argument path."""
    path = ".".join(str(part) for part in error.absolute_path)
    return f"{path}: {error.message}" if path else error.message


def _signature(spec: ToolSpec) -> str:
    """A short reminder of the parameters, e.g. "a: number (required), b: number"."""
    params = spec.parameters if isinstance(spec.parameters, dict) else {}
    properties = params.get("properties") or {}
    required = set(params.get("required") or [])
    if not properties:
        return "none (call it with an empty object {})"
    parts = []
    for pname, pschema in properties.items():
        ptype = pschema.get("type", "any") if isinstance(pschema, dict) else "any"
        if isinstance(pschema, dict) and "enum" in pschema:
            ptype = "one of " + ", ".join(repr(v) for v in pschema["enum"])
        parts.append(f"{pname}: {ptype}" + (" (required)" if pname in required else ""))
    return ", ".join(parts)


def build_registry(tools: list[ToolSpec]) -> ToolRegistry:
    return ToolRegistry(tools)
