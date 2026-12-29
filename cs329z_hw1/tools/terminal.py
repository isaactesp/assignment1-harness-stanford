"""The run_terminal tool (Problem terminal).

The course sandbox runs the command; this module turns its TerminalResult
into text for the model. The registry gives status "ok" to a tool that
returns and "tool_error" to one that raises, so a command that did not exit
with code 0 is raised as ``CommandFailed``, with the same report as message.

Output is cut before it enters the context. The start and the end of a
stream are kept, because the start shows the format and the end usually
holds the total or the error.
"""

from __future__ import annotations

from typing import Callable

from cs329z_hw1 import sandbox
from cs329z_hw1.tokens import CHARS_PER_TOKEN
from cs329z_hw1.types import AgentConfig

RUN_TERMINAL_DESCRIPTION = (
    "Run one shell command in the workspace, which holds emails.jsonl (the email "
    "archive, one JSON object per line with the keys id, thread_id, reply_to, from, to, "
    "date, subject, body) and docs/ (the company documents). Use it to count, filter or "
    "compute over many emails, or to work with files. A line of emails.jsonl looks like "
    '{"id": "em-00001", ..., "from": "a@b.com", "to": [...], "date": "2001-06-01T00:03:01Z", '
    '"subject": "...", "body": "..."}, with one space after each colon, so grep can match a '
    "field: grep -c '\"date\": \"2001-06-01' emails.jsonl. Only common text tools (grep, sed, "
    "awk, sort, uniq, wc, head, ...; jq may not be installed) and python3 -c '...' are "
    "allowed; $(...), backticks and here-documents are not. Prefer the simplest command "
    "that does the job. Long output is cut in the middle, so print only what you need, and "
    "let a command count (grep -c, wc -l) or pick a line (sed -n '7p'): never count or "
    "look up lines in the printed output yourself."
)

# One result may take this share of the context budget, up to MAX_RESULT_TOKENS.
CONTEXT_SHARE = 8
MAX_RESULT_TOKENS = 2_000
MIN_RESULT_TOKENS = 100
CUT_HINT = "To see them, run a command that prints less, for example with grep, head or sed -n"
# A cut moves to a line break if there is one within this many characters.
SNAP_CHARS = 200


class CommandFailed(Exception):
    """The command was rejected, timed out, or exited with a non-zero code."""


def run_terminal_tool(config: AgentConfig) -> Callable[..., str]:
    """The tool function for one session."""
    tokens = max(MIN_RESULT_TOKENS, min(MAX_RESULT_TOKENS, config.context_budget // CONTEXT_SHARE))
    max_chars = tokens * CHARS_PER_TOKEN

    def run_terminal(cmd: str) -> str:
        result = sandbox.run_terminal(cmd, workspace=config.workspace, timeout=config.terminal_timeout)
        report = format_result(result, max_chars)
        if result.exit_code != 0:  # None when it was rejected or timed out
            raise CommandFailed(report)
        return report

    return run_terminal


def format_result(result: sandbox.TerminalResult, max_chars: int) -> str:
    """The outcome first, then each stream that is not empty, with at most
    about ``max_chars`` characters of output in total."""
    if result.rejected:
        return result.reason
    stdout, stderr = result.stdout.rstrip(), result.stderr.rstrip()
    # stderr may take a quarter, or more if stdout leaves room.
    err_chars = max(max_chars // 4, max_chars - len(stdout))
    out_chars = max_chars - min(len(stderr), err_chars)

    parts = [result.reason if result.timed_out else f"exit code: {result.exit_code}"]
    if stdout:
        parts.append(f"stdout:\n{clip(stdout, out_chars)}")
    if stderr:
        parts.append(f"stderr:\n{clip(stderr, err_chars)}")
    if not stdout and not stderr:
        parts.append("(no output)")
    return "\n".join(parts)


def clip(text: str, max_chars: int, hint: str = CUT_HINT) -> str:
    """``text``, or its first two thirds and last third of ``max_chars``
    characters with a note in between: how much is missing, and ``hint``."""
    if len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = len(text) - (max_chars - head)
    # Prefer whole lines: half a number would look like a different number.
    newline = text.rfind("\n", head - SNAP_CHARS, head)
    head = newline if newline > 0 else head
    newline = text.find("\n", tail, tail + SNAP_CHARS)
    tail = newline + 1 if newline >= 0 else tail
    return (
        f"{text[:head]}\n"
        f"[... {tail - head} of {len(text)} characters not shown. {hint} ...]\n"
        f"{text[tail:]}"
    )
