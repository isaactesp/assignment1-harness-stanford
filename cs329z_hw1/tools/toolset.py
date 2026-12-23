"""The Cardinal toolset (Problem cardinal): which tools a session has.

``cardinal_tools`` builds the ten tools of ``cs329z_hw1/cardinal.py`` for one
session. ``session_tools`` applies the rule for an explicit list: exactly
those tools, plus ask_user when there is a user, plus remember and recall
when there is a memory directory.

Building the tools only creates closures. Nothing is read from disk until a
tool is called.

run_terminal (Problem terminal) and remember / recall (Problem memory) are
offered but not implemented: calling them gives a tool_error. In particular
no command can run before approval and the deny rules exist.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.tools import docs, emails
from cs329z_hw1.types import AgentConfig, LMCallable, ToolSpec

RUN_TERMINAL_DESCRIPTION = (
    "Run one shell command in the workspace, which holds emails.jsonl (the email "
    "archive, one JSON object per line) and docs/ (the company documents). Use it to "
    "count, filter or compute over many emails, or to work with files. Keep the output "
    "short."
)

REMEMBER_DESCRIPTION = (
    "Store one fact for future conversations: something lasting about the user or their "
    "preferences. Write a complete sentence that makes sense on its own."
)

RECALL_DESCRIPTION = (
    "Search the facts stored in earlier conversations. Use it when a request depends on "
    "who the user is, their preferences, or something they said before."
)

ASK_USER_DESCRIPTION = (
    "Ask the user one short question and get their answer. Use it only when the request "
    "is ambiguous or lacks something you cannot find with the other tools."
)


def cardinal_tools(config: AgentConfig, aux_lm: LMCallable) -> list[ToolSpec]:
    """The ten Cardinal tools, in the order of ``CARDINAL_TOOLS``."""
    implementations: dict[str, tuple[str, Callable[..., Any]]] = {
        "search_emails": (emails.SEARCH_EMAILS_DESCRIPTION, emails.search_emails_tool),
        "read_email": (emails.READ_EMAIL_DESCRIPTION, emails.read_email_tool),
        "email_qa": (
            emails.EMAIL_QA_DESCRIPTION,
            lambda question: emails.email_qa_tool(question, aux_lm),
        ),
        "daily_digest": (
            emails.DAILY_DIGEST_DESCRIPTION,
            lambda date: emails.daily_digest_tool(date, aux_lm),
        ),
        "search_docs": (docs.SEARCH_DOCS_DESCRIPTION, docs.search_docs_tool),
        "read_doc": (docs.READ_DOC_DESCRIPTION, docs.read_doc_tool),
        "run_terminal": (RUN_TERMINAL_DESCRIPTION, _not_implemented("run_terminal")),
        "remember": (REMEMBER_DESCRIPTION, _not_implemented("remember")),
        "recall": (RECALL_DESCRIPTION, _not_implemented("recall")),
        "ask_user": (ASK_USER_DESCRIPTION, _ask_user(config.user)),
    }
    return [cardinal_spec(name, *implementations[name]) for name in CARDINAL_TOOLS]


def session_tools(
    tools: Optional[list[ToolSpec]], config: AgentConfig, aux_lm: LMCallable
) -> list[ToolSpec]:
    """The tools of a session created with ``tools`` (None: the full toolset)."""
    cardinal = cardinal_tools(config, aux_lm)
    if tools is None:
        return cardinal
    extra: set[str] = set()
    if config.user is not None:
        extra.add("ask_user")
    if config.memory_dir is not None:
        extra.update(("remember", "recall"))
    listed = {spec.name for spec in tools}
    return list(tools) + [spec for spec in cardinal if spec.name in extra - listed]


def _ask_user(user: Any) -> Callable[..., str]:
    def ask_user(question: str) -> str:
        if user is None:
            raise RuntimeError(
                "no user is available to answer. Go on with the most reasonable "
                "interpretation and state it in your final answer."
            )
        return user.ask(question)

    return ask_user


def _not_implemented(name: str) -> Callable[..., str]:
    def tool(**_args: Any) -> str:
        raise NotImplementedError(f"{name} is not available yet. Do not call it again; use another tool.")

    return tool
