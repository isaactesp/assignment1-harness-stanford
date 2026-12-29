"""The Cardinal toolset (Problem cardinal): which tools a session has.

``cardinal_tools`` builds the ten tools of ``cs329z_hw1/cardinal.py`` for one
session. ``session_tools`` applies the rule for an explicit list: exactly
those tools, plus ask_user when there is a user, plus remember and recall
when there is a memory directory.

Building the tools only creates closures. Nothing is read from disk until a
tool is called.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.tools import docs, emails, memory, terminal
from cs329z_hw1.types import AgentConfig, LMCallable, ToolSpec

ASK_USER_DESCRIPTION = (
    "Ask the user one short question and get their answer. Use it when the answer depends "
    "on a detail that only the user knows (which place, product or document they mean) and "
    "that neither the conversation nor the memory gives: ask before you pick one. Do not "
    "ask for what the other tools can find."
)


def cardinal_tools(config: AgentConfig, aux_lm: LMCallable) -> list[ToolSpec]:
    """The ten Cardinal tools, in the order of ``CARDINAL_TOOLS``."""
    remember, recall = memory.memory_tools(config.memory_dir)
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
        "run_terminal": (terminal.RUN_TERMINAL_DESCRIPTION, terminal.run_terminal_tool(config)),
        "remember": (memory.REMEMBER_DESCRIPTION, remember),
        "recall": (memory.RECALL_DESCRIPTION, recall),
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
