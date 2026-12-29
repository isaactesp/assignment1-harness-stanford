"""Agent loop (Problem agent_loop).

One ``AgentSession`` holds one conversation. ``send`` appends the user
message and runs the loop: call the model, parse the reply, and either stop
(a final answer) or run the tool call and feed its result back. The control
flow, the budgets and the error handling all live here, in code; the model
only writes replies.

Two records are kept side by side:

* ``transcript``: the append-only event log the tests read. Events are
  never changed or removed.
* ``_messages``: the conversation as the model sees it (without the system
  prompt). Tool results and error messages go back to the model as user
  messages, because the model only knows the roles system, user and
  assistant. Each tool result or error message holds the exact ``content``
  of its transcript event; output from outside is put between markers (see
  untrusted.py). When the list outgrows ``config.context_budget``,
  its oldest messages are replaced by ``_summary`` (see compaction.py).

Before each model call the loop checks, in order: the turn budget
(``config.max_turns`` model calls per send), then the token budget (the sum
over this send's calls of ``count_message_tokens(messages) +
count_tokens(reply)``). A reply is malformed when it cannot be parsed, is
empty, was cut off at max_tokens, or names an unknown tool or invalid
arguments; three malformed replies in a row end the send.

Right before each model call the loop also asks ``config.user`` once for a
steering message, which joins the conversation as a user message. A valid
call goes through ``_refuse`` before it runs: first the deny rules, then, in
confirm mode, the user's approval.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Optional

from cs329z_hw1.agent.compaction import ERROR_HEADER, Compactor, result_header
from cs329z_hw1.agent.protocol import parse_response, render_tools
from cs329z_hw1.agent.registry import ToolRegistry
from cs329z_hw1.agent.untrusted import SECURITY_INTRO, is_untrusted, markers
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.tools.memory import MEMORY_INTRO
from cs329z_hw1.tools.toolset import session_tools
from cs329z_hw1.types import AgentConfig, AgentResult, LMCallable, ToolCall, ToolResult, ToolSpec

# Consecutive malformed replies that end a send.
MAX_MALFORMED = 3
# Statuses of a registry result that make the reply malformed.
MALFORMED_STATUSES = ("unknown_tool", "invalid_args")
MODES = ("confirm", "auto")
# Tools that never need approval, whatever their ``read_only`` flag says.
NEVER_ASK = ("ask_user", "remember", "recall")

SYSTEM_INTRO = (
    "You are Cardinal, an assistant that helps one employee with their email, the "
    "company documents and a terminal workspace. Work step by step: call a tool when "
    "you need information or need to act, read its result, then decide the next step. "
    "When you have what the user asked for, reply with a short, direct answer in plain "
    "text and no tool call. Answer every part of the question, with the exact figures, "
    "names and dates. State only facts that a tool result or the user gave you: look a "
    "fact up even if you think you know it, and say so if you did not find it. Never say "
    "that something was done unless a tool result shows it. If a request can mean "
    "several things with different answers, do not pick one silently: find out which one "
    "is meant, or give the answer for each case and say which is which."
)

# Added to the system prompt when the session has a user.
USER_INTRO = (
    "The user may send another message while you work. It corrects or adds to the "
    "request: where the two differ, follow the newer message. The user may also refuse "
    "a tool call. Then respect the refusal and its reason. If they object only to the "
    "method (for example, no scripts), reach the same goal with a method they accept. If "
    "they object to the action itself, do not look for another way to do it."
)


class AgentSession:
    def __init__(self, lm: LMCallable, tools: list[ToolSpec], config: AgentConfig):
        self.lm = lm
        self.aux_lm = config.aux_lm if config.aux_lm is not None else lm
        self.config = config
        self.mode = config.mode
        # Compiled here, so a broken rule fails at startup and not on a command.
        self._deny_rules = tuple(re.compile(rule) for rule in config.deny_rules)
        self.registry = ToolRegistry(tools)
        intro = [SYSTEM_INTRO, SECURITY_INTRO]
        if config.user is not None:
            intro.append(USER_INTRO)
        if config.memory_dir is not None:
            intro.append(MEMORY_INTRO)
        self.system_prompt = "\n\n".join(intro + [render_tools(self.registry.schemas())])
        self.transcript: list[dict] = []
        self._messages: list[dict] = []
        self._summary = ""  # of the messages that were compacted away
        # The messages compaction must keep: the user message being worked on,
        # then the newest steering message, if there is one.
        self._pinned: list[dict] = []
        self._compactor = Compactor(self.aux_lm, config.context_budget, self.system_prompt)

    # ---------------------------------------------------------- public ---

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode

    def send(self, user_message: str) -> AgentResult:
        self._pinned = [self._add_user(user_message, self._compactor.fit_user(user_message))]
        turns = 0
        spent = 0
        malformed = 0
        while True:
            if turns >= self.config.max_turns:
                return self._result(
                    "max_turns",
                    f"I stopped before finishing: I reached the limit of "
                    f"{self.config.max_turns} model calls for this request.",
                )
            if spent >= self.config.token_budget:
                return self._result(
                    "token_budget",
                    f"I stopped before finishing: this request used {spent} tokens, "
                    f"which reaches its budget of {self.config.token_budget}.",
                )

            self._poll_steering()
            messages = self._context()
            turns += 1
            try:
                reply = self.lm(messages)
            except OutputTruncated as exc:
                # A reply cut off at max_tokens is malformed: say so and go on.
                partial = exc.text or ""
                spent += count_message_tokens(messages) + count_tokens(partial)
                self._add_assistant(partial)
                self._add_error(
                    "Your previous reply was cut off because it was too long, so it "
                    "could not be used. Reply again, shorter: one short sentence, then "
                    "the tool call, or a short final answer."
                )
                malformed += 1
                if malformed >= MAX_MALFORMED:
                    return self._malformed_stop()
                continue
            if not isinstance(reply, str):
                reply = "" if reply is None else str(reply)
            spent += count_message_tokens(messages) + count_tokens(reply)
            self._add_assistant(reply)

            parsed = parse_response(reply)
            if parsed.error is None and parsed.tool_call is None:
                answer = parsed.text or reply.strip()
                if answer:
                    return self._result("done", answer)
                parsed.error = (
                    "Your previous reply was empty. Either call a tool or write your "
                    "final answer as plain text."
                )
            if parsed.error is not None:
                self._add_error(parsed.error)
                malformed += 1
                if malformed >= MAX_MALFORMED:
                    return self._malformed_stop()
                continue

            result = self._run_tool(parsed.tool_call)
            if result.status in MALFORMED_STATUSES:
                malformed += 1
                if malformed >= MAX_MALFORMED:
                    return self._malformed_stop()
            else:
                malformed = 0

    # ----------------------------------------------------------- tools ---

    def _run_tool(self, call: ToolCall) -> ToolResult:
        """Run one parsed call and record it: a "tool_call" event, then a
        "tool_result" event whose content is exactly what the model is shown."""
        self.transcript.append({"type": "tool_call", "name": call.name, "args": copy.deepcopy(call.args)})
        result = self.registry.validate(call.name, call.args)
        if result is None:
            result = self._refuse(call)
        if result is None:
            result = self.registry.execute(call.name, call.args)
        content = result.content if result.content.strip() else "(the tool returned no output)"
        header = result_header(call.name, result.status)
        before, after = "", ""
        if is_untrusted(call.name, result):
            before, after = markers(content)
        content = self._compactor.fit_result(content, header + before, after)
        if before:
            before, after = markers(content)  # the id is that of the text shown
        self.transcript.append(
            {"type": "tool_result", "name": call.name, "status": result.status, "content": content}
        )
        self._messages.append({"role": "user", "content": header + before + content + after})
        return ToolResult(result.status, content)

    def _refuse(self, call: ToolCall) -> Optional[ToolResult]:
        """The "denied" result of a valid call that must not run, or None if it
        may. The deny rules hold in both modes and come first, so the user is
        never asked about a command that a rule forbids."""
        if call.name == "run_terminal":
            denied = self._check_rules(str(call.args.get("cmd", "")))
            if denied is not None:
                return denied
        if self.mode == "confirm" and self._needs_approval(call.name):
            return self._ask_approval(call)
        return None

    def _check_rules(self, cmd: str) -> Optional[ToolResult]:
        for rule in self._deny_rules:
            if rule.search(cmd):
                return ToolResult(
                    "denied",
                    f"Command not executed: it matches the deny rule {rule.pattern!r}. Do not "
                    "try to get around the rule. Go on without this command, or tell the "
                    "user that it is not allowed.",
                )
        return None

    def _needs_approval(self, name: str) -> bool:
        return name not in NEVER_ASK and not self.registry.get(name).read_only

    def _ask_approval(self, call: ToolCall) -> Optional[ToolResult]:
        """Ask the user about one call. None if they approve it."""
        if self.config.user is None:
            return ToolResult(
                "denied",
                "Not executed: this call needs the user's approval, and no user is available "
                "to give it. Go on without it, or say in your final answer what is missing.",
            )
        # The user gets a copy, so the call that runs is the one that was shown.
        decision = self.config.user.approve(ToolCall(call.name, copy.deepcopy(call.args)))
        if decision.approved:
            return None
        reason = (decision.reason or "").strip() or "(none given)"
        return ToolResult(
            "denied",
            f"Not executed: the user did not approve this call. Their reason: {reason}\n"
            "Do not repeat the same call. Go on in a way that respects the reason, or tell "
            "the user what you could not do.",
        )

    # ----------------------------------------------------- bookkeeping ---

    def _poll_steering(self) -> None:
        """Add the message the user sent while the agent was working, if any.
        Called exactly once before every model call."""
        if self.config.user is None:
            return
        message = self.config.user.pending_message()
        if message is not None:
            request = self._pinned[0]
            shown = self._compactor.fit_steering(message, request)
            self._pinned = [request, self._add_user(message, shown)]

    def _context(self) -> list[dict]:
        """The messages for the next model call: the system prompt, the summary
        of what was compacted away, then the rest of the conversation. Compacts
        first if they would not fit in the context budget."""
        if not self._compactor.fits(self._messages, self._summary):
            old, self._messages = self._compactor.split(self._messages, self._pinned)
            self._summary = self._compactor.summarize(self._summary, old)
            self.transcript.append({"type": "compaction", "messages": len(old), "content": self._summary})
        head = [{"role": "system", "content": self.system_prompt}]
        if self._summary:
            head.append(self._compactor.summary_message(self._summary))
        return head + [dict(m) for m in self._messages]

    def _add_user(self, content: str, shown: str) -> dict:
        """Record a user message and return the message the model will see,
        which holds ``shown`` (``content``, cut if it is too long)."""
        self.transcript.append({"type": "user", "content": content})
        message = {"role": "user", "content": shown}
        self._messages.append(message)
        return message

    def _add_assistant(self, reply: str) -> None:
        self.transcript.append({"type": "assistant", "content": reply})
        if reply.strip():  # an empty assistant message tells the model nothing
            self._messages.append({"role": "assistant", "content": reply})

    def _add_error(self, message: str) -> None:
        message = self._compactor.fit_result(message, ERROR_HEADER)
        self.transcript.append({"type": "error", "content": message})
        self._messages.append({"role": "user", "content": ERROR_HEADER + message})

    def _malformed_stop(self) -> AgentResult:
        return self._result(
            "malformed",
            f"I stopped: my last {MAX_MALFORMED} replies could not be used (a malformed "
            "tool call, an unknown tool or invalid arguments). Please try again, perhaps "
            "rephrasing the request.",
        )

    def _result(self, status: str, text: str) -> AgentResult:
        return AgentResult(text=text, status=status, transcript=copy.deepcopy(self.transcript))


def create_session(lm: LMCallable, tools: Optional[list[ToolSpec]], config: AgentConfig) -> Any:
    """``tools=None`` gives the full Cardinal toolset (see tools/toolset.py)."""
    aux_lm = config.aux_lm if config.aux_lm is not None else lm
    return AgentSession(lm, session_tools(tools, config, aux_lm), config)
