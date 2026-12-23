"""Email tools: search_emails, read_email, email_qa and daily_digest
(Problem cardinal).

search_emails and read_email are plain code over the BM25 index of Part 1.
email_qa and daily_digest wrap the Part 1 pipelines; their model calls go to
the auxiliary model, never to the agent's own.

The archive is 58 MB, so nothing here reads it at import time or when a
session is created: the index is built the first time a tool needs it, and
every session of the process shares it (it is read-only once built).
"""

from __future__ import annotations

import re
import threading
from datetime import datetime
from typing import Optional

from cs329z_hw1 import data
from cs329z_hw1.pipelines.bm25 import BM25Index
from cs329z_hw1.pipelines.digest import daily_digest
from cs329z_hw1.pipelines.email_qa import answer_question
from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.types import Email, LMCallable

# Most results a search_emails call returns.
MAX_K = 20
# Characters of the body excerpt in a search result, and those kept before its anchor.
SNIPPET_CHARS = 240
SNIPPET_LEAD = 40
# Characters of body and number of recipients read_email shows.
BODY_CHARS = 8000
MAX_RECIPIENTS = 20

_EMAIL_ID = re.compile(r"em-\d+")
_WORD = re.compile(r"[a-z0-9]+")


class EmailIndex:
    """BM25 over the archive, plus lookup by id."""

    def __init__(self, emails: list[Email]):
        self.emails = emails
        self.by_id = {email["id"]: email for email in emails}
        self.bm25 = BM25Index([data.email_text(email) for email in emails])

    def search(self, query: str, k: int) -> list[Email]:
        return [self.emails[i] for i, _score in self.bm25.search(query, k)]


# ------------------------------------------------------ shared instance ---

_shared: Optional[EmailIndex] = None
_lock = threading.Lock()


def shared_index() -> EmailIndex:
    """The index over ``data.load_emails()``, built once on first use."""
    global _shared
    if _shared is None:
        with _lock:
            if _shared is None:
                _shared = EmailIndex(data.load_emails())
    return _shared


# ----------------------------------------------------------- the tools ---

SEARCH_EMAILS_DESCRIPTION = (
    "Search the email archive by keywords (subject and body). Returns up to k emails "
    "(default 5), best match first, each with its id, date, sender, subject and a short "
    "excerpt. Use specific words: names, projects, companies, topics. Use it to find "
    "emails; to see a whole email, call read_email with its id."
)

READ_EMAIL_DESCRIPTION = (
    "Read one email in full by its id (em-NNNNN, as shown by search_emails): sender, "
    "recipients, date, subject, body, and the id of the email it replies to."
)

EMAIL_QA_DESCRIPTION = (
    "Answer one factual question from the email archive (who, what, when, how much). It "
    "searches several times and follows names from one email to another, then returns a "
    "short answer with the ids of the supporting emails. Ask a complete, self-contained "
    "question. Prefer it over searching by hand when the user wants a fact, not a list."
)

DAILY_DIGEST_DESCRIPTION = (
    "Summarize all the email of one day (date as YYYY-MM-DD, UTC): urgent items first, "
    "then the other useful ones, without advertising and newsletters. Use it when the "
    "user asks what happened or what needs attention on a given day. It is slow: call it "
    "once per day asked about."
)


def search_emails_tool(query: str, k: int = 5) -> str:
    k = max(1, min(int(k), MAX_K))
    emails = shared_index().search(query, k)
    if not emails:
        return f"No email matches {query!r}. Try other or fewer keywords."
    terms = set(tokenize(query))
    out = [f"{len(emails)} result(s) for {query!r}:"]
    for n, email in enumerate(emails, 1):
        out.append(
            f"{n}. {email['id']} | {email['date'][:10]} | from {email.get('from') or '(unknown)'} | "
            f"{(email['subject'] or '').strip() or '(no subject)'}\n"
            f"   {_excerpt(email['body'] or '', terms) or '(empty body)'}"
        )
    return "\n".join(out)


def read_email_tool(email_id: str) -> str:
    email = shared_index().by_id.get(email_id.strip())
    if email is None:
        hint = "" if _EMAIL_ID.fullmatch(email_id.strip()) else " An id looks like em-00014."
        raise LookupError(f"No email has the id {email_id!r}.{hint} Use an id shown by search_emails.")
    to = email.get("to") or []
    recipients = ", ".join(to[:MAX_RECIPIENTS]) or "(none)"
    if len(to) > MAX_RECIPIENTS:
        recipients += f" and {len(to) - MAX_RECIPIENTS} more"
    body = (email["body"] or "").strip()
    if len(body) > BODY_CHARS:
        body = body[:BODY_CHARS] + f"\n[... cut: the first {BODY_CHARS} of {len(body)} characters are shown ...]"
    return (
        f"Id: {email['id']} (thread {email['thread_id']})\n"
        f"Reply to: {email.get('reply_to') or '(not a reply)'}\n"
        f"From: {email.get('from') or '(unknown)'}\n"
        f"To: {recipients}\n"
        f"Date: {email['date']}\n"
        f"Subject: {(email['subject'] or '').strip() or '(no subject)'}\n\n"
        f"{body or '(empty body)'}"
    )


def email_qa_tool(question: str, lm: LMCallable) -> str:
    index = shared_index()  # built here: the pipeline hides errors raised by its search
    result = answer_question(question, index.search, lm)
    if result["answer"] is None:
        return (
            "No answer found in the emails. Rephrase the question with more specific names, "
            "or look for the emails yourself with search_emails."
        )
    return f"Answer: {result['answer']}\nSupporting emails: {', '.join(result['support']) or '(none)'}"


def daily_digest_tool(date: str, lm: LMCallable) -> str:
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"{date!r} is not a calendar date; use YYYY-MM-DD.") from None
    emails = data.emails_on(date)
    if not emails:
        archive = data.load_emails()
        span = f" The archive goes from {archive[0]['date'][:10]} to {archive[-1]['date'][:10]}." if archive else ""
        return f"There are no emails on {date}.{span}"
    return f"Digest of {date} ({len(emails)} emails):\n{daily_digest(emails, lm)}"


def _excerpt(body: str, terms: set[str]) -> str:
    """The stretch of ``body`` with the most distinct query words, on one line."""
    text = " ".join(body.split())
    hits = [(m.start(), m.group()) for m in _WORD.finditer(text.lower()) if m.group() in terms]
    start, most = 0, 0
    for i, (anchor, _) in enumerate(hits):
        lo = max(0, anchor - SNIPPET_LEAD)
        inside: set[str] = set()
        for j in range(i, len(hits)):  # stops at the end of the window
            at, word = hits[j]
            if at + len(word) > lo + SNIPPET_CHARS:
                break
            inside.add(word)
        if len(inside) > most:
            start, most = lo, len(inside)
        if most == len(terms):
            break
    end = start + SNIPPET_CHARS
    return ("..." if start else "") + text[start:end].strip() + ("..." if end < len(text) else "")
