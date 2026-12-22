"""Company documents: search_docs and read_doc (Problem search_docs).

The documents are split into passages (a section, or a part of a long
section) and the passages are indexed with the BM25 index of Part 1. A
search returns at most one result per document, its best passage, with a
short excerpt around the query words and the line where the excerpt starts,
so the agent can read on from there with read_doc.

read_doc returns a bounded window of whole lines. Windows are small on
purpose: a doc question may use at most 6,000 tokens of search and read
results, so one window is about 800 tokens and several fit.

The index is read-only after it is built, so the tools share one instance,
built the first time a tool needs it (``shared_index``).
"""

from __future__ import annotations

import difflib
import re
import threading
from dataclasses import dataclass
from typing import Optional

from cs329z_hw1.pipelines.bm25 import BM25Index
from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.types import DocWindow, SearchResult

# A passage grows line by line until it reaches this many characters.
PASSAGE_CHARS = 700
# A passage with fewer tokens than this is merged into its neighbour.
MIN_PASSAGE_TOKENS = 8
# Characters of a snippet excerpt (about 90 tokens; the limit is 150).
SNIPPET_CHARS = 360
# Characters kept before the first query word of a snippet.
SNIPPET_LEAD = 60
# Characters of one read_doc window (about 800 tokens; the limit is 1500).
WINDOW_CHARS = 3200
# Most results a search_docs tool call returns.
MAX_K = 10

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Passage:
    doc_id: str
    start_line: int  # 1-based line of the first line of ``text``
    text: str  # the passage's lines joined by newlines


class DocIndex:
    """BM25 over passages, plus the documents' titles and lines."""

    def __init__(self, docs: list[dict]):
        self.titles: dict[str, str] = {}
        self.lines: dict[str, list[str]] = {}
        self.passages: list[Passage] = []
        for doc in docs:
            doc_id = doc["doc_id"]
            self.titles[doc_id] = doc["title"]
            self.lines[doc_id] = doc["text"].splitlines()
            self.passages.extend(_split(doc_id, self.lines[doc_id]))
        self.bm25 = BM25Index([p.text for p in self.passages])

    # ---------------------------------------------------------- search ---

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        hits = self.bm25.search(query, len(self.passages))
        terms = set(tokenize(query))
        results: list[SearchResult] = []
        seen: set[str] = set()
        for passage_id, score in hits:
            passage = self.passages[passage_id]
            if passage.doc_id in seen:
                continue
            seen.add(passage.doc_id)
            line, snippet = self._snippet(passage, terms)
            results.append(
                {
                    "doc_id": passage.doc_id,
                    "title": self.titles[passage.doc_id],
                    "snippet": snippet,
                    "line": line,
                    "score": round(score, 4),
                }
            )
            if len(results) == k:
                break
        return results

    def _snippet(self, passage: Passage, terms: set[str]) -> tuple[int, str]:
        """The excerpt of ``passage`` that holds the most (IDF-weighted)
        distinct query words, and the line it starts on."""
        text = passage.text
        lower = text.lower()
        source = text if len(lower) == len(text) else lower  # keep spans aligned
        tokens = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(lower)]
        hits = [t for t in tokens if t[2] in terms]
        start = 0
        if hits:
            best = None
            for anchor, _, _ in hits:
                lo = max(0, anchor - SNIPPET_LEAD)
                hi = lo + SNIPPET_CHARS
                inside = {term for s, e, term in hits if s >= lo and e <= hi}
                weight = sum(self.bm25.idf.get(term, 0.0) for term in inside)
                if best is None or weight > best[0]:
                    best = (weight, lo)
            start = best[1]
        end = start + SNIPPET_CHARS
        # Snap to whole words: first token starting at or after ``start``,
        # last token ending at or before ``end``.
        inside = [t for t in tokens if t[0] >= start and t[1] <= end]
        if not inside:
            return passage.start_line, " ".join(source[:SNIPPET_CHARS].split()) or passage.doc_id
        s, e = inside[0][0], inside[-1][1]
        if s < SNIPPET_LEAD and start == 0:
            s = 0
        if e < len(text) and not text[e:].strip():
            e = len(text)
        excerpt = " ".join(source[s:e].split())
        if s > 0:
            excerpt = "..." + excerpt
        if e < len(text):
            excerpt = excerpt + "..."
        line = passage.start_line + text.count("\n", 0, s)
        return line, excerpt

    # ------------------------------------------------------------ read ---

    def read(self, doc_id: str, start_line: int = 1) -> DocWindow:
        if not isinstance(doc_id, str) or doc_id not in self.lines:
            close = difflib.get_close_matches(str(doc_id).lower().removesuffix(".md"), list(self.lines), n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise LookupError(
                f"Unknown doc_id {doc_id!r}.{hint} doc_id is the id shown by search_docs, "
                f"for example {next(iter(self.lines), 'employee-handbook')!r}."
            )
        lines = self.lines[doc_id]
        total = len(lines)
        if isinstance(start_line, bool) or not isinstance(start_line, int):
            raise ValueError(f"start_line must be an integer, got {start_line!r}.")
        if not 1 <= start_line <= total:
            raise ValueError(
                f"start_line {start_line} is outside {doc_id!r}, which has lines 1 to {total}."
            )
        end = start_line  # 1-based, inclusive
        size = len(lines[start_line - 1])
        while end < total and size + 1 + len(lines[end]) <= WINDOW_CHARS:
            size += 1 + len(lines[end])
            end += 1
        return {
            "doc_id": doc_id,
            "start_line": start_line,
            "end_line": end,
            "total_lines": total,
            "text": "\n".join(lines[start_line - 1 : end]),
        }


def _split(doc_id: str, lines: list[str]) -> list[Passage]:
    """Cut a document into passages of consecutive lines: a heading starts a
    new passage, and a passage ends once it holds PASSAGE_CHARS characters.
    Passages too short to be useful are merged into a neighbour."""
    groups: list[list[int]] = []
    current: list[int] = []
    size = 0
    for i, line in enumerate(lines):
        has_text = any(lines[j].strip() for j in current)
        if current and has_text and (line.startswith("#") or size >= PASSAGE_CHARS):
            groups.append(current)
            current, size = [], 0
        current.append(i)
        size += len(line) + 1
    if current:
        groups.append(current)

    merged: list[list[int]] = []
    for group in groups:
        if merged and _n_tokens(lines, merged[-1]) < MIN_PASSAGE_TOKENS:
            merged[-1] = merged[-1] + group
        else:
            merged.append(group)
    if len(merged) > 1 and _n_tokens(lines, merged[-1]) < MIN_PASSAGE_TOKENS:
        last = merged.pop()
        merged[-1] = merged[-1] + last
    return [
        Passage(doc_id, group[0] + 1, "\n".join(lines[i] for i in group))
        for group in merged
    ]


def _n_tokens(lines: list[str], group: list[int]) -> int:
    return sum(len(tokenize(lines[i])) for i in group)


# ------------------------------------------------------ shared instance ---

_shared: Optional[DocIndex] = None
_lock = threading.Lock()


def build_doc_index(docs: list[dict]) -> DocIndex:
    return DocIndex(docs)


def shared_index() -> DocIndex:
    """The index over ``data.load_docs()``, built once on first use."""
    global _shared
    if _shared is None:
        with _lock:
            if _shared is None:
                from cs329z_hw1 import data

                _shared = DocIndex(data.load_docs())
    return _shared


# ----------------------------------------------------------- the tools ---

SEARCH_DOCS_DESCRIPTION = (
    "Search the Cardinal Energy company documents (policies, handbooks, product specs, "
    "announcements, project briefs) by keywords. Returns up to k documents (default 5), "
    "each with its doc_id, title, the line where the matching passage starts and a short "
    "excerpt. Use specific words that would appear in the document. To see more than "
    "the excerpt, call read_doc with the doc_id and that line."
)

READ_DOC_DESCRIPTION = (
    "Read a company document by doc_id (as shown by search_docs), from start_line "
    "(default 1). Returns a window of about 800 tokens, with line numbers; the "
    "footer says which start_line continues the document. Prefer starting at the line "
    "search_docs gave you over reading the whole document."
)


def search_docs_tool(query: str, k: int = 5) -> str:
    """The search_docs tool: results as compact text for the model."""
    k = max(1, min(int(k), MAX_K))
    results = shared_index().search(query, k)
    if not results:
        return (
            f"No document matches {query!r}. Try other or fewer keywords "
            "(words that would appear in the document)."
        )
    out = [f"{len(results)} result(s) for {query!r}:"]
    for n, r in enumerate(results, 1):
        out.append(f"{n}. doc_id={r['doc_id']} ({r['title']}), line {r['line']}: {r['snippet']}")
    out.append("Use read_doc(doc_id, start_line) to read a passage in full.")
    return "\n".join(out)


def read_doc_tool(doc_id: str, start_line: int = 1) -> str:
    """The read_doc tool: a numbered window of the document."""
    index = shared_index()
    window = index.read(doc_id, start_line)
    first, last, total = window["start_line"], window["end_line"], window["total_lines"]
    numbered = "\n".join(
        f"{first + i}: {line}" for i, line in enumerate(window["text"].split("\n"))
    )
    header = f"{doc_id} ({index.titles[doc_id]}), lines {first}-{last} of {total}:"
    footer = (
        "(end of document)"
        if last >= total
        else f"(more: call read_doc with start_line={last + 1})"
    )
    return f"{header}\n{numbered}\n{footer}"
