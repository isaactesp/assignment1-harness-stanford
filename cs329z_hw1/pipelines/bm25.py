"""BM25 over an inverted index, built from scratch (Problem bm25).

score(q, d) = sum over distinct t in q of
    IDF(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))
with the Lucene IDF(t) = ln((N - n_t + 0.5) / (n_t + 0.5) + 1).

The index is built in one pass and is read-only afterwards, so it is safe to
search from several threads at once.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter

from cs329z_hw1.tokenizer import tokenize

K1 = 1.5
B = 0.75


class BM25Index:
    """Postings: term -> (doc ids, term frequencies), in increasing doc id."""

    def __init__(self, docs: list[str], k1: float = K1, b: float = B):
        self.k1 = k1
        self.b = b
        postings: dict[str, tuple[list[int], list[int]]] = {}
        lengths: list[int] = []
        for doc_id, text in enumerate(docs):
            tokens = tokenize(text)
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                entry = postings.get(term)
                if entry is None:
                    postings[term] = ([doc_id], [tf])
                else:
                    entry[0].append(doc_id)
                    entry[1].append(tf)
        self.n_docs = len(docs)
        avgdl = sum(lengths) / self.n_docs if self.n_docs else 0.0
        self.avgdl = avgdl
        # Per-document denominator term k1 * (1 - b + b * |d| / avgdl).
        if avgdl > 0:
            self.norm = [k1 * (1 - b + b * n / avgdl) for n in lengths]
        else:
            self.norm = [k1 * (1 - b)] * self.n_docs
        self.postings = postings
        self.idf = {
            term: math.log((self.n_docs - len(ids) + 0.5) / (len(ids) + 0.5) + 1)
            for term, (ids, _) in postings.items()
        }

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k (doc_id, score), best first, ties broken by lower doc id.

        Reads only the postings of the query's terms; a document that shares
        no term with the query is never scored, so never returned.
        """
        if k <= 0:
            return []
        scores: dict[int, float] = {}
        k1_plus_1 = self.k1 + 1
        norm = self.norm
        for term in dict.fromkeys(tokenize(query)):  # distinct terms, in order
            entry = self.postings.get(term)
            if entry is None:
                continue
            idf = self.idf[term]
            for doc_id, tf in zip(*entry):
                contribution = idf * tf * k1_plus_1 / (tf + norm[doc_id])
                scores[doc_id] = scores.get(doc_id, 0.0) + contribution
        top = heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [(int(doc_id), float(score)) for doc_id, score in top]


def build(docs: list[str]) -> BM25Index:
    return BM25Index(docs)


def search(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    return index.search(query, k)
