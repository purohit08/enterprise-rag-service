"""Keyword search and rank fusion. Pure Python, so it is easy to test."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens. Keeps version numbers such as 2.5 whole."""
    return _TOKEN.findall(text.lower())


def bm25_rank(
    query: str, docs: Sequence[str], k1: float = 1.5, b: float = 0.75
) -> List[int]:
    """Return the indices of docs that match the query, best first (Okapi BM25)."""
    tokenized = [tokenize(d) for d in docs]
    if not tokenized:
        return []
    avg_len = sum(map(len, tokenized)) / len(tokenized) or 1.0
    doc_freq = Counter(t for doc in tokenized for t in set(doc))
    n = len(tokenized)

    scores: Dict[int, float] = {}
    terms = set(tokenize(query))
    for i, doc in enumerate(tokenized):
        counts = Counter(doc)
        score = 0.0
        for term in terms & counts.keys():
            idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            tf = counts[term]
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg_len))
        if score > 0:
            scores[i] = score
    return sorted(scores, key=lambda i: (-scores[i], i))


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> List[int]:
    """Merge several rankings into one. Items ranked high in any list rise."""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))
