"""Pure-Python Okapi BM25 index and cosine + Reciprocal Rank Fusion helpers."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

import numpy as np

# Keep alphanumeric codes (H-400, FY2024, Q4), decimals (24.5), percentages (18%), and words
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-./%][a-zA-Z0-9]+)*%?")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
    "and", "or", "but", "not", "this", "that", "these", "those", "it",
    "its", "what", "which", "who", "whom", "whose", "where", "when", "why",
    "how", "does", "do", "did", "can", "could", "would", "should", "will",
    "has", "have", "had", "there", "their", "them", "they", "into", "about",
    "between", "during", "according", "document", "report", "pdf", "show",
    "shows", "shown", "give", "tell", "me", "please",
}


def tokenize(text: str) -> list[str]:
    """Tokenize preserving numbers, units, and hyphenated model/code identifiers."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(raw)
        # Also emit sub-parts for hyphenated/slashed identifiers (e.g. H-400 -> h, 400)
        if "-" in raw or "/" in raw:
            for part in re.split(r"[-/]", raw):
                if part and part not in _STOPWORDS and part != raw:
                    tokens.append(part)
    return tokens


class BM25Index:
    """Lightweight Okapi BM25 lexical index over arbitrary document strings."""

    def __init__(self, doc_ids: Sequence[str], texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        assert len(doc_ids) == len(texts)
        self.doc_ids = list(doc_ids)
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = [tokenize(t) for t in texts]
        self.doc_lens: list[int] = [len(toks) for toks in self.doc_tokens]
        self.avg_dl: float = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.term_freqs: list[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]

        df: Counter[str] = Counter()
        for tf in self.term_freqs:
            for term in tf:
                df[term] += 1
        n_docs = len(self.doc_ids)
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str) -> list[tuple[str, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.doc_ids:
            return []
        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            tf = self.term_freqs[idx]
            dl = self.doc_lens[idx]
            if dl == 0:
                continue
            s = 0.0
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-6, self.avg_dl)))
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                s += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            if s > 0.0:
                scores.append((doc_id, s))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores


def cosine_rankings(
    query_vector: Sequence[float],
    doc_vectors: dict[str, Sequence[float]],
) -> list[tuple[str, float]]:
    if not query_vector or not doc_vectors:
        return []
    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return []
    scored: list[tuple[str, float]] = []
    for doc_id, vec in doc_vectors.items():
        if len(vec) != len(query_vector):
            continue
        v = np.asarray(vec, dtype=np.float32)
        v_norm = float(np.linalg.norm(v))
        if v_norm == 0.0:
            continue
        sim = float(np.dot(q, v) / (q_norm * v_norm))
        scored.append((doc_id, sim))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[tuple[str, float]]],
    k: int = 60,
) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (item_id, _) in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + (1.0 / (k + rank))
    return fused
