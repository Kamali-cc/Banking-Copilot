"""Lexical retrieval. Banking is full of exact tokens that embeddings blur:
NEFT vs RTGS, "Form 15G", "RB-IOS", "PPI", section numbers. BM25 catches them."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = set("""a an and are as at be by can do does for from how i if in is it its me my of on or our
should so than that the their them then there these they this to was we what when where which who why will
with you your yours am been being did had has have having he her him his into more most no nor not only own
same she some such too very just would could shall may""".split())


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-/]*", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
