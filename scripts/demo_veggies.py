#!/usr/bin/env python3
"""The README's motivating example, run for real: keyword search cannot match "veggies" to
"vegetables"; vector search can; hybrid search keeps exact keyword matches too.

    .venv/bin/python scripts/demo_veggies.py
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

DOCS = [
    "Roasted vegetables with olive oil and garlic",
    "Fresh vegetables delivered to your door every week",
    "A guide to growing carrots, peppers and other vegetables at home",
    "Grilled chicken with lemon and herbs",
    "Chocolate cake recipe with dark cocoa",
    "Veggies burger: a plant-based patty with pickles",
    "Tips for storing fruit so it stays fresh longer",
    "Pasta with tomato sauce and basil",
]
QUERIES = ["veggies", "healthy greens to cook tonight", "chocolate"]
STOP = {"a", "an", "and", "the", "to", "with", "so", "it", "at", "your", "for", "other", "every"}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOP]


def bm25(query: str, docs: list[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    toks = [tokens(d) for d in docs]
    avg = sum(len(t) for t in toks) / len(toks)
    df = Counter(w for t in toks for w in set(t))
    scores = np.zeros(len(docs))
    for w in set(tokens(query)):
        idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
        for i, t in enumerate(toks):
            tf = t.count(w)
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avg)) if tf else 0
    return scores


def show(title: str, scores: np.ndarray, top: int = 3) -> None:
    order = np.argsort(-scores)[:top]
    hits = [f"{scores[i]:.2f}  {DOCS[i]}" for i in order if scores[i] > 1e-9]
    print(f"  {title:8} " + ("\n           ".join(hits) if hits else "(no match)"))


def main() -> None:
    from fastembed import TextEmbedding

    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    doc_vecs = np.array(list(model.passage_embed(DOCS)))
    for query in QUERIES:
        print(f'\nquery: "{query}"')
        keyword = bm25(query, DOCS)
        semantic = doc_vecs @ np.array(list(model.query_embed([query])))[0]
        norm = lambda s: (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else np.zeros_like(s)  # noqa: E731
        show("bm25", keyword)
        show("vector", semantic)
        show("hybrid", 0.7 * norm(semantic) + 0.3 * norm(keyword))


if __name__ == "__main__":
    main()
