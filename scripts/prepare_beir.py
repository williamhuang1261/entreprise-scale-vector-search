#!/usr/bin/env python3
"""Prepare a BEIR retrieval benchmark for hybrid (keyword + vector) search.

Downloads the corpus, the test queries and their relevance judgments from Hugging Face, embeds
documents and queries with a small local model (fastembed, ONNX, no GPU needed), and writes:

  data/<name>/docs.tsv      doc_id <TAB> title <TAB> text        (one line per document, corpus order)
  data/<name>/queries.tsv   query_id <TAB> text                  (test queries that have judgments)
  data/<name>/qrels.tsv     query_id <TAB> doc_id <TAB> relevance
  data/<name>/base.fbin     document embeddings, same order as docs.tsv
  data/<name>/query.fbin    query embeddings, same order as queries.tsv
  data/<name>/dataset.ini

    .venv/bin/python scripts/prepare_beir.py --dataset scifact
"""

from __future__ import annotations

import argparse
import io
import pathlib
import subprocess

import numpy as np
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parent.parent
HF = "https://huggingface.co/datasets/BeIR"


def fetch(url: str) -> bytes:
    # curl, not urllib: some Python builds (e.g. python.org on macOS) ship without CA certificates.
    return subprocess.run(["curl", "-sfL", "--retry", "3", url], check=True, capture_output=True).stdout


def clean(s: str) -> str:
    return " ".join(str(s or "").split())  # no tabs or newlines inside fields


def write_fbin(path: pathlib.Path, m: np.ndarray) -> None:
    m = np.ascontiguousarray(m, dtype=np.float32)
    with open(path, "wb") as f:
        np.array(m.shape, dtype=np.uint32).tofile(f)
        m.tofile(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()
    name = args.dataset
    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)

    corpus = pq.read_table(io.BytesIO(fetch(f"{HF}/{name}/resolve/main/corpus/corpus-00000-of-00001.parquet"))).to_pylist()
    queries = pq.read_table(io.BytesIO(fetch(f"{HF}/{name}/resolve/main/queries/queries-00000-of-00001.parquet"))).to_pylist()
    qrels_text = fetch(f"{HF}/{name}-qrels/resolve/main/test.tsv").decode()
    qrels = [line.split("\t") for line in qrels_text.strip().splitlines()[1:]]  # query-id, corpus-id, score
    judged = {q for q, _, _ in qrels}
    queries = [q for q in queries if str(q["_id"]) in judged]
    print(f"{name}: {len(corpus)} documents, {len(queries)} judged test queries, {len(qrels)} judgments")

    with open(out / "docs.tsv", "w") as f:
        for d in corpus:
            f.write(f"{d['_id']}\t{clean(d.get('title'))}\t{clean(d.get('text'))}\n")
    with open(out / "queries.tsv", "w") as f:
        for q in queries:
            f.write(f"{q['_id']}\t{clean(q['text'])}\n")
    with open(out / "qrels.tsv", "w") as f:
        for q, d, s in qrels:
            f.write(f"{q}\t{d}\t{s.strip()}\n")

    from fastembed import TextEmbedding

    model = TextEmbedding(args.model)
    docs = [clean(f"{d.get('title') or ''} {d.get('text') or ''}") for d in corpus]
    doc_vecs = np.array(list(model.passage_embed(docs, batch_size=64)), dtype=np.float32)
    query_vecs = np.array(list(model.query_embed([clean(q["text"]) for q in queries])), dtype=np.float32)
    write_fbin(out / "base.fbin", doc_vecs)
    write_fbin(out / "query.fbin", query_vecs)
    (out / "dataset.ini").write_text(
        f"description=BEIR {name}: {len(corpus)} documents, {len(queries)} judged queries, {args.model} embeddings\n"
        "metric=cosine\nbase=base.fbin\nqueries=query.fbin\n"
        "docs=docs.tsv\ntext_queries=queries.tsv\nqrels=qrels.tsv\n")
    print(f"wrote {out} ({doc_vecs.shape[1]}-d embeddings)")


if __name__ == "__main__":
    main()
