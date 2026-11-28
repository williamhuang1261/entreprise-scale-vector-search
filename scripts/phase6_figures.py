#!/usr/bin/env python3
"""Figures and tables for docs/phase6.md, from results/<cap>/phase6-*.csv."""

from __future__ import annotations

import csv
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from plot import SERIES, SURFACE, TEXT, TEXT_2, save, style  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"
_cap = os.environ.get("VS_MAX_BASE", "10000")
RESULTS = ROOT / "results" if _cap == "all" else ROOT / "results" / f"n{_cap}-q{os.environ.get('VS_MAX_QUERIES', 'all')}"


def rows(name: str) -> list[dict]:
    path = RESULTS / f"phase6-{name}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def kw(color, style_=None):
    d = dict(color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2)
    if style_:
        d["linestyle"] = style_
    return d


STRATEGIES = [("pre-filter (exact)", "pre-filter: exact search over matches"), ("in-filter", "in-filter: graph traversal"),
              ("post-filter", "post-filter: over-fetch, then drop")]


def filter_figure() -> None:
    data = [r for r in rows("filter") if r["dataset"] == "sift" and r["index"] == "hnsw"]
    if not data:
        return
    modes = [("random", "Random categories"), ("near", "Query asks for its own region"), ("far", "Query asks for a distant region")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), dpi=150, sharex=True)
    for col, (mode, title) in enumerate(modes):
        for color, (key, label) in zip(SERIES, STRATEGIES):
            pts = sorted((float(r["selectivity"]), float(r["lat_p50_ms"]), float(r["recall@10"])) for r in data
                         if r["mode"] == mode and r["strategy"] == key)
            if not pts:
                continue
            axes[0][col].plot([p[0] for p in pts], [p[1] for p in pts], label=label, **kw(color))
            axes[1][col].plot([p[0] for p in pts], [p[2] for p in pts], label=label, **kw(color))
        axes[0][col].set_title(title, fontsize=10)
        axes[0][col].set_yscale("log")
        axes[1][col].set_xscale("log")
        axes[1][col].set_ylim(0, 1.02)
        axes[1][col].set_xlabel("Filter selectivity (fraction of vectors that match)")
    axes[0][0].set_ylabel("Median latency, 1 thread, ms (log)")
    axes[1][0].set_ylabel("Recall@10 (vs. exact filtered)")
    handles = {}
    for ax in axes.ravel():
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("Filtered search on SIFT (HNSW, ef=64, n=10,000)", x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase6-filter.png", rect=(0, 0.05, 1, 1))


def churn_figure() -> None:
    data = [r for r in rows("churn") if r["dataset"] == "sift"]
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150)
    series = [("vamana", "1", "Vamana, consolidated every round"), ("vamana", "0", "Vamana, tombstones only"),
              ("hnsw", "0", "HNSW, tombstones only")]
    for color, (index, every, label) in zip(SERIES, series):
        pts = sorted((float(r["churned"]), float(r["recall@10"]), float(r["dist_per_query"]), float(r["rebuild_recall@10"]))
                     for r in data if r["index"] == index and r["consolidate_every"] == every and r["search"] == "ef=16")
        if not pts:
            continue
        axes[0].plot([p[0] for p in pts], [p[1] for p in pts], label=label, **kw(color))
        axes[1].plot([p[0] for p in pts], [p[2] for p in pts], label=label, **kw(color))
        if index == "vamana" and every == "1":
            axes[0].plot([p[0] for p in pts], [p[3] for p in pts], label="Vamana, rebuilt from scratch", color=TEXT_2,
                         linewidth=1.5, linestyle=(0, (4, 3)))
    axes[0].set_ylabel("Recall@10 (ef=16)")
    axes[1].set_ylabel("Distance computations per query")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("Cumulative churn (deleted + reinserted, as a fraction of the index)")
    handles = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Updates: 20 rounds of deleting and inserting 10% of a 5,000-vector index (SIFT)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase6-churn.png", rect=(0, 0.1, 1, 1))


def hybrid_figure() -> None:
    data = [r for r in rows("hybrid") if r["index"] == "flat"]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    labels = [r["method"] for r in data]
    values = [float(r["ndcg@10"]) for r in data]
    colors = [SERIES[1] if m == "bm25" else SERIES[0] if m == "vector" else SERIES[2] for m in labels]
    ax.barh(range(len(values)), values, color=colors, height=0.6)
    for i, v in enumerate(values):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", color=TEXT, fontsize=8.5)
    ax.set_yticks(range(len(values)), [m.replace("linear w=", "hybrid, vector weight ") for m in labels])
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("nDCG@10 on BEIR SciFact (300 judged queries)")
    ax.set_title("Keyword (BM25) vs. vector (bge-small) vs. hybrid retrieval")
    save(fig, FIGURES / "phase6-hybrid.png")


def tables() -> None:
    def show(name, title, cols, keep=lambda r: True):
        data = [r for r in rows(name) if keep(r)]
        if not data:
            return
        print(f"\n### {title}\n")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in data:
            print("| " + " | ".join(r.get(c, "") for c in cols) + " |")

    show("filter", "Filtered search", ["dataset", "mode", "index", "selectivity", "strategy", "search", "recall@10", "returned",
                                       "dist_per_query", "qps", "lat_p50_ms"])
    show("churn", "Churn", ["dataset", "index", "search", "consolidate_every", "round", "churned", "recall@10", "rebuild_recall@10",
                            "dist_per_query", "qps", "update_s", "consolidate_s", "reachable"],
         keep=lambda r: int(r["round"]) % 5 == 0)
    show("hybrid", "Hybrid retrieval (SciFact)", ["index", "method", "ndcg@10", "recall@100", "mrr@10", "ms_per_query"])
    show("wal", "Write-ahead log", ["mode", "group", "records", "inserts_per_s", "p50_us", "p99_us", "max_us", "replayed"])


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 10
    filter_figure()
    churn_figure()
    hybrid_figure()
    tables()


if __name__ == "__main__":
    main()
