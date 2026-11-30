#!/usr/bin/env python3
"""Figures and tables for docs/phase8.md, from results/<cap>/phase8-*.csv."""

from __future__ import annotations

import csv
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from plot import SERIES, SURFACE, TEXT, TEXT_2, save, style  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"
_cap = os.environ.get("VS_MAX_BASE", "10000")
RESULTS = (ROOT / "results" if _cap == "all"
           else ROOT / "results" / f"n{_cap}-q{os.environ.get('VS_MAX_QUERIES', 'all')}")
DATASETS = [("sift", "SIFT (128-d)"), ("glove-100", "GloVe (100-d)"), ("dbpedia-openai-100k", "DBpedia (1536-d)")]


def rows(name: str) -> list[dict]:
    path = RESULTS / f"phase8-{name}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def kw(color, linestyle="-", marker="o"):
    return dict(color=color, linewidth=2, marker=marker, markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1,
                linestyle=linestyle)


def legend_below(fig, axes, ncol, y=0.0):
    handles = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=ncol, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, y))


def effort_figure() -> None:
    data = rows("effort")
    if not data:
        return
    present = [d for d in DATASETS if any(r["dataset"] == d[0] for r in data)]
    fig, axes = plt.subplots(1, len(present), figsize=(4.6 * len(present), 4.2), dpi=150, squeeze=False)
    methods = [("fixed ef", "Fixed ef", SERIES[0], "-"), ("patience", "Stop when the top 10 stops changing", SERIES[3], "-"),
               ("learned ef", "Learned ef, decided after a 16-wide first stage", SERIES[1], "-"),
               ("learned stop", "Learned stop, re-decided at each checkpoint", SERIES[2], "-")]
    for ax, (ds, title) in zip(axes[0], present):
        d = [r for r in data if r["dataset"] == ds]
        for method, label, color, ls in methods:
            pts = sorted((float(r["dist_per_query"]), float(r["recall@10"])) for r in d if r["method"] == method)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, **kw(color, ls))
        pts = sorted((float(r["dist_per_query"]), float(r["recall@10"])) for r in d if r["method"] == "oracle ef")
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker="*", s=110, color=TEXT, zorder=4,
                   label="Oracle: each query gets exactly the ef it needs")
        ax.set_xscale("log")
        lo = min(float(r["dist_per_query"]) for r in d)
        hi = max(float(r["dist_per_query"]) for r in d)
        ticks = [t for t in (200, 300, 500, 1000, 2000, 3000, 5000, 10000) if lo * 0.8 <= t <= hi * 1.2]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(max(0.7, min(float(r["recall@10"]) for r in d) - 0.02), 1.0)
        ax.set_xlabel("Distance computations per query (log)")
        ax.set_title(title)
    axes[0][0].set_ylabel("Recall@10 (held-out queries)")
    legend_below(fig, axes[0], ncol=3)
    fig.suptitle("Adaptive search effort on HNSW (n=10,000, M=16)", x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase8-effort.png", rect=(0, 0.1, 1, 1))


def difficulty_figure() -> None:
    data = [r for r in rows("difficulty") if r["kind"] == "share_needing_at_most"]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=150)
    for color, (ds, title) in zip(SERIES, DATASETS):
        pts = sorted((int(r["key"]), float(r["value"])) for r in data if r["dataset"] == ds)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=title, **kw(color))
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Beam width ef (log)")
    ax.set_ylabel("Share of queries that find all 10 neighbors")
    ax.set_title("How much search each query needs")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, FIGURES / "phase8-difficulty.png")


def routing_figure() -> None:
    data = rows("routing")
    if not data:
        return
    present = [d for d in DATASETS if any(r["dataset"] == d[0] for r in data)]
    parts = sorted({int(r["partitions"]) for r in data})
    fig, axes = plt.subplots(len(parts), len(present), figsize=(4.6 * len(present), 3.5 * len(parts)), dpi=150, squeeze=False)
    series = [(("centroid", "top-p"), "Nearest centroids, fixed count", SERIES[0], "-"),
              (("centroid", "distance ratio"), "Centroids within (1+τ) of the nearest", SERIES[3], "-"),
              (("routing table", "distance ratio"), "16 centroids per partition, (1+τ) rule", SERIES[4], "-"),
              (("learned", "predicted coverage"), "Learned: until predicted coverage ≥ t", SERIES[1], "-")]
    for i, p in enumerate(parts):
        for ax, (ds, title) in zip(axes[i], present):
            d = [r for r in data if r["dataset"] == ds and int(r["partitions"]) == p]
            for (router, policy), label, color, ls in series:
                pts = sorted((float(r["fanout"]), float(r["recall@10"])) for r in d if r["router"] == router and r["policy"] == policy)
                ax.plot([q[0] for q in pts], [q[1] for q in pts], label=label, **kw(color, ls))
            ax.set_xlim(0.8, p * 0.75 if p > 8 else p + 0.2)
            ax.set_ylim(0.5, 1.005)
            ax.set_title(f"{title}, {p} partitions")
            ax.set_xlabel("Partitions probed per query (mean)")
        axes[i][0].set_ylabel("Recall@10")
    legend_below(fig, axes.ravel(), ncol=2)
    fig.suptitle("Routing queries to k-means partitions (shards or IVF lists), n=10,000", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase8-routing.png", rect=(0, 0.07, 1, 1))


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

    show("effort", "Effort", ["dataset", "method", "setting", "recall@10", "worst10pct_recall", "queries_all_found",
                              "dist_per_query", "dist_p99", "lat_p50_ms"])
    show("difficulty", "Difficulty", ["dataset", "kind", "key", "value"])
    show("routing", "Routing", ["dataset", "partitions", "router", "policy", "setting", "recall@10", "fanout", "fanout_p99",
                                "load_imbalance", "train_s", "epochs"])


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 10
    effort_figure()
    difficulty_figure()
    routing_figure()
    tables()


if __name__ == "__main__":
    main()
