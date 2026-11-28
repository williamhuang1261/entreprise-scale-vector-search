#!/usr/bin/env python3
"""Figures and tables for docs/phase7.md, from results/<cap>/phase7-*.csv."""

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
RESULTS = (ROOT / "results" if _cap == "all"
           else ROOT / "results" / f"n{_cap}-q{os.environ.get('VS_MAX_QUERIES', 'all')}")


def rows(name: str) -> list[dict]:
    path = RESULTS / f"phase7-{name}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def kw(color, linestyle="-"):
    return dict(color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2,
                linestyle=linestyle)


def legend_below(fig, axes, ncol=3, y=0.0):
    handles = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=ncol, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, y))


def scaling_figure() -> None:
    data = rows("scaling")
    if not data:
        return
    indexes = [i for i in ("hnsw", "flat") if any(r["index"] == i for r in data)]
    fig, axes = plt.subplots(1, len(indexes), figsize=(5.6 * len(indexes), 4.2), dpi=150, squeeze=False)
    layouts = [("replicas", "Replicas (1 shard, R copies)"), ("random", "Random shards (every query hits all)"),
               ("cluster", "Cluster shards (each query hits 1)")]
    for ax, index in zip(axes[0], indexes):
        d = [r for r in data if r["index"] == index]
        one = next(float(r["qps"]) for r in d if r["layout"] == "replicas" and r["servers"] == "1")
        for color, (layout, label) in zip(SERIES, layouts):
            pts = sorted((int(r["servers"]), float(r["qps"])) for r in d
                         if r["layout"] == layout or (r["servers"] == "1" and r["layout"] == "replicas"))
            ax.plot([p[0] for p in pts], [p[1] / 1e3 for p in pts], label=label, **kw(color))
        xs = sorted({int(r["servers"]) for r in d})
        ax.plot(xs, [one * x / 1e3 for x in xs], color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)),
                label="Linear scaling")
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Server processes (one search core each)")
        ax.set_title({"hnsw": "HNSW shards (cheap queries, 0.05 ms)", "flat": "Brute-force shards (costly queries)"}[index])
    axes[0][0].set_ylabel("Throughput, thousand queries/s")
    legend_below(fig, axes[0], ncol=4)
    fig.suptitle("Throughput vs. servers on one 10-core machine (SIFT, 10,000 vectors)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase7-scaling.png", rect=(0, 0.07, 1, 1))


def shardk_figure() -> None:
    data = rows("shardk")
    if not data:
        return
    datasets = [d for d in ("sift", "glove-100") if any(r["dataset"] == d for r in data)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 3.9), dpi=150, squeeze=False, sharey=True)
    for ax, ds in zip(axes[0], datasets):
        d = [r for r in data if r["dataset"] == ds]
        for color, strategy, label in [(SERIES[0], "random", "Random sharding"), (SERIES[1], "cluster", "Cluster sharding")]:
            pts = sorted((int(r["shard_k"]), float(r["recall@10"])) for r in d if r["sharding"] == strategy)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, **kw(color))
        pts = sorted((int(r["shard_k"]), float(r["predicted_random"])) for r in d if r["sharding"] == "random")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label="Model for random sharding", color=TEXT_2, linewidth=1.2,
                linestyle=(0, (4, 3)))
        ax.set_xlabel("Results fetched from each of the 8 shards (k')")
        ax.set_title({"sift": "SIFT", "glove-100": "GloVe"}[ds])
        ax.set_ylim(0, 1.02)
    axes[0][0].set_ylabel("Recall@10 after merging")
    legend_below(fig, axes[0])
    fig.suptitle("How many results to fetch per shard, for a global top 10 (exact shards)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase7-shardk.png", rect=(0, 0.08, 1, 1))


def tail_figure() -> None:
    data = rows("tail")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=150)
    labels, groups = [], []
    for r in data:
        name = f"{r['shards']} shard{'s' if r['shards'] != '1' else ''}"
        name += ", no stragglers" if r["stragglers"] == "none" else ", stragglers"
        if r["hedge_after_ms"] != "off":
            name += f", hedge after {r['hedge_after_ms']} ms"
        labels.append(name)
        groups.append([float(r["lat_p50_ms"]), float(r["lat_p99_ms"]), float(r["lat_p999_ms"])])
    y = range(len(labels))
    for i, (color, name) in enumerate(zip(SERIES, ["p50", "p99", "p99.9"])):
        ax.scatter([g[i] for g in groups], y, color=color, s=40, label=name, zorder=3, edgecolor=SURFACE, linewidth=1)
    for yi, g in zip(y, groups):
        ax.plot([g[0], g[2]], [yi, yi], color=TEXT_2, linewidth=1, zorder=2)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Query latency, ms (log)")
    ax.set_title("Tail latency with 1% of requests delayed 10 ms (2 replicas per shard)")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    save(fig, FIGURES / "phase7-tail.png")


def tables() -> None:
    def show(name, title, cols):
        data = rows(name)
        if not data:
            return
        print(f"\n### {title}\n")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in data:
            print("| " + " | ".join(r.get(c, "") for c in cols) + " |")

    show("sharding", "Sharding", ["dataset", "shards", "sharding", "probe", "recall@10", "shards_per_query", "dist_per_query",
                                  "server_ms_per_query", "lat_p50_ms", "lat_p99_ms", "size_imbalance", "load_imbalance"])
    show("shardk", "Per-shard k", ["dataset", "shards", "sharding", "shard_k", "recall@10", "predicted_random"])
    show("scaling", "Scaling", ["index", "layout", "shards", "replicas", "clients", "qps", "lat_p50_ms", "lat_p99_ms", "recall@10",
                                "search_ms_per_query", "server_cpu_ms_per_query", "client_cpu_ms_per_query", "search_bound_qps",
                                "machine_bound_qps", "hot_shard_share", "hot_shard_bound_qps"])
    show("tail", "Tail latency", ["shards", "stragglers", "hedge_after_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "lat_p999_ms",
                                  "lat_max_ms", "extra_requests_pct", "recall@10"])
    show("failover", "Failover", ["shards", "replicas", "phase", "recall@10", "partial_results_pct", "retries", "live_servers",
                                  "lat_p50_ms", "lat_p99_ms", "lat_max_ms"])


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 10
    scaling_figure()
    shardk_figure()
    tail_figure()
    tables()


if __name__ == "__main__":
    main()
