#!/usr/bin/env python3
"""Figures and summary tables for docs/phase1.md, from results/phase1-*.csv."""

from __future__ import annotations

import csv
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from plot import GRID, SERIES, SURFACE, TEXT, TEXT_2, save, style  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"


def rows(name: str) -> list[dict]:
    path = RESULTS / f"phase1-{name}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def params(r: dict) -> dict:
    out = {}
    for field in ("build_params", "search_params"):
        for item in filter(None, r[field].split(",")):
            k, v = item.split("=", 1)
            out[k] = v
    return out


def pick(data: list[dict], **want) -> dict | None:
    """First row whose CSV columns or parsed parameters match every key."""
    for r in data:
        p = params(r)
        if all(str(r.get(k, p.get(k))) == str(v) for k, v in want.items()):
            return r
    return None


def qps(r: dict) -> float:
    return float(r["qps_mean"])


def bytes_per_vector(r: dict) -> int:
    return int(r["dim"]) * (2 if params(r).get("storage") == "fp16" else 4)


def membw() -> dict[int, float]:
    path = RESULTS / "phase1-membw.txt"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)", line)
            if m:
                out[int(m.group(1))] = float(m.group(2))
    return out


def ladder() -> None:
    kernels, threads, topk = rows("kernels"), rows("threads"), rows("topk")
    steps = [
        ("Phase 0: scalar, 1 thread", pick(kernels, storage="fp32", kernel="scalar")),
        ("Compiler vectorization", pick(kernels, storage="fp32", kernel="autovec")),
        ("Hand-written NEON", pick(kernels, storage="fp32", kernel="neon")),
        ("10 threads", pick(threads, threads=10, storage="fp32", strategy="query")),
        ("Cache blocking", pick(threads, threads=10, storage="fp32", strategy="blocked")),
        ("Matrix multiply (Accelerate)", pick(threads, threads=10, storage="fp32", strategy="gemm")),
        ("Buffered top-k", pick(topk, k=10, strategy="gemm", topk="buffer")),
    ]
    steps = [(label, r) for label, r in steps if r]
    if not steps:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(steps) + 1.3), dpi=150)
    base = qps(steps[0][1])
    for i, (label, r) in enumerate(steps):
        v = qps(r)
        ax.plot([base * 0.5, v], [i, i], color=GRID, linewidth=2, zorder=1)
        ax.scatter([v], [i], s=60, color=SERIES[0], edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.text(v, i, f"   {v:,.0f} QPS  ({v / base:,.0f}x)", va="center", color=TEXT, fontsize=8.5)
    ax.set_yticks(range(len(steps)), [s[0] for s in steps])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(base * 0.5, qps(max(steps, key=lambda s: qps(s[1]))[1]) * 8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Queries per second on SIFT1M, k=10 (log scale)")
    ax.set_title("Exact search speedup, step by step")
    save(fig, FIGURES / "phase1-ladder.png")


def memory_wall() -> None:
    data = rows("threads")
    bw = membw()
    if not data:
        return
    series = [("query", "fp32"), ("query", "fp16"), ("blocked", "fp32"), ("gemm", "fp32"), ("gemm", "fp16")]
    fig, ax = plt.subplots(figsize=(7, 4.3), dpi=150)
    for color, (strategy, storage) in zip(SERIES, series):
        pts = sorted((int(r["threads"]), qps(r) * int(r["n"]) * bytes_per_vector(r) / 1e9)
                     for r in data if params(r).get("strategy") == strategy and params(r).get("storage") == storage)
        if pts:
            ax.plot(*zip(*pts), color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"{strategy}, {storage}")
    if bw:
        pts = sorted(bw.items())
        ax.plot(*zip(*pts), color=TEXT_2, linewidth=1.5, linestyle=(0, (4, 3)), label="DRAM read bandwidth (measured)")
    ax.set_yscale("log")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Base-set bytes compared per second, GB/s (log)")
    ax.set_title("Breaking the memory wall: data reuse beats raw bandwidth")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, FIGURES / "phase1-memory-wall.png")


def latency() -> None:
    data = rows("latency")
    if not data:
        return
    datasets = [d for d in ("siftsmall", "sift") if any(r["dataset"] == d for r in data)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.5, 3.6), dpi=150, squeeze=False)
    for ax, d in zip(axes[0], datasets):
        for color, strategy in zip(SERIES, ("query", "database")):
            pts = sorted((int(r["latency_threads"]), float(r["lat_p50_ms"]))
                         for r in data if r["dataset"] == d and params(r).get("strategy") == strategy)
            ax.plot(*zip(*pts), color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=strategy)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{d} (n={next(r['n'] for r in data if r['dataset'] == d)})", fontsize=10)
        ax.set_xlabel("Threads per query")
    axes[0][0].set_ylabel("Median latency, ms")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Single-query latency: splitting the base set across threads", x=0.02, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase1-latency.png")


def scale() -> None:
    data = rows("scale")
    if not data:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.6), dpi=150)
    for color, storage in zip(SERIES, ("fp32", "fp16")):
        batch = sorted((int(r["n"]) / 1e6, qps(r)) for r in data
                       if params(r).get("storage") == storage and params(r).get("strategy") == "gemm")
        lat = sorted((int(r["n"]) / 1e6, float(r["lat_p50_ms"])) for r in data
                     if params(r).get("storage") == storage and params(r).get("strategy") == "database")
        style_kw = dict(color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, label=storage)
        if batch:
            left.plot(*zip(*batch), **style_kw)
        if lat:
            right.plot(*zip(*lat), **style_kw)
    left.set_title("Batch throughput (gemm)", fontsize=10)
    left.set_ylabel("Queries per second")
    right.set_title("One query on 10 threads (database)", fontsize=10)
    right.set_ylabel("Median latency, ms")
    for ax in (left, right):
        ax.set_xlabel("Base vectors, millions (128-d)")
        ax.set_ylim(bottom=0)
    left.legend(fontsize=8)
    fig.suptitle("How far does exact search go?", x=0.02, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase1-scale.png")


def table(name: str, columns: list[str]) -> None:
    data = rows(name)
    if not data:
        return
    print(f"\n### {name}\n")
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for r in data:
        p = params(r)
        cells = []
        for c in columns:
            v = r.get(c, p.get(c, ""))
            if c in ("qps_mean",):
                v = f"{float(v):,.0f}"
            cells.append(str(v))
        print("| " + " | ".join(cells) + " |")


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 11
    ladder()
    memory_wall()
    latency()
    scale()
    common = ["dataset", "n", "threads", "k", "storage", "strategy", "kernel", "topk", "recall@10", "qps_mean"]
    for name in ("kernels", "topk", "blocks", "datasets", "scale"):
        table(name, common + (["qblock", "dblock"] if name == "blocks" else []) +
              (["lat_p50_ms", "latency_threads", "recall@100", "index_bytes"] if name in ("datasets", "scale") else []))


if __name__ == "__main__":
    main()
