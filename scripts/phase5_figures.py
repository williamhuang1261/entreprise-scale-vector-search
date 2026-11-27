#!/usr/bin/env python3
"""Figures and tables for docs/phase5.md, from results/<cap>/phase5-*."""

from __future__ import annotations

import csv
import os
import pathlib
import re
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
DATASETS = [("sift", "SIFT (128-d)"), ("glove-100", "GloVe-100"), ("dbpedia-openai-100k", "DBpedia OpenAI (1536-d)")]


def rows(name: str) -> list[dict]:
    path = RESULTS / f"phase5-{name}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def params(r: dict) -> dict:
    out = {}
    for field in ("build_params", "search_params"):
        for item in filter(None, r.get(field, "").split(",")):
            k, v = item.split("=", 1)
            out[k] = v
    return out


def stats(r: dict) -> dict:
    return {k: float(v) for k, v in (i.split("=") for i in filter(None, r.get("index_stats", "").split(";")))}


def rc(r: dict) -> float:
    return float(r["recall@10"])


def kw(color, marker="o"):
    return dict(color=color, linewidth=2, marker=marker, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2)


def parse_table(name: str, pattern: str) -> list[tuple]:
    path = RESULTS / name
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        m = re.match(pattern, line)
        if m:
            out.append(m.groups())
    return out


def to_bytes(text: str) -> float:
    value, unit = text.split()
    return float(value) * {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}[unit]


def hierarchy_figure() -> None:
    mem = [(to_bytes(s), float(ns)) for s, ns in parse_table("phase5-memlat.txt", r"\s*([\d.]+ \w+)\s+([\d.]+)$")]
    io = [tuple(map(float, g)) for g in parse_table("phase5-iobench.txt", r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")]
    if not mem or not io:
        return
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(13, 3.9), dpi=150)
    left.plot([m[0] for m in mem], [m[1] for m in mem], label="memory (dependent loads)", **kw(SERIES[0]))
    ssd_ns = io[0][4] * 1000  # p50 at queue depth 1, in ns
    left.axhline(ssd_ns, color=SERIES[1], linewidth=2, linestyle=(0, (4, 3)))
    left.annotate(f"SSD 4 KB read, {io[0][4]:.0f} µs", xy=(0.02, ssd_ns), xycoords=("axes fraction", "data"),
                  xytext=(0, -12), textcoords="offset points", color=TEXT, fontsize=8)
    for label, x in (("L1", 64 * 1024), ("L2", 2 * 1024**2), ("SLC", 16 * 1024**2), ("DRAM", 256 * 1024**2)):
        y = min(mem, key=lambda m: abs(m[0] - x))[1]
        left.annotate(label, xy=(x, y), xytext=(0, 7), textcoords="offset points", ha="center", color=TEXT_2, fontsize=8)
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_xlabel("Working set (bytes, log)")
    left.set_ylabel("Latency per access, ns (log)")
    left.set_title("From L1 cache to SSD: 5 orders of magnitude", fontsize=10)
    depths = [p[0] for p in io]
    mid.plot(depths, [p[1] / 1000 for p in io], **kw(SERIES[1]))
    mid.set_xscale("log", base=2)
    mid.set_xlabel("Queue depth (concurrent reads)")
    mid.set_ylabel("Thousand 4 KB reads per second")
    mid.set_title("SSD throughput needs parallel reads", fontsize=10)
    mid.set_ylim(bottom=0)
    right.plot(depths, [p[4] for p in io], label="p50", **kw(SERIES[0]))
    right.plot(depths, [p[5] for p in io], label="p99", **kw(SERIES[2]))
    right.set_xscale("log", base=2)
    right.set_xlabel("Queue depth (concurrent reads)")
    right.set_ylabel("Read latency, µs")
    right.set_title("... at the cost of latency", fontsize=10)
    right.set_ylim(bottom=0)
    right.legend(fontsize=8)
    fig.suptitle("The memory hierarchy of this laptop (Apple M4)", x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase5-hierarchy.png")


def diskann_figure() -> None:
    data, ref = rows("diskann"), rows("reference")
    if not data:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), dpi=150)
    for ax, (ds, title) in zip(axes, DATASETS):
        for color, io in zip(SERIES, ("pool", "parallel", "sync")):
            pts = sorted((rc(r), float(r["lat_p50_ms"])) for r in data if r["dataset"] == ds and params(r).get("io") == io)
            if pts:
                ax.plot(*zip(*pts), label={"pool": "SSD, spinning I/O threads", "parallel": "SSD, GCD parallel reads",
                                           "sync": "SSD, one read at a time"}[io], **kw(color))
        pts = sorted((rc(r), float(r["lat_p50_ms"])) for r in ref if r["dataset"] == ds)
        if pts:
            ax.plot(*zip(*pts), label="in RAM (Vamana)", color=TEXT_2, linewidth=1.5, linestyle=(0, (4, 3)), marker="o", markersize=3)
        ax.set_yscale("log")
        ax.set_xlabel("Recall@10")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Median latency, 1 thread, ms (log)")
    handles = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    n = next((int(r["n"]) for r in data), 0)
    fig.suptitle(f"Graph search from SSD (file cache bypassed), n={n:,}: points are ef = 16 ... 128",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase5-diskann.png", rect=(0, 0.07, 1, 1))


def beam_figure() -> None:
    data = rows("beam")
    if not data:
        return
    pts = sorted((int(params(r)["beam"]), r) for r in data)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=150)
    beams = [p[0] for p in pts]
    left.plot(beams, [float(r["reads_per_query"]) for _, r in pts], label="reads per query", **kw(SERIES[0]))
    left.plot(beams, [float(r["rounds_per_query"]) for _, r in pts], label="round trips per query", **kw(SERIES[1]))
    left.set_xscale("log", base=2)
    left.set_xlabel("Beam width (reads issued together)")
    left.set_ylabel("Count per query")
    left.set_ylim(bottom=0)
    left.legend(fontsize=8)
    left.set_title("Wider beams: fewer round trips, more reads", fontsize=10)
    right.plot(beams, [float(r["lat_p50_ms"]) for _, r in pts], **kw(SERIES[2]))
    right.set_xscale("log", base=2)
    right.set_xlabel("Beam width (reads issued together)")
    right.set_ylabel("Median latency, ms")
    right.set_ylim(bottom=0)
    right.set_title("Latency, SIFT, ef=64", fontsize=10)
    save(fig, FIGURES / "phase5-beam.png")


def approaches_figure() -> None:
    disk, ivf, ref = rows("diskann"), rows("ivfpq"), rows("reference")
    if not disk or not ivf:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    for ax, (ds, title) in zip(axes, DATASETS[:2]):
        pts = sorted((rc(r), float(r["lat_p50_ms"])) for r in disk if r["dataset"] == ds and params(r).get("io") == "pool")
        ax.plot(*zip(*pts), label="DiskANN graph (many round trips)", **kw(SERIES[0]))
        for color, nprobe in zip(SERIES[1:], ("8", "32")):
            pts = sorted((rc(r), float(r["lat_p50_ms"])) for r in ivf if r["dataset"] == ds and params(r).get("io") == "pool"
                         and params(r).get("nprobe") == nprobe and params(r).get("rerank") not in ("0", "1"))
            ax.plot(*zip(*pts), label=f"IVF-PQ + SSD re-rank, nprobe={nprobe} (one round trip)", **kw(color))
        pts = sorted((rc(r), float(r["lat_p50_ms"])) for r in ref if r["dataset"] == ds)
        ax.plot(*zip(*pts), label="in RAM (Vamana)", color=TEXT_2, linewidth=1.5, linestyle=(0, (4, 3)), marker="o", markersize=3)
        ax.set_yscale("log")
        ax.set_xlabel("Recall@10")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Median latency, 1 thread, ms (log)")
    handles = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("From SSD, round trips matter more than reads", x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase5-approaches.png", rect=(0, 0.1, 1, 1))


def tables() -> None:
    def show(name: str, title: str, cols: list[str]) -> None:
        data = rows(name)
        if not data:
            return
        print(f"\n### {title}\n")
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in data:
            p, s = params(r), stats(r)
            cells = []
            for c in cols:
                if c in r:
                    v = r[c]
                elif c in p:
                    v = p[c]
                elif c in s:
                    v = f"{s[c]:g}"
                else:
                    v = ""
                if c in ("qps_mean",):
                    v = f"{float(v):,.0f}"
                cells.append(v)
            print("| " + " | ".join(cells) + " |")

    base = ["dataset", "n", "recall@10", "reads_per_query", "rounds_per_query", "read_kb_per_query", "lat_p50_ms", "lat_p99_ms", "qps_mean"]
    show("diskann", "DiskANN: ef x I/O mode", base[:1] + ["ef", "io"] + base[2:] + ["ram_bytes_per_vector", "disk_bytes_per_vector"])
    show("beam", "Beam width (SIFT, ef=64, pool)", ["beam"] + base[2:])
    show("layout", "Node layout (SIFT, ef=64, beam=4)", ["layout", "reuse"] + base[2:] + ["nodes_per_sector"])
    show("cache", "Caching (SIFT, ef=64, beam=4)", ["io", "cache", "cache_nodes"] + base[2:])
    show("entries", "Entry points (SIFT)", ["entries", "ef"] + base[2:] + ["dist_per_query"])
    show("ivfpq", "IVF-PQ with vectors on SSD", ["dataset", "nprobe", "rerank", "io"] + base[2:])
    show("reference", "In-memory Vamana reference", ["dataset", "ef", "recall@10", "lat_p50_ms", "qps_mean", "index_bytes"])


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 10
    hierarchy_figure()
    diskann_figure()
    beam_figure()
    approaches_figure()
    tables()


if __name__ == "__main__":
    main()
