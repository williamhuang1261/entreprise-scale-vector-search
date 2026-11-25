#!/usr/bin/env python3
"""Figures and tables for docs/phase4.md, from results/phase4-*.csv (plus Phase 2/3 references)."""

from __future__ import annotations

import csv
import math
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
# Same convention as scripts/common.sh: runs are capped at VS_MAX_BASE (default 10,000).
_cap = os.environ.get("VS_MAX_BASE", "10000")
RESULTS = ROOT / "results" if _cap == "all" else ROOT / "results" / f"n{_cap}-q{os.environ.get('VS_MAX_QUERIES', 'all')}"
FULL_SIZE = ROOT / "results"  # results produced before the 10,000-vector cap (e.g. BIGANN 100M)
DATASETS = [("sift", "SIFT (128-d, 512 B/vector)"), ("glove-100", "GloVe-100 (400 B/vector)"),
            ("dbpedia-openai-100k", "DBpedia OpenAI (1536-d, 6 KB/vector)")]


def rows(name: str, phase: int = 4, base: pathlib.Path | None = None) -> list[dict]:
    path = (base or RESULTS) / f"phase{phase}-{name}.csv"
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


def kw(color, marker="o", filled=True):
    return dict(color=color, linewidth=2, marker=marker, markersize=5, markeredgecolor=color if not filled else SURFACE,
                markerfacecolor=color if filled else SURFACE, markeredgewidth=1.3)


def family(r: dict) -> str:
    p = params(r)
    q = p.get("q", "")
    if q == "pq":
        return "PQ 4-bit (fast-scan)" if p.get("nbits") == "4" else "PQ 8-bit"
    return {"sq8": "SQ 8-bit", "sq4": "SQ 4-bit", "bin": "Binary", "rabitq": "RaBitQ", "opq": "OPQ 8-bit"}.get(q, q)


FAMILIES = ["SQ 8-bit", "SQ 4-bit", "PQ 8-bit", "PQ 4-bit (fast-scan)", "OPQ 8-bit", "RaBitQ", "Binary"]


def bottom_legend(fig, axes, ncol=4):
    handles = {}
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=ncol, fontsize=8.5, frameon=False)


def codes_figure() -> None:
    data = rows("codes")
    if not data:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), dpi=150, sharey="row")
    for col, (ds, title) in enumerate(DATASETS):
        for row, rerank in enumerate(("0", "10")):
            ax = axes[row][col]
            for color, fam in zip(SERIES, FAMILIES):
                pts = sorted((stats(r)["code_bytes"], rc(r)) for r in data
                             if r["dataset"] == ds and family(r) == fam and params(r).get("rerank") == rerank)
                if pts:
                    ax.plot(*zip(*pts), label=fam, **kw(color))
            ax.set_xscale("log", base=2)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{title}" if row == 0 else f"... re-ranking 10 x k candidates", fontsize=9.5)
            if row == 1:
                ax.set_xlabel("Code bytes per vector (log)")
        axes[0][0].set_ylabel("Recall@10, codes only")
        axes[1][0].set_ylabel("Recall@10, re-rank 10 x k exactly")
    bottom_legend(fig, axes.ravel(), ncol=7)
    n = next((int(r["n"]) for r in data if r["dataset"] == "sift"), 0)
    fig.suptitle(f"How much does each byte buy? Brute force over codes, n={n:,}, k=10", x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase4-codes.png", rect=(0, 0.05, 1, 1))


def rerank_figure() -> None:
    data = [r for r in rows("codes") if r["dataset"] == "sift"]
    if not data:
        return
    picks = [("q=sq4", "SQ 4-bit (64 B)"), ("M=16,q=pq", "PQ 8-bit, M=16 (16 B)"), ("M=32,nbits=4,q=pq", "PQ 4-bit, M=32 (16 B)"),
             ("q=rabitq", "RaBitQ (24 B)"), ("q=bin", "Binary (16 B)")]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for color, (build, label) in zip(SERIES, picks):
        pts = sorted((int(params(r)["rerank"]), rc(r)) for r in data if r["build_params"] == build)
        if pts:
            ax.plot([max(p[0], 1) for p in pts], [p[1] for p in pts], label=label, **kw(color))
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["none", "20", "50", "100", "200", "500"])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Candidates re-ranked with the full vectors (rerank x k, k = 10)")
    ax.set_ylabel("Recall@10")
    n = next((int(r["n"]) for r in data), 0)
    ax.set_title(f"SIFT (n={n:,}): re-ranking turns rough codes into exact answers")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, FIGURES / "phase4-rerank.png")


def ivfpq_figure() -> None:
    allrows = rows("ivfpq")
    data = [r for r in allrows if r["index"] == "ivfpq"]
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, ds, title in ((axes[0], "sift", "SIFT"), (axes[1], "glove-100", "GloVe-100")):
        series = []
        for build in dict.fromkeys(r["build_params"] for r in data if r["dataset"] == ds):
            p = {k: v for k, v in (i.split("=") for i in build.split(","))}
            for rerank in ("0", "10"):
                label = f"IVF-PQ {p['M']}x{p['nbits']}-bit" + (", re-rank" if rerank == "10" else "")
                pts = sorted((rc(r), float(r["qps_mean"])) for r in data
                             if r["dataset"] == ds and r["build_params"] == build and params(r).get("rerank") == rerank)
                series.append((label, pts, int(p["M"]) * int(p["nbits"]) // 8, rerank))
        # Keep a readable subset: smallest and largest codes, with and without re-ranking.
        sizes = sorted({s[2] for s in series})
        keep = [s for s in series if s[2] in (sizes[0], sizes[-1])]
        for color, (label, pts, _, rerank) in zip(SERIES, keep):
            ax.plot(*zip(*pts), label=label, **kw(color, filled=rerank == "0"))
        for label, index, style_ in (("IVF-Flat (no compression)", "ivf", (0, (4, 3))), ("HNSW (no compression)", "hnsw", (0, (1, 2)))):
            ref = [r for r in allrows if r["dataset"] == ds and r["index"] == index]
            if ref:
                ax.plot(*zip(*sorted((rc(r), float(r["qps_mean"])) for r in ref)), label=label,
                        color=TEXT_2, linewidth=1.5, linestyle=style_)
        ax.set_yscale("log")
        ax.set_xlim(0.1, 1.0)
        ax.set_xlabel("Recall@10")
        n = next((int(r["n"]) for r in data if r["dataset"] == ds), 0)
        ax.set_title(f"{title}, n={n:,}, points are nprobe = 1 ... 32", fontsize=10)
    axes[0].set_ylabel("Queries per second, 10 threads (log)")
    bottom_legend(fig, axes, ncol=5)
    fig.suptitle("IVF-PQ: compressed lists, optionally re-ranked (hollow = re-rank 10 x k)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase4-ivfpq.png", rect=(0, 0.08, 1, 1))


def matryoshka_figure() -> None:
    data = rows("matryoshka")
    if not data:
        return
    groups = {"Truncate (float32)": [], "Truncate + SQ 8-bit": [], "PQ 8-bit (all 1536 dims)": [],
              "Truncate to 512, then PQ": [], "Truncate to 256, then PQ": []}
    for r in data:
        p = params(r)
        dims = int(r["dim"])
        if r["index"] == "flat":
            groups["Truncate (float32)"].append((dims * 4, rc(r)))
        elif p.get("q") == "sq8":
            groups["Truncate + SQ 8-bit"].append((dims, rc(r)))
        elif p.get("q") == "pq" and dims == 1536:
            groups["PQ 8-bit (all 1536 dims)"].append((int(p["M"]), rc(r)))
        elif p.get("q") == "pq" and f"Truncate to {dims}, then PQ" in groups:
            groups[f"Truncate to {dims}, then PQ"].append((int(p["M"]), rc(r)))
    codes = [r for r in rows("codes") if r["dataset"] == "dbpedia-openai-100k" and params(r).get("rerank") == "0"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    for color, (label, pts) in zip(SERIES, groups.items()):
        if pts:
            ax.plot(*zip(*sorted(pts)), label=label, **kw(color))
    for color, (fam, marker) in zip(SERIES[5:], (("RaBitQ", "D"), ("Binary", "s"))):
        pts = [(stats(r)["code_bytes"], rc(r)) for r in codes if family(r) == fam]
        if pts:
            ax.scatter(*zip(*pts), color=color, marker=marker, s=50, edgecolors=SURFACE, zorder=4, label=f"{fam} (1 bit/dim)")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Bytes per vector (log)")
    ax.set_ylabel("Recall@10 vs. full-dimension neighbors")
    n = next((int(r["n"]) for r in data), 0)
    ax.set_title(f"DBpedia OpenAI embeddings (n={n:,}): truncating dimensions vs. quantizing them")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, FIGURES / "phase4-matryoshka.png")


def tables() -> None:
    print("\n### Codes: recall@10 by bytes per vector (codes only / re-rank 10 x k = 100 candidates), QPS without re-rank\n")
    print("| dataset | quantizer | bytes | compression | recall (codes) | recall (re-rank 100) | QPS (codes) | train s |")
    print("|---|---|---|---|---|---|---|---|")
    data = rows("codes")
    for key in dict.fromkeys((r["dataset"], r["build_params"]) for r in data):
        rs = {params(r).get("rerank"): r for r in data if (r["dataset"], r["build_params"]) == key}
        if "0" not in rs:
            continue
        s = stats(rs["0"])
        print(f"| {key[0]} | {key[1]} | {s['code_bytes']:.0f} | {s['compression']:.0f}x | {rc(rs['0']):.3f} | "
              f"{rc(rs['10']) if '10' in rs else float('nan'):.3f} | {float(rs['0']['qps_mean']):,.0f} | {s['train_s']:.1f} |")

    print("\n### IVF-PQ (best QPS at recall@10 >= 0.9 / best recall reached)\n")
    print("| dataset | build | rerank | nprobe | recall@10 | QPS | p50 ms | memory MiB | bytes/vector |")
    print("|---|---|---|---|---|---|---|---|---|")
    data = [r for r in rows("ivfpq") if r["index"] == "ivfpq"]
    for key in dict.fromkeys((r["dataset"], r["build_params"], params(r).get("rerank")) for r in data):
        rs = [r for r in data if (r["dataset"], r["build_params"], params(r).get("rerank")) == key]
        ok = [r for r in rs if rc(r) >= 0.9]
        r = max(ok, key=lambda x: float(x["qps_mean"])) if ok else max(rs, key=rc)
        print(f"| {key[0]} | {key[1]} | {key[2]} | {params(r)['nprobe']} | {rc(r):.3f} | {float(r['qps_mean']):,.0f} | "
              f"{float(r['lat_p50_ms']):.3f} | {int(r['index_bytes']) / 2**20:,.0f} | {stats(r).get('bytes_per_vector', 0):.0f} |")

    print("\n### Uncompressed references at the same size (best QPS at recall@10 >= 0.9)\n")
    print("| dataset | index | search | recall@10 | QPS | p50 ms | memory MiB |")
    print("|---|---|---|---|---|---|---|")
    refs = [r for r in rows("ivfpq") if r["index"] in ("ivf", "hnsw")]
    for key in dict.fromkeys((r["dataset"], r["index"]) for r in refs):
        rs = [r for r in refs if (r["dataset"], r["index"]) == key]
        ok = [r for r in rs if rc(r) >= 0.9]
        r = max(ok, key=lambda x: float(x["qps_mean"])) if ok else max(rs, key=rc)
        print(f"| {key[0]} | {key[1]} | {r['search_params']} | {rc(r):.3f} | {float(r['qps_mean']):,.0f} | "
              f"{float(r['lat_p50_ms']):.3f} | {int(r['index_bytes']) / 2**20:,.1f} |")

    print("\n### Matryoshka vs PQ (DBpedia, recall@10 vs full-dimension exact neighbors)\n")
    print("| method | dims | bytes/vector | recall@10 |")
    print("|---|---|---|---|")
    for r in rows("matryoshka"):
        p = params(r)
        b = int(r["dim"]) * 4 if r["index"] == "flat" else (int(r["dim"]) if p.get("q") == "sq8" else int(p.get("M", 0)))
        print(f"| {r['index']} {r['build_params'] or 'float32'} | {r['dim']} | {b} | {rc(r):.3f} |")

    print("\n### BIGANN streamed into IVF-PQ (full size, run before the 10,000-vector cap)\n")
    print("| n | build | nprobe | recall@10 | QPS | p50 ms | p99 ms | build s | memory | bytes/vector |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows("bigann", base=FULL_SIZE) + rows("bigann"):
        print(f"| {int(r['n']) / 1e6:g}M | {r['build_params']} | {params(r)['nprobe']} | {rc(r):.3f} | {float(r['qps_mean']):,.0f} | "
              f"{float(r['lat_p50_ms']):.2f} | {float(r['lat_p99_ms']):.2f} | {float(r['build_s']):.0f} | "
              f"{int(r['index_bytes']) / 2**30:.2f} GiB | {stats(r).get('bytes_per_vector', 0):.1f} |")


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 10
    codes_figure()
    rerank_figure()
    ivfpq_figure()
    matryoshka_figure()
    tables()


if __name__ == "__main__":
    main()
