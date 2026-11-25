#!/usr/bin/env python3
"""Figures and summary tables for docs/phase2.md, from results/phase2-*.csv."""

from __future__ import annotations

import csv
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from plot import SERIES, SURFACE, TEXT, TEXT_2, save, style  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"
DATASETS = [("sift", "SIFT1M (128-d, L2)"), ("glove-100", "GloVe-100 (cosine)"),
            ("dbpedia-openai-100k", "DBpedia OpenAI (1536-d, cosine)")]


def rows(*names: str) -> list[dict]:
    out = []
    for name in names:
        path = RESULTS / f"phase2-{name}.csv"
        if path.exists():
            out += list(csv.DictReader(open(path)))
    return out


def params(r: dict) -> dict:
    out = {}
    for field in ("build_params", "search_params"):
        for item in filter(None, r[field].split(",")):
            k, v = item.split("=", 1)
            out[k] = v
    return out


def stats(r: dict) -> dict:
    return {k: float(v) for k, v in (i.split("=") for i in filter(None, r.get("index_stats", "").split(";")))}


def recall(r: dict, k: int = 10) -> float:
    return float(r[f"recall@{k}"])


def frontier(points: list[tuple[float, float]], higher_is_better: bool = True) -> list[tuple[float, float]]:
    """Pareto frontier over (recall, value): keep points no other point beats on both."""
    pts = sorted(points, key=lambda p: (-p[0], -p[1] if higher_is_better else p[1]))
    out, best = [], -math.inf if higher_is_better else math.inf
    for rc, v in pts:
        if (higher_is_better and v > best) or (not higher_is_better and v < best):
            out.append((rc, v))
            best = v
    return sorted(out)


def method(r: dict) -> str | None:
    p = params(r)
    if r["index"] == "ivf":
        return f"IVF, {p.get('strategy', 'query')}"
    if r["index"] == "lsh":
        return "LSH"
    if r["index"] == "kdtree":
        return "k-d tree"
    return None


def line_kw(color):
    return dict(color=color, linewidth=2, marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1)


def pareto(metric: str) -> None:
    data = rows("ivf_sweep", "ivf_datasets", "lsh", "kd_approx", "flat")
    methods = ["IVF, grouped", "IVF, query", "LSH", "k-d tree"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), dpi=150)
    for ax, (ds, title) in zip(axes, DATASETS):
        for color, m in zip(SERIES, methods):
            if metric == "latency" and m == "IVF, grouped":
                continue  # identical to per-query for a single query
            pts = [(recall(r), float(r["qps_mean"]) if metric == "qps" else float(r["lat_p50_ms"]))
                   for r in data if r["dataset"] == ds and method(r) == m and r.get("recall@10")
                   and (metric == "qps" or float(r["lat_p50_ms"]) > 0)
                   and params(r).get("storage", "fp32") == "fp32"]
            pts = frontier(pts, higher_is_better=metric == "qps")
            if pts:
                ax.plot(*zip(*pts), label=m, **line_kw(color))
        for r in data:
            if r["dataset"] == ds and r["index"] == "flat":
                strategy = params(r).get("strategy")
                if (metric == "qps" and strategy == "gemm") or (metric == "latency" and strategy == "query"):
                    v = float(r["qps_mean"]) if metric == "qps" else float(r["lat_p50_ms"])
                    ax.axhline(v, color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)))
                    ax.annotate(f"exact ({'gemm' if metric == 'qps' else 'one thread'})", xy=(0, v),
                                xycoords=("axes fraction", "data"), xytext=(4, 3 if metric == "qps" else -10),
                                textcoords="offset points", color=TEXT_2, fontsize=7.5)
        ax.set_yscale("log")
        ax.set_xlim(0, 1.02)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Recall@10")
    axes[0].set_ylabel("Queries per second, 10 threads (log)" if metric == "qps" else "Median latency, 1 thread, ms (log)")
    handles, labels = {}, []
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), fontsize=8.5, frameon=False)
    fig.suptitle("Batch throughput vs. recall (best configuration per method)" if metric == "qps"
                 else "Single-query latency vs. recall (lower is better)", x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / f"phase2-pareto-{metric}.png", rect=(0, 0.07, 1, 1))


def ivf_nlist() -> None:
    data = rows("ivf_sweep")
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150, sharey=True)
    nlists = sorted({int(params(r)["nlist"]) for r in data})
    for ax, strategy in zip(axes, ("query", "grouped")):
        for color, nl in zip(SERIES, nlists):
            pts = sorted((recall(r), float(r["qps_mean"])) for r in data
                         if int(params(r)["nlist"]) == nl and params(r).get("strategy") == strategy)
            ax.plot(*zip(*pts), label=f"nlist={nl}", **line_kw(color))
        ax.set_yscale("log")
        ax.set_title(f"strategy={strategy}", fontsize=10)
        ax.set_xlabel("Recall@10")
        ax.axvline(0.95, color=TEXT_2, linewidth=1, linestyle=(0, (2, 3)))
    exact = [r for r in rows("flat") if r["dataset"] == "sift" and params(r).get("strategy") == "gemm"]
    for ax in axes:
        if exact:
            ax.axhline(float(exact[0]["qps_mean"]), color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)))
    axes[0].set_ylabel("Queries per second (log)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("IVF on SIFT1M: points are nprobe = 1, 2, 4 ... 256; dashed = exact search", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase2-ivf-nlist.png")


def kd_dims() -> None:
    data = rows("kd_dims")
    if not data:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    for color, kind in zip(SERIES, ("gaussian", "clustered")):
        kd = {int(r["dim"]): r for r in data if r["dataset"].startswith(f"kd-{kind}") and r["index"] == "kdtree"}
        fl = {int(r["dim"]): r for r in data if r["dataset"].startswith(f"kd-{kind}") and r["index"] == "flat"}
        dims = sorted(kd)
        left.plot(dims, [float(kd[d]["dist_per_query"]) / int(kd[d]["n"]) * 100 for d in dims],
                  label=f"{kind} synthetic", **line_kw(color))
        right.plot(dims, [float(kd[d]["qps_mean"]) / float(fl[d]["qps_mean"]) for d in dims],
                   label=f"{kind} synthetic", **line_kw(color))
    sift_kd = [r for r in data if r["dataset"] == "sift" and r["index"] == "kdtree"]
    sift_fl = [r for r in data if r["dataset"] == "sift" and r["index"] == "flat"]
    if sift_kd and sift_fl:
        kd, fl = sift_kd[0], sift_fl[0]
        kw = dict(color=SERIES[2], marker="D", s=40, edgecolors=SURFACE, zorder=4, label="SIFT (real, 100K)")
        left.scatter([128], [float(kd["dist_per_query"]) / int(kd["n"]) * 100], **kw)
        right.scatter([128], [float(kd["qps_mean"]) / float(fl["qps_mean"])], **kw)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32, 64, 128], ["2", "4", "8", "16", "32", "64", "128"])
        ax.set_xlabel("Dimensions")
    left.set_ylabel("% of vectors compared (exact search)")
    left.set_ylim(0, 105)
    right.set_yscale("log")
    right.axhline(1, color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)))
    right.annotate("brute force", xy=(1, 1), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                   textcoords="offset points", ha="right", color=TEXT_2, fontsize=8)
    right.set_ylabel("Speedup over brute force (log)")
    left.legend(fontsize=8)
    fig.suptitle("Exact k-d tree search, 100K vectors: the curse of dimensionality", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase2-kdtree-dims.png")


def tables() -> None:
    print("\n### IVF nlist: best QPS at recall@10 >= 0.95 (SIFT1M)\n")
    print("| nlist | build s | strategy | nprobe | recall@10 | QPS | p50 ms (1 thread) | dist/query |")
    print("|---|---|---|---|---|---|---|---|")
    data = rows("ivf_sweep")
    for nl in sorted({int(params(r)["nlist"]) for r in data}):
        for strategy in ("query", "grouped"):
            ok = [r for r in data if int(params(r)["nlist"]) == nl and params(r).get("strategy") == strategy and recall(r) >= 0.95]
            if ok:
                r = max(ok, key=lambda r: float(r["qps_mean"]))
                print(f"| {nl} | {float(r['build_s']):.1f} | {strategy} | {params(r)['nprobe']} | {recall(r):.3f} | "
                      f"{float(r['qps_mean']):,.0f} | {float(r['lat_p50_ms']):.2f} | {float(r['dist_per_query']):,.0f} |")

    print("\n### IVF list balance and tail latency (nprobe=16, query strategy)\n")
    print("| dataset | nlist | imbalance | largest list / mean | recall@10 | p50 ms | p99 ms | p99/p50 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows("ivf_sweep", "ivf_datasets"):
        p = params(r)
        if p.get("nprobe") == "16" and p.get("strategy") == "query" and p.get("storage", "fp32") == "fp32":
            s = stats(r)
            p50, p99 = float(r["lat_p50_ms"]), float(r["lat_p99_ms"])
            print(f"| {r['dataset']} | {p['nlist']} | {s['imbalance']:.2f} | {s['max_list_ratio']:.1f} | {recall(r):.3f} | "
                  f"{p50:.2f} | {p99:.2f} | {p99 / p50:.2f} |")

    print("\n### k-means training (SIFT1M, nlist=1024, grouped search)\n")
    print("| training | train s | imbalance | dist/query nprobe=8 | recall@10 nprobe=8 | recall@10 nprobe=32 |")
    print("|---|---|---|---|---|---|")
    data = rows("kmeans")
    configs = []
    for r in data:
        key = r["build_params"]
        if key not in configs:
            configs.append(key)
    for key in configs:
        rs = {params(r)["nprobe"]: r for r in data if r["build_params"] == key}
        s = stats(next(iter(rs.values())))
        print(f"| {key} | {s['train_s']:.1f} | {s['imbalance']:.2f} | {float(rs['8']['dist_per_query']):,.0f} | "
              f"{recall(rs['8']):.3f} | {recall(rs['32']):.3f} |")

    print("\n### LSH (SIFT1M)\n")
    print("| build | probes | prefetch | recall@10 | QPS | dist/query | index MiB |")
    print("|---|---|---|---|---|---|---|")
    for r in rows("lsh"):
        if r["dataset"] == "sift":
            p = params(r)
            print(f"| {r['build_params']} | {p.get('probes', '0')} | {p.get('prefetch', '1')} | {recall(r):.3f} | "
                  f"{float(r['qps_mean']):,.0f} | {float(r['dist_per_query']):,.0f} | {int(r['index_bytes']) / 2**20:,.0f} |")

    print("\n### k-d tree vs dimension (exact, 1 thread)\n")
    print("| dataset | dim | kd QPS | flat QPS | speedup | % compared |")
    print("|---|---|---|---|---|---|")
    data = rows("kd_dims")
    for r in data:
        if r["index"] != "kdtree":
            continue
        fl = next(f for f in data if f["dataset"] == r["dataset"] and f["index"] == "flat")
        print(f"| {r['dataset']} | {r['dim']} | {float(r['qps_mean']):,.0f} | {float(fl['qps_mean']):,.0f} | "
              f"{float(r['qps_mean']) / float(fl['qps_mean']):.2f} | {float(r['dist_per_query']) / int(r['n']) * 100:.1f} |")


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 10
    kd_dims()
    ivf_nlist()
    pareto("qps")
    pareto("latency")
    tables()


if __name__ == "__main__":
    main()
