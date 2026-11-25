#!/usr/bin/env python3
"""Figures, tables and the hard-query analysis for docs/phase3.md."""

from __future__ import annotations

import csv
import math
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from compare_libs import load  # noqa: E402
from plot import SERIES, SURFACE, TEXT, TEXT_2, save, style  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"
DATASETS = [("sift", "SIFT1M (128-d)"), ("glove-100", "GloVe-100 (cosine)"), ("dbpedia-openai-100k", "DBpedia OpenAI (1536-d)")]


def rows(*names: str, phase: int = 3) -> list[dict]:
    out = []
    for name in names:
        path = RESULTS / f"phase{phase}-{name}.csv"
        if path.exists():
            out += list(csv.DictReader(open(path)))
    return out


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
    return dict(color=color, linewidth=2, marker=marker, markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1)


def frontier(points, higher=True):
    pts = sorted(points, key=lambda p: (-p[0], -p[1] if higher else p[1]))
    out, best = [], -math.inf if higher else math.inf
    for r, v in pts:
        if (higher and v > best) or (not higher and v < best):
            out.append((r, v))
            best = v
    return sorted(out)


def bottom_legend(fig, axes):
    handles = {}
    for ax in np.ravel(axes):
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(len(handles), 5), fontsize=8.5, frameon=False)


# ---- method comparison (Phase 2 + Phase 3) ---------------------------------------------------------

def method_points(ds: str, metric: str):
    """Best-frontier points per method: (label, [(recall, value)])."""
    value = (lambda r: float(r["qps_mean"])) if metric == "qps" else (lambda r: float(r["lat_p50_ms"]))
    higher = metric == "qps"
    p2 = rows("ivf_sweep", "ivf_datasets", phase=2)
    p3 = rows("hnsw", "ablation", "vamana", "glove")
    out = []
    hnsw = [r for r in p3 if r["dataset"] == ds and r["index"] == "hnsw"
            and params(r).get("heuristic", "1") == "1" and params(r).get("hierarchy", "1") == "1"]
    out.append(("HNSW", hnsw))
    out.append(("Vamana", [r for r in p3 if r["dataset"] == ds and r["index"] == "vamana"]))
    ivf = [r for r in p2 if r["dataset"] == ds and params(r).get("storage", "fp32") == "fp32"]
    if metric == "qps":
        out.append(("IVF, grouped", [r for r in ivf if params(r).get("strategy") == "grouped"]))
    out.append(("IVF, query", [r for r in ivf if params(r).get("strategy") == "query"]))
    result = []
    for label, rs in out:
        pts = [(rc(r), value(r)) for r in rs if r.get("recall@10") and (metric == "qps" or float(r["lat_p50_ms"]) > 0)]
        result.append((label, frontier(pts, higher)))
    return result


def pareto(metric: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), dpi=150)
    colors = {"HNSW": SERIES[0], "Vamana": SERIES[1], "IVF, grouped": SERIES[2], "IVF, query": SERIES[3]}
    flat = rows("flat", phase=2)
    for ax, (ds, title) in zip(axes, DATASETS):
        for label, pts in method_points(ds, metric):
            if pts:
                ax.plot(*zip(*pts), label=label, **kw(colors[label]))
        for r in flat:
            strategy = params(r).get("strategy")
            if r["dataset"] == ds and ((metric == "qps" and strategy == "gemm") or (metric == "latency" and strategy == "query")):
                v = float(r["qps_mean"] if metric == "qps" else r["lat_p50_ms"])
                ax.axhline(v, color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)))
                ax.annotate("exact", xy=(0, v), xycoords=("axes fraction", "data"), xytext=(4, 3 if metric == "qps" else -10),
                            textcoords="offset points", color=TEXT_2, fontsize=7.5)
        ax.set_yscale("log")
        ax.set_xlim(0.5, 1.005)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Recall@10")
    axes[0].set_ylabel("Queries per second, 10 threads (log)" if metric == "qps" else "Median latency, 1 thread, ms (log)")
    bottom_legend(fig, axes)
    fig.suptitle("Graphs vs. IVF: batch throughput" if metric == "qps" else "Graphs vs. IVF: single-query latency (lower is better)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / f"phase3-pareto-{metric}.png", rect=(0, 0.07, 1, 1))


# ---- ablation --------------------------------------------------------------------------------------

def ablation() -> None:
    data = rows("ablation")
    if not data:
        return
    names = {("1", "1"): "HNSW (heuristic + layers)", ("1", "0"): "heuristic, one layer",
             ("0", "1"): "k-NN edges + layers", ("0", "0"): "k-NN edges, one layer (NSW-like)"}
    titles = dict(DATASETS + [("clustered-d8-1m", "Clustered 8-d, 1M")])
    order = ["sift", "glove-100", "dbpedia-openai-100k", "clustered-d8-1m"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), dpi=150)
    for ax, ds in zip(axes, order):
        for color, (key, label) in zip(SERIES, names.items()):
            pts = sorted((rc(r), float(r["dist_per_query"])) for r in data
                         if r["dataset"] == ds and (params(r)["heuristic"], params(r)["hierarchy"]) == key)
            if pts:
                ax.plot(*zip(*pts), label=label, **kw(color))
        ax.set_yscale("log")
        ax.set_title(titles[ds], fontsize=10)
        ax.set_xlabel("Recall@10")
    axes[0].set_ylabel("Distance computations per query (log)")
    bottom_legend(fig, axes)
    fig.suptitle("What makes HNSW work? Same M=16, ef_construction=200; points are ef = 10 ... 512",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase3-ablation.png", rect=(0, 0.08, 1, 1))


# ---- library comparison --------------------------------------------------------------------------

def libs() -> None:
    lib = rows("libs")
    mine = rows("hnsw", "ablation")
    p2 = rows("ivf_sweep", "ivf_datasets", phase=2)
    if not lib:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), dpi=150)
    for col, (ds, title) in enumerate(DATASETS[:2]):
        series = [
            ("vsearch HNSW", [r for r in mine if r["dataset"] == ds and r["build_params"] == "M=16,ef_construction=200"
                              or (r["dataset"] == ds and r["build_params"] == "M=16,ef_construction=200,heuristic=1,hierarchy=1")]),
            ("hnswlib", [r for r in lib if r["dataset"] == ds and r["library"] == "hnswlib"]),
            ("FAISS HNSW", [r for r in lib if r["dataset"] == ds and r["library"] == "faiss-hnsw"]),
            ("vsearch IVF (query)", [r for r in p2 if r["dataset"] == ds and params(r).get("nlist") == "1024"
                                     and params(r).get("strategy") == "query" and params(r).get("storage", "fp32") == "fp32"]),
            ("FAISS IVF", [r for r in lib if r["dataset"] == ds and r["library"] == "faiss-ivf"]),
        ]
        for row, metric in enumerate(("qps", "latency")):
            ax = axes[row][col]
            for color, (label, rs) in zip(SERIES, series):
                pts = sorted({(rc(r), float(r["qps_mean"] if metric == "qps" else r["lat_p50_ms"])) for r in rs if r.get("recall@10")})
                pts = [p for p in pts if p[0] >= 0.5]
                if pts:
                    ax.plot(*zip(*pts), label=label, **kw(color))
            ax.set_yscale("log")
            ax.set_xlabel("Recall@10")
            ax.set_title(f"{title}: {'batch QPS, 10 threads' if metric == 'qps' else 'latency p50, 1 thread (ms)'}", fontsize=10)
    bottom_legend(fig, axes)
    fig.suptitle("vsearch vs. hnswlib and FAISS (same data, queries, k=10)", x=0.01, ha="left", fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase3-libs.png", rect=(0, 0.05, 1, 1))


# ---- hard queries -----------------------------------------------------------------------------------

def difficulty(ds: str) -> dict[str, np.ndarray]:
    """Per-query local intrinsic dimensionality (MLE over the 100 true neighbors) and
    relative contrast (mean distance to random points / distance to the nearest neighbor)."""
    base, queries, gt, metric = load(ds, 10000)
    rng = np.random.default_rng(0)
    sample = base[rng.choice(len(base), 2000, replace=False)]
    k = min(100, gt.shape[1])
    lid, contrast, nn = [], [], []
    for i in range(len(queries)):
        d = np.sqrt(np.maximum(((base[gt[i, :k]] - queries[i]) ** 2).sum(1), 1e-12))
        d.sort()
        lid.append(-1.0 / np.mean(np.log(d[:-1] / d[-1])))
        dr = np.sqrt(((sample - queries[i]) ** 2).sum(1)).mean()
        contrast.append(dr / d[0])
        nn.append(d[0])
    return {"lid": np.array(lid), "contrast": np.array(contrast), "nn": np.array(nn)}


def hard_queries() -> None:
    path = RESULTS / "phase3-perquery.csv"
    if not path.exists():
        return
    per = list(csv.DictReader(open(path)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150, sharey=True)
    print("\n### Hard queries: mean recall@10 by local intrinsic dimensionality (LID) decile\n")
    for ax, (ds, title) in zip(axes, DATASETS[:2]):
        diff = difficulty(ds)
        deciles = np.quantile(diff["lid"], np.linspace(0, 1, 11))
        bins = np.clip(np.searchsorted(deciles, diff["lid"], side="right") - 1, 0, 9)
        configs = [("hnsw", "ef=64", "HNSW, ef=64"), ("hnsw", "ef=128", "HNSW, ef=128"),
                   ("ivf", "nprobe=8", "IVF, nprobe=8"), ("ivf", "nprobe=32", "IVF, nprobe=32")]
        print(f"**{title}** LID decile edges: " + ", ".join(f"{x:.1f}" for x in deciles))
        print("\n| config | " + " | ".join(f"D{i + 1}" for i in range(10)) + " | corr(recall, LID) | corr(recall, contrast) |")
        print("|---|" + "---|" * 12)
        for color, (index, search, label) in zip(SERIES, configs):
            rec = {int(r["query"]): float(r["recall"]) for r in per
                   if r["dataset"] == ds and r["index"] == index and r["search_params"].split(",")[0] == search}
            if not rec:
                continue
            q = np.array(sorted(rec))
            recall = np.array([rec[i] for i in q])
            means = [recall[bins[q] == b].mean() for b in range(10)]
            ax.plot(range(1, 11), means, label=label, **kw(color))
            c_lid = np.corrcoef(recall, diff["lid"][q])[0, 1]
            c_rc = np.corrcoef(recall, np.log(diff["contrast"][q]))[0, 1]
            print(f"| {label} | " + " | ".join(f"{m:.3f}" for m in means) + f" | {c_lid:+.2f} | {c_rc:+.2f} |")
        print()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Query LID decile (1 = easiest, 10 = hardest)")
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("Mean recall@10")
    bottom_legend(fig, axes)
    fig.suptitle("Hard queries are the ones in locally high-dimensional neighborhoods", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    save(fig, FIGURES / "phase3-hard-queries.png", rect=(0, 0.07, 1, 1))


# ---- tables -------------------------------------------------------------------------------------------

def tables() -> None:
    def best(rs, thresh):
        ok = [r for r in rs if rc(r) >= thresh]
        return max(ok, key=lambda r: float(r["qps_mean"])) if ok else None

    print("\n### HNSW parameters on SIFT1M (at recall@10 >= 0.95)\n")
    print("| build | build s | memory MiB | graph bytes/vector | ef | recall@10 | QPS | p50 ms |")
    print("|---|---|---|---|---|---|---|---|")
    data = rows("hnsw")
    for b in dict.fromkeys(r["build_params"] for r in data):
        r = best([x for x in data if x["build_params"] == b], 0.95)
        if r:
            s = stats(r)
            print(f"| {b} | {float(r['build_s']):.1f} | {int(r['index_bytes']) / 2**20:,.0f} | {s.get('graph_bytes_per_vector', 0):.0f} | "
                  f"{params(r)['ef']} | {rc(r):.3f} | {float(r['qps_mean']):,.0f} | {float(r['lat_p50_ms']):.3f} |")

    print("\n### Vamana (at recall@10 >= 0.95)\n")
    print("| dataset | build | build s | ef | recall@10 | QPS | p50 ms | dist/query | reachable |")
    print("|---|---|---|---|---|---|---|---|---|")
    data = rows("vamana")
    for key in dict.fromkeys((r["dataset"], r["build_params"]) for r in data):
        r = best([x for x in data if (x["dataset"], x["build_params"]) == key], 0.95)
        if r:
            s = stats(r)
            print(f"| {key[0]} | {key[1]} | {float(r['build_s']):.1f} | {params(r)['ef']} | {rc(r):.3f} | {float(r['qps_mean']):,.0f} | "
                  f"{float(r['lat_p50_ms']):.3f} | {float(r['dist_per_query']):,.0f} | {s.get('reachable', 0):.4f} |")

    print("\n### Ablation (at recall@10 >= 0.95, or the best reached)\n")
    print("| dataset | heuristic | hierarchy | levels | reachable | ef | recall@10 | dist/query | p50 ms | build s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    data = rows("ablation")
    for key in dict.fromkeys((r["dataset"], params(r)["heuristic"], params(r)["hierarchy"]) for r in data):
        rs = [x for x in data if (x["dataset"], params(x)["heuristic"], params(x)["hierarchy"]) == key]
        ok = [x for x in rs if rc(x) >= 0.95]
        r = min(ok, key=lambda x: float(x["dist_per_query"])) if ok else max(rs, key=rc)
        s = stats(r)
        print(f"| {key[0]} | {key[1]} | {key[2]} | {s.get('levels', 0):.0f} | {s.get('reachable', 0):.4f} | {params(r)['ef']} | "
              f"{rc(r):.3f} | {float(r['dist_per_query']):,.0f} | {float(r['lat_p50_ms']):.3f} | {float(r['build_s']):.1f} |")

    print("\n### Build scaling\n")
    print("| index | n | threads | build s |")
    print("|---|---|---|---|")
    for r in rows("scaling", "threads"):
        print(f"| {r['index']} | {r['n']} | {r['threads']} | {float(r['build_s']):.1f} |")

    print("\n### Libraries\n")
    print("| dataset | library | build | search | build s | recall@10 | QPS | p50 ms |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows("libs"):
        print(f"| {r['dataset']} | {r['library']} | {r['build_params']} | {r['search_params']} | {r['build_s']} | "
              f"{rc(r):.3f} | {float(r['qps_mean']):,.0f} | {float(r['lat_p50_ms']):.3f} |")


def main() -> None:
    style()
    plt.rcParams["axes.titlesize"] = 10
    pareto("qps")
    pareto("latency")
    ablation()
    libs()
    hard_queries()
    tables()


if __name__ == "__main__":
    main()
