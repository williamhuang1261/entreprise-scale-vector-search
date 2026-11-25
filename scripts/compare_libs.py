#!/usr/bin/env python3
"""Benchmark hnswlib and FAISS on this project's datasets, measured the way `vsearch bench` does:
same queries, k=10, batch QPS on 10 threads (mean of repeats, after a warm-up), and single-query
latency on 1 thread. Python adds a few microseconds per call to the latency numbers; the
`python_overhead_us` column estimates it with a trivial call.

    .venv/bin/python scripts/compare_libs.py --dataset sift --out results/phase3-libs.csv
    .venv/bin/python scripts/compare_libs.py --dataset glove-100 --max-base 10000 --out /tmp/small.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_matrix(path: pathlib.Path, max_rows: int | None = None) -> np.ndarray:
    ext = path.suffix
    if ext in (".fvecs", ".ivecs"):
        raw = np.fromfile(path, dtype=np.int32)
        dim = raw[0]
        m = raw.reshape(-1, dim + 1)[:, 1:]
        m = m.view(np.float32) if ext == ".fvecs" else m
    elif ext in (".fbin", ".ibin"):
        rows, dim = np.fromfile(path, dtype=np.uint32, count=2)
        m = np.fromfile(path, dtype=np.float32 if ext == ".fbin" else np.int32, offset=8).reshape(rows, dim)
    else:
        raise SystemExit(f"unsupported {path}")
    return np.ascontiguousarray(m[:max_rows] if max_rows else m)


def load(name: str, max_queries: int, max_base: int | None = None):
    """Base, queries, exact neighbors and metric. With max_base, only the first max_base
    vectors are used and exact neighbors for that subset are computed (FAISS flat search)."""
    d = ROOT / "data" / name
    kv = dict(line.split("=", 1) for line in (d / "dataset.ini").read_text().splitlines() if "=" in line and not line.startswith("#"))
    base = read_matrix(d / kv["base"], max_base)
    queries = read_matrix(d / kv["queries"], max_queries)
    metric = kv["metric"]
    if metric == "cosine":  # searched as inner product on unit vectors, like vsearch
        base /= np.linalg.norm(base, axis=1, keepdims=True) + 1e-30
        queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-30
    base, queries = base.astype(np.float32), queries.astype(np.float32)
    full = int(np.fromfile(d / kv["base"], dtype=np.uint32, count=1)[0]) if kv["base"].endswith("bin") else None
    truncated = max_base is not None and (full is None or max_base < full)
    # Use the shipped ground truth only for the full base set. The gt.*.ibin files in a dataset
    # directory are vsearch caches for specific subset sizes, so they are never used here.
    if truncated or not kv.get("groundtruth"):
        import faiss
        exact = faiss.IndexFlat(base.shape[1], faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT)
        exact.add(base)
        gt = exact.search(queries, min(100, len(base)))[1]
    else:
        gt = read_matrix(d / kv["groundtruth"], max_queries)
        if len(gt) < len(queries):
            raise SystemExit(f"{name}: ground truth has {len(gt)} rows for {len(queries)} queries")
    return base, queries, gt, metric


def recall(labels: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    return float(np.mean([len(set(labels[i, :k]) & set(gt[i, :k])) / k for i in range(len(labels))]))


def measure(search_batch, search_one, queries, gt, repeats=3, latency_queries=300):
    search_batch(queries)  # warm-up
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        labels = search_batch(queries)
        times.append(time.perf_counter() - t)
    lat = []
    for i in range(min(latency_queries, len(queries))):
        q = queries[i : i + 1]
        t = time.perf_counter()
        search_one(q)
        lat.append(time.perf_counter() - t)
    lat_ms = np.array(lat) * 1e3
    return dict(recall10=recall(labels, gt), qps=len(queries) / float(np.mean(times)),
                p50=float(np.percentile(lat_ms, 50)), p99=float(np.percentile(lat_ms, 99)))


def python_overhead_us() -> float:
    a = np.zeros((1, 4), dtype=np.float32)
    t = time.perf_counter()
    for _ in range(10000):
        np.ascontiguousarray(a)
    return (time.perf_counter() - t) / 10000 * 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift")
    ap.add_argument("--max-queries", type=int, default=1000)
    env = os.environ.get("VS_MAX_BASE", "10000")
    default_base = 0 if env == "all" else int(float(env.lower().replace("k", "e3").replace("m", "e6")))
    ap.add_argument("--max-base", type=int, default=default_base,
                    help="use only the first N base vectors (default $VS_MAX_BASE or 10000; 0 = all)")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(ROOT / "results" / "phase3-libs.csv"))
    ap.add_argument("--only", default="hnswlib,faiss-hnsw,faiss-ivf,faiss-flat")
    args = ap.parse_args()

    import faiss
    import hnswlib

    base, queries, gt, metric = load(args.dataset, args.max_queries, args.max_base or None)
    n, d = base.shape
    k, threads = 10, args.threads
    space = "l2" if metric == "l2" else "ip"
    overhead = python_overhead_us()
    rows = []

    def record(library, build, search, build_s, m, mem_bytes):
        rows.append(dict(dataset=args.dataset, library=library, build_params=build, search_params=search,
                         n=n, dim=d, nq=len(queries), threads=threads, build_s=f"{build_s:.2f}",
                         index_bytes=mem_bytes, **{"recall@10": f"{m['recall10']:.5f}"}, qps_mean=f"{m['qps']:.1f}",
                         lat_p50_ms=f"{m['p50']:.4f}", lat_p99_ms=f"{m['p99']:.4f}",
                         python_overhead_us=f"{overhead:.2f}"))
        print(f"{library:11} {build:28} {search:12} R@10={m['recall10']:.4f} QPS={m['qps']:10.0f} "
              f"p50={m['p50']:.3f}ms build={build_s:.1f}s")

    only = set(args.only.split(","))
    if "hnswlib" in only:
        index = hnswlib.Index(space=space, dim=d)
        index.init_index(max_elements=n, ef_construction=200, M=16, random_seed=100)
        index.set_num_threads(threads)
        t = time.perf_counter()
        index.add_items(base, num_threads=threads)
        build_s = time.perf_counter() - t
        mem = n * (d * 4 + (2 * 16 + 1) * 4 + 8 + 8)  # approx: data + level-0 links + label + level
        for ef in (16, 32, 64, 128, 256):
            index.set_ef(max(ef, k))
            m = measure(lambda q: index.knn_query(q, k=k, num_threads=threads)[0],
                        lambda q: index.knn_query(q, k=k, num_threads=1), queries, gt)
            record("hnswlib", "M=16,ef_construction=200", f"ef={ef}", build_s, m, mem)
        del index

    faiss_metric = faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT
    if "faiss-hnsw" in only:
        faiss.omp_set_num_threads(threads)
        index = faiss.IndexHNSWFlat(d, 16, faiss_metric)
        index.hnsw.efConstruction = 200
        t = time.perf_counter()
        index.add(base)
        build_s = time.perf_counter() - t
        for ef in (16, 32, 64, 128, 256):
            index.hnsw.efSearch = max(ef, k)

            def one(q, index=index):
                faiss.omp_set_num_threads(1)
                r = index.search(q, k)
                faiss.omp_set_num_threads(threads)
                return r
            m = measure(lambda q: index.search(q, k)[1], one, queries, gt)
            record("faiss-hnsw", "M=16,ef_construction=200", f"ef={ef}", build_s, m, n * (d * 4 + 2 * 16 * 4))
        del index

    if "faiss-ivf" in only:
        faiss.omp_set_num_threads(threads)
        nlist = 1024 if n > 200_000 else max(1, min(316, int(round(n ** 0.5))))
        quantizer = faiss.IndexFlat(d, faiss_metric)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss_metric)
        t = time.perf_counter()
        index.train(base)
        index.add(base)
        build_s = time.perf_counter() - t
        for nprobe in (1, 4, 16, 32, 64, 128):
            index.nprobe = nprobe

            def one(q, index=index):
                faiss.omp_set_num_threads(1)
                r = index.search(q, k)
                faiss.omp_set_num_threads(threads)
                return r
            m = measure(lambda q: index.search(q, k)[1], one, queries, gt)
            record("faiss-ivf", f"nlist={nlist}", f"nprobe={nprobe}", build_s, m, n * (d * 4 + 8))
        del index

    if "faiss-flat" in only:
        faiss.omp_set_num_threads(threads)
        index = faiss.IndexFlat(d, faiss_metric)
        index.add(base)

        def one(q, index=index):
            faiss.omp_set_num_threads(1)
            r = index.search(q, k)
            faiss.omp_set_num_threads(threads)
            return r
        m = measure(lambda q: index.search(q, k)[1], one, queries, gt, latency_queries=100)
        record("faiss-flat", "", "", 0.0, m, n * d * 4)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
