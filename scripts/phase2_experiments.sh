#!/usr/bin/env bash
# Phase 2 experiments: classic approximate search (k-d tree, LSH, k-means, IVF).
#
#   scripts/phase2_experiments.sh [kd_dims|kd_approx|ivf_sweep|ivf_datasets|kmeans|lsh|flat|all]...
#
# Each section appends to results/phase2-<section>.csv. Run on AC power, machine idle.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V="$ROOT/build/vsearch"
R="$ROOT/results"
mkdir -p "$R"
cd "$ROOT"

bench() { "$V" bench "$@" 2>&1 | grep -E "^error|^warning" || true; }
NPROBES="1|2|4|8|16|32|64|128|256"

# Curse of dimensionality: exact k-d tree vs brute force, one thread, 100K vectors.
kd_dims() {
    for kind in gaussian clustered; do
        for d in 2 4 8 16 32 64 128; do
            name="kd-$kind-d$d"
            [[ -f "data/$name/dataset.ini" ]] || "$V" generate --name="$name" --kind=$kind --n=100k --nq=200 --dim=$d --clusters=100 --gt-k=10 >/dev/null
            bench --dataset="$name" --index=flat --threads=1 --repeats=2 --latency-queries=0 --search=strategy=query --csv="$R/phase2-kd_dims.csv"
            bench --dataset="$name" --index=kdtree --threads=1 --repeats=2 --latency-queries=0 --csv="$R/phase2-kd_dims.csv"
        done
    done
    # Real 128-d data (SIFT, first 100K vectors) for comparison.
    bench --dataset=sift --max-base=100k --max-queries=200 --index=flat --threads=1 --repeats=2 --latency-queries=0 \
        --search=strategy=query --csv="$R/phase2-kd_dims.csv"
    bench --dataset=sift --max-base=100k --max-queries=200 --index=kdtree --threads=1 --repeats=2 --latency-queries=0 \
        --csv="$R/phase2-kd_dims.csv"
}

# Approximate k-d tree (leaf budget) on SIFT1M.
kd_approx() {
    bench --dataset=sift --max-queries=1000 --index=kdtree --repeats=2 --latency-queries=200 \
        --search="max_leaves=8|32|128|512|2048|8192|32768" --csv="$R/phase2-kd_approx.csv"
}

# IVF on SIFT1M: nlist x nprobe x strategy.
ivf_sweep() {
    for nlist in 256 1024 4096 16384; do
        bench --dataset=sift --max-queries=1000 --index=ivf --build=nlist=$nlist --repeats=2 --latency-queries=200 \
            --search="nprobe=$NPROBES,strategy=query|grouped" --csv="$R/phase2-ivf_sweep.csv"
    done
}

# IVF on the other datasets (also measures list imbalance per dataset).
ivf_datasets() {
    bench --dataset=glove-100 --max-queries=1000 --index=ivf --build=nlist=1024 --repeats=2 --latency-queries=200 \
        --search="nprobe=$NPROBES,strategy=query|grouped" --csv="$R/phase2-ivf_datasets.csv"
    bench --dataset=dbpedia-openai-100k --max-queries=1000 --index=ivf --build=nlist=316 --repeats=2 --latency-queries=200 \
        --search="nprobe=1|2|4|8|16|32|64|128,strategy=query|grouped" --csv="$R/phase2-ivf_datasets.csv"
    bench --dataset=sift --max-queries=1000 --index=ivf --build=nlist=1024,storage=fp16 --repeats=2 --latency-queries=200 \
        --search="nprobe=8|16|32|64,strategy=grouped" --csv="$R/phase2-ivf_datasets.csv"
}

# k-means training: sample size, init and mini-batch vs recall and build time (nlist=1024).
kmeans() {
    for ts in 2048 8192 32768 131072 1000000; do
        bench --dataset=sift --max-queries=1000 --index=ivf --build=nlist=1024,train_size=$ts --repeats=1 --latency-queries=0 \
            --search="nprobe=8|32,strategy=grouped" --csv="$R/phase2-kmeans.csv"
    done
    bench --dataset=sift --max-queries=1000 --index=ivf --build=nlist=1024,init=kmeans++ --repeats=1 --latency-queries=0 \
        --search="nprobe=8|32,strategy=grouped" --csv="$R/phase2-kmeans.csv"
    for it in 50 200 1000; do
        bench --dataset=sift --max-queries=1000 --index=ivf --build=nlist=1024,minibatch=1,iterations=$it,train_size=1000000 \
            --repeats=1 --latency-queries=0 --search="nprobe=8|32,strategy=grouped" --csv="$R/phase2-kmeans.csv"
    done
    for it in 1 5 10; do
        bench --dataset=sift --max-queries=1000 --index=ivf --build=nlist=1024,iterations=$it --repeats=1 --latency-queries=0 \
            --search="nprobe=8|32,strategy=grouped" --csv="$R/phase2-kmeans.csv"
    done
}

# LSH: tables, bits, multi-probe; prefetch on/off.
lsh() {
    for tables in 8 16 32; do
        bench --dataset=sift --max-queries=1000 --index=lsh --build=tables=$tables,bits=16 --repeats=2 --latency-queries=200 \
            --search="probes=0|2|8|32" --csv="$R/phase2-lsh.csv"
    done
    for bits in 12 20; do
        bench --dataset=sift --max-queries=1000 --index=lsh --build=tables=16,bits=$bits --repeats=2 --latency-queries=200 \
            --search="probes=0|2|8|32" --csv="$R/phase2-lsh.csv"
    done
    bench --dataset=sift --max-queries=1000 --index=lsh --build=tables=16,bits=16 --repeats=2 --latency-queries=0 \
        --search="probes=8,prefetch=0|1" --csv="$R/phase2-lsh.csv"
    for tables in 16 32; do
        bench --dataset=glove-100 --max-queries=1000 --index=lsh --build=tables=$tables,bits=14 --repeats=2 --latency-queries=200 \
            --search="probes=0|4|14" --csv="$R/phase2-lsh.csv"
        bench --dataset=dbpedia-openai-100k --max-queries=1000 --index=lsh --build=tables=$tables,bits=12 --repeats=2 \
            --latency-queries=200 --search="probes=0|4|12" --csv="$R/phase2-lsh.csv"
    done
}

# Exact baselines for the Pareto plots: best batch (gemm) and best single-thread latency (neon).
flat() {
    for d in sift glove-100 dbpedia-openai-100k; do
        bench --dataset=$d --max-queries=1000 --index=flat --repeats=2 --latency-queries=200 \
            --search="strategy=gemm|query,topk=buffer" --csv="$R/phase2-flat.csv"
    done
    bench --dataset=glove-100 --max-queries=1000 --index=kdtree --repeats=2 --latency-queries=100 \
        --search="max_leaves=32|512|8192" --csv="$R/phase2-kd_approx.csv"
}

sections=("$@")
[[ ${#sections[@]} -gt 0 ]] || sections=(all)
[[ "${sections[0]}" == all ]] && sections=(flat kd_dims kd_approx ivf_sweep ivf_datasets kmeans lsh)
for s in "${sections[@]}"; do
    echo "== $s  $(date +%H:%M:%S)"
    "$s"
done
echo "== finished $(date +%H:%M:%S)"
