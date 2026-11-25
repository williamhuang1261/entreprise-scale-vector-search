#!/usr/bin/env bash
# Phase 1 experiments: how fast can exact brute-force search go on one machine?
#
#   scripts/phase1_experiments.sh [membw|kernels|threads|topk|blocks|latency|scale|datasets|all]...
#
#   VS_MAX_BASE=10000 scripts/phase1_experiments.sh kernels   # quick run on a smaller dataset
#
# Each section appends to results/phase1-<section>.csv (capped runs: see scripts/common.sh).
# Run on AC power, machine idle.
set -euo pipefail
source "$(dirname "$0")/common.sh"

flat_bench() { bench --index=flat "$@"; }

membw() {
    "$V" membw --size=2G --threads=1,2,3,4,6,8,10 --repeats=5 | tee "$R/phase1-membw.txt"
}

# Single thread: what does each distance kernel buy, in fp32 and fp16?
kernels() {
    for storage in fp32 fp16; do
        for kernel in scalar autovec neon; do
            flat_bench --dataset=sift --max-queries=200 --threads=1 --repeats=3 --latency-queries=50 \
                --build=storage=$storage --search=strategy=query,kernel=$kernel --csv="$R/phase1-kernels.csv"
        done
        flat_bench --dataset=sift --max-queries=200 --threads=1 --repeats=3 --latency-queries=50 \
            --build=storage=$storage --search=strategy=gemm --csv="$R/phase1-kernels.csv"
    done
}

# Thread scaling per strategy: where does each one hit the memory wall?
threads() {
    for t in 1 2 4 6 8 10; do
        for storage in fp32 fp16; do
            flat_bench --dataset=sift --max-queries=1000 --threads=$t --repeats=3 --latency-queries=0 \
                --build=storage=$storage --search="strategy=query|blocked|gemm" --csv="$R/phase1-threads.csv"
        done
    done
}

# Top-k collectors: does the heap matter once distances are cheap?
topk() {
    for k in 10 100; do
        flat_bench --dataset=sift --max-queries=1000 --k=$k --repeats=3 --latency-queries=0 \
            --search="strategy=query|gemm,topk=heap|buffer" --csv="$R/phase1-topk.csv"
        flat_bench --dataset=sift --max-queries=1000 --k=$k --repeats=3 --latency-queries=0 \
            --search="strategy=query,topk=select" --csv="$R/phase1-topk.csv"
    done
}

# Block sizes for the blocked and gemm strategies.
blocks() {
    flat_bench --dataset=sift --max-queries=1000 --repeats=3 --latency-queries=0 \
        --search="strategy=blocked|gemm,qblock=16|64|256,dblock=256|1024|4096" --csv="$R/phase1-blocks.csv"
}

# Single-query latency: split one query across threads (strategy=database).
latency() {
    for d in siftsmall sift; do
        for lt in 1 2 4 6 8 10; do
            flat_bench --dataset=$d --max-queries=100 --repeats=1 --latency-queries=300 --latency-threads=$lt \
                --search="strategy=query|database" --csv="$R/phase1-latency.csv"
        done
    done
}

# How far does brute force go? 1M..10M synthetic 128-d vectors (cost does not depend on the data).
scale() {
    [[ -f data/gauss-10m/dataset.ini ]] || "$V" generate --name=gauss-10m --kind=gaussian --n=10M --nq=1000 --dim=128 --gt-k=10
    for n in 1M 2M 5M 10M; do
        for storage in fp32 fp16; do
            flat_bench --dataset=gauss-10m --max-base=$n --k=10 --repeats=3 --latency-queries=100 --latency-threads=10 \
                --build=storage=$storage --search="strategy=gemm|database" --csv="$R/phase1-scale.csv"
        done
    done
}

# Best configurations on every real dataset, against the Phase 0 baseline settings.
datasets() {
    for d in sift glove-100 dbpedia-openai-100k; do
        flat_bench --dataset=$d --max-queries=1000 --k=100 --repeats=3 --latency-queries=200 \
            --search="strategy=query,kernel=scalar|neon" --csv="$R/phase1-datasets.csv"
        for storage in fp32 fp16; do
            flat_bench --dataset=$d --max-queries=1000 --k=100 --repeats=3 --latency-queries=200 \
                --build=storage=$storage --search="strategy=query|gemm,topk=buffer" --csv="$R/phase1-datasets.csv"
        done
    done
}

SECTIONS=("$@")
run_sections membw kernels threads topk blocks latency scale datasets
