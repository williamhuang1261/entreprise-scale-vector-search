#!/usr/bin/env bash
# Phase 3 experiments: graph indexes (HNSW, flat NSW-style graphs, Vamana).
#
#   scripts/phase3_experiments.sh [hnsw|ablation|vamana|scaling|hard|glove|libs|all]...
#   VS_MAX_BASE=10000 scripts/phase3_experiments.sh glove     # quick run on a smaller dataset
#
# Each section appends to results/phase3-<section>.csv (capped runs: see scripts/common.sh).
# Run on AC power, machine idle.
set -euo pipefail
source "$(dirname "$0")/common.sh"

EFS="10|16|24|32|48|64|96|128|192|256|384|512"

# HNSW on SIFT1M: M and ef_construction.
hnsw() {
    for m in 8 16 32; do
        bench --dataset=sift --max-queries=1000 --index=hnsw --build=M=$m,ef_construction=200 --repeats=2 \
            --latency-queries=300 --search="ef=$EFS" --csv="$R/phase3-hnsw.csv"
    done
    for efc in 100 400; do
        bench --dataset=sift --max-queries=1000 --index=hnsw --build=M=16,ef_construction=$efc --repeats=2 \
            --latency-queries=300 --search="ef=$EFS" --csv="$R/phase3-hnsw.csv"
    done
}

# Does the hierarchy matter? Does the neighbor heuristic? Four graphs per dataset.
ablation() {
    [[ -f data/clustered-d8-1m/dataset.ini ]] || "$V" generate --name=clustered-d8-1m --kind=clustered --n=1M --nq=1000 \
        --dim=8 --clusters=1000 --gt-k=10 >/dev/null
    for d in sift glove-100 dbpedia-openai-100k clustered-d8-1m; do
        for h in "heuristic=1,hierarchy=1" "heuristic=1,hierarchy=0" "heuristic=0,hierarchy=1" "heuristic=0,hierarchy=0"; do
            bench --dataset=$d --max-queries=1000 --index=hnsw --build="M=16,ef_construction=200,$h" --repeats=2 \
                --latency-queries=300 --search="ef=$EFS" --csv="$R/phase3-ablation.csv"
        done
    done
}

# Vamana: degree and alpha.
vamana() {
    for r in 32 64; do
        for a in 1.0 1.2 1.4; do
            bench --dataset=sift --max-queries=1000 --index=vamana --build=R=$r,L=100,alpha=$a --repeats=2 \
                --latency-queries=300 --search="ef=$EFS" --csv="$R/phase3-vamana.csv"
        done
    done
    for d in glove-100 dbpedia-openai-100k; do
        bench --dataset=$d --max-queries=1000 --index=vamana --build=R=32,L=100,alpha=1.2 --repeats=2 \
            --latency-queries=300 --search="ef=$EFS" --csv="$R/phase3-vamana.csv"
    done
}

# Build time vs size (10 threads) and vs threads (250K vectors).
scaling() {
    for n in 100k 250k 500k 1M; do
        bench --dataset=sift --max-base=$n --max-queries=1000 --index=hnsw --repeats=1 --latency-queries=0 \
            --search=ef=64 --csv="$R/phase3-scaling.csv"
        bench --dataset=sift --max-base=$n --max-queries=1000 --index=vamana --repeats=1 --latency-queries=0 \
            --search=ef=64 --csv="$R/phase3-scaling.csv"
    done
    for t in 1 2 4 6 8 10; do
        bench --dataset=sift --max-base=250k --max-queries=1000 --index=hnsw --threads=$t --repeats=1 --latency-queries=0 \
            --search=ef=64 --csv="$R/phase3-threads.csv"
    done
}

# Which queries are hard? Per-query recall and work, analysed against query difficulty.
hard() {
    for d in sift glove-100; do
        bench --dataset=$d --max-queries=10000 --index=hnsw --repeats=1 --latency-queries=0 --search="ef=32|64|128" \
            --per-query="$R/phase3-perquery.csv" --csv="$R/phase3-hard.csv"
        bench --dataset=$d --max-queries=10000 --index=ivf --build=nlist=1024 --repeats=1 --latency-queries=0 \
            --search="nprobe=8|32" --per-query="$R/phase3-perquery.csv" --csv="$R/phase3-hard.csv"
    done
}

# GloVe is the hard dataset: denser graphs and wider beams.
glove() {
    for m in 16 32 48; do
        bench --dataset=glove-100 --max-queries=1000 --index=hnsw --build=M=$m,ef_construction=$([[ $m == 16 ]] && echo 200 || echo 400) --repeats=2 \
            --latency-queries=300 --search="ef=64|128|256|512|1024|2048" --csv="$R/phase3-glove.csv"
    done
    bench --dataset=glove-100 --max-queries=1000 --index=vamana --build=R=64,L=200,alpha=1.2 --repeats=2 \
        --latency-queries=300 --search="ef=64|128|256|512|1024|2048" --csv="$R/phase3-glove.csv"
}

# hnswlib and FAISS on the same data and queries.
libs() {
    for d in sift glove-100; do
        # shellcheck disable=SC2046
        "$PY" scripts/compare_libs.py --dataset $d $(lib_size_args) --out "$R/phase3-libs.csv"
    done
}

SECTIONS=("$@")
run_sections hnsw ablation vamana scaling hard glove libs
