#!/usr/bin/env bash
# Phase 6 experiments: real-world features (filters, updates, hybrid search, durability).
#
#   scripts/phase6_experiments.sh [filter|churn|hybrid|wal|all]...
#
# Runs use at most 10,000 base vectors unless VS_MAX_BASE says otherwise (see scripts/common.sh).
# hybrid needs data/scifact (scripts/prepare_beir.py --dataset scifact).
set -euo pipefail
source "$(dirname "$0")/common.sh"

# vsearch experiment commands with the size caps of common.sh applied.
run() {
    local cmd="$1"; shift
    local args=("$@")
    [[ -n "$MAX_BASE" ]] && args+=("--max-base=$MAX_BASE") || args+=("--max-base=all")
    [[ -n "$MAX_QUERIES" ]] && args+=("--max-queries=$MAX_QUERIES")
    "$V" "$cmd" "${args[@]}" 2>&1 | grep -E "^error" || true
}

SEL="0.5,0.2,0.1,0.05,0.01,0.005,0.001"

filter() {
    for d in sift glove-100; do
        for mode in random near far; do
            run filter --dataset=$d --index=hnsw --mode=$mode --selectivity=$SEL --search=ef=64 --csv="$R/phase6-filter.csv"
        done
        run filter --dataset=$d --index=ivf --mode=random --selectivity=$SEL --search=nprobe=16 --csv="$R/phase6-filter.csv"
    done
}

churn() {
    for ef in 16 64; do
        for every in 1 0; do
            run churn --dataset=sift --index=vamana --rounds=20 --churn=0.1 --consolidate-every=$every --search=ef=$ef \
                --csv="$R/phase6-churn.csv"
        done
        run churn --dataset=sift --index=hnsw --rounds=20 --churn=0.1 --consolidate-every=0 --search=ef=$ef \
            --csv="$R/phase6-churn.csv"
    done
    for every in 1 0; do
        run churn --dataset=glove-100 --index=vamana --rounds=20 --churn=0.1 --consolidate-every=$every --search=ef=32 \
            --csv="$R/phase6-churn.csv"
    done
}

hybrid() {
    run hybrid --dataset=scifact --index=flat --weights=0.1,0.3,0.5,0.6,0.7,0.8,0.9 --csv="$R/phase6-hybrid.csv"
    run hybrid --dataset=scifact --index=hnsw --search=ef=100 --weights=0.5,0.7 --csv="$R/phase6-hybrid.csv"
}

wal() {
    "$V" walbench --records=1000 --modes=none,fsync,fullfsync --groups=1,10,100 --file=data/wal-bench.tmp \
        --csv="$R/phase6-wal.csv" | tail -8
}

SECTIONS=("$@")
run_sections filter churn hybrid wal
