#!/usr/bin/env bash
# Phase 7 experiments: distributed search on a local cluster of shard-server processes.
#
#   scripts/phase7_experiments.sh [sharding|shardk|scaling|tail|failover|all]...
#
# Runs use at most 10,000 base vectors unless VS_MAX_BASE says otherwise (see scripts/common.sh).
# Each shard server is a separate `vsearch serve` process limited to one search core.
set -euo pipefail
source "$(dirname "$0")/common.sh"

# vsearch cluster with the size caps of common.sh applied.
cluster() {
    local args=("$@")
    [[ -n "$MAX_BASE" ]] && args+=("--max-base=$MAX_BASE") || args+=("--max-base=all")
    args+=("--max-queries=${MAX_QUERIES:-1000}")
    "$V" cluster "${args[@]}" --csv-prefix="$R/phase7-" 2>&1 | grep -E "^error" || true
}

sharding() {
    cluster --dataset=sift --experiment=sharding --search=ef=64
    cluster --dataset=glove-100 --experiment=sharding --search=ef=64
}
shardk() {
    cluster --dataset=sift --experiment=shardk --shards=8
    cluster --dataset=glove-100 --experiment=shardk --shards=8
}
scaling() {
    cluster --dataset=sift --experiment=scaling --index=hnsw --search=ef=64 --duration=3
    cluster --dataset=sift --experiment=scaling --index=flat --search= --duration=3
}
tail() {
    cluster --dataset=sift --experiment=tail --shards=8 --straggler-prob=0.01 --straggler-ms=10
}
failover() {
    cluster --dataset=sift --experiment=failover --shards=4
}

SECTIONS=("$@")
run_sections sharding shardk scaling tail failover
