#!/usr/bin/env bash
# Phase 8 experiments: spending search effort where it is needed.
#
#   scripts/phase8_experiments.sh [effort|routing|all]...
#
# Runs use at most 10,000 base vectors unless VS_MAX_BASE says otherwise (see scripts/common.sh).
# effort: half of the queries train the effort model, the other half are measured.
set -euo pipefail
source "$(dirname "$0")/common.sh"

caps() {
    [[ -n "$MAX_BASE" ]] && echo "--max-base=$MAX_BASE" || echo "--max-base=all"
}

effort() {
    for d in sift glove-100 dbpedia-openai-100k; do
        "$V" adaptive --dataset=$d "$(caps)" --max-queries="${MAX_QUERIES:-2000}" --experiment=effort,difficulty \
            --csv-prefix="$R/phase8-" 2>&1 | grep -E "^error" || true
    done
}

routing() {
    for d in sift glove-100 dbpedia-openai-100k; do
        "$V" routing --dataset=$d "$(caps)" --max-queries="${MAX_QUERIES:-1000}" --partitions=8,32 \
            --csv="$R/phase8-routing.csv" 2>&1 | grep -E "^error" || true
    done
}

SECTIONS=("$@")
run_sections effort routing
