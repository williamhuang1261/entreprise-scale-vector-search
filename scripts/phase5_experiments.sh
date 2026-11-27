#!/usr/bin/env bash
# Phase 5 experiments: beyond RAM (memory hierarchy, SSD-resident indexes).
#
#   scripts/phase5_experiments.sh [hierarchy|diskann|ivfpq_disk|reference|all]...
#
# Runs use at most 10,000 base vectors unless VS_MAX_BASE says otherwise (see scripts/common.sh).
# Disk indexes bypass the OS file cache by default (cache=nocache), so every read reaches the SSD
# even though a 10,000-vector index would fit in RAM. Run on AC power, machine idle.
set -euo pipefail
source "$(dirname "$0")/common.sh"

EFS="ef=16|24|32|48|64|96|128"

# Latency of each memory level, and SSD random reads by queue depth (1 GB temp file, removed).
hierarchy() {
    "$V" memlat --max=1G --accesses=20000000 | tee "$R/phase5-memlat.txt"
    "$V" iobench --size=1G --seconds=3 --depths=1,2,4,8,16,32,64 | tee "$R/phase5-iobench.txt"
}

diskann() {
    for d in sift glove-100 dbpedia-openai-100k; do
        bench --dataset=$d --max-queries=1000 --index=diskann --repeats=2 --latency-queries=300 \
            --search="$EFS,beam=4,io=pool|parallel|sync" --csv="$R/phase5-diskann.csv"
    done
    # Beam width (reads issued per round trip).
    bench --dataset=sift --max-queries=1000 --index=diskann --repeats=2 --latency-queries=300 \
        --search="ef=64,beam=1|2|4|8|16,io=pool" --csv="$R/phase5-beam.csv"
    # Node layout on disk (which nodes share a sector).
    for layout in id bfs pack cluster; do
        bench --dataset=sift --max-queries=1000 --index=diskann --build=layout=$layout --repeats=2 --latency-queries=300 \
            --search="ef=64,beam=4,io=pool,reuse=1|0" --csv="$R/phase5-layout.csv"
    done
    # RAM node cache around the medoid, OS file cache, memory mapping.
    bench --dataset=sift --max-queries=1000 --index=diskann --repeats=2 --latency-queries=300 \
        --search="ef=64,beam=4,io=pool,cache_nodes=0|100|500|1000|2500|10000" --csv="$R/phase5-cache.csv"
    bench --dataset=sift --max-queries=1000 --index=diskann --repeats=2 --latency-queries=300 \
        --search="ef=64,beam=4,io=pool|sync,cache=os" --csv="$R/phase5-cache.csv"
    bench --dataset=sift --max-queries=1000 --index=diskann --threads=1 --repeats=2 --latency-queries=300 \
        --search="ef=64,beam=4,io=mmap" --csv="$R/phase5-cache.csv"
    # Entry points (k-means representatives) on top of the medoid.
    for e in 1 16 64; do
        bench --dataset=sift --max-queries=1000 --index=diskann --build=entries=$e --repeats=2 --latency-queries=300 \
            --search="ef=32|64,beam=4,io=pool" --csv="$R/phase5-entries.csv"
    done
}

# IVF-PQ with the float vectors on SSD: how much re-ranking costs and buys.
ivfpq_disk() {
    for d in sift glove-100; do
        local m=16; [[ $d == glove-100 ]] && m=20
        bench --dataset=$d --max-queries=1000 --index=ivfpq --build="M=$m,keep_raw=1,raw=disk" --repeats=2 --latency-queries=300 \
            --search="nprobe=8|32,rerank=0|1|2|5|10|20,io=pool|sync" --csv="$R/phase5-ivfpq.csv"
    done
}

# In-memory references at the same size.
reference() {
    for d in sift glove-100 dbpedia-openai-100k; do
        bench --dataset=$d --max-queries=1000 --index=vamana --repeats=2 --latency-queries=300 --search="$EFS" \
            --csv="$R/phase5-reference.csv"
    done
}

SECTIONS=("$@")
run_sections hierarchy diskann ivfpq_disk reference
