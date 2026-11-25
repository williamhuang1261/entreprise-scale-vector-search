#!/usr/bin/env bash
# Phase 4 experiments: compression (quantizers, re-ranking, IVF-PQ, Matryoshka, 100M streaming).
#
#   scripts/phase4_experiments.sh [codes|ivfpq|matryoshka|bigann|all]...
#   VS_MAX_BASE=100000 scripts/phase4_experiments.sh codes      # more vectors than the default 10,000
#
# Runs use at most 10,000 base vectors unless VS_MAX_BASE says otherwise (see scripts/common.sh);
# results go to results/n<base>-q<queries>/. IVF list counts are automatic (about sqrt(n)).
set -euo pipefail
source "$(dirname "$0")/common.sh"

RERANK="rerank=0|2|5|10|20|50"

# Bytes per vector vs recall for every quantizer, without and with re-ranking.
codes() {
    for spec in "sift:8 16 32 64" "glove-100:10 20 25 50" "dbpedia-openai-100k:16 32 64 128 192"; do
        local d="${spec%%:*}" ms="${spec#*:}"
        for q in "q=sq8" "q=sq4" "q=bin" "q=rabitq"; do
            bench --dataset=$d --max-queries=1000 --index=quant --build="$q" --repeats=1 --latency-queries=0 \
                --search="$RERANK" --csv="$R/phase4-codes.csv"
        done
        for m in $ms; do
            bench --dataset=$d --max-queries=1000 --index=quant --build="q=pq,M=$m" --repeats=1 --latency-queries=0 \
                --search="$RERANK" --csv="$R/phase4-codes.csv"
            bench --dataset=$d --max-queries=1000 --index=quant --build="q=pq,M=$m,nbits=4" --repeats=1 --latency-queries=0 \
                --search="$RERANK" --csv="$R/phase4-codes.csv"
        done
        for m in $(echo $ms | cut -d' ' -f2-3); do
            bench --dataset=$d --max-queries=1000 --index=quant --build="q=opq,M=$m" --repeats=1 --latency-queries=0 \
                --search="$RERANK" --csv="$R/phase4-codes.csv"
        done
    done
}

# IVF-PQ on SIFT and GloVe: code size, 8-bit vs 4-bit fast-scan, re-ranking; uncompressed
# IVF-Flat and HNSW at the same size as references.
ivfpq() {
    for d in sift glove-100; do
        bench --dataset=$d --max-queries=1000 --index=ivf --repeats=2 --latency-queries=200 \
            --search="nprobe=1|2|4|8|16|32" --csv="$R/phase4-ivfpq.csv"
        bench --dataset=$d --max-queries=1000 --index=hnsw --repeats=2 --latency-queries=200 \
            --search="ef=10|16|32|64|128" --csv="$R/phase4-ivfpq.csv"
        local ms="16 32 64"; [[ $d == glove-100 ]] && ms="20 50 100"
        for m in $ms; do
            for nbits in 8 4; do
                bench --dataset=$d --max-queries=1000 --index=ivfpq --build="M=$m,nbits=$nbits,keep_raw=1" \
                    --repeats=2 --latency-queries=200 --search="nprobe=1|2|4|8|16|32,rerank=0|10" --csv="$R/phase4-ivfpq.csv"
            done
        done
    done
}

# Matryoshka: keep the first D dimensions of the OpenAI embeddings, against PQ at equal bytes.
# Recall is always measured against the full 1536-dimension exact neighbors.
matryoshka() {
    for dims in 16 32 64 128 256 384 512 768 1024 1536; do
        bench --dataset=dbpedia-openai-100k --index=flat --dims=$dims --repeats=1 --latency-queries=0 \
            --search=strategy=gemm,topk=buffer --csv="$R/phase4-matryoshka.csv"
        bench --dataset=dbpedia-openai-100k --index=quant --dims=$dims --build=q=sq8 --repeats=1 --latency-queries=0 \
            --csv="$R/phase4-matryoshka.csv"
    done
    for m in 16 32 64 128 256 384 512; do
        bench --dataset=dbpedia-openai-100k --index=quant --build="q=pq,M=$m" --repeats=1 --latency-queries=0 \
            --csv="$R/phase4-matryoshka.csv"
    done
    for dims in 256 512; do  # truncate, then PQ
        for m in 64 128; do
            bench --dataset=dbpedia-openai-100k --index=quant --dims=$dims --build="q=pq,M=$m" --repeats=1 --latency-queries=0 \
                --csv="$R/phase4-matryoshka.csv"
        done
    done
}

# BIGANN streamed from the server into IVF-PQ (only codes and ids stay in memory). At the default
# cap this streams 10,000 vectors (1.3 MB). VS_MAX_BASE=all streams the full 10M (1.3 GB) and
# 100M (12.8 GB) sets with the published parameters.
bigann() {
    if [[ -n "$MAX_BASE" ]]; then
        bench --dataset=bigann-100m --max-queries=1000 --index=ivfpq --build=M=64 --repeats=2 --latency-queries=200 \
            --search="nprobe=1|2|4|8|16|32" --csv="$R/phase4-bigann.csv"
        return
    fi
    bench --dataset=bigann-10m --max-queries=1000 --index=ivfpq --build=nlist=4096,M=64 --repeats=2 --latency-queries=200 \
        --search="nprobe=16|32|64|128" --csv="$R/phase4-bigann.csv"
    bench --dataset=bigann-100m --max-queries=1000 --index=ivfpq --build=nlist=16384,M=64 --repeats=2 --latency-queries=200 \
        --search="nprobe=16|32|64|128|256" --csv="$R/phase4-bigann.csv"
}

SECTIONS=("$@")
run_sections codes ivfpq matryoshka bigann
