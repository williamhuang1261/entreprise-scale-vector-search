#!/usr/bin/env bash
# Download benchmark datasets into data/<name>/ with a dataset.ini manifest.
#
#   scripts/fetch_datasets.sh siftsmall sift glove-100 dbpedia-openai-100k
#
# Set VS_DATA_DIR to change the destination, KEEP_DOWNLOADS=1 to keep archives.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${VS_DATA_DIR:-$ROOT/data}"
DL="$DATA/_downloads"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
TEXMEX="ftp://ftp.irisa.fr/local/texmex/corpus"
ANN="http://ann-benchmarks.com"
HF="https://huggingface.co/datasets"

usage() {
    cat <<USAGE
usage: $0 <dataset>...

  siftsmall             10K x 128 SIFT, 100 queries (5 MB) - smoke tests
  sift                  1M x 128 SIFT, 10K queries (~500 MB) - the classic baseline
  glove-25 | glove-100  1.18M GloVe word vectors, angular, 10K queries (~120 / ~460 MB)
  dbpedia-openai-100k   99K OpenAI text-embedding-3-large (1536d), 1K held-out queries (~1.6 GB incl. download)

Python converters need: python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
USAGE
}

fetch() {  # fetch <url> <dest>: resumable download
    local url="$1" dest="$2"
    mkdir -p "$(dirname "$dest")"
    if [[ -s "$dest" ]]; then echo "  cached $dest"; return; fi
    echo "  downloading $url"
    curl -L --fail --retry 3 -C - -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
}

cleanup() { [[ "${KEEP_DOWNLOADS:-0}" == 1 ]] || rm -f "$@"; }

texmex() {  # texmex <archive-name> <file-prefix> <description>
    local name="$1" prefix="$2" description="$3" out="$DATA/$1"
    if [[ -f "$out/dataset.ini" ]]; then echo "$name: already present"; return; fi
    echo "$name:"
    fetch "$TEXMEX/$name.tar.gz" "$DL/$name.tar.gz"
    mkdir -p "$out"
    tar -xzf "$DL/$name.tar.gz" -C "$out" --strip-components=1
    rm -f "$out/${prefix}_learn.fvecs"  # training split, unused for now
    cat > "$out/dataset.ini" <<INI
description=$description
metric=l2
base=${prefix}_base.fvecs
queries=${prefix}_query.fvecs
groundtruth=${prefix}_groundtruth.ivecs
INI
    cleanup "$DL/$name.tar.gz"
}

glove() {  # glove <dim>
    local name="glove-$1" out="$DATA/glove-$1"
    if [[ -f "$out/dataset.ini" ]]; then echo "$name: already present"; return; fi
    echo "$name:"
    fetch "$ANN/glove-$1-angular.hdf5" "$DL/glove-$1-angular.hdf5"
    "$PY" "$ROOT/scripts/convert_dataset.py" hdf5 --in "$DL/glove-$1-angular.hdf5" --out "$out" \
        --description "GloVe Twitter word vectors ($1d), ann-benchmarks"
    cleanup "$DL/glove-$1-angular.hdf5"
}

dbpedia() {
    local name="dbpedia-openai-100k" out="$DATA/dbpedia-openai-100k"
    local repo="$HF/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K/resolve/main/data"
    if [[ -f "$out/dataset.ini" ]]; then echo "$name: already present"; return; fi
    echo "$name:"
    local files=()
    for i in 0 1 2; do
        fetch "$repo/train-0000$i-of-00003.parquet" "$DL/dbpedia-$i.parquet"
        files+=("$DL/dbpedia-$i.parquet")
    done
    "$PY" "$ROOT/scripts/convert_dataset.py" parquet --in "${files[@]}" --out "$out" \
        --column text-embedding-3-large-1536-embedding --metric cosine --queries 1000 \
        --description "DBpedia entities, OpenAI text-embedding-3-large (1536d)"
    cleanup "${files[@]}"
}

[[ $# -gt 0 ]] || { usage; exit 1; }
for dataset in "$@"; do
    case "$dataset" in
        siftsmall) texmex siftsmall siftsmall "TEXMEX SIFT 10K (smoke test)" ;;
        sift) texmex sift sift "TEXMEX SIFT 1M" ;;
        glove-25) glove 25 ;;
        glove-100) glove 100 ;;
        dbpedia-openai-100k) dbpedia ;;
        -h|--help) usage ;;
        *) echo "unknown dataset '$dataset'"; usage; exit 1 ;;
    esac
done
echo "done. datasets live in $DATA"
