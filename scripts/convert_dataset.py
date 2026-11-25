#!/usr/bin/env python3
"""Convert third-party dataset formats into this project's layout.

Writes `<out>/base.fbin`, `<out>/query.fbin`, optionally `<out>/groundtruth.ibin`,
and a `dataset.ini` manifest that `vsearch` reads.

    # ann-benchmarks HDF5 (train/test/neighbors + 'distance' attribute)
    convert_dataset.py hdf5 --in glove-100-angular.hdf5 --out data/glove-100

    # Parquet files with one embedding column; queries are held out of the base set
    convert_dataset.py parquet --in a.parquet b.parquet --column emb \
        --out data/dbpedia-openai-100k --metric cosine --queries 1000
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

METRICS = {"angular": "cosine", "cosine": "cosine", "euclidean": "l2", "l2": "l2", "dot": "ip", "ip": "ip"}


def write_bin(path: pathlib.Path, array: np.ndarray, dtype) -> None:
    """big-ann-benchmarks layout: uint32 rows, uint32 dim, then row-major data."""
    array = np.ascontiguousarray(array, dtype=dtype)
    rows, dim = array.shape
    with open(path, "wb") as f:
        np.array([rows, dim], dtype=np.uint32).tofile(f)
        array.tofile(f)
    print(f"  wrote {path} ({rows} x {dim})")


def write_manifest(out: pathlib.Path, metric: str, description: str, groundtruth: bool) -> None:
    lines = [f"description={description}", f"metric={metric}", "base=base.fbin", "queries=query.fbin"]
    if groundtruth:
        lines.append("groundtruth=groundtruth.ibin")
    (out / "dataset.ini").write_text("\n".join(lines) + "\n")
    print(f"  wrote {out / 'dataset.ini'}")


def convert_hdf5(args: argparse.Namespace) -> None:
    import h5py

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.inputs[0], "r") as f:
        distance = f.attrs.get("distance", "euclidean")
        if isinstance(distance, bytes):
            distance = distance.decode()
        metric = METRICS[distance]
        write_bin(out / "base.fbin", f["train"][:], np.float32)
        write_bin(out / "query.fbin", f["test"][:], np.float32)
        write_bin(out / "groundtruth.ibin", f["neighbors"][:], np.int32)
    write_manifest(out, metric, args.description or f"ann-benchmarks {pathlib.Path(args.inputs[0]).stem}", True)


def convert_parquet(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for path in args.inputs:
        column = pq.read_table(path, columns=[args.column]).column(args.column).combine_chunks()
        dim = len(column[0])
        values = column.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        if values.size != len(column) * dim:
            sys.exit(f"{path}: embeddings do not all have dimension {dim}")
        parts.append(values.reshape(len(column), dim))
        print(f"  read {path} ({len(column)} x {dim})")
    vectors = np.concatenate(parts)
    del parts

    # Hold out a random, reproducible subset as queries so they are not in the base set.
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(vectors))
    queries, base = order[: args.queries], np.sort(order[args.queries :])
    write_bin(out / "base.fbin", vectors[base], np.float32)
    write_bin(out / "query.fbin", vectors[queries], np.float32)
    description = args.description or f"{len(base)} embeddings from {args.column}, {args.queries} held-out queries"
    write_manifest(out, METRICS[args.metric], description, False)
    print("  no ground truth shipped: run `vsearch groundtruth --dataset=...` to compute and cache it")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("format", choices=["hdf5", "parquet"])
    parser.add_argument("--in", dest="inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--column", help="parquet: embedding column name")
    parser.add_argument("--metric", default="cosine", choices=sorted(METRICS), help="parquet: similarity metric")
    parser.add_argument("--queries", type=int, default=1000, help="parquet: number of held-out queries")
    parser.add_argument("--seed", type=int, default=0, help="parquet: query sampling seed")
    args = parser.parse_args()
    if args.format == "hdf5":
        convert_hdf5(args)
    else:
        if not args.column:
            parser.error("--column is required for parquet")
        convert_parquet(args)


if __name__ == "__main__":
    main()
