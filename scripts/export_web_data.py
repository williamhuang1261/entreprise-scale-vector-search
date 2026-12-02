#!/usr/bin/env python3
"""Export datasets and published results for the in-browser dashboard (dashboard/data/).

    .venv/bin/python scripts/export_web_data.py            # datasets + results
    .venv/bin/python scripts/export_web_data.py results    # results only

Datasets (the browser playground). Each is capped like every other run: the first 10,000 base
vectors and the first 500 queries, with the exact top-100 neighbors computed by the native build
(data/<name>/gt.n10000.q1000.k100.<metric>.ibin). Arrays are raw little-endian files described in
dashboard/data/datasets.json:

    base / queries   uint8 when every value is an integer in 0..255 (SIFT: exact, 4x smaller),
                     float32 otherwise
    groundtruth      int32, queries x 100 neighbor ids (ascending distance)

Only datasets whose license allows redistribution are exported: SIFT (copyright waived by its
authors) and GloVe (Public Domain Dedication and License). DBpedia's vectors are not: their source
states no license. Its measured results still appear in the results bundle.

Results (the results explorer), in dashboard/data/results.json:
  - phases: each write-up's title, opening paragraph and figures in order (caption, section,
    link), read from docs/phaseN.md. The figures themselves are drawn by the phase figure scripts:
    plot.save() writes an interactive copy of every published figure to dashboard/data/figures/.
  - tables: every published phase CSV, numeric columns converted.

Output is deterministic: running twice writes the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from plot import FULL_RESULTS, ROOT, capped_results, read_csv  # noqa: E402

OUT = ROOT / "dashboard" / "data"
REPO_URL = "https://github.com/williamhuang1261/entreprise-scale-vector-search"
N, NQ, GT_K = 10_000, 500, 100

DATASETS = [
    {
        "name": "sift",
        "title": "SIFT",
        "description": "SIFT image descriptors (128-d), the classic nearest-neighbor benchmark",
        "source": "TEXMEX ANN_SIFT1M, http://corpus-texmex.irisa.fr/",
        "license": "Copyright waived by the authors (L. Amsaleg, H. Jégou)",
        "citation": "H. Jégou, M. Douze, C. Schmid. Product quantization for nearest neighbor search. IEEE TPAMI, 2011.",
    },
    {
        "name": "glove-100",
        "title": "GloVe",
        "description": "GloVe Twitter word vectors (100-d, cosine), a hard case with a skewed distribution",
        "source": "Stanford GloVe via ann-benchmarks (glove-100-angular)",
        "license": "Public Domain Dedication and License (PDDL) v1.0",
        "citation": "J. Pennington, R. Socher, C. D. Manning. GloVe: Global Vectors for Word Representation. EMNLP, 2014.",
    },
]

PHASE_COUNT = 9  # docs/phase0.md ... docs/phase8.md
# Superseded or very large files that no figure in the write-ups shows as-is.
SKIP = {"phase0-stability-before-qos-fix", "phase4-codes-fullsize-partial", "phase3-perquery"}


def read_manifest(name: str) -> dict:
    kv = {}
    for line in (ROOT / "data" / name / "dataset.ini").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


def read_vectors(path, rows: int) -> np.ndarray:
    """First `rows` vectors of an .fvecs or .fbin file, as float32."""
    if path.suffix == ".fvecs":
        dim = int(np.fromfile(path, dtype=np.int32, count=1)[0])
        raw = np.fromfile(path, dtype=np.int32, count=rows * (dim + 1)).reshape(-1, dim + 1)
        return raw[:, 1:].view(np.float32).copy()
    if path.suffix == ".fbin":
        n, dim = np.fromfile(path, dtype=np.uint32, count=2)
        rows = min(rows, int(n))
        return np.fromfile(path, dtype=np.float32, count=rows * int(dim), offset=8).reshape(rows, int(dim))
    raise ValueError(f"unsupported vector file {path}")


def read_ibin(path) -> np.ndarray:
    rows, k = np.fromfile(path, dtype=np.uint32, count=2)
    return np.fromfile(path, dtype=np.int32, count=int(rows) * int(k), offset=8).reshape(int(rows), int(k))


def exact_neighbors(base: np.ndarray, queries: np.ndarray, metric: str, k: int) -> np.ndarray:
    """Exact top-k in float64, for checking the native ground truth."""
    b, q = base.astype(np.float64), queries.astype(np.float64)
    if metric == "cosine":
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        d = -q @ b.T
    else:
        d = (q * q).sum(1)[:, None] - 2 * q @ b.T + (b * b).sum(1)[None, :]
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def write_array(path, array: np.ndarray) -> dict:
    data = np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path.relative_to(OUT)), "dtype": array.dtype.name, "shape": list(array.shape),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def export_dataset(spec: dict) -> dict:
    name = spec["name"]
    m = read_manifest(name)
    metric = m["metric"]
    base = read_vectors(ROOT / "data" / name / m["base"], N)
    queries = read_vectors(ROOT / "data" / name / m["queries"], NQ)
    gt = read_ibin(ROOT / "data" / name / f"gt.n{N}.q1000.k{GT_K}.{metric}.ibin")[:NQ]

    # The native ground truth must agree with an independent float64 computation (ties aside).
    check = exact_neighbors(base, queries, metric, 10)
    agree = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(check, gt[:, :10])])
    if agree < 0.999:
        raise SystemExit(f"{name}: native ground truth disagrees with numpy ({agree:.4f})")

    exact_bytes = bool(np.all(base == np.round(base)) and base.min() >= 0 and base.max() <= 255
                       and np.all(queries == np.round(queries)) and queries.min() >= 0 and queries.max() <= 255)
    encode = (lambda a: a.astype(np.uint8)) if exact_bytes else (lambda a: a.astype(np.float32))
    files = {
        "base": write_array(OUT / name / "base.bin", encode(base)),
        "queries": write_array(OUT / name / "queries.bin", encode(queries)),
        "groundtruth": write_array(OUT / name / "groundtruth.bin", gt.astype(np.int32)),
    }
    print(f"{name}: {base.shape[0]} x {base.shape[1]} ({files['base']['dtype']}), {queries.shape[0]} queries, "
          f"ground truth checked ({agree:.4f}), {sum(f['bytes'] for f in files.values()) / 1e6:.1f} MB")
    return {**spec, "metric": metric, "dim": int(base.shape[1]), "vectors": int(base.shape[0]),
            "queries": int(queries.shape[0]), "groundtruth_k": GT_K, "files": files}


def number(v: str):
    """CSV cell -> int, float or string."""
    try:
        f = float(v)
    except ValueError:
        return v
    if f != f or f in (float("inf"), float("-inf")):
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


def plain(markdown: str) -> str:
    """Markdown inline formatting removed: **bold**, `code`, [text](link)."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown)
    return re.sub(r"\*\*|`", "", text).strip()


def anchor(heading: str) -> str:
    """GitHub's anchor for a heading."""
    slug = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return slug.replace(" ", "-")


def read_phase(n: int) -> dict:
    """A write-up's title, opening paragraph and figures (in order, with their section)."""
    doc = f"docs/phase{n}.md"
    lines = (ROOT / doc).read_text().splitlines()
    title = re.sub(r"^#\s*Phase \d+:\s*", "", lines[0]).strip()
    paragraph = []
    for line in lines[1:]:
        if not line.strip():
            if paragraph:
                break
            continue
        paragraph.append(line.strip())
    figures, section = [], ""
    for line in lines:
        if line.startswith("## "):
            section = line[3:].strip()
        m = re.match(r"!\[([^\]]*)\]\(figures/([\w.-]+)\.png\)", line.strip())
        if m:
            caption, name = m.groups()
            if not (OUT / "figures" / f"{name}.json").exists():
                raise SystemExit(f"{doc}: no interactive copy of {name} (rerun its phase figure script)")
            figures.append({"name": name, "caption": caption, "section": section,
                            "link": f"{REPO_URL}/blob/main/{doc}" + (f"#{anchor(section)}" if section else "")})
    summary = plain(" ".join(paragraph))
    if summary.endswith(":"):  # the paragraph introduces a list: end before that sentence
        summary = summary[: summary.rstrip(":").rfind(". ") + 1] or summary
    return {"phase": n, "title": title, "summary": summary,
            "doc": f"{REPO_URL}/blob/main/{doc}", "figures": figures}


def export_results() -> None:
    capped = capped_results()
    tables = []
    for directory, size in [(FULL_RESULTS, "full"), (capped, "capped")]:
        for path in sorted(directory.glob("phase*.csv")):
            if path.stem in SKIP:
                continue
            rows = read_csv(path)
            if not rows:
                continue
            columns = list(rows[0].keys())
            tables.append({
                "phase": int(path.stem[5]),
                "name": path.stem.split("-", 1)[1],
                "size": "full size" if size == "full" else f"capped ({capped.name})",
                "columns": columns,
                "rows": [[number(r[c]) for c in columns] for r in rows],
            })
    bundle = {"phases": [read_phase(n) for n in range(PHASE_COUNT)], "tables": tables}
    text = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(text)
    figures = sum(len(p["figures"]) for p in bundle["phases"])
    print(f"results: {figures} figures, {len(tables)} tables, {sum(len(t['rows']) for t in tables)} rows, "
          f"{len(text) / 1e6:.2f} MB")


def main() -> None:
    what = sys.argv[1:] or ["datasets", "results"]
    if "datasets" in what:
        datasets = [export_dataset(spec) for spec in DATASETS]
        manifest = {"cap": {"vectors": N, "queries": NQ}, "datasets": datasets}
        (OUT / "datasets.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        total = sum(f["bytes"] for d in datasets for f in d["files"].values())
        print(f"datasets: {total / 1e6:.1f} MB in total")
    if "results" in what:
        export_results()


if __name__ == "__main__":
    main()
