#!/usr/bin/env python3
"""Native reference numbers for the dashboard playground (dashboard/data/native.json).

    .venv/bin/python scripts/export_native_reference.py

For every index type in the playground's catalog (dashboard/js/catalog.js, read through Node so the
two never disagree), runs the native build of vsearch on exactly the data the playground uses (the
first 10,000 vectors and 500 queries of each exported dataset), with the default build and every
setting of its search knob, on one thread, so the browser's single-thread numbers have a like-for-
like reference.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from plot import ROOT, read_csv  # noqa: E402

OUT = ROOT / "dashboard" / "data" / "native.json"
VSEARCH = ROOT / "build" / "vsearch"

CATALOG = """
import { INDEXES, buildSpec, knobValues, searchSpec } from "./dashboard/js/catalog.js";
const dim = Number(process.argv[1]);
console.log(JSON.stringify(INDEXES.map((e) => ({
  type: e.type,
  build: buildSpec(e, {}, dim),
  searches: e.knob ? knobValues(e, {}).map((v) => searchSpec(e, v)) : [searchSpec(e, null)],
}))));
"""


def params(spec: str) -> dict:
    return dict(p.split("=", 1) for p in spec.split(",") if p)


def main() -> None:
    datasets = json.loads((ROOT / "dashboard" / "data" / "datasets.json").read_text())
    rows, cpu = [], ""
    for d in datasets["datasets"]:
        catalog = json.loads(subprocess.run(["node", "--input-type=module", "-e", CATALOG, str(d["dim"])], cwd=ROOT,
                                            check=True, capture_output=True, text=True).stdout)
        for entry in catalog:
            with tempfile.TemporaryDirectory() as tmp:
                csv_path = f"{tmp}/bench.csv"
                # One sweep: the searches differ only in the knob, which bench takes as a|b|c.
                sweep = entry["searches"]
                if len(sweep) > 1:
                    key_values = [params(s) for s in sweep]
                    knob = next(k for k in key_values[0] if len({kv[k] for kv in key_values}) > 1)
                    fixed = {k: v for k, v in key_values[0].items() if k != knob}
                    search = ",".join([f"{knob}=" + "|".join(kv[knob] for kv in key_values)] +
                                      [f"{k}={v}" for k, v in fixed.items()])
                else:
                    search = sweep[0]
                cmd = [str(VSEARCH), "bench", f"--dataset={d['name']}", f"--index={entry['type']}",
                       f"--build={entry['build']}", f"--search={search}", f"--max-base={d['vectors']}",
                       f"--max-queries={d['queries']}", "--threads=1", "--latency-threads=1", f"--csv={csv_path}"]
                subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
                for r in read_csv(__import__("pathlib").Path(csv_path)):
                    cpu = r["cpu"]
                    rows.append({
                        "dataset": d["name"], "type": entry["type"],
                        "build": params(r["build_params"]), "search": params(r["search_params"]),
                        "recall_at_10": round(float(r["recall@10"]), 4),
                        "qps": round(float(r["qps_mean"]), 1),
                        "lat_p50_ms": round(float(r["lat_p50_ms"]), 4),
                        "dist_per_query": round(float(r["dist_per_query"]), 1),
                        "build_s": round(float(r["build_s"]), 3),
                    })
            print(f"{d['name']:10} {entry['type']:7} {len(sweep)} settings")
    OUT.write_text(json.dumps({"machine": f"{cpu}, native build, 1 thread", "rows": rows}, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows")


if __name__ == "__main__":
    main()
