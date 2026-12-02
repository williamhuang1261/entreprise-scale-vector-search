#!/usr/bin/env python3
"""Plot benchmark CSVs written by `vsearch bench`.

    # recall vs. throughput, one line per index build (points = search params)
    plot.py pareto results/sift.csv --recall 10 --out docs/figures/sift-pareto.png

    # run-to-run spread of throughput for each configuration
    plot.py runs results/stability.csv --label threads,qos --out docs/figures/stability.png

    # throughput of successive runs (thermal drift under sustained load)
    plot.py trend results/sustained.csv --out docs/figures/sustained.png
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"
FULL_RESULTS = ROOT / "results"


def capped_results() -> pathlib.Path:
    """Where capped runs write their CSVs: results/n<base>-q<queries>/, as in scripts/common.sh
    (VS_MAX_BASE defaults to 10000; VS_MAX_BASE=all means full-size results in results/)."""
    cap = os.environ.get("VS_MAX_BASE", "10000")
    return FULL_RESULTS if cap == "all" else FULL_RESULTS / f"n{cap}-q{os.environ.get('VS_MAX_QUERIES', 'all')}"


def read_csv(path: pathlib.Path) -> list[dict]:
    """Rows of a CSV as dicts; empty if the file does not exist (that experiment was not run)."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# Categorical slots, assigned in this fixed order (never cycled past 8).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "legend.frameon": False, "legend.labelcolor": TEXT, "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def read_rows(paths: list[str], dataset: str | None) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            rows += [r for r in csv.DictReader(f) if not dataset or r["dataset"] == dataset]
    if not rows:
        raise SystemExit("no matching rows")
    return rows


def check_series_count(n: int) -> None:
    if n > len(SERIES):
        raise SystemExit(f"{n} series: more than {len(SERIES)} colors; filter with --dataset or split the CSV")


def pareto(args: argparse.Namespace) -> None:
    rows = read_rows(args.csv, args.dataset)
    key = f"recall@{args.recall}"
    series: OrderedDict[str, list[tuple[float, float, str]]] = OrderedDict()
    for r in rows:
        if not r.get(key):
            continue
        label = r["index"] + (f" ({r['build_params']})" if r["build_params"] else "")
        series.setdefault(label, []).append((float(r[key]), float(r["qps_mean"]), r["search_params"]))
    if not series:
        raise SystemExit(f"no rows with {key}; was the benchmark run with --k >= {args.recall}?")
    check_series_count(len(series))

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for color, (label, points) in zip(SERIES, series.items()):
        points.sort()
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
    ax.set_yscale("log")
    ax.set_xlabel(f"Recall@{args.recall}")
    ax.set_ylabel("Queries per second (log scale)")
    first = rows[0]
    ax.set_title(args.title or f"{first['dataset']}: recall vs. throughput")
    ax.text(0, 1.02, f"n={first['n']}  dim={first['dim']}  k={first['k']}  threads={first['threads']}  "
            f"commit {first['git_commit']}", transform=ax.transAxes, color=TEXT_2, fontsize=8)
    ax.legend(loc="best")
    save(fig, args.out)


def runs(args: argparse.Namespace) -> None:
    rows = read_rows(args.csv, args.dataset)
    fields = args.label.split(",")
    groups: OrderedDict[str, list[float]] = OrderedDict()
    for r in rows:
        label = "  ".join(f"{f}={r[f]}" for f in fields)
        groups.setdefault(label, []).extend(float(q) for q in r["qps_runs"].split(";") if q)

    fig, ax = plt.subplots(figsize=(7, 0.55 * len(groups) + 1.4), dpi=150)
    color = SERIES[0]
    for i, values in enumerate(groups.values()):
        mean = sum(values) / len(values)
        spread = (max(values) - min(values)) / mean * 100
        ax.scatter(values, [i] * len(values), s=36, color=color, alpha=0.7, edgecolors=SURFACE, linewidths=1, zorder=3)
        ax.plot([min(values), max(values)], [i, i], color=color, linewidth=2, alpha=0.35, zorder=2)
        ax.text(max(values), i + 0.28, f"  {mean:,.0f} QPS, range {spread:.1f}%", color=TEXT_2, fontsize=8, va="center")
    ax.set_yticks(range(len(groups)), list(groups))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xscale("log" if args.log else "linear")
    ax.set_xlabel("Queries per second, one dot per timed run" + (" (log scale)" if args.log else ""))
    ax.set_title(args.title or "Run-to-run throughput spread")
    save(fig, args.out)


def trend(args: argparse.Namespace) -> None:
    rows = read_rows(args.csv, args.dataset)
    check_series_count(len(rows))
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    for color, r in zip(SERIES, rows):
        values = [float(q) for q in r["qps_runs"].split(";") if q]
        label = f"{r['dataset']} threads={r['threads']} qos={r['qos']}"
        ax.plot(range(1, len(values) + 1), values, color=color, linewidth=2, marker="o", markersize=4,
                markeredgecolor=SURFACE, markeredgewidth=1, label=label)
        mean = sum(values) / len(values)
        ax.axhline(mean, color=TEXT_2, linewidth=1, linestyle=(0, (3, 3)))
        ax.annotate(f"mean {mean:,.1f}", xy=(1, mean), xytext=(0, -12), textcoords="offset points",
                    color=TEXT_2, fontsize=8, va="top")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Timed run (consecutive, back to back)")
    ax.set_ylabel("Queries per second")
    ax.set_title(args.title or "Throughput under sustained load")
    if len(rows) > 1:
        ax.legend(loc="lower left")
    save(fig, args.out)


def save(fig, out, rect=None) -> None:
    fig.tight_layout(rect=rect)
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"wrote {path}")


def main() -> None:
    style()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pareto", help="recall vs QPS")
    p.add_argument("csv", nargs="+")
    p.add_argument("--recall", type=int, default=10, choices=[1, 10, 100])
    p.add_argument("--dataset")
    p.add_argument("--title")
    p.add_argument("--out", required=True)
    p.set_defaults(func=pareto)
    r = sub.add_parser("runs", help="throughput spread across repeats")
    r.add_argument("csv", nargs="+")
    r.add_argument("--label", default="index,search_params", help="comma-separated CSV columns naming each row")
    r.add_argument("--dataset")
    r.add_argument("--log", action="store_true")
    r.add_argument("--title")
    r.add_argument("--out", required=True)
    r.set_defaults(func=runs)
    t = sub.add_parser("trend", help="throughput of consecutive runs")
    t.add_argument("csv", nargs="+")
    t.add_argument("--dataset")
    t.add_argument("--title")
    t.add_argument("--out", required=True)
    t.set_defaults(func=trend)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
