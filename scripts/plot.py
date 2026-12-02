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
import json
import math
import os
import pathlib
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"
FULL_RESULTS = ROOT / "results"
WEB_FIGURES = ROOT / "dashboard" / "data" / "figures"  # interactive copies for the dashboard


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
    """Write the figure; a published figure (under docs/figures/) also gets an interactive copy."""
    fig.tight_layout(rect=rect)
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"wrote {path}")
    if path.resolve().parent == FIGURES.resolve():
        WEB_FIGURES.mkdir(parents=True, exist_ok=True)
        web = WEB_FIGURES / f"{path.stem}.json"
        web.write_text(json.dumps(figure_spec(fig), separators=(",", ":"), ensure_ascii=False) + "\n")


# ---- interactive copies of the figures ------------------------------------------------------------


def _num(v):
    """A float rounded to 6 significant digits (stable output), or None for NaN / infinity."""
    v = float(v)
    return float(f"{v:.6g}") if math.isfinite(v) else None


def _hex(color) -> str:
    from matplotlib.colors import to_hex
    return to_hex(color, keep_alpha=False)


def _custom_ticks(axis, lo, hi):
    """Tick positions and labels when the figure set them explicitly (e.g. category names)."""
    from matplotlib.ticker import FixedLocator
    if not isinstance(axis.get_major_locator(), FixedLocator):
        return None
    lo, hi = min(lo, hi), max(lo, hi)
    return [{"value": _num(t), "label": label.get_text()}
            for t, label in zip(axis.get_ticklocs(), axis.get_ticklabels()) if lo - 1e-9 <= t <= hi + 1e-9]


def _panel(ax) -> dict:
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    panel = {
        "title": ax.get_title("left") or ax.get_title() or ax.get_title("right"),
        "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
        "x": {"scale": ax.get_xscale(), "lim": [_num(v) for v in xlim]},
        "y": {"scale": ax.get_yscale(), "lim": [_num(v) for v in ylim]},
        "series": [], "texts": [],
    }
    for key, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        if panel[key]["scale"] == "log":
            panel[key]["base"] = _num(axis.get_transform().base)
        ticks = _custom_ticks(axis, *(xlim if key == "x" else ylim))
        if ticks is not None:
            panel[key]["ticks"] = ticks
    spec = ax.get_subplotspec()
    if spec is not None:
        panel["row"], panel["col"] = spec.rowspan.start, spec.colspan.start
    for line in ax.get_lines():
        label = line.get_label()
        style = {"label": "" if label.startswith("_") else label, "color": _hex(line.get_color()),
                 "dash": line.get_linestyle() not in ("-", "solid"), "width": _num(line.get_linewidth())}
        xs, ys = list(line.get_xdata()), list(line.get_ydata())
        if line.get_transform() == ax.get_yaxis_transform():    # axhline: a reference value
            panel["series"].append({"kind": "hline", "value": _num(ys[0]), **style})
        elif line.get_transform() == ax.get_xaxis_transform():  # axvline
            panel["series"].append({"kind": "vline", "value": _num(xs[0]), **style})
        elif line.get_linestyle() in ("None", "none", "") and line.get_marker() in ("None", "none", ""):
            continue
        else:
            panel["series"].append({"kind": "line", "marker": line.get_marker() not in ("None", "none", ""),
                                    "points": [[_num(x), _num(y)] for x, y in zip(xs, ys)], **style})
    for coll in ax.collections:
        offsets = coll.get_offsets()
        if len(offsets) == 0:
            continue
        colors = coll.get_facecolor()
        label = coll.get_label()
        panel["series"].append({"kind": "scatter", "label": "" if label.startswith("_") else label,
                                "color": _hex(colors[0]) if len(colors) else "#000000",
                                "points": [[_num(x), _num(y)] for x, y in offsets]})
    bars = [p for p in ax.patches if p.get_width() > 0 and p.get_height() > 0]
    if bars:
        horizontal = ax.yaxis.get_ticklabels() and isinstance(ax.yaxis.get_major_locator(), __import__(
            "matplotlib.ticker", fromlist=["FixedLocator"]).FixedLocator)
        items = []
        for b in bars:
            if horizontal:
                items.append({"at": _num(b.get_y() + b.get_height() / 2), "value": _num(b.get_x() + b.get_width()),
                              "color": _hex(b.get_facecolor())})
            else:
                items.append({"at": _num(b.get_x() + b.get_width() / 2), "value": _num(b.get_y() + b.get_height()),
                              "color": _hex(b.get_facecolor())})
        panel["series"].append({"kind": "bars", "orientation": "h" if horizontal else "v", "label": "", "items": items})
    for t in ax.texts:
        text = t.get_text()
        if not text:
            continue
        xy = getattr(t, "xy", None) if hasattr(t, "xyann") else t.get_position()
        coords = "data" if (hasattr(t, "xyann") or t.get_transform() == ax.transData) else "axes"
        panel["texts"].append({"text": text, "x": _num(xy[0]), "y": _num(xy[1]), "coords": coords})
    return panel


def figure_spec(fig) -> dict:
    """What a figure shows, as data: panels (subplots) with their axes, series and annotations.
    The dashboard redraws it interactively, so its numbers are exactly the published figure's."""
    fig.canvas.draw()  # resolves tick labels
    axes = [ax for ax in fig.axes if ax.get_visible() and (ax.get_lines() or ax.collections or ax.patches)]
    spec = fig.axes[0].get_subplotspec() if fig.axes else None
    grid = spec.get_gridspec().get_geometry() if spec is not None else (1, 1)
    suptitle = fig._suptitle.get_text() if getattr(fig, "_suptitle", None) else ""
    legend = []
    for leg in list(fig.legends) + [ax.get_legend() for ax in axes if ax.get_legend()]:
        for t in leg.get_texts():
            if t.get_text() not in legend:
                legend.append(t.get_text())
    return {"title": suptitle, "grid": list(grid), "legend": legend, "panels": [_panel(ax) for ax in axes]}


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
