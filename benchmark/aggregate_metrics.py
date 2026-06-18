#!/usr/bin/env python3
"""Aggregate benchmark metrics.json files into comparison plots."""

from __future__ import annotations

import argparse
import json
import os
from glob import glob

import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in __import__("sys").path:
    __import__("sys").path.insert(0, _REPO_ROOT)
from src.plot_style import ensure_plot_style


def _load_metrics(results_root):
    rows = []
    for path in sorted(glob(os.path.join(results_root, "*", "*", "metrics.json"))):
        with open(path) as f:
            m = json.load(f)
        m["_path"] = path
        rows.append(m)
    return rows


def _bar_plot(labels, values, ylabel, title, out_path):
    ensure_plot_style()
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5))
    x = np.arange(len(labels))
    ax.bar(x, values, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def aggregate(results_root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = _load_metrics(results_root)
    if not rows:
        print(f"No metrics.json under {results_root}")
        return

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(rows, f, indent=2)

    for suite in sorted({r["suite"] for r in rows}):
        subset = [r for r in rows if r["suite"] == suite]
        labels = [r["backbone"] for r in subset]
        r2 = [r["aggregate"]["mean_r2"] for r in subset]
        mape = [r["aggregate"]["mean_mape"] for r in subset]
        times = [r.get("train_wall_seconds", 0.0) for r in subset]
        _bar_plot(labels, r2, "Mean R²", f"{suite} suite: mean R²", os.path.join(out_dir, f"{suite}_r2.png"))
        _bar_plot(labels, mape, "Mean MAPE [%]", f"{suite} suite: mean MAPE", os.path.join(out_dir, f"{suite}_mape.png"))
        _bar_plot(labels, times, "Train wall time [s]", f"{suite} suite: train time", os.path.join(out_dir, f"{suite}_train_time.png"))
        print(f"Wrote {suite} comparison plots to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", default=os.path.join(os.path.dirname(__file__), "results"))
    parser.add_argument("--out_dir", default=os.path.join(os.path.dirname(__file__), "results", "aggregate"))
    args = parser.parse_args()
    aggregate(args.results_root, args.out_dir)


if __name__ == "__main__":
    main()
