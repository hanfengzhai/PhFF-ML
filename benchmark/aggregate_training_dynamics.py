#!/usr/bin/env python3
"""Aggregate training-dynamics runs into comparison plots and analysis summaries."""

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

_FONT_SIZE = 15
_PLATEAU_THRESHOLD = 0.99
_BREAKTHROUGH_RATIO = 0.1


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _load_train_config(run_dir):
    path = os.path.join(run_dir, "train_config.json")
    if os.path.isfile(path):
        return _load_json(path)
    return {}


def _discover_runs(results_root, subdir):
    runs = []
    pattern = os.path.join(results_root, subdir, "*", "train_losses.json")
    for losses_path in sorted(glob(pattern)):
        run_dir = os.path.dirname(losses_path)
        cfg = _load_train_config(run_dir)
        runs.append({"run_dir": run_dir,
                    "label": os.path.basename(run_dir),
                    "losses": _load_json(losses_path),
                    "config": cfg})
    return runs


def _stage_boundaries(config):
    if config.get("schedule_mode") != "phi_then_disp":
        return []
    p1 = int(config.get("phi_stage_epochs", 30))
    p2 = p1 + int(config.get("disp_stage_epochs", 60))
    p3 = p2 + int(config.get("finetune_epochs", 10))
    return [
        (p1, r"$\phi$ stage end"),
        (p1 + 1, "disp unlock"),
        (p2, "disp stage end"),
        (p2 + 1, "joint unlock"),
        (p3, "finetune end"),
    ]


def _plot_loss_panel(ax, runs, train_key, test_key, ylabel, title, stage_config=None):
    for run in runs:
        hist = run["losses"]
        epochs = np.arange(1, len(hist[train_key]) + 1)
        ax.plot(epochs, hist[train_key], label=f"{run['label']} train", linewidth=1.5)
        if hist.get(test_key):
            ax.plot(epochs, hist[test_key], linestyle="--", linewidth=1.5,
                    label=f"{run['label']} val")
    if stage_config:
        ymax = ax.get_ylim()[1]
        for epoch, _ in _stage_boundaries(stage_config):
            if epoch <= len(runs[0]["losses"][train_key]):
                ax.axvline(epoch, color="0.5", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Epoch", fontsize=_FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=_FONT_SIZE)
    ax.set_yscale("log")
    ax.set_title(title, fontsize=_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=_FONT_SIZE)
    ax.grid(True, alpha=0.3)


def _plot_comparison(runs, out_path, title, stage_config=None):
    ensure_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5))
    panels = (
        ("train_phi", "test_phi", r"$\mathcal{L}(\phi')$", r"Phase $\phi'$"),
        ("train_ux", "test_ux", r"$\mathcal{L}(u_x')$", r"Displacement $u_x$"),
        ("train_uy", "test_uy", r"$\mathcal{L}(u_y')$", r"Displacement $u_y$"))
    for ax, (tr, te, ylab, panel_title) in zip(axes, panels):
        _plot_loss_panel(ax, runs, tr, te, ylab, panel_title, stage_config=stage_config)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(handles)),
                   fontsize=11, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=_FONT_SIZE + 1, y=1.08)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plateau_length(values, threshold=_PLATEAU_THRESHOLD):
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return 0
    ref = float(np.max(arr))
    if ref <= 0.0:
        return 0
    tol = (1.0 - threshold) * ref
    run = 0
    best = 0
    for v in arr:
        if abs(v - ref) <= tol:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return int(best)


def _breakthrough_epoch(values, ratio=_BREAKTHROUGH_RATIO):
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return None
    start = float(arr[0])
    if start <= 0.0:
        return None
    target = start * ratio
    for i, v in enumerate(arr):
        if v <= target:
            return int(i + 1)
    return None


def _summarize_run(run):
    hist = run["losses"]
    cfg = run["config"]
    n_epochs = len(hist.get("train_phi", []))
    summary = { "label": run["label"],
                "run_dir": run["run_dir"],
                "optimizer": cfg.get("optimizer", "adam"),
                "n_epochs": n_epochs,
                "phi_stage_epochs": cfg.get("phi_stage_epochs"),
                "disp_stage_epochs": cfg.get("disp_stage_epochs"),
                "finetune_epochs": cfg.get("finetune_epochs"),
                "final_test_phi": hist["test_phi"][-1] if hist.get("test_phi") else None,
                "final_test_ux": hist["test_ux"][-1] if hist.get("test_ux") else None,
                "final_test_uy": hist["test_uy"][-1] if hist.get("test_uy") else None,
                "best_selection_metric": hist.get("best_selection_metric"),
                "ux_plateau_epochs": _plateau_length(hist.get("train_ux", [])),
                "uy_plateau_epochs": _plateau_length(hist.get("train_uy", [])),
                "ux_breakthrough_epoch": _breakthrough_epoch(hist.get("train_ux", [])),
                "uy_breakthrough_epoch": _breakthrough_epoch(hist.get("train_uy", [])),
                "checkpoints_saved": os.path.isfile(os.path.join(run["run_dir"], "checkpoint_index.json"))}
    metrics_path = os.path.join(run["run_dir"], "metrics.json")
    if os.path.isfile(metrics_path):
        metrics = _load_json(metrics_path)
        summary["train_wall_seconds"] = metrics.get("train_wall_seconds")
        summary["locked_test_phi_r2_mean"] = metrics.get("locked_test_phi_r2_mean")
    return summary


def _write_summary_markdown(summaries, out_path):
    lines = ["# Training dynamics summary",
             "",
             "Automated notes for discussing loss plateaus, staged unlocking, and grokking-like transitions.",
             "",
             "| Run | Optimizer | Epochs | Val $\\mathcal{L}(u_x)$ final | $u_x$ plateau | $u_x$ breakthrough | Checkpoints |",
             "|-----|-----------|--------|------------------------------|---------------|--------------------|-------------|"]
    for row in summaries:
        lines.append(f"| {row['label']} | {row.get('optimizer', 'adam')} | {row['n_epochs']} | "
                        f"{row['final_test_ux']:.3e} | {row['ux_plateau_epochs']} | "
                        f"{row.get('ux_breakthrough_epoch', '—')} | "
                        f"{'yes' if row['checkpoints_saved'] else 'no'} |")
    lines.extend(["",
        "## Interpretation hooks",
        "",
        "- **Staged curriculum**: displacement losses stay at the initial plateau until the "
        "$\\phi$-only stage ends; the vertical dotted lines mark stage boundaries.",
        "- **Loss plateau**: long flat regions in $u_x,u_y$ before a sharp drop suggest the "
        "optimizer is traversing a flat energy basin before finding a descent channel.",
        "- **Grokking analogy**: if validation loss drops long after training loss on $\\phi$, "
        "compare checkpoints saved at stage boundaries (`models/checkpoints/epoch_XXXX.pth`).",
        "- **Optimizer comparison**: sign-based methods (Lion) and orthogonalized updates (Muon) "
        "can change how quickly the model escapes the displacement plateau.",
        ""])
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate training-dynamics benchmark runs.")
    parser.add_argument("--results_root",
                        default=os.path.join(_REPO_ROOT, "benchmark", "results", "training_dynamics"))
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.join(args.results_root, "aggregate")
    os.makedirs(out_dir, exist_ok=True)

    epoch_runs = _discover_runs(args.results_root, "epochs")
    opt_runs = _discover_runs(args.results_root, "optimizers")
    all_runs = epoch_runs + opt_runs
    if not all_runs:
        print(f"No training-dynamics runs found under {args.results_root}")
        raise SystemExit(0)

    summaries = [_summarize_run(run) for run in all_runs]
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"runs": summaries}, f, indent=2)
    _write_summary_markdown(summaries, os.path.join(out_dir, "summary.md"))

    if epoch_runs:
        stage_cfg = epoch_runs[0]["config"]
        _plot_comparison(
            epoch_runs,
            os.path.join(out_dir, "epoch_sweep_loss.png"),
            "Epoch-length sweep (Adam, scaled 30/60/10 schedule)",
            stage_config=stage_cfg,
        )

    if opt_runs:
        stage_cfg = opt_runs[0]["config"]
        _plot_comparison(
            opt_runs,
            os.path.join(out_dir, "optimizer_sweep_loss.png"),
            f"Optimizer sweep ({stage_cfg.get('n_epochs', 100)} epochs, fixed schedule)",
            stage_config=stage_cfg,
        )

    print(f"Wrote aggregate outputs to {out_dir}")