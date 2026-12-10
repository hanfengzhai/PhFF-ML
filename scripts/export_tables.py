"""Export and verify all quantitative summary tables from saved training, benchmark, and sensitivity runs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.surrogate import PathManifest, load_damage_ratio_npz, summarize_damage_ratio_series


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt_sci(val):
    mant, exp = f"{float(val):.2e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def compute_report_distribution(metrics_json_path):
    """Compute per-trajectory R^2 distribution across all 25 report runs (Table 1)."""
    payload = _load_json(metrics_json_path)
    per_cfg = payload.get("per_config") or {}
    rows = {}
    for field in ("phi", "ux", "uy"):
        pairs = [(int(cid), float(entry[field]["r2"])) for cid, entry in per_cfg.items() if field in entry]
        vals = np.asarray([val for _, val in pairs], dtype=np.float64)
        worst_cid, worst_val = min(pairs, key=lambda item: item[1])
        rows[field] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "p10": float(np.percentile(vals, 10)),
            "median": float(np.median(vals)),
            "p90": float(np.percentile(vals, 90)),
            "worst_r2": float(worst_val),
            "worst_config_id": int(worst_cid),
            "n_configs": len(pairs),
        }
    return rows


def compute_speedup_table(cpu_json_path, gpu_json_path):
    """Combine archival FEM wall time with CPU and GPU rollout timing (Table 2)."""
    cpu_rows = _load_json(cpu_json_path)["results"]
    gpu_by_id = {int(r["config_id"]): r for r in _load_json(gpu_json_path)["results"]}
    combined = []
    for idx, crow in enumerate(cpu_rows, start=1):
        cid = int(crow["config_id"])
        grow = gpu_by_id[cid]
        fem_h = float(crow["fem_wall_seconds"]) / 3600.0
        cpu_s = float(crow["surrogate_wall_seconds"])
        gpu_s = float(grow["surrogate_wall_seconds"])
        combined.append(
            {
                "sim_index": idx,
                "config_id": cid,
                "steps": int(crow["n_steps"]),
                "fem_hours": fem_h,
                "cpu_seconds": cpu_s,
                "cpu_ratio": float(crow["fem_wall_seconds"]) / max(cpu_s, 1e-9),
                "gpu_seconds": gpu_s,
                "gpu_ratio": float(grow["fem_wall_seconds"]) / max(gpu_s, 1e-9),
            }
        )
    summary = {
        "mean_steps": float(np.mean([r["steps"] for r in combined])),
        "mean_fem_hours": float(np.mean([r["fem_hours"] for r in combined])),
        "mean_cpu_seconds": float(np.mean([r["cpu_seconds"] for r in combined])),
        "mean_cpu_ratio": float(np.mean([r["cpu_ratio"] for r in combined])),
        "mean_gpu_seconds": float(np.mean([r["gpu_seconds"] for r in combined])),
        "mean_gpu_ratio": float(np.mean([r["gpu_ratio"] for r in combined])),
    }
    return {"rows": combined, "mean": summary}


def compute_optimizer_sweep(opt_root):
    """Summarize Adam, Muon, and SGD 100-epoch runs (Table C.1)."""
    rows = []
    for label, dirname in (("Adam", "adam_ep100"), ("Muon", "muon_ep100"), ("SGD", "sgd_ep100")):
        run_dir = Path(opt_root) / dirname
        metrics = _load_json(run_dir / "metrics.json")
        losses = _load_json(run_dir / "train_losses.json")
        test_phi = float(losses["test_phi"][-1])
        test_ux = float(losses["test_ux"][-1])
        test_uy = float(losses["test_uy"][-1])
        rows.append(
            {
                "optimizer": label,
                "phi_r2": float(metrics["aggregate"]["phi_r2_mean"]),
                "report_loss_phi": test_phi,
                "report_loss_ux": test_ux,
                "report_loss_uy": test_uy,
                "hours": float(metrics["train_wall_seconds"]) / 3600.0,
                "stable": bool(np.isfinite([test_phi, test_ux, test_uy]).all()),
            }
        )
    return rows


def compute_architecture_benchmark(benchmark_root):
    """Summarize matched-budget Spatial and Temporal backbone suites (Table C.2)."""
    order = (
        ("cnn2d_convgru", "CNN2D--ConvGRU (baseline)"),
        ("fno2d_convgru", "FNO2D--ConvGRU"),
        ("deeponet_convgru", "DeepONet--ConvGRU"),
        ("pointnet_convgru", "PointNet--ConvGRU"),
        ("cnn2d_gru", "CNN2D--GRU"),
        ("cnn2d_lstm", "CNN2D--LSTM"),
        ("cnn2d_rnn", "CNN2D--RNN"),
        ("cnn2d_ode", "CNN2D--Neural ODE"),
    )
    rows = []
    for key, label in order:
        entry = {"backbone": key, "label": label, "spatial": None, "temporal": None}
        for suite in ("spatial", "temporal"):
            mp = Path(benchmark_root) / suite / key / "metrics.json"
            if mp.is_file():
                m = _load_json(mp)
                r2 = float(m["aggregate"]["phi_r2_mean"])
                entry[suite] = {
                    "phi_r2": r2,
                    "hours": float(m["train_wall_seconds"]) / 3600.0,
                    "passed": bool(r2 >= 0.99),
                }
        rows.append(entry)
    return rows


def compute_sensitivity_highlights(sensitivity_dir):
    """Extract key zero-shot sensitivity and rollout-drift diagnostics from saved JSON suites."""
    sdir = Path(sensitivity_dir)
    out = {}

    def _pick(*names):
        for name in names:
            p = sdir / name
            if p.is_file():
                return _load_json(p)
        return None

    sparse_obj = _pick("sensor_sparsity_single.json", "res_c4_and_sparse_single.json")
    if sparse_obj:
        base = sparse_obj["baseline_32x32"]
        sp = sparse_obj["sparse_single_step"]
        out["baseline_32x32"] = {
            "iou_mean": base["iou_0p5"]["mean"],
            "iou_min": base["iou_0p5"]["min"],
            "ux_r2": base["r2_ux"]["mean"],
            "uy_r2": base["r2_uy"]["mean"],
        }
        for key in (
            "grid_8x8_Ns64",
            "grid_4x4_Ns16",
            "grid_2x2_Ns4",
            "grid_1x1_Ns1",
            "boundary_rbf_Ns4",
            "boundary_rbf_Ns8",
            "boundary_rbf_Ns16",
            "boundary_rbf_Ns32",
            "control_zero_curr",
            "sensor_only_sk_grid32",
            "sensor_only_sk_grid8",
            "sensor_only_sk_grid4",
            "sensor_only_sk_boundary8",
            "noise_0p01mm_grid32",
            "noise_0p05mm_grid32",
        ):
            if key in sp:
                out[key] = {
                    "iou_mean": sp[key]["iou_0p5"]["mean"],
                    "ux_r2": sp[key]["r2_ux"]["mean"],
                    "uy_r2": sp[key]["r2_uy"]["mean"],
                }

    hist_obj = _pick("history_and_grid.json", "res_c1_and_c3.json")
    if hist_obj:
        hw = hist_obj.get("history_window") or hist_obj.get("C1_history_truncation") or {}
        out["history_window"] = {
            k: {"iou_mean": v["iou_0p5"]["mean"], "uy_r2": v["r2_uy"]["mean"]}
            for k, v in hw.items()
        }

    scale_obj = _pick("physical_scale_transfer.json", "res_c3_physical_scale.json")
    if scale_obj:
        ps = scale_obj.get("physical_scale_transfer") or scale_obj.get("C3_physical_scale") or {}
        out["physical_scale_transfer"] = {
            k: {
                "iou_mean": v["iou_0p5"]["mean"],
                "ux_r2": v["r2_ux"]["mean"],
                "uy_r2": v["r2_uy"]["mean"],
            }
            for k, v in ps.items()
        }

    rollout_obj = _pick("rollout_grids.json", "res_rollout_grids.json")
    if rollout_obj and "rollout_grids" in rollout_obj:
        rg = rollout_obj["rollout_grids"]
        out["closed_loop_rollout_eta_mae_pct"] = {
            k: rg[k]["eta_mae_pct"]["mean"]
            for k in ("grid_32x32_Ns1024", "grid_16x16_Ns256", "grid_8x8_Ns64", "grid_4x4_Ns16")
            if k in rg and "eta_mae_pct" in rg[k]
        }

    return out


def render_report_distribution_tex(dist_rows):
    """Format Table 1 LaTeX table at exact \\normalsize."""
    field_tex = {"phi": r"$\phi$", "ux": r"$u_x$", "uy": r"$u_y$"}
    lines = [
        r"\begin{table}[htbp]",
        r"\normalsize",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\centering",
        r"\caption{Distribution of per-trajectory $R^2$ across all $25$ report trajectories for CNN2D--ConvGRU.}",
        r"\label{tab:report_distribution}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc}",
        r"\toprule",
        r"Field & Mean & Std.\ dev. & 10th pct. & Median & 90th pct. & Worst case (trajectory) \\",
        r"\midrule",
    ]
    for key in ("phi", "ux", "uy"):
        r = dist_rows[key]
        lines.append(
            f"{field_tex[key]} & ${r['mean']:.4f}$ & ${r['std']:.4f}$ & ${r['p10']:.4f}$ & "
            f"${r['median']:.4f}$ & ${r['p90']:.4f}$ & ${r['worst_r2']:.4f}$ ({r['worst_config_id']}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""])
    return "\n".join(lines)


def render_speedup_tex(speedup_data):
    """Format Table 2 LaTeX table at exact \\normalsize."""
    lines = [
        r"\begin{table}[htbp]",
        r"\normalsize",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\centering",
        r"\caption{Marginal inference wall time versus archival forward FEM runtime for ten evaluated $256\times256$ report trajectories.}",
        r"\label{tab:rollout_speedup_256}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}r r r r r r r}",
        r"\toprule",
        r"Simulation & Steps & FEM [h] & Time CPU [s] & Ratio CPU & Time GPU [s] & Ratio GPU \\",
        r"\midrule",
    ]
    for r in speedup_data["rows"]:
        lines.append(
            f"{r['sim_index']} & {r['steps']} & {r['fem_hours']:.2f} & {r['cpu_seconds']:.1f} & "
            f"{r['cpu_ratio']:.0f}$\\times$ & {r['gpu_seconds']:.1f} & {r['gpu_ratio']:.0f}$\\times$ \\\\"
        )
    m = speedup_data["mean"]
    lines.extend(
        [
            r"\midrule",
            f"Mean & {m['mean_steps']:.1f} & {m['mean_fem_hours']:.2f} & {m['mean_cpu_seconds']:.1f} & "
            f"{m['mean_cpu_ratio']:.0f}$\\times$ & {m['mean_gpu_seconds']:.1f} & {m['mean_gpu_ratio']:.0f}$\\times$ \\\\",
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def render_optimizer_tex(opt_rows):
    """Format Table C.1 LaTeX table at exact \\normalsize."""
    lines = [
        r"\begin{table}[htbp]",
        r"\normalsize",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\centering",
        r"\caption{Optimizer sweep for the baseline CNN2D--ConvGRU model comparing Adam, Muon, and SGD over $100$ epochs ($30$/$60$/$10$ schedule) on the $75$ training and $25$ report trajectories using a single NVIDIA L40S GPU.}",
        r"\label{tab:optimizer_sweep}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc}",
        r"\toprule",
        r"Optimizer & $\phi$ $R^2$ & Report $\mathcal{L}(\phi')$ & Report $\mathcal{L}(\widetilde{u}_x)$ & Report $\mathcal{L}(\widetilde{u}_y)$ & Time [h] & Stable \\",
        r"\midrule",
    ]
    for r in opt_rows:
        mark = r"\benchpass" if r["stable"] else r"\benchfail"
        lines.append(
            f"{r['optimizer']} & ${r['phi_r2']:.4f}$ & {_fmt_sci(r['report_loss_phi'])} & "
            f"{_fmt_sci(r['report_loss_ux'])} & {_fmt_sci(r['report_loss_uy'])} & "
            f"${r['hours']:.1f}$ & {mark} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""])
    return "\n".join(lines)


def render_benchmark_tex(bench_rows):
    """Format Table C.2 LaTeX table at exact \\normalsize."""
    lines = [
        r"\begin{table}[htbp]",
        r"\normalsize",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\centering",
        r"\caption{Controlled architecture benchmark comparing spatial encoders paired with ConvGRU (Spatial suite, left) and temporal sequence models paired with the CNN2D encoder (Temporal suite, right) under a matched $\approx2.52\times10^5$-parameter budget on $75$ training and $25$ report trajectories over $100$ epochs on a single NVIDIA L40S GPU.}",
        r"\label{tab:benchmark_combined}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Spatial} & \multicolumn{3}{c}{Temporal} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Backbone & $\phi$ $R^2$ & Time [h] & Pass & $\phi$ $R^2$ & Time [h] & Pass \\",
        r"\midrule",
    ]
    for r in bench_rows:
        cells = []
        for suite in ("spatial", "temporal"):
            sub = r[suite]
            if sub is None:
                cells.extend(["--", "--", "--"])
            else:
                mark = r"\benchpass" if sub["passed"] else r"\benchfail"
                cells.extend([f"${sub['phi_r2']:.4f}$", f"${sub['hours']:.2f}$", mark])
        lines.append(f"{r['label']} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export all quantitative summary tables from saved artifacts.")
    parser.add_argument("--config", default=None, help="Path to JSON manifest (see config/figures.example.json)")
    parser.add_argument("--out-dir", default="outputs/tables", help="Output directory for JSON and LaTeX tables")
    args = parser.parse_args()

    manifest = PathManifest.from_json(args.config) if args.config else PathManifest.from_env()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results_dir = manifest.resolve("results_dir")
    bench_root = manifest.resolve("benchmark_root")
    opt_root = manifest.resolve("optimizer_root")
    sens_dir = manifest.resolve("sensitivity_dir")

    summary = {}

    spatial_base = bench_root / "spatial" / "cnn2d_convgru" / "metrics.json"
    if spatial_base.is_file():
        summary["report_distribution"] = compute_report_distribution(spatial_base)
        (out_dir / "report_distribution.tex").write_text(
            render_report_distribution_tex(summary["report_distribution"]), encoding="utf-8"
        )

    for tag, fname in (("damage_ratio_256", "damage_ratio_evolution_256_soft.npz"), ("damage_ratio_512", "damage_ratio_evolution_512.npz")):
        npz_path = results_dir / fname
        if npz_path.is_file():
            summary[tag] = summarize_damage_ratio_series(load_damage_ratio_npz(npz_path), seq_len=10)

    cpu_speedup = bench_root / "rollout_speedup" / "rollout_speedup_256.json"
    gpu_speedup = bench_root / "rollout_speedup_gpu" / "rollout_speedup_256.json"
    if cpu_speedup.is_file() and gpu_speedup.is_file():
        summary["rollout_speedup_256"] = compute_speedup_table(cpu_speedup, gpu_speedup)
        (out_dir / "rollout_speedup_256.tex").write_text(
            render_speedup_tex(summary["rollout_speedup_256"]), encoding="utf-8"
        )

    if (opt_root / "adam_ep100" / "metrics.json").is_file():
        summary["optimizer_sweep"] = compute_optimizer_sweep(opt_root)
        (out_dir / "optimizer_sweep.tex").write_text(
            render_optimizer_tex(summary["optimizer_sweep"]), encoding="utf-8"
        )

    if (bench_root / "spatial").is_dir() and (bench_root / "temporal").is_dir():
        summary["architecture_benchmark"] = compute_architecture_benchmark(bench_root)
        (out_dir / "benchmark_combined.tex").write_text(
            render_benchmark_tex(summary["architecture_benchmark"]), encoding="utf-8"
        )

    if sens_dir.is_dir():
        summary["sensitivity"] = compute_sensitivity_highlights(sens_dir)

    (out_dir / "tables_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote tables and summary JSON to {out_dir}")
    for section, payload in summary.items():
        if section == "report_distribution":
            print("\n[Table 1] Report-set per-trajectory R^2 (25 trajectories):")
            for field, r in payload.items():
                print(f"  {field:3s}: mean={r['mean']:.4f} std={r['std']:.4f} p10={r['p10']:.4f} med={r['median']:.4f} p90={r['p90']:.4f} worst={r['worst_r2']:.4f} ({r['worst_config_id']})")
        elif section in ("damage_ratio_256", "damage_ratio_512"):
            print(
                f"\n[{section}] n={payload['n_configs']} "
                f"bias={payload['mean_bias_pct']:+.3f}% MAE={payload['mean_mae_pct']:.3f}% "
                f"RMSE={payload['mean_rmse_pct']:.3f}% worst_MAE={payload['worst_mae_pct']:.3f}% "
                f"(config_{payload['worst_config_id']:03d})"
            )
        elif section == "rollout_speedup_256":
            m = payload["mean"]
            print(
                f"\n[Table 2] Rollout speedup (10 runs): mean steps={m['mean_steps']:.1f}, "
                f"FEM={m['mean_fem_hours']:.2f}h, CPU={m['mean_cpu_seconds']:.1f}s ({m['mean_cpu_ratio']:.0f}x), "
                f"GPU={m['mean_gpu_seconds']:.1f}s ({m['mean_gpu_ratio']:.0f}x)"
            )
        elif section == "optimizer_sweep":
            print("\n[Table C.1] Optimizer sweep:")
            for r in payload:
                print(
                    f"  {r['optimizer']:4s}: phi_R2={r['phi_r2']:.4f} "
                    f"L_phi={r['report_loss_phi']:.2e} L_ux={r['report_loss_ux']:.2e} "
                    f"L_uy={r['report_loss_uy']:.2e} time={r['hours']:.1f}h stable={r['stable']}"
                )
        elif section == "architecture_benchmark":
            print("\n[Table C.2] Architecture benchmark:")
            for r in payload:
                sp = f"{r['spatial']['phi_r2']:.4f} ({r['spatial']['hours']:.2f}h)" if r["spatial"] else "--"
                te = f"{r['temporal']['phi_r2']:.4f} ({r['temporal']['hours']:.2f}h)" if r["temporal"] else "--"
                print(f"  {r['label']:26s} | Spatial: {sp:17s} | Temporal: {te}")
