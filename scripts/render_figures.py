"""Unified CLI entry point for rendering fracture surrogate figures."""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.surrogate.schema import PathManifest, default_fracture_state_spec
from src.visualization import (
    FieldRowSpec,
    MilestoneMarker,
    OverviewSpec,
    load_results_comparison_data,
    load_slit_benchmark_arrays,
    load_workflow_frames,
    render_domain_overview,
    render_loss_history,
    render_optimizer_sweep,
    render_parity_overview,
    render_results_comparison,
    render_sensitivity_summary,
    render_training_and_parity,
    render_workflow_overview,
)
from src.visualization.style import MILESTONE_PALETTE


def build_overview_figure(data_dir, output_pdf, output_png):
    """Render the boundary-value schematic, force-displacement curve, and field snapshots."""
    data = load_slit_benchmark_arrays(str(data_dir), grid_n=256)
    idx_map = data["idx_map"]
    milestones = [
        MilestoneMarker(r"$t_0$", idx_map["t0"], MILESTONE_PALETTE[0]),
        MilestoneMarker(r"$t_1$", idx_map["t1"], MILESTONE_PALETTE[1]),
        MilestoneMarker(r"$t_2$", idx_map["t2"], MILESTONE_PALETTE[2]),
        MilestoneMarker(r"$t_3$", idx_map["t3"], MILESTONE_PALETTE[3]),
    ]
    field_rows = [
        FieldRowSpec(label=r"$\phi$", cmap="Greys", vmin=0.0, vmax=1.0, extractor=lambda s, i: s[i]["phi"]),
        FieldRowSpec(label=r"$u_x$ [mm]", cmap="RdBu_r", symmetric=True, extractor=lambda s, i: s[i]["ux"]),
        FieldRowSpec(label=r"$u_y$ [mm]", cmap="Purples", vmin=0.0, vmax=0.80, extractor=lambda s, i: s[i]["uy"]),
    ]
    spec = OverviewSpec(
        domain_extent=(-0.5, 0.5, -0.5, 0.5),
        domain_length_label=r"$L = 1\,\mathrm{m}$",
        precrack_segment=((-0.5, 0.0), (0.0, 0.0)),
        precrack_label=r"$\phi = 1$",
        top_bc_label=r"$u_y = t\,u_r$",
        bottom_bc_label=r"$\mathbf{u} = \mathbf{0}$",
        response_xlabel=r"$u_y$ [mm]",
        response_ylabel=r"$F_y$ [N]",
        milestones=milestones,
        field_rows=field_rows,
    )
    render_domain_overview(data, spec, output_pdf=str(output_pdf), output_png=str(output_png))


def build_results_figure(ml_root, results_dir, data_root, eta_npz, rep_config_id, sensor_n, eta_legend_loc, output_pdf, output_png):
    """Render unified field comparison and integral damage evolution eta(t)."""
    data = load_results_comparison_data(
        ml_root=str(ml_root),
        results_dir=str(results_dir),
        data_root=str(data_root),
        eta_npz_path=str(eta_npz),
        rep_config_id=rep_config_id,
        sensor_n=sensor_n,
        device="cpu",
        state_spec=default_fracture_state_spec(),
    )
    field_specs = [
        FieldRowSpec(label=r"$\phi$", cmap="Greys", vmin=0.0, vmax=1.0),
        FieldRowSpec(label=r"$u_x$ [mm]", cmap="RdBu_r", symmetric=True),
        FieldRowSpec(label=r"$u_y$ [mm]", cmap="Purples", vmin=0.0),
    ]
    render_results_comparison(
        data,
        field_specs=field_specs,
        output_pdf=str(output_pdf),
        output_png=str(output_png),
        eta_legend_loc=eta_legend_loc,
    )


def resolve_outputs(figure_choice, default_stem, out_dir, out_pdf_cli, out_png_cli):
    """Choose explicit CLI output paths for single figures or structured paths under out_dir."""
    if figure_choice == "all":
        return out_dir / f"{default_stem}.pdf", out_dir / f"{default_stem}.png"
    pdf_path = Path(out_pdf_cli) if out_pdf_cli else out_dir / f"{default_stem}.pdf"
    png_path = Path(out_png_cli) if out_png_cli else pdf_path.with_suffix(".png")
    return pdf_path, png_path


def find_sensitivity_file(sensitivity_dir, *candidates):
    """Return the first matching JSON archive under sensitivity_dir."""
    for name in candidates:
        path = sensitivity_dir / name
        if path.exists():
            return path
    return sensitivity_dir / candidates[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render fracture surrogate figures from a JSON path manifest.")
    parser.add_argument(
        "--figure",
        choices=[
            "domain_overview",
            "surrogate_workflow",
            "loss_history",
            "parity_overview",
            "training_and_parity",
            "sensitivity_summary",
            "optimizer_sweep",
            "results_256",
            "results_512",
            "all",
        ],
        default="domain_overview",
    )
    parser.add_argument("--config", default=None, help="Path to JSON manifest (see config/figures.example.json)")
    parser.add_argument("--data-dir", default=None, help="Override slit demo directory")
    parser.add_argument("--ml-root", default=None, help="Override ML source directory")
    parser.add_argument("--out-dir", default=None, help="Override default output directory")
    parser.add_argument("--out-pdf", default=None, help="Explicit output PDF path (single-figure mode)")
    parser.add_argument("--out-png", default=None, help="Explicit output PNG path (single-figure mode)")
    args = parser.parse_args()

    manifest = PathManifest.from_json(args.config) if args.config else PathManifest.from_env()
    out_dir = Path(args.out_dir) if args.out_dir else Path(manifest.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_spec = default_fracture_state_spec()

    if args.figure in ("domain_overview", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "domain_overview", out_dir, args.out_pdf, args.out_png)
        build_overview_figure(manifest.resolve("slit_demo_dir", args.data_dir), output_pdf, output_png)

    if args.figure in ("surrogate_workflow", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "surrogate_workflow", out_dir, args.out_pdf, args.out_png)
        random_cracks_dir = manifest.resolve("random_cracks_dir")
        frames = load_workflow_frames(
            random_cracks_dir / "config_077" / "step_data.npz",
            history_indices=(155, 160, 164),
            target_index=165,
            coarse_n=32,
            state_spec=state_spec,
        )
        workflow_specs = [
            FieldRowSpec(label=r"$\phi$", cmap="Greys", vmin=0.0, vmax=1.0),
            FieldRowSpec(label=r"$u_x$", cmap="RdBu_r", symmetric=True),
            FieldRowSpec(label=r"$u_y$", cmap="Purples", vmin=0.0),
        ]
        render_workflow_overview(frames, field_specs=workflow_specs, output_pdf=output_pdf, output_png=output_png)

    if args.figure in ("loss_history", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "loss_history", out_dir, args.out_pdf, args.out_png)
        results_dir = manifest.resolve("results_dir")
        render_loss_history(results_dir / "train_losses.json", output_pdf=output_pdf, output_png=output_png)

    if args.figure in ("parity_overview", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "parity_overview", out_dir, args.out_pdf, args.out_png)
        results_dir = manifest.resolve("results_dir")
        render_parity_overview(results_dir / "parity_overall_256_cache.npz", output_pdf=output_pdf, output_png=output_png)

    if args.figure in ("training_and_parity", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "training_and_parity", out_dir, args.out_pdf, args.out_png)
        results_dir = manifest.resolve("results_dir")
        sensitivity_dir = Path(manifest.sensitivity_dir) if manifest.sensitivity_dir else out_dir
        render_training_and_parity(
            results_dir / "train_losses.json",
            results_dir / "parity_overall_256_cache.npz",
            output_pdf=output_pdf,
            output_png=output_png,
            fast_cache_npz=sensitivity_dir / "parity_8k_cache.npz",
        )

    if args.figure in ("sensitivity_summary", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "sensitivity_summary", out_dir, args.out_pdf, args.out_png)
        sensitivity_dir = manifest.resolve("sensitivity_dir")
        render_sensitivity_summary(
            find_sensitivity_file(sensitivity_dir, "sensor_sparsity_single.json", "res_c4_and_sparse_single.json"),
            find_sensitivity_file(sensitivity_dir, "history_and_grid.json", "res_c1_and_c3.json"),
            find_sensitivity_file(sensitivity_dir, "physical_scale_transfer.json", "res_c3_physical_scale.json"),
            output_pdf=output_pdf,
            output_png=output_png,
        )

    if args.figure in ("optimizer_sweep", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "optimizer_sweep", out_dir, args.out_pdf, args.out_png)
        opt_root = manifest.resolve("optimizer_root")
        render_optimizer_sweep(
            [
                ("Adam", opt_root / "adam_ep100", "#2b5c8f"),
                ("Muon", opt_root / "muon_ep100", "#009e73"),
                ("SGD", opt_root / "sgd_ep100", "#b42318"),
            ],
            output_pdf=output_pdf,
            output_png=output_png,
        )

    if args.figure in ("results_256", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "results_256", out_dir, args.out_pdf, args.out_png)
        results_dir = manifest.resolve("results_dir")
        build_results_figure(
            ml_root=manifest.resolve("ml_root", args.ml_root),
            results_dir=results_dir,
            data_root=manifest.resolve("random_cracks_dir"),
            eta_npz=results_dir / "damage_ratio_evolution_256_soft.npz",
            rep_config_id=77,
            sensor_n=32,
            eta_legend_loc="upper right",
            output_pdf=output_pdf,
            output_png=output_png,
        )

    if args.figure in ("results_512", "all"):
        output_pdf, output_png = resolve_outputs(args.figure, "results_512", out_dir, args.out_pdf, args.out_png)
        results_dir = manifest.resolve("results_dir")
        build_results_figure(
            ml_root=manifest.resolve("ml_root", args.ml_root),
            results_dir=results_dir,
            data_root=manifest.resolve("dense_512_dir"),
            eta_npz=results_dir / "damage_ratio_evolution_512.npz",
            rep_config_id=7,
            sensor_n=64,
            eta_legend_loc="lower right",
            output_pdf=output_pdf,
            output_png=output_png,
        )
