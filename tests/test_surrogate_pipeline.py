"""Unit, math-parity, benchmark-aggregation, layout, and code-hygiene tests for PhFF-ML."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.surrogate import (
    FieldSpec,
    MaskLossSpec,
    PathManifest,
    SensorSpec,
    StateSpec,
    aggregate_trajectory_metrics,
    apply_sensor_operator,
    build_window_tensors,
    compute_band_metrics,
    compute_integral_damage_ratio,
    compute_mask_weights,
    compute_r2,
    compute_rmse,
    compute_step_scale,
    denormalize_vector_field,
    load_damage_ratio_npz,
    masked_vector_loss,
    normalize_vector_field,
    save_damage_ratio_npz,
    summarize_damage_ratio_series,
)
from src.visualization.style import canonical_width_in, save_locked_width


class TestSurrogatePipeline(unittest.TestCase):
    """Verify schemas, equations, models, benchmark tables, figure checks, and code hygiene."""

    def test_declarative_state_spec_works_with_arbitrary_domain_fields(self):
        """StateSpec loads non-fracture fields dynamically without hard-coded names."""
        custom_spec = StateSpec(
            fields=(
                FieldSpec(name="temp", npz_key="temperature_K", clip_bounds=(200.0, 1000.0)),
                FieldSpec(name="vx", npz_key="velocity", component_index=0, unit_scale=1.0),
                FieldSpec(name="vy", npz_key="velocity", component_index=1, unit_scale=1.0),
                FieldSpec(name="vz", npz_key="velocity", component_index=2, unit_scale=1.0),
            ),
            scalar_field_name="temp",
            vector_field_names=("vx", "vy", "vz"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "custom_traj.npz"
            temp = np.full((6, 16, 16), 500.0, dtype=np.float32)
            vel = np.ones((6, 3, 16, 16), dtype=np.float32) * 2.5
            np.savez(npz_path, temperature_K=temp, velocity=vel)

            scalar, vector = custom_spec.load_trajectory(npz_path)
            self.assertEqual(scalar.shape, (6, 16, 16))
            self.assertEqual(vector.shape, (6, 3, 16, 16))
            recon, s_k = apply_sensor_operator(vector, SensorSpec(kind="grid", param=4))
            self.assertEqual(recon.shape, (6, 3, 16, 16))
            np.testing.assert_allclose(s_k, np.sqrt(3.0 * 2.5**2), atol=1e-4)

    def test_vector_normalization_round_trip(self):
        """Normalize and denormalize recover physical displacements exactly."""
        rng = np.random.default_rng(7)
        u = rng.uniform(-0.02, 0.02, size=(5, 2, 16, 16)).astype(np.float32)
        s_k = compute_step_scale(u)
        u_norm = normalize_vector_field(u, s_k)
        self.assertGreaterEqual(float(np.min(u_norm)), 1.0 - 1e-6)
        self.assertLessEqual(float(np.max(u_norm)), 2.0 + 1e-6)
        u_rec = denormalize_vector_field(u_norm, s_k)
        np.testing.assert_allclose(u, u_rec, atol=1e-6)

    def test_sensor_operators_reproduce_constant_fields(self):
        """Grid, boundary, and scattered sensor operators reproduce a constant field."""
        field = np.zeros((4, 2, 32, 32), dtype=np.float32)
        field[:, 0] = 0.003
        field[:, 1] = -0.004
        for kind, param in (("grid", 4), ("boundary", 8), ("scattered", 9)):
            recon, s_k = apply_sensor_operator(field, SensorSpec(kind=kind, param=param, noise_std=0.0, seed=11))
            self.assertEqual(recon.shape, field.shape)
            np.testing.assert_allclose(recon, field, atol=1e-4)
            np.testing.assert_allclose(s_k, 0.005, atol=1e-4)

    def test_masked_loss_matches_solid_and_laplace_interface_equations(self):
        """compute_mask_weights and masked_vector_loss match Eqs. (10)-(11) exactly."""
        mask_spec = MaskLossSpec(tau=1.5, beta=0.05, b=0.05, gamma_int=3.0)
        phi_shift = torch.tensor([[[1.0, 1.5], [1.55, 2.0]]], dtype=torch.float32)
        w_s, w_int = compute_mask_weights(phi_shift, mask_spec)

        self.assertTrue(torch.isclose(w_s[0, 0, 1], torch.tensor(0.5), atol=1e-6))
        self.assertTrue(torch.isclose(w_int[0, 0, 1], torch.tensor(1.0), atol=1e-6))
        phi_two_b = torch.tensor([[[1.60]]], dtype=torch.float32)
        _, w_int_two_b = compute_mask_weights(phi_two_b, mask_spec)
        self.assertTrue(torch.isclose(w_int_two_b[0, 0, 0], torch.exp(torch.tensor(-2.0)), atol=1e-5))

        true_u = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
        pred_u = torch.ones((1, 2, 2, 2), dtype=torch.float32) * 2.0
        loss_val = masked_vector_loss(pred_u, true_u, phi_shift, mask_spec)
        self.assertTrue(torch.isclose(loss_val, torch.tensor(4.0), atol=1e-5))

    def test_integral_damage_ratio_and_npz_round_trip(self):
        """Integral damage ratio and 6-row NPZ cache preserve exact k >= seq_len summary metrics."""
        phi = np.full((3, 8, 8), 0.25, dtype=np.float32)
        eta = compute_integral_damage_ratio(phi)
        np.testing.assert_allclose(eta, 0.25 / 0.75, atol=1e-6)

        steps = np.arange(15, dtype=np.float32)
        gt_soft = np.linspace(0.04, 0.07, 15, dtype=np.float32)
        pred_soft = gt_soft.copy()
        pred_soft[10:] += 0.001  # +0.100% bias on predicted steps
        series = [
            {
                "config_id": 77,
                "steps": steps,
                "gt_ratio": gt_soft,
                "pred_ratio": pred_soft,
                "field_mae_pct": np.zeros(15, dtype=np.float32),
                "gt_soft": gt_soft,
                "pred_soft": pred_soft,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = save_damage_ratio_npz(series, Path(tmp) / "eta_test.npz")
            loaded = load_damage_ratio_npz(npz_path)
            stats = summarize_damage_ratio_series(loaded, seq_len=10)
            self.assertEqual(stats["n_configs"], 1)
            self.assertAlmostEqual(stats["mean_bias_pct"], 0.100, places=4)
            self.assertAlmostEqual(stats["mean_mae_pct"], 0.100, places=4)
            self.assertEqual(stats["worst_config_id"], 77)

    def test_window_packing_withholds_current_scalar_and_respects_controls(self):
        """Current-step scalar channel stays zero; zero_curr and persistence controls work."""
        phi_s = np.full((15, 8, 8), 1.2, dtype=np.float32)
        sp_mag = np.arange(15, dtype=np.float32)[:, None, None] * np.ones((1, 8, 8), dtype=np.float32)
        u_n = np.full((15, 2, 8, 8), 1.7, dtype=np.float32)
        sp_un = np.full((15, 2, 8, 8), 1.8, dtype=np.float32)

        x_phi, x_disp = build_window_tensors(phi_s, sp_mag, u_n, sp_un, step_idx=12, seq_len=10)
        self.assertTrue(np.all(x_phi[10, 1] == 0.0))
        self.assertTrue(np.all(x_disp[10, 2] == 0.0))
        np.testing.assert_allclose(x_phi[10, 0], 12.0)

        x_phi_z, x_disp_z = build_window_tensors(phi_s, sp_mag, u_n, sp_un, step_idx=12, seq_len=10, control_mode="zero_curr")
        self.assertTrue(np.all(x_phi_z[10, 0] == 0.0))
        np.testing.assert_allclose(x_disp_z[10, :2], 1.5)

        x_phi_p, _ = build_window_tensors(phi_s, sp_mag, u_n, sp_un, step_idx=12, seq_len=10, control_mode="persistence")
        np.testing.assert_allclose(x_phi_p[10, 0], 11.0)

    def test_metrics_and_aggregation_preserve_worst_case_tails(self):
        """Metrics compute exact R2/RMSE/IoU/Dice and aggregate exposes worst-case tails."""
        y = np.array([0.0, 0.2, 0.8, 1.0])
        self.assertAlmostEqual(compute_r2(y, y), 1.0, places=6)
        self.assertAlmostEqual(compute_rmse(y, y), 0.0, places=6)
        iou, dice, brmse = compute_band_metrics(y, y, thr=0.5)
        self.assertAlmostEqual(iou, 1.0, places=6)
        self.assertAlmostEqual(dice, 1.0, places=6)
        self.assertAlmostEqual(brmse, 0.0, places=6)

        agg = aggregate_trajectory_metrics([
            {"config_id": 1, "r2_phi": 0.99, "r2_ux": 0.95},
            {"config_id": 2, "r2_phi": 0.80, "r2_ux": 0.70},
        ])
        self.assertEqual(agg["n_configs"], 2)
        self.assertEqual(agg["worst_r2_phi"][0]["config_id"], 2)
        self.assertAlmostEqual(agg["r2_phi"]["min"], 0.80, places=6)

    def test_cnn2d_convgru_forward_and_parameter_budget(self):
        """Three-branch CNN2D-ConvGRU runs on 32x32 and 64x64 rasters at exact 251,619 params."""
        from src.models.param_budget import reference_budget
        from src.models.train_convgru import PhiConvGRUDispModel

        model = PhiConvGRUDispModel(image_size=256, C_hid=32, use_fno_refiner=False)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, 251619)
        self.assertEqual(n_params, reference_budget(256, 32, use_fno_refiner=False))

        model.eval()
        with torch.no_grad():
            for side in (32, 64):
                x_phi = torch.ones((1, 4, 2, side, side), dtype=torch.float32)
                x_disp = torch.ones((1, 4, 3, side, side), dtype=torch.float32)
                out, aux = model(x_phi, x_disp)
                self.assertEqual(tuple(out.shape), (1, 3, side, side))
                self.assertTrue(torch.isfinite(out).all())

    def test_benchmark_aggregators_emit_75_25_tables(self):
        """Spatial/temporal and optimizer aggregators read report R2 and emit clean 75/25 LaTeX."""
        from src.benchmark.aggregate_metrics import write_combined_latex_table
        from src.benchmark.aggregate_training_dynamics import _summarize_run, write_optimizer_latex_table

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rows = [
                {
                    "suite": "spatial",
                    "backbone": "cnn2d_convgru",
                    "gpu_name": "NVIDIA L40S",
                    "train_wall_seconds": 3600.0 * 66.22,
                    "test_config_ids": list(range(76, 101)),
                    "aggregate": {"phi_r2_mean": 0.9998},
                    "per_config": {"76": {"phi": {"r2": 0.9998}}},
                }
            ]
            comb_tex = tmp_dir / "combined.tex"
            write_combined_latex_table(rows, str(comb_tex))
            comb_text = comb_tex.read_text(encoding="utf-8")
            self.assertIn("75 training and 25 report trajectories", comb_text)
            self.assertIn("configs 76--100", comb_text)
            self.assertIn("$0.9998$", comb_text)

            run_dir = tmp_dir / "adam_ep100"
            run_dir.mkdir()
            (run_dir / "metrics.json").write_text(
                json.dumps({"train_wall_seconds": 238051.5, "aggregate": {"phi_r2_mean": 0.9997}}),
                encoding="utf-8",
            )
            run_summary = _summarize_run(
                {
                    "label": "adam_ep100",
                    "run_dir": str(run_dir),
                    "config": {"optimizer": "adam", "phi_stage_epochs": 30, "disp_stage_epochs": 60, "finetune_epochs": 10},
                    "losses": {"train_phi": [1e-4], "test_phi": [8.35e-6], "train_ux": [1e-4], "test_ux": [1.52e-5], "train_uy": [1e-4], "test_uy": [2.24e-5]},
                }
            )
            self.assertAlmostEqual(run_summary["report_phi_r2_mean"], 0.9997, places=4)
            opt_tex = tmp_dir / "optimizer.tex"
            write_optimizer_latex_table([run_summary], str(opt_tex))
            self.assertIn("$0.9997$", opt_tex.read_text(encoding="utf-8"))

    def test_path_manifest_json_and_missing_key(self):
        """PathManifest reads JSON manifests and raises a clear error on empty required paths."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "paths.json"
            cfg_file.write_text('{"ml_root": "/tmp/ml_dir", "sensitivity_dir": ""}', encoding="utf-8")
            manifest = PathManifest.from_json(cfg_file)
            self.assertEqual(manifest.resolve("ml_root"), Path("/tmp/ml_dir"))
            with self.assertRaises(ValueError):
                manifest.resolve("sensitivity_dir")

    def test_locked_width_and_opaque_rgb_png_export(self):
        """save_locked_width produces exact canonical PDF width and opaque RGB PNG."""
        import fitz
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            w_in = canonical_width_in(0.8)
            fig, ax = plt.subplots(figsize=(w_in, 3.0))
            fig.subplots_adjust(left=0.15, right=0.92, bottom=0.22, top=0.88)
            ax.plot([0, 1], [0, 1])
            pdf_out = Path(tmp) / "locked_width_test.pdf"
            png_out = Path(tmp) / "locked_width_test.png"
            save_locked_width(fig, pdf_out, png_out, tex_width_frac=0.8)
            plt.close(fig)

            doc = fitz.open(pdf_out)
            self.assertAlmostEqual(doc[0].rect.width, w_in * 72.0, delta=0.5)
            doc.close()

            with Image.open(png_out) as img:
                self.assertEqual(img.mode, "RGB")

    def test_layout_check_catches_real_overlap(self):
        """check_page_geometry flags two colliding text lines on a synthetic PDF."""
        import fitz
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from check_figure_layout import check_page_geometry

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "overlap.pdf"
            fig, ax = plt.subplots(figsize=(4.0, 2.0))
            ax.axis("off")
            ax.text(0.5, 0.5, "Label Alpha", ha="center", va="center", fontsize=15)
            ax.text(0.51, 0.505, "Label Beta", ha="center", va="center", fontsize=15)
            fig.savefig(pdf_path)
            plt.close(fig)

            doc = fitz.open(pdf_path)
            _, overlaps = check_page_geometry(doc[0])
            doc.close()
            self.assertGreaterEqual(len(overlaps), 1)

    def test_static_hygiene_paths_style_and_intuitive_naming(self):
        """Enforce zero literal user paths, zero private cluster leaks, interactive style, and intuitive names."""
        checked_dirs = [REPO_ROOT / "src" / "surrogate", REPO_ROOT / "src" / "visualization", REPO_ROOT / "scripts"]
        forbidden_code_names = (
            r"\bpaper_[a-zA-Z0-9_]*",
            r"\bmanuscript_[a-zA-Z0-9_]*",
            r"\bfig[0-9]+_[a-zA-Z0-9_]*",
            r"\bsec[0-9]+_[a-zA-Z0-9_]*",
            r"\btab[0-9]+_[a-zA-Z0-9_]*",
            r"\bc4_sparse\b",
            r"\bc1_c3_json\b",
            r"\bc3_phys_json\b",
            r"\bstage2_dirs\b",
            r"\bstage2_results\b",
        )
        for folder in checked_dirs:
            for py_file in sorted(folder.glob("*.py")):
                fname = py_file.name
                self.assertFalse(fname.startswith(("paper_", "fig", "sec", "tab", "adhoc_")), f"Non-intuitive filename: {fname}")
                text = py_file.read_text(encoding="utf-8")
                self.assertNotIn("/home/cai/hzhai", text, f"Hard-coded user path found in {py_file}")
                self.assertNotIn("marlowe-m000233", text, f"Private account ID found in {py_file}")
                for pat in forbidden_code_names:
                    match = re.search(pat, text)
                    self.assertIsNone(match, f"Non-intuitive code identifier {match} found in {py_file}")

        for py_file in sorted((REPO_ROOT / "scripts").glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn("def main(", text, f"def main() wrapper found in {py_file}")

        if (REPO_ROOT / ".git").exists():
            tracked = subprocess.check_output(
                ["git", "ls-files"], cwd=str(REPO_ROOT), text=True
            ).splitlines()
            for prefix in ("data_geomat/", "evaluations/", "doc/paper/", "paper/", "config/"):
                leaked = [p for p in tracked if p.startswith(prefix)]
                self.assertEqual(leaked, [], f"Superseded tracked paths present under {prefix}: {leaked[:3]}")
            tex_tracked = [p for p in tracked if p.endswith(".tex")]
            self.assertEqual(tex_tracked, [], f"Tracked .tex files must not be pushed: {tex_tracked}")
        else:
            for removed in (
                REPO_ROOT / "data_geomat",
                REPO_ROOT / "evaluations",
                REPO_ROOT / "doc" / "paper",
                REPO_ROOT / "paper",
                REPO_ROOT / "config",
            ):
                self.assertFalse(removed.exists(), f"Superseded path still present: {removed}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
