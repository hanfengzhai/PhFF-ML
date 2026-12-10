"""Run sensor sparsity, scaling/noise, history length, rollout, and resolution sensitivity suites."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.surrogate import (
    PathManifest,
    SensorSpec,
    default_fracture_state_spec,
    eval_physical_scale_transfer,
    eval_sequential_rollout_suite,
    eval_single_step_suite,
    load_surrogate_model,
)


def save_results(out_path, results, label, start_time):
    """Write incremental JSON results to disk and print elapsed time."""
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[saved] {label} ({time.time() - start_time:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run sensitivity and sequential deployment suites.")
    parser.add_argument("--config", default=None, help="Path to JSON path manifest")
    parser.add_argument("--ml-root", default=None, help="Override ML source root")
    parser.add_argument("--results-dir", default=None, help="Override trained model results directory")
    parser.add_argument("--data-root", default=None, help="Override 256x256 random-cracks dataset root")
    parser.add_argument("--dense-512-root", default=None, help="Override 512x512 dense-crack dataset root")
    parser.add_argument("--out-json", required=True, help="Output JSON path for aggregated results")
    parser.add_argument(
        "--block",
        choices=["all", "sparse_single", "rollout_grids", "rollout_layouts", "history_and_grid", "physical_scale"],
        default="all",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    manifest = PathManifest.from_json(args.config) if args.config else PathManifest.from_env()
    ml_root = manifest.resolve("ml_root", args.ml_root)
    results_dir = Path(args.results_dir) if args.results_dir else (Path(manifest.results_dir) if manifest.results_dir else None)
    data_root = manifest.resolve("random_cracks_dir", args.data_root)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("OMP_NUM_THREADS", "4")))
    torch.set_num_threads(n_threads)
    t0 = time.time()
    device = torch.device(args.device)
    state_spec = default_fracture_state_spec()
    model, _, u_mag_scale = load_surrogate_model(ml_root, results_dir=results_dir, device=device)

    report_ids = list(range(76, 101))
    rollout_ids = [76, 77, 80, 82, 92]
    results = {"block": args.block, "device": str(device), "u_mag_scale": u_mag_scale}
    print(f"[info] block={args.block}, device={device}, threads={n_threads}", flush=True)

    if args.block in ("all", "sparse_single"):
        results["baseline_32x32"] = eval_single_step_suite(
            model, data_root, report_ids, device, u_mag_scale,
            sensor_spec=SensorSpec(kind="grid", param=32), state_spec=state_spec, max_steps_per_cfg=12, show_progress=True,
        )
        save_results(out_path, results, "baseline_32x32", t0)

        sparse = {}
        for side in (16, 8, 4, 3, 2, 1):
            sparse[f"grid_{side}x{side}_Ns{side * side}"] = eval_single_step_suite(
                model, data_root, report_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=side), state_spec=state_spec, max_steps_per_cfg=12, show_progress=True,
            )
            results["sparse_single_step"] = sparse
            save_results(out_path, results, f"single_grid_{side}", t0)

        for kind in ("scattered", "boundary"):
            for N_s in (32, 16, 8, 4):
                sparse[f"{kind}_rbf_Ns{N_s}"] = eval_single_step_suite(
                    model, data_root, report_ids, device, u_mag_scale,
                    sensor_spec=SensorSpec(kind=kind, param=N_s), state_spec=state_spec, max_steps_per_cfg=12,
                )

        for mode in ("zero_curr", "persistence"):
            sparse[f"control_{mode}"] = eval_single_step_suite(
                model, data_root, report_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=32, control_mode=mode), state_spec=state_spec, max_steps_per_cfg=12,
            )

        for tag, kind, prm in (("grid32", "grid", 32), ("grid8", "grid", 8), ("grid4", "grid", 4), ("grid2", "grid", 2), ("boundary8", "boundary", 8)):
            sparse[f"sensor_only_sk_{tag}"] = eval_single_step_suite(
                model, data_root, report_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind=kind, param=prm, use_sensor_scale=True), state_spec=state_spec, max_steps_per_cfg=12,
            )

        for tag, sigma_n in (("noise_0p01mm_grid32", 1e-5), ("noise_0p05mm_grid32", 5e-5)):
            sparse[tag] = eval_single_step_suite(
                model, data_root, report_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=32, noise_std=sigma_n), state_spec=state_spec, max_steps_per_cfg=12,
            )
        results["sparse_single_step"] = sparse
        save_results(out_path, results, "sparse_single_step", t0)

    if args.block in ("all", "rollout_grids"):
        rollout_grids = {}
        for side in (32, 16, 8, 4, 3, 2, 1):
            rollout_grids[f"grid_{side}x{side}_Ns{side * side}"] = eval_sequential_rollout_suite(
                model, data_root, rollout_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=side), state_spec=state_spec, show_progress=True,
            )
            results["rollout_grids"] = rollout_grids
            save_results(out_path, results, f"rollout_grid_{side}", t0)
        for side in (32, 8, 4, 2):
            rollout_grids[f"sensor_only_sk_grid_{side}x{side}"] = eval_sequential_rollout_suite(
                model, data_root, rollout_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=side, use_sensor_scale=True), state_spec=state_spec,
            )
            results["rollout_grids"] = rollout_grids
            save_results(out_path, results, f"rollout_sk_grid_{side}", t0)

    if args.block in ("all", "rollout_layouts"):
        rollout_layouts = {}
        for kind in ("scattered", "boundary"):
            for N_s in (32, 16, 8, 4):
                rollout_layouts[f"{kind}_rbf_Ns{N_s}"] = eval_sequential_rollout_suite(
                    model, data_root, rollout_ids, device, u_mag_scale,
                    sensor_spec=SensorSpec(kind=kind, param=N_s), state_spec=state_spec,
                )
        for mode in ("zero_curr", "persistence"):
            rollout_layouts[f"control_{mode}"] = eval_sequential_rollout_suite(
                model, data_root, rollout_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=32, control_mode=mode), state_spec=state_spec,
            )
        results["rollout_layouts"] = rollout_layouts
        save_results(out_path, results, "rollout_layouts", t0)

    if args.block in ("all", "history_and_grid"):
        history_sweep = {}
        for w_len in (1, 3, 5):
            history_sweep[f"T_{w_len}"] = eval_single_step_suite(
                model, data_root, report_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=32), state_spec=state_spec, seq_len=w_len, max_steps_per_cfg=12,
            )
        results["history_window"] = history_sweep
        save_results(out_path, results, "history_window", t0)

        res_sweep = {}
        for grid_n in (128, 512, 1024):
            res_sweep[f"N_{grid_n}"] = eval_single_step_suite(
                model, data_root, report_ids, device, u_mag_scale,
                sensor_spec=SensorSpec(kind="grid", param=grid_n // 8), state_spec=state_spec, target_size=grid_n, max_steps_per_cfg=6,
            )
        results["grid_resolution"] = res_sweep
        save_results(out_path, results, "grid_resolution", t0)

    if args.block in ("all", "physical_scale"):
        scale_results = {}
        for grid_n in (128, 256, 512, 1024):
            scale_results[f"N_{grid_n}"] = eval_physical_scale_transfer(
                model, data_root, report_ids, device, u_mag_scale,
                target_size=grid_n, sensor_n=grid_n // 8, state_spec=state_spec, max_steps_per_cfg=6, show_progress=True,
            )
            results["physical_scale_transfer"] = scale_results
            save_results(out_path, results, f"scale_N_{grid_n}", t0)
        dense_root = manifest.resolve("dense_512_dir", args.dense_512_root)
        scale_results["real_512_dense"] = eval_physical_scale_transfer(
            model, dense_root, list(range(1, 11)), device, u_mag_scale,
            target_size=512, sensor_n=64, state_spec=state_spec, max_steps_per_cfg=6, show_progress=True,
        )
        results["physical_scale_transfer"] = scale_results
        save_results(out_path, results, "scale_real_512", t0)

    print(f"[done] block={args.block} finished in {time.time() - t0:.1f}s", flush=True)
