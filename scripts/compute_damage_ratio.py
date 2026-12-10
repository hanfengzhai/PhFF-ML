"""Compute integral damage-ratio evolution caches (256x256 report and 512x512 dense-crack ensembles)."""

import argparse
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.surrogate import (
    PathManifest,
    compute_damage_ratio_series,
    load_damage_ratio_npz,
    load_surrogate_model,
    save_damage_ratio_npz,
    summarize_damage_ratio_series,
)

CASE_SPECS = {
    "256": {
        "data_field": "random_cracks_dir",
        "config_ids": [76, 77, 80, 81, 84, 86, 87, 94, 98, 100],
        "sensor_n": 32,
        "grid_size": 256,
        "default_npz": "damage_ratio_evolution_256_soft.npz",
    },
    "512": {
        "data_field": "dense_512_dir",
        "config_ids": list(range(1, 11)),
        "sensor_n": 64,
        "grid_size": 512,
        "default_npz": "damage_ratio_evolution_512.npz",
    },
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute or summarize 6-row integral damage-ratio evolution caches."
    )
    parser.add_argument("--config", default=None, help="Path to JSON path manifest")
    parser.add_argument("--case", choices=("256", "512"), required=True)
    parser.add_argument("--config-ids", default="", help="Optional comma-separated config ID override")
    parser.add_argument("--out-npz", default=None, help="Output NPZ path (defaults inside results_dir)")
    parser.add_argument("--summary-only", action="store_true", help="Read existing NPZ and print summary")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    manifest = PathManifest.from_json(args.config) if args.config else PathManifest.from_env()
    spec = CASE_SPECS[args.case]
    results_dir = manifest.resolve("results_dir")
    out_npz = Path(args.out_npz) if args.out_npz else results_dir / spec["default_npz"]

    if args.summary_only:
        series = load_damage_ratio_npz(out_npz)
    else:
        ml_root = manifest.resolve("ml_root")
        data_root = manifest.resolve(spec["data_field"])
        config_ids = (
            [int(tok.strip()) for tok in args.config_ids.split(",") if tok.strip()]
            if args.config_ids
            else list(spec["config_ids"])
        )
        device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
        model, cfg, u_mag_scale = load_surrogate_model(
            ml_root,
            results_dir=results_dir,
            grid_size=spec["grid_size"],
            device=device,
        )
        series = compute_damage_ratio_series(
            model,
            ml_root,
            data_root,
            config_ids,
            u_mag_scale,
            sensor_n=spec["sensor_n"],
            seq_len=int(cfg.get("seq_len", 10)),
            device=device,
            show_progress=True,
        )
        save_damage_ratio_npz(series, out_npz)
        print(f"Saved damage-ratio cache: {out_npz}")

    stats = summarize_damage_ratio_series(series, seq_len=10)
    print(
        f"[case {args.case}] n={stats['n_configs']} "
        f"bias={stats['mean_bias_pct']:+.3f}% "
        f"MAE={stats['mean_mae_pct']:.3f}% "
        f"RMSE={stats['mean_rmse_pct']:.3f}% "
        f"worst_MAE={stats['worst_mae_pct']:.3f}% (config_{stats['worst_config_id']:03d})"
    )
