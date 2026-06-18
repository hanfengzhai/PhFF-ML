# PhFF-GeoMat on MC3 — step-by-step

Copy-paste each step in order. Run all `sbatch` commands from **`machine_learning/`**.

Logs: `machine_learning/bash_logs/`.  
Checkpoints / plots: `machine_learning/results_convgru/`.

---

## Step 0 — Clone and environment

```bash
cd ~/codes/PhFF-GeoMat.git
# MC3 login nodes usually have python3 + PyTorch; optional:
# conda activate <your_env>
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Step 1 — Simulation data (256²)

Training expects FEniCS exports under `examples/ResultsDir_random_cracks/config_XXX/`, each with at least `step_data.npz` and `phase_evolution.npz`.

```bash
cd ~/codes/PhFF-GeoMat.git
ls examples/ResultsDir_random_cracks/config_*/step_data.npz | wc -l
```

Generate new data if needed (see `examples/run/gen_random_cracks.py` and `examples/submit/`).

Optional **512²** eval set (post-train diagnostics):

```bash
ls examples/ResultsDir_random_cracks_512_dense10_24cracks/config_*/step_data.npz 2>/dev/null | wc -l
```

---

## Step 2 — Train ConvGRU (256²)

Submits `ml/train_convgru.py` with the staged φ → displacement schedule. If the 512² directory from Step 1 exists, the job also runs field-comparison, damage-ratio, and phase-evolution video plots at 512² when training finishes.

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
sbatch submit/mc3/train_model.sh
```

Skip 512 post-train plots:

```bash
RUN_POST_TRAIN_512_EVAL=0 sbatch submit/mc3/train_model.sh
```

Monitor:

```bash
squeue -u $USER
tail -f bash_logs/TrainPhaseDispGRU_<jobid>.out
```

**Outputs when done:**

| Artifact | Path |
|----------|------|
| Best checkpoint | `results_convgru/models/best_convgru.pth` |
| Loss / parity | `results_convgru/loss_plot.png`, `parity_plot_{phi,ux,uy}.png` |
| Config / norm | `results_convgru/train_config.json`, `norm_cache.json` |

---

## Step 3 — Regenerate eval plots (256² test config)

Re-runs `plot_only` diagnostics from the saved checkpoint (no retraining):

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
EVAL_CONFIG_ID=51 sbatch submit/mc3/eval_model.sh
```

---

## Step 4 — Overall parity figure (cached, fast)

Local or login-node (no GPU required if cache exists):

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
bash submit/plot_only_256_parity.sh
```

Refresh cache from scratch:

```bash
bash submit/plot_only_256_parity.sh --rebuild_parity_cache
```

GPU batch alternative:

```bash
sbatch submit/mc3/plot_only_256_parity.sh
```

---

## Step 5 — 512² diagnostics (optional)

Requires `examples/ResultsDir_random_cracks_512_dense10_24cracks/` and a trained checkpoint in `results_convgru/`.

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
sbatch submit/mc3/plot_damage_ratio_512.sh
sbatch submit/mc3/plot_evolution_video_512.sh
```

**Integral (soft) damage ratio** with bias-corrected paper plots:

```bash
# From cache (fast)
python3 ml/adhoc_plot_damage_ratio_512.py

# Full recompute + soft/calibrated PNGs
sbatch submit/mc3/adhoc_plot_damage_ratio_512.sh
ADHOC_RECOMPUTE=1 sbatch submit/mc3/adhoc_plot_damage_ratio_512.sh
```

256² calibrated damage-ratio plot (test configs 76–100 subset):

```bash
python3 ml/adhoc_plot_damage_ratio_256.py
# full recompute:
python3 ml/adhoc_plot_damage_ratio_256.py --recompute --device cuda
```

---

## Step 6 — Interactive smoke test (optional)

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
python3 ml/train_convgru.py \
  --data_root ../examples/ResultsDir_random_cracks \
  --output_dir ./results_convgru_smoke \
  --train_first_config 1 --train_last_config 2 \
  --test_first_config 3 --test_last_config 3 \
  --n_epochs 2 --batch_size 1 --device cuda
```

---

## Monitor jobs

```bash
squeue -u $USER
tail -f machine_learning/bash_logs/<jobname>_<jobid>.out
```

**Note:** Step 2 must finish (or a checkpoint must already exist) before Steps 3–5.
