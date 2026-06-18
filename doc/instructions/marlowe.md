# PhFF-GeoMat on Marlowe — step-by-step

Copy-paste each step in order. Run all `sbatch` commands from **`machine_learning/`**.

Logs: `machine_learning/bash_logs/marlowe/`.  
Default checkpoints: `machine_learning/results_convgru/` in your clone (override with scratch paths below).

Marlowe jobs need an **account** and typically use the **`preempt`** GPU partition. Default account in submit scripts: `marlowe-m000233` — change with `-A` if yours differs.

---

## Step 0 — Environment (one-time)

PyTorch comes from conda (Marlowe has no PyTorch Lmod module):

```bash
module load conda
module load python/3.12.7    # or set MARLOWE_PYTHON_MODULE in submit/marlowe/_defaults.sh
conda activate torch_env     # default in submit/env/marlowe.sh
python3 -c "import torch; print('ok', torch.cuda.is_available())"
```

If batch jobs cannot find the env:

```bash
export PYTHON_EXE=$HOME/.conda/envs/torch_env/bin/python3
export CONDA_ENV=torch_env
```

See also `machine_learning/submit/marlowe/load_modules.sh`.

---

## Step 1 — Simulation data

**Option A — data in the repo** (same as MC3):

```bash
cd ~/codes/PhFF-GeoMat.git
ls examples/ResultsDir_random_cracks/config_*/step_data.npz | wc -l
```

**Option B — data on scratch** (recommended for large transfers):

```bash
# Example layout on scratch:
# /scratch/m000233/phff/ResultsDir_random_cracks/config_XXX/...
export MARLOWE_DATA_ROOT=/scratch/m000233/phff/ResultsDir_random_cracks
ls "${MARLOWE_DATA_ROOT}"/config_*/step_data.npz | wc -l
```

512² eval data (optional):

```bash
export EVAL_512_DATA_ROOT=/scratch/m000233/phff/ResultsDir_random_cracks_512_dense10_24cracks
```

When using scratch, export before `sbatch`:

```bash
DATA_ROOT=/scratch/m000233/phff/ResultsDir_random_cracks \
OUTPUT_DIR=/scratch/m000233/phff/results_convgru \
sbatch -A marlowe-m000233 submit/marlowe/train_model.sh
```

---

## Step 2 — Train ConvGRU (256²)

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
sbatch -A marlowe-m000233 -p preempt submit/marlowe/train_model.sh
```

Skip 512 post-train diagnostics:

```bash
RUN_POST_TRAIN_512_EVAL=0 sbatch -A marlowe-m000233 submit/marlowe/train_model.sh
```

Monitor:

```bash
squeue -u $USER
tail -f bash_logs/marlowe/TrainPhaseDispGRU_<jobid>.out
```

---

## Step 3 — Regenerate eval plots

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
EVAL_CONFIG_ID=51 sbatch -A marlowe-m000233 submit/marlowe/eval_model.sh
```

With scratch output dir:

```bash
OUTPUT_DIR=/scratch/m000233/phff/results_convgru \
  sbatch -A marlowe-m000233 submit/marlowe/eval_model.sh
```

---

## Step 4 — Parity and 512 diagnostics

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning

sbatch -A marlowe-m000233 submit/marlowe/plot_only_256_parity.sh
sbatch -A marlowe-m000233 submit/marlowe/plot_damage_ratio_512.sh
sbatch -A marlowe-m000233 submit/marlowe/plot_evolution_video_512.sh
ADHOC_RECOMPUTE=1 sbatch -A marlowe-m000233 submit/marlowe/adhoc_plot_damage_ratio_512.sh
```

Login-node parity replot:

```bash
PHFF_CLUSTER=marlowe bash submit/plot_only_256_parity.sh
```

---

## Step 5 — Copy results to MC3 (optional)

Marlowe and MC3 may not allow direct `scp` between clusters. Pack on Marlowe, then pull from MC3:

```bash
# On Marlowe
cd ~/codes/PhFF-GeoMat.git/machine_learning
tar czf /scratch/m000233/phff/results_convgru_pngs.tgz results_convgru/*.png results_convgru/*.json

# On MC3 (pull)
scp hzhai@marlowe:<path>/results_convgru_pngs.tgz .
tar xzf results_convgru_pngs.tgz
```

Checkpoints (`.pth`) are gitignored; use `rsync`/`scp` for full `results_convgru/` if needed.

---

## Monitor jobs

```bash
squeue -u $USER
tail -f machine_learning/bash_logs/marlowe/<jobname>_<jobid>.out
```

**Note:** Preempt jobs can restart — use a stable `OUTPUT_DIR` on scratch so checkpoints survive resubmission.
