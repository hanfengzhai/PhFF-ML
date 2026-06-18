# PhFF-GeoMat on Sherlock — step-by-step

Copy-paste each step in order. Run all `sbatch` commands from **`machine_learning/`**.

Logs: `machine_learning/bash_logs/sherlock/`.  
Checkpoints / plots: `machine_learning/results_convgru/` (under your clone).

Sherlock uses the same job bodies as MC3; only SLURM headers and module/conda bootstrap differ. See [`submit/sherlock/load_modules.sh`](../../machine_learning/submit/sherlock/load_modules.sh) for default Lmod names.

---

## Step 0 — Environment

Use a conda env (or Lmod stack) with PyTorch and the project dependencies:

```bash
cd ~/codes/PhFF-GeoMat.git
module load python/3.9.0 pytorch/2.0.1 cudatoolkit/11.7.1   # confirm with module spider
conda activate <your_env>   # optional if modules suffice
python3 -c "import torch; print('ok', torch.cuda.is_available())"
```

Override module names when needed:

```bash
export PYTHON_MODULE=python/3.11.9
export PYTORCH_MODULE=pytorch/2.1.0
export CUDA_MODULE=cudatoolkit/12.1.1
```

---

## Step 1 — Simulation data

Same layout as MC3 — data lives in the repo (or a symlink):

```bash
cd ~/codes/PhFF-GeoMat.git
ls examples/ResultsDir_random_cracks/config_*/step_data.npz | wc -l
```

Optional 512² eval data:

```bash
ls examples/ResultsDir_random_cracks_512_dense10_24cracks/config_*/step_data.npz 2>/dev/null | wc -l
```

---

## Step 2 — Train ConvGRU (256²)

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
export CONDA_ENV=<your_env>    # if using conda instead of modules only
sbatch submit/sherlock/train_model.sh
```

Longer walltime if needed:

```bash
sbatch --time=100:00:00 submit/sherlock/train_model.sh
```

Monitor:

```bash
squeue -u $USER
tail -f bash_logs/sherlock/TrainPhaseDispGRU_<jobid>.out
```

---

## Step 3 — Regenerate eval plots

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
export CONDA_ENV=<your_env>
EVAL_CONFIG_ID=51 sbatch submit/sherlock/eval_model.sh
```

---

## Step 4 — Parity / 512 diagnostics

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
export CONDA_ENV=<your_env>

sbatch submit/sherlock/plot_only_256_parity.sh
sbatch submit/sherlock/plot_damage_ratio_512.sh
sbatch submit/sherlock/plot_evolution_video_512.sh
ADHOC_RECOMPUTE=1 sbatch submit/sherlock/adhoc_plot_damage_ratio_512.sh
```

Local parity replot on a login node (no sbatch):

```bash
PHFF_CLUSTER=sherlock bash submit/plot_only_256_parity.sh
```

---

## Monitor jobs

```bash
squeue -u $USER
tail -f machine_learning/bash_logs/sherlock/<jobname>_<jobid>.out
```

**Note:** Confirm GPU partition name (`gpu`) and account limits with `sinfo` / `sacctmgr` on Sherlock before large training jobs.
