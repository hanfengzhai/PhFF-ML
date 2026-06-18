# Train the CNN2D–ConvGRU surrogate (all clusters)

Step-by-step guide for training the **proposed** phase-field + displacement model
(three `CNN2D_ConvGRU` heads: φ, u_x, u_y) on **256×256** data.

| Item | Value |
|------|--------|
| Train configs | **1–50** |
| Default test configs (during training) | **51–55** |
| Staged schedule | φ (30 ep) → displacement (60 ep) → joint (10 ep) |
| Checkpoint | `machine_learning/results_convgru/models/best_convgru.pth` |

Submit wrappers: `machine_learning/submit/{mc3,sherlock,marlowe}/train_model.sh`  
Shared job body: `machine_learning/submit/common/train_model_run.sh`

**Always `cd machine_learning` before `sbatch`** (except where noted).

---

## Step 0 — Clone and check data

```bash
cd ~/codes/PhFF-GeoMat.git
```

Each training config needs `step_data.npz` and `phase_evolution.npz`:

```bash
ls examples/ResultsDir_random_cracks/config_*/step_data.npz | wc -l
```

Optional **512²** post-train diagnostics (field plots, damage-ratio videos):

```bash
ls examples/ResultsDir_random_cracks_512_dense10_24cracks/config_*/step_data.npz 2>/dev/null | wc -l
```

Generate 256² data if missing: `examples/run/gen_random_cracks.py` and `examples/submit/`.

---

## Step 1 — Environment (per cluster)

### MC3

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# optional: conda activate <your_env>
```

### Sherlock

```bash
module load python/3.9.0 pytorch/2.0.1 cudatoolkit/11.7.1   # confirm with module spider
conda activate <your_env>   # optional if modules suffice
python3 -c "import torch; print('ok', torch.cuda.is_available())"
```

Override modules if needed: `PYTHON_MODULE`, `PYTORCH_MODULE`, `CUDA_MODULE` (see
`machine_learning/submit/sherlock/load_modules.sh`).

### Marlowe

```bash
module load conda
module load python/3.12.7
conda activate torch_env
python3 -c "import torch; print('ok', torch.cuda.is_available())"
```

If batch jobs miss the env: `export PYTHON_EXE=$HOME/.conda/envs/torch_env/bin/python3`

---

## Step 2 — Submit training

### MC3

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
sbatch submit/mc3/train_model.sh
```

Skip automatic 512² post-train plots:

```bash
RUN_POST_TRAIN_512_EVAL=0 sbatch submit/mc3/train_model.sh
```

Logs: `bash_logs/TrainPhaseDispGRU_<jobid>.out`

### Sherlock

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
export CONDA_ENV=<your_env>
sbatch submit/sherlock/train_model.sh
```

Longer walltime: `sbatch --time=100:00:00 submit/sherlock/train_model.sh`

Logs: `bash_logs/sherlock/TrainPhaseDispGRU_<jobid>.out`

### Marlowe

**Repo data** (same paths as MC3):

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
sbatch -A marlowe-m000233 -p preempt submit/marlowe/train_model.sh
```

**Scratch data** (recommended for large datasets):

```bash
export MARLOWE_DATA_ROOT=/scratch/<account>/phff/ResultsDir_random_cracks
DATA_ROOT="${MARLOWE_DATA_ROOT}" \
OUTPUT_DIR=/scratch/<account>/phff/results_convgru \
sbatch -A marlowe-m000233 -p preempt submit/marlowe/train_model.sh
```

Logs: `bash_logs/marlowe/TrainPhaseDispGRU_<jobid>.out`

---

## Step 3 — Monitor

```bash
squeue -u $USER
tail -f machine_learning/bash_logs/*/TrainPhaseDispGRU_<jobid>.out
# MC3: machine_learning/bash_logs/TrainPhaseDispGRU_<jobid>.out
```

---

## Step 4 — Training outputs

| Artifact | Path |
|----------|------|
| Best checkpoint | `results_convgru/models/best_convgru.pth` |
| Loss curves | `results_convgru/loss_plot.png`, `train_losses.json` |
| Parity plots | `results_convgru/parity_plot_{phi,ux,uy}.png` |
| Config / norm | `results_convgru/train_config.json`, `norm_cache.json` |

When 512² data exists, Step 2 also writes field comparisons, damage-ratio evolution,
and phase-evolution videos under `results_convgru/`.

---

## Step 5 — Regenerate plots (no retraining)

From a saved checkpoint:

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
EVAL_CONFIG_ID=51 sbatch submit/<cluster>/eval_model.sh
```

Replace `<cluster>` with `mc3`, `sherlock`, or `marlowe`. On Marlowe add `-A marlowe-m000233`.

**Fast 256² overall parity** (login node, cache):

```bash
bash submit/plot_only_256_parity.sh
# or: PHFF_CLUSTER=sherlock bash submit/plot_only_256_parity.sh
```

**512² diagnostics** (optional):

```bash
sbatch submit/<cluster>/plot_damage_ratio_512.sh
sbatch submit/<cluster>/plot_evolution_video_512.sh
ADHOC_RECOMPUTE=1 sbatch submit/<cluster>/adhoc_plot_damage_ratio_512.sh
```

---

## Step 6 — Smoke test (optional)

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

## Environment variables (training)

| Variable | Purpose |
|----------|---------|
| `DATA_ROOT` | `examples/ResultsDir_random_cracks` (or scratch on Marlowe) |
| `OUTPUT_DIR` | Default `./results_convgru` |
| `RUN_POST_TRAIN_512_EVAL` | `1` (default) run 512 plots after train; `0` skip |
| `CONDA_ENV` | Sherlock/Marlowe conda env |
| `MARLOWE_DATA_ROOT` | Marlowe scratch training data |
| `EVAL_512_DATA_ROOT` | 512² eval corpus for post-train plots |

More detail: [`machine_learning/submit/README.md`](../../machine_learning/submit/README.md).
