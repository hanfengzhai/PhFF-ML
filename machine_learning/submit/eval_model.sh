#!/bin/bash
#SBATCH --job-name=EvalPhaseDispGRU
#SBATCH --output=bash_logs/EvalPhaseDispGRU_%j.out
#SBATCH --error=bash_logs/EvalPhaseDispGRU_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00

mkdir -p bash_logs
python3 ml/train_convgru.py \
  --plot_only \
  --output_dir ./results_convgru \
  --eval_config_id 51 \
  --device cuda
