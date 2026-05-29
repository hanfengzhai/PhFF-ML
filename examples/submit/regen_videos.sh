#!/bin/bash
#SBATCH --job-name=RegenVids
#SBATCH --output=bash_logs/%x_%j.out
#SBATCH --error=bash_logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-L40S
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}" || exit 1
mkdir -p bash_logs

python3 examples/run/gen_random_cracks.py \
  --output_dir examples/ResultsDir_random_cracks_512_dense10_24cracks \
  --regenerate_videos \
  --regenerate_videos_force \
  --sensor_field_n 65 \
  --sensor_overlay_n 65
