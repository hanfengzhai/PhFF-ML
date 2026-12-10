#!/bin/bash
#SBATCH --job-name=FracMech
#SBATCH --output=FracMech.out
#SBATCH --error=FracMech.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00

EXAMPLES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${EXAMPLES_DIR}" || exit 1

# ================ 2D Fracture Mechanics =================
python3 run/1_fracture_slit_crack_2D.py
python3 run/2_fracture_sphere_hole_2D.py
python3 run/3_fracture_geomat_pore_2D.py

# ================ 3D (archived under to_be_del/) =================
# srun --mpi=pmix -n4 python3 to_be_del/4_fracture_slit_crack_3D.py
