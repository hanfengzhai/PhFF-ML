#!/bin/bash
#SBATCH --job-name=FracMech
#SBATCH --output=FracMech.out
#SBATCH --error=FracMech.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00

# ================ 2D Fracture Mechanics =================
python3 1_fracture_slit_crack_2D.py # slit-like crack in 2D
python3 2_fracture_sphere_hole_2D.py # spherical hole in 2D
python3 3_fracture_geomat_pore_2D.py # geomaterial (digital rocks) in 2D
rm -r __pycache__

# ================ 3D Fracture Mechanics =================
rm -r Results*3D/
source ~/.bashrc # or ~/.bash_profile if that’s what you use
source ~/activate_fenics
srun --mpi=pmix -n4 python3 4_fracture_slit_crack_3D.py # mpirun -np 4 python3 5_fracture_geomat_pore_3D.py
rm -r __pycache__

python3 -i evaluate_training.py