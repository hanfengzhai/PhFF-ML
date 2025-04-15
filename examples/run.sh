#!/bin/bash 
#SBATCH --job-name=FracMech
#SBATCH --output=FracMech.out
#SBATCH --error=FracMech.err
#SBATCH --nodes=1
#SBATCH --partition=cpu
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00

# ================ 2D Fracture Mechanics =================
# mpirun -np 4 python3 1_fracture_slit_crack_2D.py # slit-like crack in 2D
# mpirun -np 4 python3 2_fracture_sphere_hole_2D.py # spherical hole in 2D
# mpirun -np 4 python3 3_fracture_geomat_pore_2D.py # geomaterial (digital rocks) in 2D
# rm -r __pycache__

# ================ 3D Fracture Mechanics =================
rm -r Results*3D/
mpirun -np 4 python3 4_fracture_slit_crack_3D.py
# mpirun -np 4 python3 5_fracture_geomat_pore_3D.py
rm -r __pycache__