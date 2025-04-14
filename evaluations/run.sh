#!/bin/bash 
#SBATCH --job-name=ElasFlow
#SBATCH --output=ElasFlow.out
#SBATCH --error=ElasFlow.err
#SBATCH --nodes=1
#SBATCH --partition=cpu
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00

# ================ 2D Porous Media =================
rm -r Markers
python3 0_generate_mesh_marker.py -keyword 'PorousMedia'
python3 1_generate_mesh_marker.py -keyword 'PorousMedia'
python3 2_generate_mesh_marker.py -keyword 'PorousMedia'
python3 3_generate_mesh_marker.py -keyword 'PorousMedia'
rm __pycache__

# ================ 3D Porous Media =================
# rm -r Markers | No need to delete again
python3 0_generate_mesh_marker.py -dim 3 -Nmesh 25 -keyword 'PorousMedia'
mpirun -np 4 python3 4_eval_elastic_mod_3D.py -keyword 'PorousMedia'
mpirun -np 4 python3 5_eval_gassman_eqn_3D.py -keyword 'PorousMedia'
mpirun -np 4 python3 6_eval_permeability_3D.py -keyword 'PorousMedia'
rm __pycache__