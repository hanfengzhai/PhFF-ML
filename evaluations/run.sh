#!/bin/bash 
#SBATCH --job-name=ElasFlow
#SBATCH --output=ElasFlow.out
#SBATCH --error=ElasFlow.err
#SBATCH --nodes=1
#SBATCH --partition=cpu
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00
mkdir log_output
# ================ 2D Porous Media =================
rm -r Markers
python3 0_generate_mesh_marker.py -keyword 'PorousMedia'
python3 1_eval_elastic_mod_2D.py -keyword 'PorousMedia'
python3 2_eval_gassman_eqn_2D.py -keyword 'PorousMedia'
python3 3_eval_permeability_2D.py -keyword 'PorousMedia'
rm -r __pycache__

# ================ 3D Porous Media =================
# rm -r Markers | No need to delete again
python3 0_generate_mesh_marker.py -dim 3 -Nmesh 50 -keyword 'PorousMedia'
python3 4_eval_elastic_mod_3D.py -keyword 'PorousMedia'
python3 5_eval_gassman_eqn_3D.py -keyword 'PorousMedia'
python3 6_eval_permeability_3D.py -keyword 'PorousMedia'
rm -r __pycache__ None

mv *.out *.err log_output