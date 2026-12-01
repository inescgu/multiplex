#!/bin/bash
#SBATCH --job-name=step7d_neighbors
#SBATCH --output=slurm_logs/step7d_neighbors_%j.out
#SBATCH --error=slurm_logs/step7d_neighbors_%j.err
#SBATCH --time=3:00:00
#SBATCH --mem=10G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source run_env.sh   # BUILD (default pseudobulk) sets BUILD_* paths and BUILD_TAG

echo "Step 7d: Neighbor profiles - can by run anytime after step 1"
echo "Running on host: $(hostname)"
echo "Starting at: $(date)"

module load Python/3.12.3-GCCcore-13.3.0
source /lisc/data/scratch/menche/ines/multixrank_env/bin/activate

 
python step7d_seed_layer_profile.py \
    --wdir $BUILD_WDIR \
    --output-dir 07d_module_neighbors${BUILD_TAG} \
    --disease-module-csv $BUILD_MODULE/disease_module.csv \
    --seed-csv 00_inputs/seed_genes.csv \
    --markers-csv 00_inputs/hdrg_pseudobulk_markers_all.csv

echo "Finished at: $(date)"
 