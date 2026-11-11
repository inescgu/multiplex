#!/bin/bash
#SBATCH --job-name=step6b_diag
#SBATCH --output=slurm_logs/step6b_diag_%j.out
#SBATCH --error=slurm_logs/step6b_diag_%j.err
#SBATCH --time=3:00:00
#SBATCH --mem=35G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source run_env.sh   # BUILD (default pseudobulk) sets the BUILD_* paths
echo "Build: $BUILD"

echo "Step 6b: Investigating disease module structure"
echo "Running on host: $(hostname)"
echo "Starting at: $(date)"

module load Python/3.12.3-GCCcore-13.3.0
source /lisc/data/scratch/menche/ines/multixrank_env/bin/activate

python step6b_module_diagnostics.py \
    --output-dir $BUILD_MODULE \
    --input-dir  $BUILD_WDIR \
    --markers-csv 00_inputs/hdrg_pseudobulk_markers_all.csv \
    --celltype-gene-sets $BUILD_WDIR/celltype_gene_sets.json
    
echo "Finished at: $(date)"