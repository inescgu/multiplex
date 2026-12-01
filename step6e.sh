#!/bin/bash
#SBATCH --job-name=step6e
#SBATCH --output=slurm_logs/step6e_%j.out
#SBATCH --error=slurm_logs/step6e_%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=10G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source run_env.sh   # BUILD (default pseudobulk) sets BUILD_* paths and BUILD_TAG

echo "Export for datadivr"
echo "Running on host: $(hostname)"; echo "Starting at: $(date)"
module load Python/3.10.4-GCCcore-11.3.0
source /lisc/data/scratch/menche/ines/hidef_env/bin/activate

python step6e_export_wwiznet.py \
    --module-dir $BUILD_MODULE \
    --per-celltype-scores $BUILD_MXR/per_celltype_scores.csv \
    --provenance $BUILD_WDIR/scored_lr_edge_provenance.csv \
    --out 06_disease_module/wwiznet_export${BUILD_TAG}/data
echo "Finished at: $(date)"