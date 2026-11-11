#!/bin/bash
#SBATCH --job-name=step6_dm
#SBATCH --output=slurm_logs/step6_dm_%j.out
#SBATCH --error=slurm_logs/step6_dm_%j.err
#SBATCH --time=10:00:00
#SBATCH --mem=8G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source run_env.sh   # BUILD (default pseudobulk) sets the BUILD_* paths
echo "Build: $BUILD"

echo "Step 6: Building disease module"
echo "Running on host: $(hostname)"
echo "Starting at: $(date)"

module load Python/3.12.3-GCCcore-13.3.0
source /lisc/data/scratch/menche/ines/multixrank_env/bin/activate

# unreachable seeds, written by step5 (empty file = none)
EXCL=$BUILD_WDIR/seeds/excluded_seeds.txt
[ -f "$EXCL" ] || { echo "ERROR: $EXCL missing -- run step5 first"; exit 1; }

python step6_build_disease_module.py \
    --scores $BUILD_MXR/gene_rwr_scores.csv \
    --per-celltype-scores $BUILD_MXR/per_celltype_scores.csv \
    --input-dir $BUILD_WDIR \
    --output-dir $BUILD_MODULE \
    --connectivity all \
    --k 200 \
    --max-bridge 30000 \
    --lcc-per-layer \
    --exclude-ppi-seeds \
    --exclude-seeds $(cat "$EXCL")
echo "Finished at: $(date)"