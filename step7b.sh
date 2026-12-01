#!/bin/bash
#SBATCH --job-name=step7b_lcc
#SBATCH --output=slurm_logs/step7b_lcc_%j.out
#SBATCH --error=slurm_logs/step7b_lcc_%j.err
#SBATCH --time=48:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16      # match this to the workers you actually want

cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source run_env.sh   # BUILD (default pseudobulk) sets BUILD_* paths and BUILD_TAG

echo "Step 7b: Per-cell-type LCC significance analysis"
echo "Host: $(hostname)"
echo "Start: $(date)"

module load Python/3.12.3-GCCcore-13.3.0   # general_env is built on 3.12.3
source /lisc/data/scratch/menche/ines/general_env/bin/activate

python step7b_layer_lcc_analysis.py \
    --wdir $BUILD_WDIR \
    --seed-genes 00_inputs/seed_genes.csv \
    --pool-mode reference \
    --output-dir 07b_layer_lcc_analysis${BUILD_TAG} \
    --plots-dir 07b_layer_lcc_analysis${BUILD_TAG}/plots \
    --per-component

echo "End: $(date)"