#!/bin/bash
#SBATCH --job-name=step12g_removed
#SBATCH --output=slurm_logs/step12g_%j.out
#SBATCH --error=slurm_logs/step12g_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=6G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source run_env.sh   # BUILD (default pseudobulk) sets BUILD_* paths and BUILD_TAG
module load Python/3.12.3-GCCcore-13.3.0   # general_env is built on 3.12.3
source /lisc/data/scratch/menche/ines/general_env/bin/activate

# Add --betweenness-k N / change --cascading-step if the main run used non-default values.
python step12g_removed_genes.py \
    --module-graph $BUILD_MODULE/module_graph.pkl \
    --disease-module $BUILD_MODULE/disease_module.csv \
    --output-dir 12_hub_removal${BUILD_TAG} \
    --modes degree,betweenness,degree_betweenness \
    --cascading --cascading-step 10 --betweenness-k 200 --module-background