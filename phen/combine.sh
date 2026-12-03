#!/bin/bash
#SBATCH --job-name=phen_combine
#SBATCH --output=slurm_logs/phen_combine_%j.out
#SBATCH --error=slurm_logs/phen_combine_%j.err
#SBATCH --time=1:00:00
#SBATCH --mem=8G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Re-facet and re-combine existing analyzer outputs (no analyzer reruns).
# Use after rerunning the OMIM / Orphanet notebooks. Then tb.sh, phenviz.sh, plttrs.sh.
set -eo pipefail
cd /lisc/home/user/gerardursin/multiplex/phen/
echo "Starting at: $(date)"
module load Python/3.10.4-GCCcore-11.3.0
source /lisc/data/scratch/menche/ines/hidef_env/bin/activate
python run_multiplex_enrichment_pipeline.py --combine-only
echo "Finished at: $(date)"
