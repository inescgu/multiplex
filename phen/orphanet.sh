#!/bin/bash
#SBATCH --job-name=orphanet
#SBATCH --output=slurm_logs/orphanet_%j.out
#SBATCH --error=slurm_logs/orphanet_%j.err
#SBATCH --time=2:00:00
#SBATCH --mem=8G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Orphanet enrichment from Orphadata en_product6.xml (offline). Then combine.sh.
set -eo pipefail
cd /lisc/home/user/gerardursin/multiplex/phen/
module load Python/3.10.4-GCCcore-11.3.0
source /lisc/data/scratch/menche/ines/hidef_env/bin/activate
python analyze_orphanet.py
