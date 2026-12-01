#!/bin/bash
#SBATCH --job-name=step13_compare
#SBATCH --output=slurm_logs/step13_compare_%j.out
#SBATCH --error=slurm_logs/step13_compare_%j.err
#SBATCH --time=2:00:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

# Compare two Part A builds (default: specific vs non-specific layers).
# Run after:  BUILD=pseudobulk_nonspec bash submit_partA.sh
# Usage:      sbatch 13_specificity_comparison/compare_builds.sh
#             BUILD_A=... BUILD_B=... sbatch 13_specificity_comparison/compare_builds.sh
# Set ENRICH=0 to skip Enrichr (it needs internet).

cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail

BUILD_A=${BUILD_A:-pseudobulk}
BUILD_B=${BUILD_B:-pseudobulk_nonspec}
OUT=${OUT:-13_specificity_comparison/results}
ENRICH=${ENRICH:-1}

# Resolve each build's paths from run_env.sh, so they always match what Part A wrote.
paths() { BUILD=$1 bash -c 'source run_env.sh >/dev/null && echo "$BUILD_LAYERS $BUILD_WDIR $BUILD_MXR $BUILD_MODULE"'; }
read LA WA MA DA <<< "$(paths $BUILD_A)"
read LB WB MB DB <<< "$(paths $BUILD_B)"

module load Python/3.12.3-GCCcore-13.3.0
source /lisc/data/scratch/menche/ines/general_env/bin/activate

mkdir -p "$OUT"
cp "$0" "$OUT/compare_builds_${SLURM_JOB_ID:-manual}.sh"

python 13_specificity_comparison/compare_builds.py \
    --a-name $BUILD_A --a-layers $LA --a-wdir $WA --a-mxr $MA --a-module $DA \
    --b-name $BUILD_B --b-layers $LB --b-wdir $WB --b-mxr $MB --b-module $DB \
    --output-dir "$OUT" \
    $( [ "$ENRICH" = 1 ] && echo --enrichment )

echo "Finished at: $(date)"
