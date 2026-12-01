#!/bin/bash
# Usage (login node, from multiplex/):  bash submit_partA.sh
# Submits Part A (multiplex build -> disease module -> layer analyses, steps 1-7)
# with afterok dependencies, and records the job IDs Part B depends on in
# slurm_logs/partA_jobs.txt for submit_partB.sh. Step 7b (~17 h, nothing in
# Part B reads it) is submitted but not recorded.
# Step 5 writes the unreachable seeds to <wdir>/seeds/excluded_seeds.txt and
# step 6 (and later 10, 11i) read them, so the chain needs no manual pause.
#
# Restart partway through the chain, keeping the earlier outputs:
#   FROM=step5 bash submit_partA.sh      # reruns 5 -> 4 -> 6 -> 6b..7dn (not 7b)
#   FROM=step6 bash submit_partA.sh      # reruns 6 -> 6b..7dn (not 7b)
#
# Alternative builds (see the BUILD block in run_env.sh):
#   BUILD=pseudobulk_nonspec bash submit_partA.sh
# runs the same steps into *_<tag> output folders (see BUILD_TAG in run_env.sh),
# skips 7b (~17 h), and records job IDs in slurm_logs/partA_jobs_<BUILD>.txt, which
# BUILD=<same> bash submit_partB.sh reads.
# Run with bash, not sbatch: this script calls sbatch itself.
set -euo pipefail
cd /lisc/home/user/gerardursin/multiplex/
source run_env.sh
CANON=0; [ "$BUILD" = pseudobulk ] && CANON=1

CHAIN=(step2_buildcoex step1 step2 step3 step3b step5 step4 step6)
AFTER6=(step6b step6c step6d step6e step7_top step7c step7d step7dn)
FROM=${FROM:-${CHAIN[0]}}
[[ " ${CHAIN[*]} " == *" $FROM "* ]] || { echo "FROM must be one of: ${CHAIN[*]}"; exit 1; }

WDIR=$BUILD_WDIR
if [ "$FROM" = "${CHAIN[0]}" ] && [ -e "$WDIR" ]; then
    echo "$WDIR exists -- move it aside first so step 1 starts from an empty folder"; exit 1
fi

# The non-specific layers have ~30x the layer edges of the canonical build
# (2.55M vs 86k; whole graph ~7x), so give those jobs more memory/time.
# Command-line options override the #SBATCH lines in each launcher.
declare -A RES=()
if [ "$CANON" -eq 0 ]; then
    RES=([step1]="--mem=40G" [step2]="--mem=40G" [step3]="--mem=40G --time=6:00:00"
         [step3b]="--mem=80G --time=24:00:00" [step5]="--mem=60G --time=24:00:00"
         [step4]="--mem=80G --time=24:00:00" [step6]="--mem=80G --time=96:00:00"
         [step6b]="--mem=80G --time=12:00:00" [step6d]="--mem=80G --time=48:00:00"
         [step7_top]="--mem=60G --time=12:00:00" [step7c]="--mem=60G" [step7d]="--mem=40G"
         [step7dn]="--mem=40G")
fi

mkdir -p slurm_logs
sub() { local dep=$1 s=$2; sbatch --parsable --export=ALL,BUILD=$BUILD ${RES[$s]:-} ${dep:+--dependency=afterok:$dep} $s.sh; }
IDS=()
add() { IDS+=("$1"); echo "$1 $2"; }

J=""; ON=0
for s in "${CHAIN[@]}"; do
    [ "$s" = "$FROM" ] && ON=1
    [ "$ON" -eq 1 ] || continue
    J=$(sub "$J" $s); add $J $s
done
J6=$J
for s in "${AFTER6[@]}"; do add "$(sub $J6 $s)" $s; done
if [ "$FROM" = "${CHAIN[0]}" ] && [ "$CANON" -eq 1 ]; then J7B=$(sub $J6 step7b); echo "$J7B step7b (not recorded)"; fi

if [ "$CANON" -eq 1 ]; then
    printf "%s\n" "${IDS[@]}" > slurm_logs/partA_jobs.txt
    echo "$FROM" > slurm_logs/partA_from.txt   # submit_partB.sh only checks freshness of what this run rebuilt
    echo
    echo "Part A submitted from $FROM (${#IDS[@]} jobs recorded in slurm_logs/partA_jobs.txt)."
    echo "When they're done:  bash submit_partB.sh"
else
    printf "%s\n" "${IDS[@]}" > slurm_logs/partA_jobs_${BUILD}.txt
    echo
    echo "Part A ($BUILD) submitted from $FROM (${#IDS[@]} jobs in slurm_logs/partA_jobs_${BUILD}.txt)."
    echo "When they're done:  BUILD=$BUILD bash submit_partB.sh"
    echo "                    BUILD_B=$BUILD sbatch 13_specificity_comparison/compare_builds.sh"
fi
