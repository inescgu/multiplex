#!/bin/bash
#SBATCH --job-name=painfig_pb
#SBATCH --output=slurm_logs/pfpb_%j.out
#SBATCH --error=slurm_logs/pfpb_%j.err
#SBATCH --time=2:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
# Every deck figure for the canonical pseudobulk build (log2FC > 0.25, FDR < 0.05).
# Writes into a fresh folder and only replaces deck_figures_pb if every script
# succeeds, so deck_figures_pb never mixes figures from different runs.
set -eo pipefail
BASE=/lisc/home/user/gerardursin/multiplex
cd $BASE/deck_figure_scripts
module load Python/3.10.4-GCCcore-11.3.0
source /lisc/data/scratch/menche/ines/hidef_env/bin/activate
FINAL=deck_figures_pb
OUT=${FINAL}.new_${SLURM_JOB_ID:-manual}
rm -rf "$OUT"; mkdir -p "$OUT"
set -x
python fig_step7_topology.py --step7-dir $BASE/07_analysis/topology_output --out-dir $OUT \
    --figsize 5.9 1.95 --rename "unknown=Global PPI (bridge)" "Non-classified=ATF3 (unresolved)"
python fig_step7c_density.py --step7c-dir $BASE/07_analysis/interlayer_connectivity --out-dir $OUT --figsize 3.2 2.9
python fig_step7c_density.py --step7c-dir $BASE/07_analysis/interlayer_connectivity --out-dir $OUT --figsize 3.2 2.9 --metric total
python fig_step10b_nulls.py --validation-dir $BASE/10_validation --out-dir $OUT --true-size 6956
python fig_step7d_neighbors.py --step7d-dir $BASE/07d_module_neighbors --out-dir $OUT --top-n 30
python fig_step7b_lcc.py --step7b-dir $BASE/07b_layer_lcc_analysis --out-dir $OUT --n-sims 1000 --drop-nonneuronal
python fig_step12_removed.py all --removed-dir $BASE/12_hub_removal/hub_removal/removed_genes \
    --attack degree_static --out-dir $OUT
# fig31a / fig32a / fig32b: phen/ gene-level enrichment of the multiplex module
python fig_step12_enrichment.py gene --tsv $BASE/phen/combined_gene_results_multiplex_significant_only.tsv --out $OUT
# fig33a: cluster x source lollipop grid for persistence Tier 1 (>= 90th percentile), from phen/tb.sh output
python fig_step12_enrichment.py grid --table $BASE/phen/output/combined26_multiplex/cluster_enrichment_long.csv \
    --tier 1 --out $OUT
set +x
rm -rf "$FINAL" && mv "$OUT" "$FINAL"
echo "done -> $FINAL ($(ls $FINAL | wc -l) files)"
