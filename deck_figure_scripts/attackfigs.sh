#!/bin/bash
#SBATCH --job-name=attackfigs
#SBATCH --output=slurm_logs/attackfigs_%j.out
#SBATCH --error=slurm_logs/attackfigs_%j.err
#SBATCH --time=1:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
# Figures for the attack / robustness / clustering-appendix slides, canonical
# pseudobulk build (no _enriched folders). Run from deck_figure_scripts/:
#   sbatch attackfigs.sh      or      bash attackfigs.sh
#
#   slide 1  fig38a_collapse_by_attack.png      fig_attack_charts.py collapse
#   slide 2  fig38b_module_vs_control.png       fig_attack_charts.py control
#   slide 4  fig35a_removed_profile.png         fig_step12_removed.py
#   slide 5  fig36a_split_timing.png            fig_step12_removed.py
#   slide 6  fig37a_removed_enrichment.png      fig_step12_removed.py
#   slide 7  fig38c_crosstype_by_zoom.png       fig_attack_charts.py zoom
#   slide 8  fig31a_source_saturation.png       fig_step12_enrichment.py gene
#   slide 9  fig32a_direction.png, fig32b_celltype.png   fig_step12_enrichment.py gene
set -euo pipefail
BASE=/lisc/home/user/gerardursin/multiplex
cd $BASE/deck_figure_scripts
mkdir -p slurm_logs
module load Python/3.10.4-GCCcore-11.3.0
source /lisc/data/scratch/menche/ines/hidef_env/bin/activate

OUT=deck_figures_attacks
HUB=$BASE/12_hub_removal/hub_removal
MATCHED=$HUB/matched/matched_fc_comparison.csv
RANDOM_CURVE=$HUB/attack_curve_random.csv
ENSEMBLE=$BASE/11_hidef_module/ensemble.pkl
PHEN_TSV=$BASE/phen/combined_gene_results_multiplex_significant_only.tsv

# Fail early with a clear message if an input is not where we expect it.
for f in "$MATCHED" "$RANDOM_CURVE" "$ENSEMBLE" "$PHEN_TSV" "$HUB/removed_genes"; do
    [ -e "$f" ] || { echo "MISSING: $f  (edit the path at the top of attackfigs.sh)"; exit 1; }
done

set -x
python fig_attack_charts.py all \
    --matched "$MATCHED" --random-curve "$RANDOM_CURVE" --ensemble "$ENSEMBLE" \
    --out-dir $OUT
python fig_step12_removed.py all --removed-dir "$HUB/removed_genes" \
    --attack degree_static --out-dir $OUT
python fig_step12_enrichment.py gene --tsv "$PHEN_TSV" --out $OUT
set +x
echo "done -> $BASE/deck_figure_scripts/$OUT"
ls -1 $OUT