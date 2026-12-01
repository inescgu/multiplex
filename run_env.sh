# Sourced by every step11*.sh and the Part A launchers (BUILD block at the bottom). Edit HERE to switch runs.
export RUN_DIR=11_hidef_module/results_cpm   # for a new run use e.g. results/11c/neighbors5_chi5_p75
export NEIGHBORS=2 CHI=5 CONSENSUS_P=75 JACCARD=0.75 MINSIZE=4

# copy the submitted sbatch script next to the outputs, named by job id
snapshot() { mkdir -p "$1" && cp "$0" "$1/${SLURM_JOB_NAME:-manual}_${SLURM_JOB_ID:-nojob}.sh"; }
# refuse to run if the path already exists
guard() { if [ -e "$1" ]; then echo "REFUSING: $1 already exists (rename it or change RUN_DIR)"; exit 1; fi; }

# --- Part A build (steps 2-layers, 1, 2, 3, 3b, 5, 4, 6, 6b) ----------------
# BUILD picks which multiplex those launchers build/read. Default = canonical.
#   pseudobulk          cell-type-SPECIFIC + reliably expressed layers (marker log2FC > 0.25, FDR < 0.05)
#   pseudobulk_nonspec  reliably expressed layers, no specificity filter
#   pseudobulk_enriched reliably expressed + enriched in the type (marker log2FC > 0, FDR < 0.05)
# Run a non-default build with:  BUILD=pseudobulk_nonspec bash submit_partA.sh
export BUILD=${BUILD:-pseudobulk}
case "$BUILD" in
    pseudobulk)
        BUILD_MXR=05_multixrank_results/multixrank_pseudo_results
        BUILD_LAYER_FILTER="--log2fc-threshold 0.25 --p-val-threshold 0.05" ;;
    pseudobulk_nonspec)
        BUILD_MXR=05_multixrank_results/multixrank_${BUILD}_results
        BUILD_LAYER_FILTER="" ;;
    pseudobulk_enriched)
        BUILD_MXR=05_multixrank_results/multixrank_${BUILD}_results
        BUILD_LAYER_FILTER="--log2fc-threshold 0 --p-val-threshold 0.05" ;;
    *) echo "Unknown BUILD=$BUILD (see run_env.sh)"; return 1 2>/dev/null || exit 1 ;;
esac
export BUILD_MXR BUILD_LAYER_FILTER
export BUILD_LAYERS=02_hdrg_multiplex/multiplex_2025hdrg_${BUILD}
export BUILD_WDIR=04_multixrank_prep/multixrank_hetero_input_${BUILD}
export BUILD_MODULE=06_disease_module/disease_module_output_${BUILD}

# Downstream outputs (6c-12): the canonical build keeps the original folder names;
# other builds append a tag, e.g. 08_spectral_analysis_enriched, 12_hub_removal_enriched.
export BUILD_TAG=""
[ "$BUILD" = pseudobulk ] || BUILD_TAG="_${BUILD#pseudobulk_}"
export HIDEF_DIR=11_hidef_module${BUILD_TAG}
[ "$BUILD" = pseudobulk ] || export RUN_DIR=$HIDEF_DIR/results_cpm   # canonical keeps the RUN_DIR set above
