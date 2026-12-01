#!/bin/bash
#SBATCH --job-name=step6f
#SBATCH --output=slurm_logs/step6f_%j.out
#SBATCH --error=slurm_logs/step6f_%j.err
#SBATCH --time=1:00:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source ./run_env.sh          # provides $RUN_DIR

echo "Plotting single-layer module decomposition into multiplex neuron-type sub-modules"
echo "Running on host: $(hostname)"; echo "Starting at: $(date)"
module load Python/3.10.4-GCCcore-11.3.0
source /lisc/data/scratch/menche/ines/hidef_env/bin/activate   # hidef env: igraph, networkx, pandas, matplotlib

# fail early with a clear message if something the script needs is missing from the env
python -c "import igraph, networkx, pandas, matplotlib; print('igraph', igraph.__version__)" || {
    echo "ERROR: hidef_env is missing one of igraph/networkx/pandas/matplotlib"; exit 1; }

SL=../og_gene_set
SL_PPI=${SL_PPI:-ppi20261028}    # single-layer network (combined26 = pre-2026-10-28 PPI)
OUT="$RUN_DIR/compare_singlelayer"      # same folder compare_ml_sl.sbatch wrote matched_pairs.csv to
SL_CLUSTER=${SL_CLUSTER:-11}            # on ppi20261028: 11 = HCN1/2/4 module (Orphanet AApoAII amyloidosis); 7 = old combined26 SL 6
HIGHLIGHT=${HIGHLIGHT:-"HCN1 HCN2 HCN4"}   # genes to highlight; override: HIGHLIGHT="EBP SCN3B" SL_CLUSTER=7 sbatch ...


python step6f_export_sl_decomposition_wwiznet.py \
    --sl-cluster "$SL_CLUSTER" \
    --matched-pairs "$RUN_DIR/compare_singlelayer/matched_pairs.csv" \
    --ml-nodes "$RUN_DIR/heterogeneous_hidef_faithful_cpm.nodes" \
    --ml-edges "$RUN_DIR/heterogeneous_hidef_faithful_cpm.edges" \
    --supra-graph 11_hidef_module/supra_graph.pkl \
    --sl-communities $SL/output/${SL_PPI}/hidef/hidef_communities.pkl \
    --sl-network $SL/output/${SL_PPI}/rwr/module_graph.pkl \
    --highlight $HIGHLIGHT \
    --out "$RUN_DIR/compare_singlelayer/wwiznet_SL${SL_CLUSTER}" \
    --animate "$RUN_DIR/compare_singlelayer/wwiznet_SL${SL_CLUSTER}/SL${SL_CLUSTER}_decomposition.gif"

echo "Finished at: $(date)"
