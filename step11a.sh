#!/bin/bash
#SBATCH --job-name=step11a_supra_graph
#SBATCH --output=slurm_logs/step11a_supra_graph_%j.out
#SBATCH --error=slurm_logs/step11a_supra_graph_%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
cd /lisc/home/user/gerardursin/multiplex/
set -eo pipefail
source ./run_env.sh

echo "Step 11a: Building heterogeneous supra-graph (all cell types + bipartite edges, no flattening)"
echo "Running on host: $(hostname)"
echo "Starting at: $(date)"
module load Python/3.10.4-GCCcore-11.3.0
source /lisc/data/scratch/menche/ines/hidef_env/bin/activate

snapshot $HIDEF_DIR

python step11a_supragraph.py \
    --wdir $BUILD_WDIR \
    --module-csv $BUILD_MODULE/disease_module.csv \
    --output $HIDEF_DIR/supra_graph.pkl
    
echo "Finished at: $(date)"