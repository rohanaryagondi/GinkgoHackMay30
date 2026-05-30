#!/bin/bash
#SBATCH --job-name=vcpi-exp
#SBATCH --partition=day
#SBATCH --account=pi_mg269
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=36G
#SBATCH --output=/home/rag88/scratch_pi_mg269/rag88/vcpi-contest/logs/exp-%j.out

set -euo pipefail
PROJ=/home/rag88/scratch_pi_mg269/rag88/vcpi-contest
source /apps/software/system/software/miniconda/24.11.3/etc/profile.d/conda.sh
conda activate vcpi
export PYTHONNOUSERSITE=1
export HF_HOME=$PROJ/cache/hf
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TOKENIZERS_PARALLELISM=false
source "$PROJ/secrets/tvc.env"
cd "$PROJ/code"

echo "EXP tag=${TAG:-NONE} flags=${FLAGS:-NONE} node=$(hostname) cpus=${SLURM_CPUS_PER_TASK}"
# Y.npy is cached -> step 1 (download) is skipped inside data_vcpi.load_cached.
python run.py real ${FLAGS} --tag "${TAG}" --nobracket
echo "EXP_DONE tag=${TAG} rc=$?"
