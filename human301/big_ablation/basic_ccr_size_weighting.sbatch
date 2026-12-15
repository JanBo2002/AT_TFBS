#!/bin/bash
#SBATCH --job-name=basic_ccr_size
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=basic_ccr_size_weighting_%j.log

# Runs basic_ccr_size_weighting.py from the folder in which sbatch is called.
# All options are passed through, e.g.
#   sbatch basic_ccr_size_weighting.sbatch
#   sbatch basic_ccr_size_weighting.sbatch --train-fasta-pattern '/path/{TF}/{assay}/train/positives.fa' --assay-names CHS=CHIP,GHTS=GHTS
#   sbatch basic_ccr_size_weighting.sbatch --from-grid /data/projects/SFB_A03/jan/AT_TFBS/human301/big_ablation/results/prediction_overlap/size_weighting_grid.csv --train-sizes train_sizes.csv

set -eo pipefail

SCRIPT="${SLURM_SUBMIT_DIR:-$PWD}/basic_ccr_size_weighting.py"
if [[ ! -f "$SCRIPT" ]]; then
    echo "ERROR: $SCRIPT not found. Call sbatch in the folder that contains basic_ccr_size_weighting.py." >&2
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate at_env

# One thread per worker process; parallelism comes from --workers.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python -u "$SCRIPT" --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
