#!/bin/bash
#SBATCH --job-name=mlp_ablation
#SBATCH --output=scripts/logs/mlp/%A_%a.out
#SBATCH --error=scripts/logs/mlp/%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --partition=gpu          # adjust to your cluster's GPU partition
#SBATCH --gres=gpu:1
#SBATCH --array=1-22%8

# Submit from the project root:  sbatch scripts/mlp_experiments.sh
# SLURM_SUBMIT_DIR is the directory the job was submitted from.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Activate your environment before submitting, e.g.:
#   python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# If you use conda, adapt the following two lines:
#   source "$(conda info --base)/etc/profile.d/conda.sh"
#   conda activate mlp-ablation

export PYTHONPATH="${SLURM_SUBMIT_DIR:-$(pwd)}:$PYTHONPATH"

mkdir -p scripts/logs/mlp results

# Filter out comment (#) and empty lines, then pick the task line by array index.
ARGS=$(grep -v "^#" scripts/mlp_experiments_tasks.txt | grep -v "^[[:space:]]*$" | sed -n "${SLURM_ARRAY_TASK_ID}p")

echo "Running task ${SLURM_ARRAY_TASK_ID}: python -u main.py $ARGS"
python -u main.py $ARGS
