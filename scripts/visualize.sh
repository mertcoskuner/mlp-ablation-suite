#!/bin/bash
#SBATCH --job-name=mlp_viz
#SBATCH --output=scripts/logs/viz/%A_%a.out
#SBATCH --error=scripts/logs/viz/%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=gpu          # adjust to your cluster's GPU partition
#SBATCH --gres=gpu:1
#SBATCH --array=1-2%2

# Submit from the project root:  sbatch scripts/visualize.sh
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Activate your environment before submitting (see requirements.txt), e.g.:
#   source .venv/bin/activate

export PYTHONPATH="${SLURM_SUBMIT_DIR:-$(pwd)}:$PYTHONPATH"

mkdir -p scripts/logs/viz plots

# Filter out comment (#) and empty lines, then pick the task line by array index.
ARGS=$(grep -v "^#" scripts/visualize_tasks.txt | grep -v "^[[:space:]]*$" | sed -n "${SLURM_ARRAY_TASK_ID}p")

echo "Running task ${SLURM_ARRAY_TASK_ID}: python -u main.py --mode visualize $ARGS"
python -u main.py --mode visualize $ARGS
