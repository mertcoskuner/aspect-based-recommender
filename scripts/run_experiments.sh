#!/bin/bash -l
#SBATCH --job-name=review_mining_sweep
#SBATCH --output=logs/experiments/%A_%a.out
#SBATCH --error=logs/experiments/%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=1-31%4
#
# Hyperparameter sweep driver for the review-mining pipeline, run as a SLURM
# job array. Each array task reads one argument line from $TASK_FILE and calls
# main.py with those arguments, writing a per-run metrics file so parallel tasks
# never clobber each other's results.
#
# Cluster-specific settings you will likely need to adjust for your site:
#   --partition / --gres : partition name and GPU request
#   the environment setup below (activate your own venv/conda env)
#
# Submit from the repository root, e.g.:
#   sbatch scripts/run_experiments.sh
#   TASK_FILE=scripts/hierarchical_experiments_tasks.txt sbatch scripts/run_experiments.sh

# Run everything relative to the directory the job was submitted from.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$(pwd)}:${PYTHONPATH}"

TASK_FILE="${TASK_FILE:-scripts/experiments_tasks.txt}"
LOG_DIR="logs/experiments"
mkdir -p "$LOG_DIR"

# Activate your Python environment here. For example, with a project venv:
#   source .venv/bin/activate
# or install the dependencies once with:
#   pip install -r requirements.txt

# Task 1 cleans up logs from previous runs (keeps the current job's logs).
if [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
    find "$LOG_DIR" -name "*.out" -not -name "${SLURM_ARRAY_JOB_ID}_*" -delete
    find "$LOG_DIR" -name "*.err" -not -name "${SLURM_ARRAY_JOB_ID}_*" -delete
fi

ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASK_FILE")
echo "Task ${SLURM_ARRAY_TASK_ID} from ${TASK_FILE}: python -u main.py $ARGS"
python -u main.py $ARGS
