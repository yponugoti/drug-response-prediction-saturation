#!/bin/bash
#SBATCH --job-name=drug_final_models
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=22:00:00
#SBATCH --output=logs/final_models_%A_%a.out
#SBATCH --error=logs/final_models_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
N=$(($(wc -l < data/final/runlist.csv) - 1))
if [[ -n "${SINGLE_IDX:-}" ]]; then
  "$PYTHON" -u src/run_final_models.py --idx "$SINGLE_IDX" --seeds 5
else
  for ((i=SLURM_ARRAY_TASK_ID; i<N; i+=8)); do
    echo "Run index $i / $N for run_final_models.py"; "$PYTHON" -u src/run_final_models.py --idx "$i" --seeds 5
  done
fi
