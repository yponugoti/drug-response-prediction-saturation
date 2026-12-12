#!/bin/bash
#SBATCH --job-name=drug_targets
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=22:00:00
#SBATCH --output=logs/final_targets_%A_%a.out
#SBATCH --error=logs/final_targets_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
N=$(($(wc -l < data/final/runlist.csv) - 1))
if [[ -n "${SINGLE_IDX:-}" ]]; then
  "$PYTHON" -u src/run_final_target_hits.py --idx "$SINGLE_IDX" 
else
  for ((i=SLURM_ARRAY_TASK_ID; i<N; i+=8)); do
    echo "Run index $i / $N for run_final_target_hits.py"; "$PYTHON" -u src/run_final_target_hits.py --idx "$i" 
  done
fi
