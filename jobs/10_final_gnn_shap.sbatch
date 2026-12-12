#!/bin/bash
#SBATCH --job-name=drug_gnn_shap
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=22:00:00
#SBATCH --output=logs/final_gnn_shap_%A_%a.out
#SBATCH --error=logs/final_gnn_shap_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
N=$(($(wc -l < data/final/graph_subset.csv) - 1))
if [[ -n "${SINGLE_IDX:-}" ]]; then
  "$PYTHON" -u src/run_final_gnn_shap.py --subset-index "$SINGLE_IDX" 
else
  for ((i=SLURM_ARRAY_TASK_ID; i<N; i+=8)); do
    echo "Run index $i / $N for run_final_gnn_shap.py"; "$PYTHON" -u src/run_final_gnn_shap.py --subset-index "$i" 
  done
fi
