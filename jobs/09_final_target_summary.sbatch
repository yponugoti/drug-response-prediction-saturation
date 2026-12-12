#!/bin/bash
#SBATCH --job-name=drug_target_summary
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/final_target_summary_%j.out
#SBATCH --error=logs/final_target_summary_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
"$PYTHON" -u src/summarize_final_targets.py
