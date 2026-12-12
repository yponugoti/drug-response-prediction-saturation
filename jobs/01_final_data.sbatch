#!/bin/bash
#SBATCH --job-name=drug_final_data
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/final_data_%j.out
#SBATCH --error=logs/final_data_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
"$PYTHON" -c 'import numpy,pandas,sklearn,openpyxl; print("Data environment verified", flush=True)'
"$PYTHON" -u src/build_final_data.py
