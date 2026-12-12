#!/bin/bash
#SBATCH --job-name=drug_figures
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/final_figures_%j.out
#SBATCH --error=logs/final_figures_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
"$PYTHON" -u src/make_final_figures.py
