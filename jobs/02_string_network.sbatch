#!/bin/bash
#SBATCH --job-name=drug_string_graph
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/string_graph_%j.out
#SBATCH --error=logs/string_graph_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
"$PYTHON" -u src/build_string_network.py
