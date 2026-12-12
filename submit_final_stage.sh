#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/final
PYTHON="$HOME/.conda/envs/drugresponse/bin/python"
[[ -x "$PYTHON" ]] || { echo "Missing env Python: $PYTHON" >&2; exit 1; }
[[ -s data/final/runlist.csv && -s data/final/string_graph.npz ]] || { echo 'Missing final dataset/graph' >&2; exit 1; }
case "${1:-}" in
  models-test)
    echo "Test final models on drug index 0 only."
    sbatch --array=0 --export=ALL,SINGLE_IDX=0 jobs/03_final_models.sbatch ;;
  models)
    echo "132-drug model stage: 8 array jobs total, no more than 2 running."
    sbatch --array=0-7%2 jobs/03_final_models.sbatch ;;
  rq1)
    sbatch jobs/04_final_rq1_summary.sbatch ;;
  shap|shap-test)
    "$PYTHON" -c 'import shap,torch; print("SHAP available")' || { echo 'Install shap into drugresponse env on a Sol interactive compute session first.' >&2; exit 1; }
    if [[ "${1}" == shap-test ]]; then
      sbatch --array=0 --export=ALL,SINGLE_IDX=0 jobs/05_final_shap.sbatch
    else
      sbatch --array=0-7%2 jobs/05_final_shap.sbatch
    fi ;;
  null)
    sbatch --array=0-7%2 jobs/06_final_null.sbatch ;;
  targets)
    sbatch --array=0-7%2 jobs/07_final_targets.sbatch ;;
  gnn|gnn-test)
    if [[ "${1}" == gnn-test ]]; then
      sbatch --array=0 --export=ALL,SINGLE_IDX=0 jobs/08_final_gnn.sbatch
    else
      sbatch --array=0-7%2 jobs/08_final_gnn.sbatch
    fi ;;
  gnn-shap)
    "$PYTHON" -c 'import shap' || { echo 'SHAP unavailable' >&2; exit 1; }
    sbatch --array=0-7%2 jobs/10_final_gnn_shap.sbatch ;;
  gnn-hits)
    sbatch --array=0-7%2 jobs/11_final_gnn_hits.sbatch ;;
  summary)
    sbatch jobs/09_final_target_summary.sbatch ;;
  figures)
    "$PYTHON" -c 'import matplotlib' || { echo 'Matplotlib unavailable' >&2; exit 1; }
    sbatch jobs/12_final_figures.sbatch ;;
  *)
    echo 'Usage: bash submit_final_stage.sh models-test|models|rq1|shap-test|shap|null|targets|gnn-test|gnn|gnn-shap|gnn-hits|summary|figures' >&2
    exit 1 ;;
esac
