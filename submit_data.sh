#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
for file in data/raw/OmicsExpressionProteinCodingGenesTPMLogp1.csv data/raw/Model.csv data/raw/GDSC2_fitted_dose_response_27Oct23.xlsx data/reference/l1000_landmarks.txt; do
  [[ -s "$file" ]] || { echo "Missing: $file" >&2; exit 1; }
done
jobid=$(sbatch --parsable jobs/01_final_data.sbatch)
printf 'Final-data job: %s\nInspect data/final/audit.json and target_mapping_review.csv before submitting 02_string_network.sbatch.\n' "$jobid"
