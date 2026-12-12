# What Do Drug Response Prediction Models Learn? (Team 11, Project 1)

Final-project code for comparing a dummy mean predictor, Ridge regression and a two-hidden-layer MLP for predicting GDSC2 drug response (LN_IC50) from DepMap gene expression across **132 drugs**, using a fixed **1,066-gene panel** (978 LINCS L1000 landmarks + 88 mapped drug-target genes) and saved five-fold cell-line splits.

Main result (report Table I): mean held-out Spearman 0.534 (Ridge) vs 0.454 (MLP, 5 seeds); R² 0.301 vs 0.072; median paired Spearman difference (MLP − Ridge) −0.080, 95% bootstrap CI [−0.086, −0.065], Wilcoxon p = 2.24 × 10⁻²³.

## 1. Dependencies

Python 3.11. Tested on ASU Sol (CPU only).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # numpy, pandas, scipy, scikit-learn, openpyxl, torch, matplotlib
```

On Sol we used a conda env:

```bash
module load mamba/latest
mamba create -y -n drugresponse -c conda-forge python=3.11 numpy pandas scipy scikit-learn openpyxl pytorch-cpu matplotlib
```

## 2. Data access

**Processed inputs are already in the repo**, so the main result can be reproduced without downloading raw data:

| Path | Contents |
|---|---|
| `data/final/drugs/0000.npz … 0131.npz` | Per-drug `X` (cells × 1,066 genes), `y` (LN_IC50), `folds` (saved 5-fold split, seed 0), `genes` |
| `data/final/runlist.csv` | The 132 eligible drugs (index → label, name, targets, group) |
| `data/final/drug_manifest.csv`, `target_mapping_review.csv` | All 270 candidate drugs, mapping status, exclusion reasons (138 excluded) |
| `data/final/gene_panel.csv` | 1,066 panel genes and source (`LINCS` / `target_added`) |
| `data/final/audit.json`, `string_audit.json` | Data and STRING graph audit counts |
| `data/final/string_graph.npz` | Real and degree-preserving rewired STRING v12.0 graphs (score ≥ 700) |
| `results/final/<label>/metrics.csv` | Per-fold, per-seed metrics for each drug |
| `results/final/per_drug_metrics.csv`, `rq1_summary.json` | Aggregated RQ1 results |

**Raw data** (only needed to rebuild `data/final/` from scratch; not committed because of size):

- DepMap 24Q4: `OmicsExpressionProteinCodingGenesTPMLogp1.csv`, `Model.csv`
- GDSC2 release 8.5: `GDSC2_fitted_dose_response_27Oct23.xlsx`

`bash download_data.sh` downloads all three into `data/raw/`. `bash download_references.sh` downloads the LINCS landmark list and STRING v12.0 files into `data/reference/` (already committed).

## 3. Reproduce the main result (RQ1)

**A. From committed per-drug outputs (seconds):**

```bash
python src/summarize_final_rq1.py        # rewrites results/final/rq1_summary.json and per_drug_metrics.csv
python -c "import sys; sys.path.insert(0, 'src'); import make_final_figures as m; m.rq1()"   # Figs. 1–2
python src/rq1_extra_analysis.py         # win counts, calibration, Fig. 3 -> results/final/rq1_extra_summary.json
```

The summary should match the numbers above.

**B. Retrain models for one drug from committed inputs (minutes on CPU):**

```bash
python src/run_final_models.py --idx 0 --force     # Camptothecin; writes results/final/0000/
```

Ridge and dummy results are deterministic. MLP results can differ slightly across PyTorch versions/hardware.

**C. Full pipeline on ASU Sol:**

```bash
bash submit_data.sh                          # build_final_data.py -> data/final/ (needs data/raw/)
sbatch jobs/02_string_network.sbatch         # build_string_network.py -> string_graph.npz
bash submit_final_stage.sh models            # 132 drugs, 8 array tasks
bash submit_final_stage.sh rq1               # summarize_final_rq1.py
```

## 4. Method summary

- One model set per drug; identical saved folds (`KFold(5, shuffle=True, random_state=0)`) for every model.
- **Dummy:** training-fold mean.
- **Ridge:** median imputation + standardization + Ridge; alpha ∈ {0.1, 1, 10, 100, 1000, 10000} chosen by 3-fold CV inside the training fold.
- **MLP:** two ReLU hidden layers; 4-config grid (128-64 or 64-32 units, lr 1e-3 or 3e-4, weight decay 1e-3 or 1e-2) chosen on a 16% validation split of the training fold; Adam, batch 64, up to 130 epochs, early stopping (patience 14); 5 seeds per fold.
- Imputation, scaling, alpha, MLP config and early stopping use training cells only.
- Metrics: held-out Spearman (ranking), RMSE and R² (value accuracy). Cross-drug test: Wilcoxon signed-rank on per-drug MLP − Ridge Spearman; 2,000-resample bootstrap CI on the median difference.


## 6. Pilot (Milestone 3)

`src/prepare_data.py`, `src/baseline.py`, `src/mlp.py`, `analyze_pilot.py`, `make_figures.py` and `jobs/01–03_*.sbatch` are the one-drug MG-132 pilot (alphabetical 1,000-gene placeholder panel). Outputs are in `results/*.csv` and `data/processed/`.
