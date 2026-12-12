# Baselines notes (Ganesh Pratik Vudaru)

What I built for the baseline comparison (report Sec. II-E, III, IV).

1. Dummy: predicts the mean LN_IC50 of the training fold.
2. Ridge: imputation, standardization, then ridge regression. Alpha is chosen
   from 0.1, 1, 10, 100, 1000, 10000 by 3-fold cross-validation inside each
   training fold (mean squared error).
3. Wider alpha check: in the pilot, the narrow grid picked its top value, so
   the final grid was widened. Strong shrinkage won in every fold
   (alpha 1000 in 540 of 660 folds, alpha 10000 in 120).
4. Direct measurement (planned for RQ2-3): a model-free ranking of genes by
   their correlation with drug response. Code is direct_scores() in
   src/run_final_models.py and src/run_final_null.py.
5. Shuffle test: response labels are shuffled to get a chance level for the
   rankings (not yet run on all drugs).
