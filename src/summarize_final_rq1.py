"""Summarize complete multdrug RQ1 performance; fail if drug outputs missing."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/final'
OUT = ROOT / 'results/final'


def main():
    runlist = pd.read_csv(DATA / 'runlist.csv', dtype={'label': str})
    frames, missing = [], []
    for r in runlist.itertuples(index=False):
        path = OUT / str(r.label).zfill(4)
        if not (path / 'done.json').exists() or not (path / 'metrics.csv').exists():
            missing.append(str(r.label).zfill(4))
        else:
            frames.append(pd.read_csv(path / 'metrics.csv'))
    if missing:
        (OUT / 'missing_jobs.txt').write_text('\n'.join(missing) + '\n')
        raise SystemExit(f'{len(missing)} drugs not finished; first: {missing[:15]}. '
                         'Check results/final/missing_jobs.txt and the SLURM logs.')
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / 'all_fold_metrics.csv', index=False)
    summary = df.groupby(['label', 'drug_name', 'model'], as_index=False)[['spearman', 'rmse', 'r2']].mean()
    summary.to_csv(OUT / 'per_drug_metrics.csv', index=False)
    medians = summary.groupby('model')[['spearman', 'rmse', 'r2']].agg(['mean', 'median', 'std'])
    print(medians.to_string(), flush=True)
    wide = summary.pivot(index='label', columns='model', values='spearman')
    delta = (wide['mlp'] - wide['ridge']).dropna()
    rng = np.random.default_rng(0)
    med_boot = np.median(rng.choice(delta.to_numpy(), size=(2000, len(delta)), replace=True), axis=1)
    test = wilcoxon(delta) if len(delta) > 0 else None
    report = {
        'drugs': int(len(runlist)), 'mlp_seeds': int(df.loc[df.model == 'mlp', 'seed'].nunique()),
        'median_mlp_minus_ridge_spearman': float(delta.median()),
        'median_difference_95pct_bootstrap_ci': np.quantile(med_boot, [0.025, 0.975]).tolist(),
        'paired_wilcoxon_two_sided_p': float(test.pvalue) if test else None,
        'note': 'Per-drug MLP scores first average folds and seeds. '
                'Spearman measures ordering, whereas RMSE and R2 measure numerical response accuracy.'
    }
    (OUT / 'rq1_summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
