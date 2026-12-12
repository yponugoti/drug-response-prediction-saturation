import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/final'


def calibration(label):
    d = pd.read_csv(OUT / label / 'predictions.csv')
    rows = []
    for model in ['ridge', 'mlp']:
        vals = []
        for _, x in d[d.model == model].groupby(['fold', 'seed']):
            slope = np.polyfit(x.predicted, x.actual, 1)[0]      # actual ~ predicted; 1 = well calibrated
            spread = x.predicted.std() / x.actual.std()
            bias = (x.predicted - x.actual).mean()
            vals.append((slope, spread, bias))
        slope, spread, bias = np.mean(vals, axis=0)
        rows.append({'label': label, 'model': model, 'slope': slope, 'spread_ratio': spread, 'bias': bias})
    return rows


def main():
    per = pd.read_csv(OUT / 'per_drug_metrics.csv', dtype={'label': str})
    per['label'] = per.label.str.zfill(4)
    wide = per.pivot(index='label', columns='model', values=['spearman', 'rmse', 'r2'])
    d_sp = wide['spearman', 'mlp'] - wide['spearman', 'ridge']
    d_r2 = wide['r2', 'mlp'] - wide['r2', 'ridge']

    folds = pd.read_csv(OUT / 'all_fold_metrics.csv', dtype={'label': str})
    mlp = folds[folds.model == 'mlp']
    ridge = folds[folds.model == 'ridge']

    cal = pd.DataFrame([r for label in wide.index for r in calibration(label)])
    cal.to_csv(OUT / 'calibration_per_drug.csv', index=False)
    med = cal.groupby('model')[['slope', 'spread_ratio', 'bias']].median()

    neg = wide['r2', 'mlp'] < 0
    summary = {
        'drugs': int(len(wide)),
        'ridge_higher_spearman': int((d_sp < 0).sum()),
        'ridge_higher_r2': int((d_r2 < 0).sum()),
        'ridge_lower_rmse': int((wide['rmse', 'ridge'] < wide['rmse', 'mlp']).sum()),
        'mlp_negative_r2_drugs': int(neg.sum()),
        'ridge_negative_r2_drugs': int((wide['r2', 'ridge'] < 0).sum()),
        'mlp_spearman_on_negative_r2_drugs_mean': float(wide['spearman', 'mlp'][neg].mean()),
        'median_mlp_minus_ridge_r2': float(d_r2.median()),
        'mean_within_fold_seed_sd_spearman': float(mlp.groupby(['label', 'fold']).spearman.std().mean()),
        'mean_within_fold_seed_sd_r2': float(mlp.groupby(['label', 'fold']).r2.std().mean()),
        'ridge_alpha_counts': {str(k): int(v) for k, v in ridge.alpha.value_counts().items()},
        'mlp_best_epoch_median': float(mlp.best_epoch.median()),
        'median_calibration': med.to_dict(orient='index'),
    }
    (OUT / 'rq1_extra_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.4))
    for ax, vals, name in [(axes[0], d_sp, 'Spearman'), (axes[1], d_r2, 'R²')]:
        ax.hist(vals, bins=25, color='#3b6ea8', edgecolor='white')
        ax.axvline(0, color='black', linestyle='--', linewidth=1)
        ax.axvline(np.median(vals), color='#c0392b', linewidth=1.5, label=f'median {np.median(vals):.3f}')
        ax.set(xlabel=f'MLP − Ridge held-out {name}', ylabel='Drugs')
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    (OUT / 'figures').mkdir(exist_ok=True)
    fig.savefig(OUT / 'figures' / 'rq1_differences.png', dpi=220)


if __name__ == '__main__':
    main()