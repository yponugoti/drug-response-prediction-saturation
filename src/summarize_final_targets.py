"""Aggregate RQ2-RQ4 target recovery, null, agreement, and 20-drug GNN comparisons."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from run_final_models import DATA, OUT


def aggregate(runlist, filename):
    frames, missing = [], []
    for r in runlist.itertuples(index=False):
        path = OUT / str(r.label).zfill(4) / filename
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            missing.append(str(r.label).zfill(4))
    if missing:
        raise ValueError(f'{len(missing)} drugs missing {filename}; first {missing[:10]}')
    return pd.concat(frames, ignore_index=True)


def main():
    runlist = pd.read_csv(DATA / 'runlist.csv', dtype={'label': str})
    hits = aggregate(runlist, 'target_hits.csv')
    null = aggregate(runlist, 'null_hits.csv')
    agreement = aggregate(runlist, 'ranking_agreement.csv')
    hits.to_csv(OUT / 'all_target_hits.csv', index=False)
    null.to_csv(OUT / 'all_null_hits.csv', index=False)
    agreement.to_csv(OUT / 'all_rank_agreement.csv', index=False)
    by_drug = hits.groupby(['label', 'drug_name', 'group', 'model', 'hit_type', 'k'],
                           as_index=False)['hit'].mean()
    by_drug.to_csv(OUT / 'per_drug_hit_rates.csv', index=False)
    overall = by_drug.groupby(['group', 'model', 'hit_type', 'k'], as_index=False)['hit'].agg(['mean', 'count'])
    overall.to_csv(OUT / 'overall_target_hit_rates.csv', index=False)
    subset = pd.read_csv(DATA / 'graph_subset.csv', dtype={'label': str})
    gnn = aggregate(subset, 'gnn_metrics.csv')
    gnn.to_csv(OUT / 'gnn_all_fold_metrics.csv', index=False)
    gnn_hits = aggregate(subset, 'gnn_target_hits.csv')
    gnn_hits.to_csv(OUT / 'gnn_all_target_hits.csv', index=False)
    gnn_rates = gnn_hits.groupby(['group', 'graph', 'k', 'hit_type'], as_index=False)['hit'].mean()
    gnn_rates.to_csv(OUT / 'gnn_target_hit_rates.csv', index=False)
    gnn_by_drug = gnn.groupby(['label', 'drug_name', 'group', 'graph'], as_index=False)[['spearman','rmse','r2']].mean()
    gnn_by_drug.to_csv(OUT / 'gnn_per_drug_metrics.csv', index=False)
    comparison = gnn_by_drug.pivot(index='label', columns='graph', values='spearman').dropna()
    delta = comparison['real'] - comparison['rewired']
    summary = {'n_drugs': len(runlist), 'n_graph_subset': len(subset),
               'n_graph_controls': int((subset.group == 'CDK_HDAC').sum()),
               'median_real_minus_rewired_spearman': float(delta.median()),
               'gnn_wilcoxon_p': float(wilcoxon(delta).pvalue) if len(delta) else None,
               'caveats': [
                   'Adjacent target definition includes exact targets and direct STRING high-confidence interactions, not HGNC family.',
                   'Ridge shuffle null holds real-data-selected alpha fixed; it does not retune alpha on each shuffle.',
                   'MLP and GNN shuffle-null retraining is not included.',
                   'SHAP attributions use a sample of held-out cells and seed-0 checkpoints.',
                   'The ten non-CDK/HDAC graph-subset drugs were selected by coverage, not independently curated positives.',
                   'These caveats must be documented as deviations from the proposal.'
               ]}
    (OUT / 'target_gnn_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print('\nOverall target-hit rates:')
    print(overall.to_string(index=False), flush=True)

if __name__ == '__main__':
    main()
