"""Exact and direct STRING-neighbor target recovery; SHAP/Ridge/direct rankings.
Does NOT include same-HGNC-family matching (requires an external verified HGNC family file).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from run_final_models import DATA, OUT
from run_final_null import target_flags


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--idx', type=int, required=True)
    a = p.parse_args()
    runlist = pd.read_csv(DATA / 'runlist.csv', dtype={'label': str})
    label = str(runlist.iloc[a.idx].label).zfill(4)
    out = OUT / label
    with np.load(DATA / 'drugs' / f'{label}.npz') as z:
        genes, targets = z['genes'], z['targets']
    with np.load(DATA / 'string_graph.npz') as z:
        edges, graph_genes = z['real'], z['genes']
    if not np.array_equal(genes, graph_genes):
        raise ValueError('Genes do not match graph')
    with np.load(out / 'rankings.npz') as z:
        scores = {'ridge': z['ridge'], 'direct': z['direct']}
    with np.load(out / 'shap_scores.npz') as z:
        if not np.array_equal(genes, z['genes']):
            raise ValueError('Genes do not match SHAP')
        scores['shap'] = z['scores']
    flags = target_flags(genes, targets, edges)
    rows, agreement = [], []
    for method, fold_scores in scores.items():
        for fold in range(5):
            ranks = np.argsort(-fold_scores[fold])
            for k in (10, 25, 50):
                for typ, flag in flags.items():
                    rows.append({'label': label, 'drug_name': runlist.iloc[a.idx].drug_name,
                                 'group': runlist.iloc[a.idx].group, 'model': method,
                                 'fold': fold, 'k': k, 'hit_type': typ,
                                 'hit': int(flag[ranks[:k]].any()),
                                 'best_rank': int(np.flatnonzero(flag[ranks])[0] + 1) if flag.any() else np.nan})
    for a1, a2 in [('shap', 'ridge'), ('shap', 'direct'), ('ridge', 'direct')]:
        r1 = np.argsort(-scores[a1].mean(axis=0))
        r2 = np.argsort(-scores[a2].mean(axis=0))
        for k in (10, 25, 50):
            s1, s2 = set(r1[:k]), set(r2[:k])
            agreement.append({'label': label, 'method_a': a1, 'method_b': a2,
                              'k': k, 'jaccard': len(s1 & s2) / len(s1 | s2),
                              'spearman_full_score_rank': float(spearmanr(scores[a1].mean(axis=0),
                                                                          scores[a2].mean(axis=0)).statistic)})
    pd.DataFrame(rows).to_csv(out / 'target_hits.csv', index=False)
    pd.DataFrame(agreement).to_csv(out / 'ranking_agreement.csv', index=False)
    print(f'{label} target hits and RQ4 agreement finished', flush=True)

if __name__ == '__main__':
    main()
