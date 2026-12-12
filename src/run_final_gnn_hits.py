"""Compute exact and STRING-neighbor drug-target hit rates for real/rewired GNN SHAP."""
import argparse
import numpy as np
import pandas as pd
from run_final_models import DATA, OUT
from run_final_null import target_flags


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--subset-index', type=int, required=True)
    a = p.parse_args()
    subset = pd.read_csv(DATA / 'graph_subset.csv', dtype={'label': str})
    r = subset.iloc[a.subset_index]
    label = str(r.label).zfill(4)
    out = OUT / label
    with np.load(DATA / 'drugs' / f'{label}.npz') as z:
        genes, targets = z['genes'], z['targets']
    with np.load(DATA / 'string_graph.npz') as z:
        edges = z['real']
        if not np.array_equal(genes, z['genes']):
            raise ValueError('Mismatch gene panel')
    with np.load(out / 'gnn_shap_scores.npz') as z:
        scores = {name: z[name] for name in ('real', 'rewired')}
    flags = target_flags(genes, targets, edges)
    rows = []
    for graph_name, fold_scores in scores.items():
        for fold in range(5):
            ranking = np.argsort(-fold_scores[fold])
            for k in (10, 25, 50):
                for typ, f in flags.items():
                    rows.append({'label': label, 'drug_name': r.drug_name, 'group': r.group,
                                 'graph': graph_name, 'fold': fold,
                                 'k': k, 'hit_type': typ, 'hit': int(f[ranking[:k]].any())})
    pd.DataFrame(rows).to_csv(out / 'gnn_target_hits.csv', index=False)
    print(f'{label} GNN target hits saved', flush=True)

if __name__ == '__main__':
    main()
