"""Response-shuffled target-hit null for Ridge/direct measurement, train folds only.
Fixed true-data Ridge alpha is reused for shuffles; does not retune each permutation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from run_final_models import DATA, OUT


def target_flags(genes, targets, edges):
    idx = {g: i for i, g in enumerate(genes)}
    exact = {idx[g] for g in targets if g in idx}
    neighbor = set(exact)
    for aa, bb in edges:
        if aa in exact:
            neighbor.add(int(bb))
        if bb in exact:
            neighbor.add(int(aa))
    flags = {}
    for kind, selected in [('exact', exact), ('string_adjacent_or_exact', neighbor)]:
        f = np.zeros(len(genes), dtype=bool)
        f[list(selected)] = True
        flags[kind] = f
    return flags


def run():
    p = argparse.ArgumentParser()
    p.add_argument('--idx', type=int, required=True)
    p.add_argument('--shuffles', type=int, default=1000)
    p.add_argument('--batch', type=int, default=40)
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    runlist = pd.read_csv(DATA / 'runlist.csv', dtype={'label': str})
    label = str(runlist.iloc[a.idx].label).zfill(4)
    out = OUT / label
    if (out / 'null_hits.csv').exists() and not a.force:
        print(f'{label} null complete')
        return
    if not (out / 'rankings.npz').exists():
        raise ValueError(f'Missing model ranks for {label}')
    with np.load(DATA / 'drugs' / f'{label}.npz') as z:
        X, y, folds, genes, targets = (z[x] for x in ['X', 'y', 'folds', 'genes', 'targets'])
    with np.load(DATA / 'string_graph.npz') as z:
        graph, graph_genes = z['real'], z['genes']
    if not np.array_equal(genes, graph_genes):
        raise ValueError('Gene panel does not match STRING graph')
    with np.load(out / 'rankings.npz') as z:
        alphas = z['alphas']
    flags = target_flags(genes, targets, graph)
    counts = {(method, kind, k): 0 for method in ('ridge', 'direct') for kind in flags for k in (10, 25, 50)}
    n_total = 0
    for fold in range(5):
        train = np.flatnonzero(folds != fold)
        yy = y[train].astype('float64')
        imp = SimpleImputer(strategy='median', keep_empty_features=True)
        ximp = imp.fit_transform(X[train])
        x = StandardScaler().fit_transform(ximp).astype('float64')
        rx = rankdata(ximp, axis=0)
        rx -= rx.mean(axis=0)
        rx /= np.maximum(np.linalg.norm(rx, axis=0), 1e-12)
        ry = rankdata(yy)
        ry -= ry.mean()
        ry /= max(np.linalg.norm(ry), 1e-12)
        kernel = x @ x.T
        kernel.flat[::len(kernel) + 1] += float(alphas[fold])
        factor = cho_factor(kernel, overwrite_a=True, check_finite=False)
        rng = np.random.default_rng(10000 + a.idx * 100 + fold)
        for first in range(0, a.shuffles, a.batch):
            size = min(a.batch, a.shuffles - first)
            perms = np.column_stack([rng.permutation(len(yy)) for _ in range(size)])
            responses = yy[perms] - yy.mean()
            ridge_coef = x.T @ cho_solve(factor, responses, check_finite=False)
            direct_coef = rx.T @ ry[perms]
            for method, coef in [('ridge', ridge_coef), ('direct', direct_coef)]:
                order = np.argsort(-np.abs(coef), axis=0)
                for k in (10, 25, 50):
                    selected = order[:k, :]
                    for kind, flag in flags.items():
                        counts[method, kind, k] += int(flag[selected].any(axis=0).sum())
        n_total += a.shuffles
        print(f'{label} null fold {fold}: {a.shuffles} shuffled training responses', flush=True)
    rows = [{'label': label, 'method': m, 'hit_type': typ, 'k': k,
             'null_hit_rate': count / n_total, 'null_shuffles_total': n_total,
             'ridge_alpha_fixed_on_unshuffled_data': True}
            for (m, typ, k), count in counts.items()]
    pd.DataFrame(rows).to_csv(out / 'null_hits.csv', index=False)

if __name__ == '__main__':
    run()
