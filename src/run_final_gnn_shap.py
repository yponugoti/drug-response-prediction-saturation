"""SHAP attributions of real vs rewired GCNs using held-out cells, seed 0."""
import argparse
import numpy as np
import pandas as pd
import torch
import shap
from run_final_models import DATA, OUT
from run_final_gnn import SimpleGCN


class ScalarOutput(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x).unsqueeze(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--subset-index', type=int, required=True)
    p.add_argument('--background', type=int, default=20)
    p.add_argument('--max-eval', type=int, default=20)
    p.add_argument('--nsamples', type=int, default=40)
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    subset = pd.read_csv(DATA / 'graph_subset.csv', dtype={'label': str})
    label = str(subset.iloc[a.subset_index].label).zfill(4)
    out = OUT / label
    if (out / 'gnn_shap_scores.npz').exists() and not a.force:
        print(f'{label} GNN SHAP exists')
        return
    if not (out / 'gnn_metrics.csv').exists():
        raise ValueError(f'{label} GNN models not completed')
    with np.load(DATA / 'drugs' / f'{label}.npz') as z:
        X, folds, genes = [z[k] for k in ('X', 'folds', 'genes')]
    with np.load(DATA / 'string_graph.npz') as z:
        edges = {'real': z['real'], 'rewired': z['rewired']}
    attr = {}
    for graph_name, edge_list in edges.items():
        fold_scores = []
        for fold in range(5):
            ckpt = torch.load(out / f'gnn_{graph_name}_fold{fold}_seed0.pt',
                              map_location='cpu', weights_only=False)
            med = ckpt['medians']
            mean, std = ckpt['scaler_mean'], ckpt['scaler_scale']
            def trans(arr):
                x = np.where(np.isfinite(arr), arr, med[None, :])
                return ((x - mean[None, :]) / std[None, :]).astype('float32')
            train = np.flatnonzero(folds != fold)
            test = np.flatnonzero(folds == fold)
            rng = np.random.default_rng(400 + fold)
            bg = rng.choice(train, min(a.background, len(train)), replace=False)
            ex = rng.choice(test, min(a.max_eval, len(test)), replace=False)
            model = SimpleGCN(len(genes), edge_list)
            model.load_state_dict(ckpt['state_dict'])
            model.eval()
            explainer = shap.GradientExplainer(ScalarOutput(model), torch.from_numpy(trans(X[bg])))
            sv = explainer.shap_values(torch.from_numpy(trans(X[ex])), nsamples=a.nsamples, rseed=fold)
            sv = np.asarray(sv[0] if isinstance(sv, list) else sv).reshape(len(ex), len(genes))
            fold_scores.append(np.abs(sv).mean(axis=0).astype('float32'))
            print(f'{label} {graph_name} GNN SHAP fold {fold} completed', flush=True)
        attr[graph_name] = np.stack(fold_scores)
    np.savez_compressed(out / 'gnn_shap_scores.npz', genes=genes,
                        real=attr['real'], rewired=attr['rewired'])

if __name__ == '__main__':
    main()
