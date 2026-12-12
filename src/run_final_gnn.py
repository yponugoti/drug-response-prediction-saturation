"""Real STRING vs degree-preserving rewired graph, same PyTorch GCN and 5-fold/5-seed splits.
Custom PyTorch sparse GCN (not PyTorch Geometric); no extra binary dependency on Sol.
"""
import argparse
import copy
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from run_final_models import DATA, OUT, preprocess, make_metrics


class SimpleGCN(nn.Module):
    def __init__(self, n, edge_list, width=12, emb=6):
        super().__init__()
        self.n = n
        self.gene_embed = nn.Parameter(torch.randn(n, emb) * 0.03)
        self.conv1 = nn.Linear(emb + 1, width)
        self.conv2 = nn.Linear(width, width)
        self.pool_logits = nn.Parameter(torch.zeros(n))
        self.head = nn.Sequential(nn.Linear(width + 1, 16), nn.ReLU(), nn.Linear(16, 1))
        adj = self.make_adj(n, edge_list)
        self.register_buffer('adj', adj)

    @staticmethod
    def make_adj(n, edges):
        sources, destinations = np.asarray(edges).T
        row = np.concatenate([sources, destinations, np.arange(n)])
        col = np.concatenate([destinations, sources, np.arange(n)])
        degree = np.bincount(row, minlength=n).astype('float64')
        weights = 1 / np.sqrt(degree[row] * degree[col])
        idx = torch.from_numpy(np.vstack([row, col]).astype('int64'))
        val = torch.from_numpy(weights.astype('float32'))
        return torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()

    def pass_edges(self, h):
        batch, nodes, width = h.shape
        x = h.permute(1, 0, 2).reshape(nodes, batch * width)
        mapped = torch.sparse.mm(self.adj, x)
        return mapped.view(nodes, batch, width).permute(1, 0, 2)

    def forward(self, x):
        batch, nodes = x.shape
        tokens = self.gene_embed.unsqueeze(0).expand(batch, -1, -1)
        h = torch.cat([x.unsqueeze(2), tokens], dim=2)
        h = torch.relu(self.conv1(self.pass_edges(h)))
        h = torch.relu(self.conv2(self.pass_edges(h)))
        weight = torch.softmax(self.pool_logits, dim=0)
        pooled = (h * weight[None, :, None]).sum(1)
        pooled = torch.cat([pooled, x.mean(dim=1, keepdim=True)], dim=1)
        return self.head(pooled).squeeze(-1)


def fit_gnn(train_x, train_y, val_x, val_y, edges, seed, epochs, patience):
    torch.manual_seed(seed)
    model = SimpleGCN(train_x.shape[1], edges)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loader = DataLoader(TensorDataset(torch.tensor(train_x), torch.tensor(train_y)),
                        batch_size=32, shuffle=True)
    xv, yv = torch.tensor(val_x), torch.tensor(val_y)
    best, best_weights, best_epoch, stale = float('inf'), None, 0, 0
    for epoch in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = ((model(bx) - by) ** 2).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = ((model(xv) - yv) ** 2).mean().item()
        if val_loss < best - 1e-5:
            best = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_weights)
    model.eval()
    return model, best_epoch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--subset-index', type=int, required=True)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(min(4, int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))))
    subset = pd.read_csv(DATA / 'graph_subset.csv', dtype={'label': str})
    if not 0 <= a.subset_index < len(subset):
        raise ValueError('subset-index out of range')
    info = subset.iloc[a.subset_index]
    label = str(info.label).zfill(4)
    with np.load(DATA / 'drugs' / f'{label}.npz') as z:
        X, y, folds, genes = [z[k] for k in ('X', 'y', 'folds', 'genes')]
    with np.load(DATA / 'string_graph.npz') as z:
        if not np.array_equal(z['genes'], genes):
            raise ValueError('STRING gene panel does not match final data')
        graph_sets = {'real': z['real'], 'rewired': z['rewired']}
    out = OUT / label
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'gnn_metrics.csv').exists() and not a.force:
        print(f'{label} GNN results already exist')
        return
    rows = []
    for fold in range(5):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        subtrain, val = train_test_split(train, test_size=0.16, random_state=fold + 7)
        xsub, (xval, xtest), imp, scale = preprocess(X, subtrain, [val, test])
        for seed in range(a.seeds):
            for graph_name, edge_list in graph_sets.items():
                model, epoch = fit_gnn(xsub, y[subtrain], xval, y[val], edge_list,
                                       seed=seed + 100 * fold, epochs=a.epochs, patience=a.patience)
                with torch.no_grad():
                    pred = model(torch.tensor(xtest)).numpy()
                rows.append({'label': label, 'drug_name': info.drug_name, 'group': info.group,
                             'graph': graph_name, 'model': 'gnn', 'fold': fold, 'seed': seed,
                             'epochs': epoch, **make_metrics(y[test], pred)})
                if seed == 0:
                    torch.save({'state_dict': model.state_dict(), 'features': X.shape[1],
                                'medians': imp.statistics_.astype('float32'),
                                'scaler_mean': scale.mean_.astype('float32'),
                                'scaler_scale': scale.scale_.astype('float32'),
                                'fold': fold, 'graph': graph_name},
                               out / f'gnn_{graph_name}_fold{fold}_seed0.pt')
        print(f'{label} GNN fold {fold} complete', flush=True)
    pd.DataFrame(rows).to_csv(out / 'gnn_metrics.csv', index=False)
    print(f'{label} GNN real vs rewired done', flush=True)


if __name__ == '__main__':
    main()
