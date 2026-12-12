"""Run one final-panel drug: 5 held-out folds, dummy/Ridge, tuned MLP (5 seeds), gene rankings.
Usage: python src/run_final_models.py --idx 0
Inputs: data/final/runlist.csv, data/final/drugs/0000.npz
Outputs: results/final/0000/{metrics.csv,predictions.csv,rankings.npz,mlp_fold*_seed0.pt,done.json}
"""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/final'
OUT = ROOT / 'results/final'
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
MLP_CONFIGS = [(128, 64, 1e-3, 1e-3), (64, 32, 1e-3, 1e-3),
               (128, 64, 3e-4, 1e-3), (128, 64, 1e-3, 1e-2)]


class MLP(nn.Module):
    def __init__(self, n_features, hidden1=128, hidden2=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden1), nn.ReLU(),
                                 nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Linear(hidden2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def preprocess(X, train_idx, other_indices):
    """All preprocessing fitted only to subtraining cells."""
    # keep_empty_features prevents accidental changes in feature count.
    imp = SimpleImputer(strategy='median', keep_empty_features=True)
    scale = StandardScaler()
    a = scale.fit_transform(imp.fit_transform(X[train_idx])).astype('float32')
    others = [scale.transform(imp.transform(X[idx])).astype('float32') for idx in other_indices]
    return a, others, imp, scale


def train_nn(x_train, y_train, x_val, y_val, config, seed, epochs, patience):
    torch.manual_seed(int(seed))
    h1, h2, lr, wd = config
    model = MLP(x_train.shape[1], h1, h2)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype('float32'))),
                        batch_size=64, shuffle=True)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val.astype('float32'))
    best, state, bad, best_epoch = float('inf'), None, 0, 0
    for epoch in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = ((model(bx) - by) ** 2).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = ((model(xv) - yv) ** 2).mean().item()
        if validation_loss < best - 1e-5:
            best = validation_loss
            state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model, float(best), int(best_epoch)


def make_metrics(y, p):
    correlation = float(spearmanr(y, p).statistic) if np.std(p) > 1e-10 else float('nan')
    return {'spearman': correlation, 'rmse': float(np.sqrt(mean_squared_error(y, p))),
            'r2': float(r2_score(y, p))}


def direct_scores(X, y):
    """Absolute train-only Spearman correlation of each gene vs response."""
    a = rankdata(np.asarray(X, dtype='float64'), axis=0)
    b = rankdata(np.asarray(y, dtype='float64'))
    a -= a.mean(axis=0, keepdims=True)
    b -= b.mean()
    denom = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum())
    return np.abs(np.divide(a.T @ b, denom, out=np.zeros(a.shape[1]), where=denom > 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--idx', type=int, required=True)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=130)
    parser.add_argument('--tune-epochs', type=int, default=65)
    parser.add_argument('--patience', type=int, default=14)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '2')), 4))
    np.random.seed(0)
    runlist = pd.read_csv(DATA / 'runlist.csv', dtype={'label': str})
    if args.idx < 0 or args.idx >= len(runlist):
        raise ValueError(f'--idx={args.idx} not in 0..{len(runlist)-1}')
    info = runlist.iloc[args.idx]
    label = str(info.label).zfill(4)
    out = OUT / label
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done.json').exists() and not args.force:
        print(f'{label} already completed; use --force to rerun')
        return
    with np.load(DATA / 'drugs' / f'{label}.npz') as z:
        X, y, folds, genes = z['X'].astype('float32'), z['y'].astype('float32'), z['folds'], z['genes']
    assert len(y) == len(folds) == len(X) and X.shape[1] == len(genes)
    assert set(folds.tolist()) == set(range(5))
    print(f'Start {label}: {info.drug_name}, {len(y)} cells, {X.shape[1]} genes', flush=True)
    metric_rows, pred_rows = [], []
    direct_ranks = np.empty((5, X.shape[1]), dtype='float32')
    ridge_ranks = np.empty_like(direct_ranks)
    ridge_alphas = []
    for fold in range(5):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        yt, ytest = y[train], y[test]
        dummy = DummyRegressor(strategy='mean').fit(X[train], yt)
        ridge = GridSearchCV(
            Pipeline([('imp', SimpleImputer(strategy='median', keep_empty_features=True)),
                      ('scale', StandardScaler()), ('ridge', Ridge())]),
            {'ridge__alpha': ALPHAS},
            scoring='neg_mean_squared_error', cv=KFold(n_splits=3, shuffle=True, random_state=0),
            n_jobs=1, refit=True)
        ridge.fit(X[train], yt)
        ridge_alphas.append(float(ridge.best_params_['ridge__alpha']))
        xtrain_imp = ridge.best_estimator_.named_steps['imp'].transform(X[train])
        direct_ranks[fold] = direct_scores(xtrain_imp, yt)
        ridge_ranks[fold] = np.abs(ridge.best_estimator_.named_steps['ridge'].coef_)
        for name, model in [('dummy', dummy), ('ridge', ridge)]:
            pred = np.asarray(model.predict(X[test])).reshape(-1)
            row = {'label': label, 'drug_name': info.drug_name, 'model': name, 'fold': fold, 'seed': -1,
                   'alpha': ridge_alphas[-1] if name == 'ridge' else np.nan, **make_metrics(ytest, pred)}
            metric_rows.append(row)
            pred_rows.extend({'model': name, 'fold': fold, 'seed': -1, 'row_idx': int(i),
                              'actual': float(v), 'predicted': float(p)} for i, v, p in zip(test, ytest, pred))

        subtrain, val = train_test_split(train, test_size=0.16, random_state=fold + 7)
        xsub, (xval, xtest), imp, scale = preprocess(X, subtrain, [val, test])
        candidate_results = []
        for ci, cfg in enumerate(MLP_CONFIGS):
            _, loss, _ = train_nn(xsub, y[subtrain], xval, y[val], cfg,
                                  seed=300 + fold, epochs=args.tune_epochs,
                                  patience=max(8, args.patience // 2))
            candidate_results.append(loss)
        selected = MLP_CONFIGS[int(np.argmin(candidate_results))]
        for seed in range(args.seeds):
            model, _, best_epoch = train_nn(xsub, y[subtrain], xval, y[val], selected,
                                             seed=seed + 100 * fold, epochs=args.epochs,
                                             patience=args.patience)
            with torch.no_grad():
                prediction = model(torch.from_numpy(xtest)).numpy()
            metric_rows.append({'label': label, 'drug_name': info.drug_name, 'model': 'mlp',
                                'fold': fold, 'seed': seed, 'alpha': np.nan,
                                'best_epoch': best_epoch, **make_metrics(ytest, prediction)})
            pred_rows.extend({'model': 'mlp', 'fold': fold, 'seed': seed, 'row_idx': int(i),
                              'actual': float(v), 'predicted': float(p)}
                             for i, v, p in zip(test, ytest, prediction))
            if seed == 0:
                torch.save({'state_dict': model.state_dict(), 'features': X.shape[1],
                            'h1': selected[0], 'h2': selected[1],
                            'imputer_medians': imp.statistics_.astype('float32'),
                            'scaler_mean': scale.mean_.astype('float32'),
                            'scaler_scale': scale.scale_.astype('float32'),
                            'fold': fold, 'seed': seed}, out / f'mlp_fold{fold}_seed0.pt')
        print(f'{label}: fold {fold + 1}/5 completed (ridge alpha={ridge_alphas[-1]}, '
              f'MLP config={selected})', flush=True)

    pd.DataFrame(metric_rows).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(out / 'predictions.csv', index=False)
    np.savez_compressed(out / 'rankings.npz', ridge=ridge_ranks, direct=direct_ranks,
                        genes=genes, alphas=np.asarray(ridge_alphas))
    (out / 'done.json').write_text(json.dumps({'label': label, 'drug_name': str(info.drug_name),
                                               'n_cells': len(y), 'n_genes': X.shape[1],
                                               'folds': 5, 'mlp_seeds': args.seeds,
                                               'ridge_alphas': ridge_alphas, 'status': 'complete'}, indent=2))
    print(f'Complete {label}: {info.drug_name}', flush=True)


if __name__ == '__main__':
    main()
