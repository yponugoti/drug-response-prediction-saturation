"""Held-out SHAP expected-gradient attribution for saved seed-0 MLP checkpoints.
Requires shap installed in the same drugresponse environment on Sol.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import shap

from run_final_models import DATA, OUT, MLP


def load_checkpoint(path):
    # Load only checkpoints created by our own train_final_models.py.
    return torch.load(path, map_location='cpu', weights_only=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--idx', type=int, required=True)
    p.add_argument('--max-eval', type=int, default=40)
    p.add_argument('--background', type=int, default=40)
    p.add_argument('--nsamples', type=int, default=60)
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    runlist = pd.read_csv(DATA / 'runlist.csv', dtype={'label': str})
    label = str(runlist.iloc[a.idx].label).zfill(4)
    out = OUT / label
    if (out / 'shap_scores.npz').exists() and not a.force:
        print(f'{label} SHAP already finished')
        return
    if not (out / 'done.json').exists():
        raise ValueError(f'Finish model training for {label} before SHAP')
    with np.load(DATA / 'drugs' / f'{label}.npz') as z:
        X, folds, genes = z['X'].astype('float32'), z['folds'], z['genes']
    scores, sizes = [], []
    for fold in range(5):
        c = load_checkpoint(out / f'mlp_fold{fold}_seed0.pt')
        med, mean, scale = c['imputer_medians'], c['scaler_mean'], c['scaler_scale']
        def transform(arr):
            x = np.where(np.isfinite(arr), arr, med[None, :])
            return ((x - mean[None, :]) / scale[None, :]).astype('float32')
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        rng = np.random.default_rng(2026 + fold)
        bgidx = rng.choice(train, size=min(a.background, len(train)), replace=False)
        evidx = rng.choice(test, size=min(a.max_eval, len(test)), replace=False)
        background = torch.tensor(transform(X[bgidx]))
        heldout = torch.tensor(transform(X[evidx]))
        model = MLP(len(genes), c['h1'], c['h2'])
        model.load_state_dict(c['state_dict'])
        model.eval()
        class ScalarOutput(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
            def forward(self, data):
                return self.inner(data).unsqueeze(1)
        explainer = shap.GradientExplainer(ScalarOutput(model), background)
        vals = explainer.shap_values(heldout, nsamples=a.nsamples, rseed=fold)
        vals = np.asarray(vals[0] if isinstance(vals, list) else vals)
        vals = vals.reshape(len(evidx), len(genes))
        if vals.shape != (len(evidx), len(genes)):
            raise ValueError(f'Unexpected SHAP array shape {vals.shape} for {label} fold {fold}')
        scores.append(np.abs(vals).mean(axis=0).astype('float32'))
        sizes.append(len(evidx))
        print(f'{label} SHAP fold {fold} complete, {len(evidx)} held-out cells', flush=True)
    np.savez_compressed(out / 'shap_scores.npz', scores=np.stack(scores), genes=genes,
                        evaluated=np.array(sizes), nsamples=np.int32(a.nsamples))
    print(f'{label} SHAP finished', flush=True)

if __name__ == '__main__':
    main()
