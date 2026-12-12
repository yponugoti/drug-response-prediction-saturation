"""Make the final report figures directly on Sol from aggregate results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_final_models import OUT

FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)


def bootstrap_ci(values, seed=0):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(2000, len(x)), replace=True).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def rq1():
    df = pd.read_csv(OUT / 'per_drug_metrics.csv', dtype={'label': str})
    sp = df.pivot(index='label', columns='model', values='spearman')
    r2 = df.pivot(index='label', columns='model', values='r2')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(sp.ridge, sp.mlp, alpha=0.7, s=24)
    low = min(sp.ridge.min(), sp.mlp.min()) - .05
    high = max(sp.ridge.max(), sp.mlp.max()) + .05
    ax.plot([low, high], [low, high], linestyle='--', color='gray')
    ax.set(xlabel='Ridge held-out Spearman', ylabel='MLP held-out Spearman',
           title='RQ1: Ranking drug-response sensitivity')
    fig.tight_layout(); fig.savefig(FIG / 'rq1_spearman.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(r2.ridge, r2.mlp, alpha=0.7, s=24)
    low = min(r2.ridge.min(), r2.mlp.min()) - .05
    high = max(r2.ridge.max(), r2.mlp.max()) + .05
    ax.plot([low, high], [low, high], linestyle='--', color='gray')
    ax.axhline(0, color='gray', alpha=0.5, linewidth=0.8)
    ax.set(xlabel='Ridge held-out R²', ylabel='MLP held-out R²',
           title='RQ1: Numerical drug-response accuracy')
    fig.tight_layout(); fig.savefig(FIG / 'rq1_r2.png', dpi=180); plt.close(fig)


def hit_rates():
    df = pd.read_csv(OUT / 'per_drug_hit_rates.csv', dtype={'label': str})
    null = pd.read_csv(OUT / 'all_null_hits.csv', dtype={'label': str})
    for group in df.group.unique():
        for typ in ['exact', 'string_adjacent_or_exact']:
            d = df[(df.group == group) & (df.hit_type == typ)]
            n = null.merge(d[['label']].drop_duplicates(), on='label', how='inner')
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for model, color in [('direct', 'tab:green'), ('ridge', 'tab:orange'), ('shap', 'tab:blue')]:
                means, lows, highs = [], [], []
                for k in [10, 25, 50]:
                    values = d[(d.model == model) & (d.k == k)].hit.values
                    means.append(np.mean(values))
                    lo, hi = bootstrap_ci(values)
                    lows.append(np.mean(values)-lo)
                    highs.append(hi-np.mean(values))
                ax.errorbar([10,25,50], means, yerr=np.array([lows,highs]),
                            marker='o', color=color, label=model, capsize=3)
                if model in ['direct','ridge']:
                    sub = n[(n.method == model) & (n.hit_type == typ)]
                    null_rates = [sub[sub.k == k].null_hit_rate.mean() for k in [10,25,50]]
                    ax.plot([10,25,50], null_rates, linestyle='--', color=color,
                            alpha=0.65, label=f'{model} shuffled null')
            ax.set(ylim=(0,1.05), xticks=[10,25,50], xlabel='Top k genes', ylabel='Target hit rate',
                   title=f'RQ2/RQ3: {group} • {typ.replace("_", " ")}')
            ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(FIG / f'target_hit_{group}_{typ}.png', dpi=180); plt.close(fig)


def agreement():
    df = pd.read_csv(OUT / 'all_rank_agreement.csv')
    rows = df[df.k == 50]
    methods = ['shap','ridge','direct']
    values = np.eye(3)
    for i, left in enumerate(methods):
        for j, right in enumerate(methods):
            if i < j:
                pair = rows[(rows.method_a == left) & (rows.method_b == right) |
                            (rows.method_a == right) & (rows.method_b == left)]
                values[i,j] = values[j,i] = pair.jaccard.mean()
    fig, ax = plt.subplots(figsize=(5,4.5))
    im = ax.imshow(values, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(3),methods); ax.set_yticks(range(3),methods)
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center')
    ax.set(title='RQ4: Mean top-50 Jaccard agreement')
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout(); fig.savefig(FIG/'rq4_agreement.png',dpi=180); plt.close(fig)


def graph_hit():
    df = pd.read_csv(OUT / 'gnn_all_target_hits.csv')
    filt = df[(df.k == 25) & (df.hit_type == 'exact')]
    means = filt.groupby(['group','graph']).hit.mean().unstack('graph')
    ax = means[['real','rewired']].plot(kind='bar',figsize=(6.5,4.5),rot=0)
    ax.set(ylim=(0,1.05), ylabel='Target hit rate (top 25, exact)',
           title='GNN: STRING graph vs degree-preserving rewiring')
    fig = ax.get_figure(); fig.tight_layout(); fig.savefig(FIG/'gnn_real_vs_rewired_hits.png',dpi=180); plt.close(fig)

if __name__ == '__main__':
    rq1(); hit_rates(); agreement(); graph_hit()
    print(f'Figures written to {FIG}', flush=True)
