"""Build STRING v12.0 real/degree-preserving-rewired graphs on final panel."""
import argparse
import gzip
import json
from pathlib import Path

import random
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'data/reference'
OUT = ROOT / 'data/final'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--info', type=Path, default=REF / '9606.protein.info.v12.0.txt.gz')
    p.add_argument('--links', type=Path, default=REF / '9606.protein.links.v12.0.txt.gz')
    p.add_argument('--min-score', type=int, default=700)
    args = p.parse_args()
    for path in [args.info, args.links, OUT / 'gene_panel.csv']:
        if not path.exists():
            p.error(f'Missing {path}; run download_references.sh and 01_final_data first')

    genes = pd.read_csv(OUT / 'gene_panel.csv').gene.astype(str).tolist()
    gene_idx = {g: n for n, g in enumerate(genes)}
    with gzip.open(args.info, 'rt') as f:
        info = pd.read_csv(f, sep='\t')
    info.columns = [c.lstrip('#') for c in info.columns]
    if not {'string_protein_id', 'preferred_name'} <= set(info.columns):
        raise ValueError('Unexpected STRING protein.info header: ' + str(info.columns.tolist()))
    info['preferred_name'] = info.preferred_name.astype(str).str.upper()
    info = info[info.preferred_name.isin(gene_idx)]
    # Ambiguous STRING preferred symbols are not matched arbitrarily.
    dup = set(info.groupby('preferred_name').string_protein_id.nunique().loc[lambda s: s > 1].index)
    info = info[~info.preferred_name.isin(dup)]
    protein_to_gene = {row.string_protein_id: gene_idx[row.preferred_name] for row in info.itertuples(index=False)}
    edges = set()
    print(f'START graph: matched {len(protein_to_gene)} STRING proteins for {len(genes)} genes', flush=True)
    with gzip.open(args.links, 'rt') as f:
        header = f.readline().split()
        for line in f:
            parts = line.split()
            if len(parts) != len(header):
                continue
            a, b = protein_to_gene.get(parts[0]), protein_to_gene.get(parts[1])
            if a is None or b is None or a == b or int(parts[-1]) < args.min_score:
                continue
            edges.add((min(a, b), max(a, b)))
    # Degree-preserving double-edge swap, implemented with the Python standard
    # library so the existing Sol environment needs no extra packages.
    real_edges = sorted(edges)
    changed_edges = real_edges.copy()
    current = set(real_edges)
    rng = random.Random(0)
    target_swaps = min(len(real_edges) * 5, 50000)
    swaps_done = 0
    for _ in range(target_swaps * 40):
        if swaps_done >= target_swaps or len(changed_edges) < 2:
            break
        i, j = rng.sample(range(len(changed_edges)), 2)
        a, b = changed_edges[i]
        c, d = changed_edges[j]
        if len({a, b, c, d}) != 4:
            continue
        if rng.random() < 0.5:
            a, b = b, a
        if rng.random() < 0.5:
            c, d = d, c
        edge1, edge2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if edge1 == edge2 or edge1 in current or edge2 in current:
            continue
        current.remove(changed_edges[i])
        current.remove(changed_edges[j])
        current.update([edge1, edge2])
        changed_edges[i], changed_edges[j] = edge1, edge2
        swaps_done += 1
    real_degree = Counter(v for e in real_edges for v in e)
    rewired_degree = Counter(v for e in changed_edges for v in e)
    if real_degree != rewired_degree:
        raise ValueError('Graph rewiring changed node degree!')
    real = np.asarray(real_edges, dtype=np.int32).reshape((-1, 2))
    rewired = np.asarray(sorted(current), dtype=np.int32).reshape((-1, 2))
    if len(real) == 0:
        raise ValueError('No confidence >=700 edges within panel; cannot run GNN comparison')
    np.savez_compressed(OUT / 'string_graph.npz', real=real, rewired=rewired, genes=np.asarray(genes, dtype=str))
    audit = {'string_version': '12.0', 'min_combined_score': args.min_score,
             'num_genes': len(genes), 'mapped_STRING_proteins': len(protein_to_gene),
             'edges_real': len(real), 'edges_rewired': len(rewired),
             'degree_preserved': True, 'edge_swaps': swaps_done,
             'rewiring_changed_edges': bool(set(map(tuple, real)) != set(map(tuple, rewired)))}
    (OUT / 'string_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

if __name__ == '__main__':
    main()
