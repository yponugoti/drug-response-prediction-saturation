"""Create the FINAL (not pilot) drug/gene panel and per-drug data on ASU Sol.

Safety: target mapping is intentionally conservative; unresolved targets are never
silently described as mapped. Human review of target_mapping_review.csv is required.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
REF = ROOT / 'data/reference'
OUT = ROOT / 'data/final'

# Only unambiguous, gene-specific HGNC symbol aliases. Protein families/processes
# are deliberately NOT converted into invented single-gene targets.
ALIASES = {
    'HER2': ['ERBB2'], 'HER-2': ['ERBB2'], 'HER1': ['EGFR'],
    'BCL-XL': ['BCL2L1'], 'BCL-X(L)': ['BCL2L1'],
    'MEK1': ['MAP2K1'], 'MEK2': ['MAP2K2'],
    'ERK1': ['MAPK3'], 'ERK2': ['MAPK1'],
    'P38ALPHA': ['MAPK14'], 'P38 ALPHA': ['MAPK14'],
    'VEGFR2': ['KDR'], 'VEGFR-2': ['KDR'],
    'VEGFR1': ['FLT1'], 'VEGFR-1': ['FLT1'],
    'VEGFR3': ['FLT4'], 'VEGFR-3': ['FLT4'],
    'PDGFR-ALPHA': ['PDGFRA'], 'PDGFR-BETA': ['PDGFRB'],
    'PI3KALPHA': ['PIK3CA'], 'PI3K-ALPHA': ['PIK3CA'],
    'PI3KBETA': ['PIK3CB'], 'PI3K-BETA': ['PIK3CB'],
    'PI3KDELTA': ['PIK3CD'], 'PI3K-DELTA': ['PIK3CD'],
    'PI3KGAMMA': ['PIK3CG'], 'PI3K-GAMMA': ['PIK3CG'],
    'C-ABL': ['ABL1'], 'C-KIT': ['KIT'],
    'M-TOR': ['MTOR'], 'MTORC1': ['MTOR'],
}


def col(df, options):
    canonical = {re.sub('[^a-z0-9]', '', str(c).lower()): c for c in df.columns}
    for name in options:
        result = canonical.get(re.sub('[^a-z0-9]', '', name.lower()))
        if result is not None:
            return result
    raise ValueError(f'Missing one of {options}. Columns begin: {df.columns[:30].tolist()}')


def normalize_id(s):
    return pd.to_numeric(s, errors='coerce').astype('Int64')


def gene_symbol(column):
    # DepMap columns look like 'EGFR (1956)'. Their gene symbols are the part before (1956).
    return re.sub(r'\s*\(\d+\)$', '', str(column)).strip().upper()


def load_overrides(path):
    if not path.exists():
        return {}
    frame = pd.read_csv(path, keep_default_na=False)
    for name in ['raw_target', 'action', 'genes']:
        if name not in frame.columns:
            raise ValueError(f'Override CSV is missing {name}')
    result = {}
    for row in frame.itertuples(index=False):
        raw, action, genes = str(row.raw_target).strip().upper(), str(row.action).strip().lower(), str(row.genes)
        if not raw or raw.startswith('#'):
            continue
        if action not in ['map', 'exclude']:
            raise ValueError(f'Override for {raw}: action must be map or exclude')
        result[raw] = (action, [g.strip().upper() for g in re.split(r'[;,| ]+', genes) if g.strip()])
    return result


def map_target(raw, available, overrides):
    key = str(raw).strip().upper()
    if not key or key in ('NAN', 'NONE', '-', 'UNKNOWN', 'NA', 'N/A'):
        return [], 'unresolved', 'Missing/non-gene target'
    if key in overrides:
        action, genes = overrides[key]
        if action == 'exclude':
            return [], 'excluded_by_review', 'Explicitly excluded in target_overrides.csv'
        missing = sorted(set(genes) - available)
        if missing:
            return [], 'unresolved', 'Override genes missing from DepMap: ' + ', '.join(missing)
        return sorted(set(genes)), 'mapped_override', 'Reviewed mapping'
    if key in ALIASES:
        gs = ALIASES[key]
        if set(gs) <= available:
            return gs, 'mapped_alias', 'Unambiguous alias'
    if key in available:
        return [key], 'mapped_exact', 'Exact gene symbol'
    # Only split explicitly delimited multi-gene targets. Families, processes and
    # mixed lists are not assumed to refer to one specific gene.
    parts = [x.strip() for x in re.split(r'\s*[,;/+&]\s*|\s+AND\s+', key) if x.strip()]
    if len(parts) > 1:
        genes = []
        unresolved = []
        for part in parts:
            mapped = ALIASES.get(part, [part] if part in available else [])
            if mapped and set(mapped) <= available:
                genes.extend(mapped)
            else:
                unresolved.append(part)
        if not unresolved and genes:
            return sorted(set(genes)), 'mapped_multi', 'All components resolved'
        return [], 'unresolved', 'Unresolved component(s): ' + ', '.join(unresolved)
    return [], 'unresolved', 'No unambiguous HGNC gene mapping'


def prepare(args):
    OUT.mkdir(parents=True, exist_ok=True)
    print('Loading raw DepMap expression, Model.csv, and GDSC2...', flush=True)
    expr = pd.read_csv(args.expression, low_memory=False)
    expr_key = col(expr, ['ModelID', 'DepMap_ID', 'DepMapID', 'Unnamed: 0'])
    expr = expr.rename(columns={expr_key: 'ModelID'})
    expr['ModelID'] = expr['ModelID'].astype(str).str.strip()
    expr = expr.drop_duplicates('ModelID')
    expression_cols = {gene_symbol(c): c for c in expr.columns if c != 'ModelID'}
    expression_genes = set(expression_cols)

    models = pd.read_csv(args.model, low_memory=False)
    mid = col(models, ['ModelID', 'DepMap_ID', 'DepMapID'])
    cid = col(models, ['COSMICID', 'COSMIC_ID', 'COSMIC ID'])
    models = models[[mid, cid]].rename(columns={mid: 'ModelID', cid: 'COSMIC_ID'})
    models['ModelID'] = models['ModelID'].astype(str).str.strip()
    models['COSMIC_ID'] = normalize_id(models['COSMIC_ID'])
    models = models.dropna().drop_duplicates()
    ambiguous = set(models.groupby('COSMIC_ID').ModelID.nunique().loc[lambda x: x > 1].index)
    models = models.loc[~models.COSMIC_ID.isin(ambiguous)].drop_duplicates('COSMIC_ID')
    models = models[models.ModelID.isin(set(expr.ModelID))]

    gdsc = pd.read_excel(args.gdsc) if args.gdsc.suffix.lower() in ('.xls', '.xlsx') else pd.read_csv(args.gdsc)
    renames = {}
    for name, choices in {
        'COSMIC_ID': ['COSMIC_ID', 'COSMICID'],
        'DRUG_ID': ['DRUG_ID', 'DRUGID'],
        'DRUG_NAME': ['DRUG_NAME', 'DRUGNAME'],
        'LN_IC50': ['LN_IC50', 'LNIC50'],
        'PUTATIVE_TARGET': ['PUTATIVE_TARGET', 'PUTATIVETARGET'],
    }.items():
        renames[col(gdsc, choices)] = name
    gdsc = gdsc.rename(columns=renames)
    gdsc['COSMIC_ID'] = normalize_id(gdsc.COSMIC_ID)
    gdsc['LN_IC50'] = pd.to_numeric(gdsc.LN_IC50, errors='coerce')
    gdsc['DRUG_NAME'] = gdsc.DRUG_NAME.astype(str).str.strip()
    gdsc['PUTATIVE_TARGET'] = gdsc.PUTATIVE_TARGET.fillna('').astype(str).str.strip()
    gdsc = gdsc.dropna(subset=['COSMIC_ID', 'DRUG_ID', 'DRUG_NAME', 'LN_IC50'])
    gdsc = gdsc.merge(models, on='COSMIC_ID', how='inner', validate='many_to_one')
    if gdsc.empty:
        raise ValueError('No matched GDSC/DepMap cell lines')
    # Average replicate screens for identical drug ID/cell line (no imputation).
    group = ['DRUG_NAME', 'DRUG_ID', 'ModelID']
    target_strings = gdsc.groupby(group)['PUTATIVE_TARGET'].agg(lambda s: next((v for v in s if v), '')).reset_index()
    gdsc = gdsc.groupby(group, as_index=False).LN_IC50.mean().merge(target_strings, on=group)
    counts = gdsc.groupby(['DRUG_NAME', 'DRUG_ID'], as_index=False).ModelID.nunique().rename(columns={'ModelID': 'n_cells'})
    best = counts.sort_values(['DRUG_NAME', 'n_cells', 'DRUG_ID'], ascending=[True, False, True]).drop_duplicates('DRUG_NAME')
    best = best[best.n_cells >= args.min_cells].copy()
    if best.empty:
        raise ValueError('No drugs have enough matched cell lines')

    landmarks = [s.strip().upper() for s in args.landmarks.read_text().splitlines() if s.strip()]
    if len(landmarks) != 978 or len(set(landmarks)) != 978:
        raise ValueError(f'Expected 978 unique LINCS genes in {args.landmarks}, got {len(landmarks)} / {len(set(landmarks))}')
    missing_landmarks = sorted(set(landmarks) - expression_genes)
    overrides = load_overrides(args.overrides)
    reviews = []
    for name in sorted(gdsc.PUTATIVE_TARGET.unique()):
        genes, status, note = map_target(name, expression_genes, overrides)
        reviews.append({'raw_target': name, 'mapped_genes': ';'.join(genes), 'status': status, 'note': note})
    review = pd.DataFrame(reviews)
    review.to_csv(OUT / 'target_mapping_review.csv', index=False)
    by_target = {r.raw_target: (r.mapped_genes, r.status) for r in review.itertuples(index=False)}

    manifest = []
    for r in best.itertuples(index=False):
        sample = gdsc[(gdsc.DRUG_NAME == r.DRUG_NAME) & (gdsc.DRUG_ID == r.DRUG_ID)]
        raws = sorted(set(sample.PUTATIVE_TARGET) - {''})
        mapped, bad = set(), []
        for t in raws:
            symbols, status = by_target[t]
            if status.startswith('mapped') and symbols:
                mapped.update(symbols.split(';'))
            else:
                bad.append(f'{t} [{status}]')
        # Conservative inclusion: require mapping of every target label for the drug.
        included = bool(mapped) and not bad
        manifest.append({'drug_name': r.DRUG_NAME, 'drug_id': str(r.DRUG_ID), 'n_cells': int(r.n_cells),
                         'raw_targets': ' | '.join(raws), 'target_genes': ';'.join(sorted(mapped)),
                         'eligible': bool(included),
                         'exclusion_reason': ('; '.join(bad) if bad else ('no target given' if not mapped else '')),
                         'group': ('CDK_HDAC' if any(re.fullmatch(r'(?:CDK|HDAC)\d+[A-Z0-9]*', g) for g in mapped) else 'other')})
    manifest = pd.DataFrame(manifest).sort_values(['eligible', 'n_cells'], ascending=[False, False]).reset_index(drop=True)
    manifest.to_csv(OUT / 'drug_manifest.csv', index=False)
    eligible = manifest[manifest.eligible].reset_index(drop=True)
    if eligible.empty:
        raise ValueError('No drug has fully mappable target(s). Inspect target_mapping_review.csv and target_overrides.csv')

    # The entire panel is fixed using external gene/target annotations only (not LN_IC50).
    # Include targets identified anywhere in the raw response metadata, even if a drug
    # is excluded for incomplete target mapping.
    targets_all = set()
    for genes in review.loc[review.status.str.startswith('mapped'), 'mapped_genes']:
        targets_all.update(genes.split(';'))
    selected_genes = list(dict.fromkeys([g for g in landmarks if g in expression_genes] + sorted(targets_all - set(landmarks))))
    panel = pd.DataFrame({'gene': selected_genes, 'source': ['LINCS' if g in landmarks else 'target_added' for g in selected_genes]})
    panel.to_csv(OUT / 'gene_panel.csv', index=False)
    feature_cols = [expression_cols[g] for g in selected_genes]
    expression = expr.set_index('ModelID')[feature_cols].apply(pd.to_numeric, errors='coerce').astype(np.float32)
    if expression.isna().all().any():
        bad_genes = [g for g, absent in zip(selected_genes, expression.isna().all().tolist()) if absent]
        raise ValueError(f'Entire gene expression columns missing: {bad_genes[:10]}')

    drug_dir = OUT / 'drugs'
    drug_dir.mkdir(exist_ok=True)
    runlist = []
    for index, drug in eligible.iterrows():
        responses = gdsc[(gdsc.DRUG_NAME == drug.drug_name) & (gdsc.DRUG_ID.astype(str) == drug.drug_id)]
        responses = responses.set_index('ModelID').loc[lambda f: f.index.isin(expression.index)].sort_index()
        X = expression.loc[responses.index].to_numpy(copy=True)
        y = responses.LN_IC50.to_numpy(np.float32)
        if len(y) < args.min_cells or not np.isfinite(y).all():
            raise ValueError(f'Unexpected missing data for {drug.drug_name}')
        fold_assignments = np.empty(len(y), dtype=np.int8)
        for number, (_, test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=0).split(X)):
            fold_assignments[test] = number
        label = f'{index:04d}'
        np.savez_compressed(drug_dir / f'{label}.npz', X=X, y=y, model_ids=responses.index.to_numpy(dtype=str),
                            genes=np.asarray(selected_genes, dtype=str), folds=fold_assignments,
                            targets=np.asarray(drug.target_genes.split(';'), dtype=str))
        runlist.append({'idx': index, 'label': label, 'drug_name': drug.drug_name, 'n_cells': len(y),
                        'drug_id': drug.drug_id, 'targets': drug.target_genes, 'group': drug.group})
    runlist = pd.DataFrame(runlist)
    runlist.to_csv(OUT / 'runlist.csv', index=False)
    # Deterministic smaller graph analysis subset. This does not silently replace
    # the all-drug RQ1/RQ2-RQ4 run list.
    controls = runlist[runlist.group == 'CDK_HDAC'].head(10)
    main = runlist[runlist.group != 'CDK_HDAC'].head(10)
    subset = pd.concat([main, controls]).drop_duplicates('label')
    if len(subset) < min(20, len(runlist)):
        extra = runlist[~runlist.label.isin(subset.label)].head(min(20, len(runlist)) - len(subset))
        subset = pd.concat([subset, extra])
    subset.to_csv(OUT / 'graph_subset.csv', index=False)

    summary = {
        'all_drug_names_with_at_least_300_matched_cells': len(best),
        'eligible_fully_mapped_drugs': len(runlist),
        'excluded_due_to_target_mapping': len(best) - len(runlist),
        'lincs_landmarks_requested': len(landmarks),
        'lincs_landmarks_present_in_expression': len(landmarks) - len(missing_landmarks),
        'missing_lincs_landmarks': missing_landmarks,
        'fixed_panel_genes': len(selected_genes),
        'graph_subset_drugs': len(subset),
        'graph_subset_cdk_hdac_count': int((subset.group == 'CDK_HDAC').sum()),
        'raw_input_files': [str(args.expression), str(args.model), str(args.gdsc)],
        'seed': 0,
        'notes': ['Mapping is conservatively automatic unless explicitly overridden.',
                  'Unresolved drug targets excluded, never treated as negative hits.',
                  'Missing expression values retained for train-fold-only imputation.']
    }
    (OUT / 'audit.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print('REVIEW data/final/target_mapping_review.csv and drug_manifest.csv before scientific claims.')
    print(f'Saved {len(runlist)} drug arrays under {drug_dir}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expression', type=Path, default=RAW / 'OmicsExpressionProteinCodingGenesTPMLogp1.csv')
    parser.add_argument('--model', type=Path, default=RAW / 'Model.csv')
    parser.add_argument('--gdsc', type=Path, default=RAW / 'GDSC2_fitted_dose_response_27Oct23.xlsx')
    parser.add_argument('--landmarks', type=Path, default=REF / 'l1000_landmarks.txt')
    parser.add_argument('--overrides', type=Path, default=REF / 'target_overrides.csv')
    parser.add_argument('--min-cells', type=int, default=300)
    args = parser.parse_args()
    for path in [args.expression, args.model, args.gdsc, args.landmarks]:
        if not path.exists():
            parser.error(f'Required input missing: {path}')
    prepare(args)


if __name__ == '__main__':
    main()
