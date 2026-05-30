import anndata
import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import rbf_kernel
import numpy as np 

def mmd_distance(x, y, gamma):
        xx = rbf_kernel(x, x, gamma)
        xy = rbf_kernel(x, y, gamma)
        yy = rbf_kernel(y, y, gamma)

        return xx.mean() + yy.mean() - 2 * xy.mean()


def compute_scalar_mmd(target, transport, gammas=None):
    if gammas is None:
        gammas = np.logspace(1, -3, num=50) 
        #gammas = [2, 1, 0.5, 0.1, 0.01, 0.005]

    def safe_mmd(*args):
        try:
            mmd = mmd_distance(*args)
        except ValueError:
            mmd = np.nan
        return mmd

    return np.mean(list(map(lambda x: safe_mmd(target, transport, x), gammas)))


def compute_knn_enrichment(imputed, treated, k=100):
    combined = np.vstack([imputed, treated])
    labels = np.array([0] * len(imputed) + [1] * len(treated))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(combined)
    _, indices = nn.kneighbors(imputed)
    enrichment = (labels[indices[:, 1:]] == 0).mean()
    return enrichment

 
def evaluate(predicted_X, treated_X, source_X, n_cells_list=[100, 250, 500], n_reps=10):
    results = []

    for ncells in n_cells_list:
        if ncells > min(len(predicted_X), len(treated_X), len(source_X)):
            break
        for r in range(n_reps):
            idx_t = np.random.choice(len(treated_X), ncells, replace=False)
            idx_i = np.random.choice(len(predicted_X), ncells, replace=False)
            idx_s = np.random.choice(len(source_X), ncells, replace=False)
            trt = treated_X[idx_t]
            imp = predicted_X[idx_i]
            src = source_X[idx_s]

            mut, mui = trt.mean(0), imp.mean(0)
            stdt, stdi = trt.std(0), imp.std(0)
            mus = src.mean(0)

            delta_real = mut - mus
            delta_pred = mui - mus
            signature_corr, _ = pearsonr(delta_real, delta_pred)

            r2_means, _ = pearsonr(mut, mui)
            r2_stds, _  = pearsonr(stdt, stdi)

            mmd = compute_scalar_mmd(trt, imp) 
            enrich_k50  = compute_knn_enrichment(imp, trt, k=50)
            enrich_k100 = compute_knn_enrichment(imp, trt, k=100)

            results.append({
                'ncells':       ncells,
                'l2-means':     np.linalg.norm(mut - mui),
                'l2-stds':      np.linalg.norm(stdt - stdi),
                'r2-means':     r2_means,
                'r2-stds':      r2_stds,
                'signature-corr':  signature_corr,
                'mmd':          mmd,
                'enrich-k50':   enrich_k50,
                'enrich-k100':  enrich_k100,
            })

    return pd.DataFrame(results)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir',    type=str, required=True,  help='Result dir (contains predictions.h5ad, evals saved here)')
    parser.add_argument('--data_path', type=str, required=True,  help='Path to original .h5ad')
    parser.add_argument('--features',  type=str, default=None,   help='Path to features.txt (optional)')
    parser.add_argument('--source',    type=str, default='control', help='Source label')
    parser.add_argument('--target',    type=str, required=True,  help='Target label')
    parser.add_argument('--condition', type=str, default='drug', help='Obs column for condition')
    return parser.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)

    # ── Load ───────────────────────────────────────────────
    original  = anndata.read(args.data_path)
    predicted = anndata.read(outdir / 'predictions.h5ad')

    if args.features is not None:
        features_path = Path(args.features)
    elif (Path(args.data_path).parent / 'features.txt').exists():
        features_path = Path(args.data_path).parent / 'features.txt'
        print(f"Auto-detected features: {features_path}")
    else:
        features_path = None

    if features_path is not None:
        features = features_path.read_text().split()
        original = original[:, features].copy()
        print(f"Using {len(features)} features")
    else:
        print(f"No features.txt, using all {original.n_vars} genes")

    predicted.var_names = original.var_names

    # ── Extract arrays ─────────────────────────────────────
    treated = original[original.obs[args.condition] == args.target].X
    source  = original[original.obs[args.condition] == args.source].X
    pred    = predicted.X

    for name, arr in [('treated', treated), ('source', source), ('pred', pred)]:
        if hasattr(arr, 'A'):
            arr = arr.A
        locals()[name] = arr  # won't work, assign explicitly below

    if hasattr(treated, 'A'): treated = treated.A
    if hasattr(source,  'A'): source  = source.A
    if hasattr(pred,    'A'): pred    = pred.A

    print(f"treated: {treated.shape}")
    print(f"source:  {source.shape}")
    print(f"pred:    {pred.shape}")

    # ── Evaluate ───────────────────────────────────────────
    print("\n=== Identity (no transport) ===")
    identity_evals = evaluate(source, treated, source)
    print(identity_evals.groupby('ncells').mean(numeric_only=True).to_string())

    print(f"\n=== CellOTFlow: {args.target} ===")
    model_evals = evaluate(pred, treated, source)
    print(model_evals.groupby('ncells').mean(numeric_only=True).to_string())

    # ── Save ───────────────────────────────────────────────
    identity_evals.to_csv(outdir / 'evals_identity.csv',    index=False)
    model_evals.to_csv(   outdir / 'evals_cellotflow.csv',  index=False)
    print(f"\nSaved CSVs to {outdir}/")

    # ── Transport cost (train & test) ──────────────────────
    pred_obs_names = predicted.obs_names
    source_matched = original[pred_obs_names].copy()
    source_X = source_matched.X
    if hasattr(source_X, 'A'): source_X = source_X.A

    if hasattr(pred, 'A'): pred = pred.A

    tc_all   = np.mean(np.sum((source_X - pred) ** 2, axis=1))
    print(f"Transport cost (all):   {tc_all:.4f}  n={len(pred)}")



if __name__ == '__main__':
    main()