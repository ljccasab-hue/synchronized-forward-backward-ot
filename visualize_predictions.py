import argparse
import anndata
import scanpy as sc
import matplotlib.pyplot as plt
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir',  type=str, required=True,  help='Path to result dir (contains predictions.h5ad)')
    parser.add_argument('--data_path',   type=str, required=True,  help='Path to original .h5ad')
    parser.add_argument('--features', type=str, default=None, help='Path to features.txt (optional)')
    parser.add_argument('--source',      type=str, default='control',    help='Source drug label')
    parser.add_argument('--target',      type=str, required=True,  help='Target drug label')
    parser.add_argument('--condition',   type=str, default='drug',       help='Obs column for condition')
    return parser.parse_args()


def main():
    args   = parse_args()
    outdir = Path(args.outdir)
    save_path            = outdir / 'umap_predictions.png'
    save_path_individual = outdir / 'umap_individual.png'

    # ── Load ───────────────────────────────────────────────────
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
        print(f"No features.txt found, using all {original.n_vars} genes")

    predicted.var_names = original.var_names

    print(f"Original : {original.shape}")
    print(f"Predicted: {predicted.shape}")

    # ── Label ──────────────────────────────────────────────────
    original_source = original[original.obs[args.condition] == args.source].copy()
    original_target = original[original.obs[args.condition] == args.target].copy()

    pop_source    = f'source ({args.source})'
    pop_target    = f'target (real {args.target})'
    pop_predicted = f'target (predicted {args.target})'

    original_source.obs['population'] = pop_source
    original_target.obs['population'] = pop_target
    predicted.obs['population']       = pop_predicted

    palette = {
        pop_source:    '#4e79a7',
        pop_target:    '#2ca02c',
        pop_predicted: '#d62728',
    }

    # ── Joint embedding ────────────────────────────────────────
    combined = anndata.concat([original_source, original_target, predicted])
    combined.obs_names_make_unique()
    sc.pp.neighbors(combined, n_neighbors=15, use_rep='X')
    sc.tl.umap(combined)

    fig, ax = plt.subplots(figsize=(7, 6))
    sc.pl.umap(combined, color='population', palette=palette,
               title='Source / Real / Predicted', ax=ax, show=False,
               legend_loc='right margin')
    plt.tight_layout()
    plt.savefig(outdir / 'umap_all.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {outdir / 'umap_all.png'}")
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    real_vs_pred = combined[combined.obs['population'].isin(
        [pop_target, pop_predicted])].copy()
    sc.pl.umap(real_vs_pred, color='population', palette=palette,
               title=f'Real vs Predicted {args.target}', ax=ax, show=False,
               legend_loc='right margin')
    plt.tight_layout()
    plt.savefig(outdir / 'umap_real_vs_predicted.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {outdir / 'umap_real_vs_predicted.png'}")
    plt.close()

    groups = [
        (pop_source,                        '#4e79a7', f'Source ({args.source})',          'umap_source.png'),
        (pop_predicted,                     '#d62728', f'Predicted {args.target}',         'umap_predicted.png'),
        (pop_target,                        '#2ca02c', f'Real {args.target}',              'umap_real.png'),
        ([pop_source, pop_predicted], None, f'Source + Predicted {args.target}',           'umap_source_predicted.png'),
    ]

    for (pop_label, color, title, filename) in groups:
        pops = pop_label if isinstance(pop_label, list) else [pop_label]
        subset = combined[combined.obs['population'].isin(pops)].copy()

        fig, ax = plt.subplots(figsize=(7, 6))
        sc.pl.umap(
            subset,
            color='population',
            palette=palette,
            title=title,
            ax=ax,
            show=False,
            legend_loc='right margin',
        )
        ax.set_title(title, fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(outdir / filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {outdir / filename}")
        plt.close()
    

if __name__ == '__main__':
    main()