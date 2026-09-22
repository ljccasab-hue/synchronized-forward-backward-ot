import sys
import numpy as np
from collections import namedtuple
from tqdm import trange
import yaml
from itertools import cycle
from absl import app, flags
from utils.experiment import prepare
import torch
import random
from tqdm.auto import tqdm
from data.cell import load_cell_data
from data.utils import cast_loader_to_iterator
from solvers.solvers_cell import BarycenterFlowSolver, get_schedules,compute_scalar_mmd
Pair = namedtuple("Pair", "source target")

FLAGS = flags.FLAGS

flags.DEFINE_multi_string("config", "", "Path to config")
flags.DEFINE_string("exp_group", "cellot_exps", "Name of experiment.")
flags.DEFINE_string("online", "offline", "Run experiment online or offline.")
flags.DEFINE_boolean("restart", False, "Delete cache.")
flags.DEFINE_boolean("debug", False, "Debug mode.")
flags.DEFINE_boolean("dry", False, "Dry mode.")
flags.DEFINE_boolean("verbose", False, "Run in verbose mode.")

# =========================================================
# Cell Experiment
# =========================================================

def run_cell_ot(argv):

    print("\n=== Running Experiment: Cells ===")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    config, outdir = prepare(argv)
    print("hidden_dim =", config.model.hidden_dim)
    print("num_layers =", config.model.num_layers)
    print("disc hidden=", config.model.discriminator.hidden_dim)
    print("disc layers=", config.model.discriminator.num_layers)
    print("target =", config.data.get("target", "NOT SET"))
    loader, model_kwargs = load_cell_data(config, include_model_kwargs=True)
    iterator = cast_loader_to_iterator(loader, cycle_all=False)
    print(f"Input dim: {model_kwargs['input_dim']}")

    n_epochs = config.training.n_epochs          # ← yaml 里改成 n_epochs
    solver = BarycenterFlowSolver(device, config, input_dim=model_kwargs['input_dim'])
    pbar = tqdm(
        range(n_epochs),
        desc="Epochs",
        unit="epoch",
        leave=False,
        dynamic_ncols=True
    )

    minmmd = np.inf                      

    log_epochs_full = []
    log_ot_full     = []
    log_mmd_full    = []

    pair_batch_on = 'pair_batch_on' in config.training
    ot_decay = config.training.ot_decay


    if pair_batch_on:
        n_source = sum(len(b) for k in loader.train.source for b in loader.train.source[k])
        n_target = sum(len(b) for k in loader.train.target for b in loader.train.target[k])
        steps_per_epoch = sum(len(loader.train.source[k]) for k in loader.train.source)
    else:
        n_source = sum(len(b) for b in loader.train.source)
        n_target = sum(len(b) for b in loader.train.target)
        steps_per_epoch = len(loader.train.source)

    print(f"Train | source: {n_source}  target: {n_target}")

    for epoch in pbar:
        g_loss_acc, d_loss_acc, ot_loss_acc = 0.0, 0.0, 0.0
        cyc_test_acc, ot_test_acc, mmd_test_acc = 0.0, 0.0, 0.0
        n_train_batches = 0

        if pair_batch_on:
            keys      = list(loader.train.target.keys())
            test_keys = list(loader.test.target.keys())
            for key in keys:
                target_cycle = cycle(loader.train.target[key])
                for source in loader.train.source[key]: 
                    source = source.to(device)
                    target = next(target_cycle).to(device)

                    lambdas = get_schedules(epoch // 10, ot_decay=ot_decay)
                    weights = lambdas[0:3]
                    lg, ld, lot= solver.train_step(source, target, weights)

                    g_loss_acc  += lg
                    d_loss_acc  += ld
                    ot_loss_acc += lot
                    n_train_batches += 1

            test_key = random.choice(test_keys)
            test_target_cycle = cycle(loader.test.target[test_key])
            for test_source in loader.test.source[test_key]:
                test_source = test_source.to(device)
                test_target = next(test_target_cycle).to(device)
                lot, lcyc, mmd = solver.evaluate_step(test_source, test_target)
                ot_test_acc  += lot
                cyc_test_acc += lcyc
                mmd_test_acc += mmd

        else:
            target_cycle = cycle(loader.train.target)
            for source in loader.train.source: 
                source = source.to(device)
                target = next(target_cycle).to(device)

                lambdas = get_schedules(epoch // 10, ot_decay=ot_decay)
                weights = lambdas[0:3]
                lg, ld, lot= solver.train_step(source, target, weights)

                g_loss_acc  += lg
                d_loss_acc  += ld
                ot_loss_acc += lot
                n_train_batches += 1

            test_target_cycle = cycle(loader.test.target)
            for test_source in loader.test.source:
                test_source = test_source.to(device)
                test_target = next(test_target_cycle).to(device)
                lot, lcyc, mmd = solver.evaluate_step(test_source, test_target)
                ot_test_acc  += lot
                cyc_test_acc += lcyc
                mmd_test_acc += mmd

        full_ot, full_cyc, full_mmd = evaluate_full_dataset(solver, loader, device)

        log_epochs_full.append(epoch)
        log_ot_full.append(full_ot)
        log_mmd_full.append(full_mmd)

        n_test_batches = max(
            len(loader.test.source) if not pair_batch_on else
            sum(len(loader.test.source[k]) for k in loader.test.source), 1
        )

        pbar.set_postfix_str(
            f"Epoch {epoch:04d} | "
            f"G={g_loss_acc/n_train_batches:.4f}  "
            f"D={d_loss_acc/n_train_batches:.4f}  "
            f"OT={ot_loss_acc/n_train_batches:.4f} | "
            f"OT_test={ot_test_acc/n_test_batches:.4f}  "
            f"Cyc_test={cyc_test_acc/n_test_batches:.4f}  "
            f"MMD={full_mmd:.4f}  BestMMD={minmmd:.4f}"
        )

        if full_mmd < minmmd:
            minmmd = full_mmd
            outdir.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch':   epoch,
                'minmmd':  minmmd,
                'G_f':     solver.G_f.state_dict(),
                'G_g':     solver.G_g.state_dict(),
                'D_m':     solver.D_m.state_dict(),
                'D_f':     solver.D_f.state_dict(),
            }, outdir / 'model_best.pt')

    torch.save({
        'epoch': n_epochs,
        'G_f':   solver.G_f.state_dict(),
        'G_g':   solver.G_g.state_dict(),
    }, outdir / 'model_final.pt')

    print(f"\nLoading best model (MMD={minmmd:.4f}) for prediction...")
    best_ckpt = torch.load(outdir / 'model_best.pt', map_location=device, weights_only=False)
    solver.G_f.load_state_dict(best_ckpt['G_f'])
    solver.G_f.eval()

    # ── Plot ─────────────────────────────────────
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(log_epochs_full, log_ot_full,
                 label='OT Loss (full dataset)', alpha=0.9, linewidth=2,
                 color='navy', marker='o', markersize=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('OT Loss')
    axes[0].set_title('OT Loss over Training')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(log_epochs_full, log_mmd_full,
                 label='MMD (full dataset)', alpha=0.9, linewidth=2,
                 color='darkorange', marker='o', markersize=3)
    axes[1].axhline(y=minmmd, color='red', linestyle='--', linewidth=1,
                    label=f'Best MMD={minmmd:.4f}')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MMD')
    axes[1].set_title('MMD over Training')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outdir / 'loss_curves.png', dpi=150)
    plt.close()
    print(f"Saved loss curves to: {outdir / 'loss_curves.png'}")

    # ── Save Prediction Result ───────────────────────────────────────────────
    import anndata
    data = load_cell_data(config, return_as='anndata')
    source_data = data[data.obs['transport'] == 'source'].copy()
    inputs = torch.tensor(source_data.X, dtype=torch.float32).to(device)
    with torch.no_grad():
        preds = solver.G_f(inputs).cpu().numpy()
    pred_adata = anndata.AnnData(preds, obs=source_data.obs.copy())
    pred_adata.write(outdir / 'predictions.h5ad')
    print(f"\nSaved model and predictions to: {outdir}")


def evaluate_full_dataset(solver, loader, device):
    solver.G_f.eval()
    solver.G_g.eval()

    total_ot, total_cyc = 0.0, 0.0
    n_batches = 0
    all_transport, all_target = [], []

    with torch.no_grad():
        for source, target in zip(loader.test.source, loader.test.target):
            source = source.to(device)
            target = target.to(device)
            lot, lcyc, mmd = solver.evaluate_step(source, target)
            total_ot  += lot
            total_cyc += lcyc
            n_batches += 1

            transport = solver.G_f(source)
            all_transport.append(transport.cpu().numpy())
            all_target.append(target.cpu().numpy())

    # Compute MMD
    all_transport = np.concatenate(all_transport, axis=0)
    all_target    = np.concatenate(all_target,    axis=0)
    full_mmd = compute_scalar_mmd(all_target, all_transport)

    solver.G_f.train()
    solver.G_g.train()

    return total_ot / n_batches, total_cyc / n_batches, full_mmd


if __name__ == "__main__":
    run_cell_ot(sys.argv)