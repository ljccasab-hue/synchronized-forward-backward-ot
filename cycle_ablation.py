import torch
import torch.nn as nn
import numpy as np
from datasets import sample_gaussian_2d, visualize_forward_comparison
from solvers.solvers_2d import BarycenterFlowSolver, get_schedules
from torch.utils.data import DataLoader, TensorDataset
from itertools import cycle
from tqdm import tqdm
import matplotlib.pyplot as plt


def train(z, x, device, use_cycle, epochs=40, batch_size=512):
    z_loader = DataLoader(TensorDataset(torch.from_numpy(z)), batch_size=batch_size, shuffle=True, drop_last=True)
    x_loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=True, drop_last=True)

    solver = BarycenterFlowSolver(device)
    steps_per_epoch = min(len(z_loader), len(x_loader))

    tag = "with_cycle" if use_cycle else "no_cycle"
    epoch_pbar = tqdm(range(epochs), desc=f"Training ({tag})", unit="epoch")

    for epoch in epoch_pbar:
        g_loss_acc, d_loss_acc, ot_loss_acc = 0.0, 0.0, 0.0

        for (zb,), (xb,) in zip(cycle(z_loader), x_loader):
            zb = zb.to(device)
            xb = xb.to(device)

            lambdas = get_schedules(epoch, use_cycle=use_cycle)
            weights = lambdas[0:3]
            lg, ld, lot = solver.train_step(zb, xb, weights)

            g_loss_acc += lg
            d_loss_acc += ld
            ot_loss_acc += lot

        epoch_pbar.set_postfix({
            "G": f"{g_loss_acc/steps_per_epoch:.3f}",
            "D": f"{d_loss_acc/steps_per_epoch:.3f}",
            "OT": f"{ot_loss_acc/steps_per_epoch:.3f}",
        })

    solver.G_f.eval()
    return solver

def run_gaussian_to_gaussian():
    print("\n=== Experiment: Gaussian(-5,0) -> Gaussian(5,0) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    N = 60000
    EPOCHS = 20

    z = sample_gaussian_2d(N, mean=[-5.0, 0], cov=[[1.0, 0.0], [0.0, 1.0]], seed=0)
    x = sample_gaussian_2d(N, mean=[5.0, 0], cov=[[1.0, 0.0], [0.0, 1.0]], seed=1)

    solver_cycle = train(z, x, device, use_cycle=True, epochs=EPOCHS)
    solver_nocycle = train(z, x, device, use_cycle=False, epochs=EPOCHS)

    visualize_forward_comparison(solver_cycle, solver_nocycle, z[:8000], x[:8000])

    print("Done.")


if __name__ == "__main__":
    run_gaussian_to_gaussian()