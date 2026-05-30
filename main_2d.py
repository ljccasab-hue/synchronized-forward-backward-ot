import torch
import torch.nn as nn
from datasets import sample_gaussian_2d, make_swiss_roll_2d
from datasets import visualize_transport_panel, visualize_interpolation_paths,make_progress_panel
from solvers.solvers_2d import BarycenterFlowSolver, get_schedules
from torch.utils.data import DataLoader, TensorDataset
from itertools import cycle
import copy
from tqdm import tqdm

# =========================================================
# 4) Run Experiment
# =========================================================
def run_gaussian_to_swissroll():
    print("\n=== Running Experiment: Gaussian -> Swiss roll ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    BATCH_SIZE = 512
    N          = 60000
    EPOCHS     = 40

    z = sample_gaussian_2d(
        N,
        mean=[0.0, 0.0],
        cov=[[2.0, 0.0], [0.0, 2.0]],
        seed=0
    )
    x = make_swiss_roll_2d(N, noise=0.35, seed=1)

    z_loader = DataLoader(TensorDataset(torch.from_numpy(z)), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    x_loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    solver = BarycenterFlowSolver(device)
    steps_per_epoch = min(len(z_loader), len(x_loader))
    checkpoints = []
    checkpoints.append((0, copy.deepcopy(solver.G_f.state_dict())))
    epoch_pbar = tqdm(range(EPOCHS), desc="Training (Gaussian <-> Swiss)", unit="epoch")

    for epoch in epoch_pbar:
        g_loss_acc, d_loss_acc, ot_loss_acc = 0.0, 0.0, 0.0

        for (zb,), (xb,) in zip(cycle(z_loader), x_loader):
            zb = zb.to(device)
            xb = xb.to(device)

            lambdas = get_schedules(epoch)
            weights = lambdas[0:3]
            lg, ld, lot= solver.train_step(zb, xb, weights)

            g_loss_acc += lg
            d_loss_acc += ld
            ot_loss_acc += lot

        epoch_pbar.set_postfix({
            "G": f"{g_loss_acc/steps_per_epoch:.3f}",
            "D": f"{d_loss_acc/steps_per_epoch:.3f}",
            "OT": f"{ot_loss_acc/steps_per_epoch:.3f}",
        })

        if (epoch + 1) %2 ==0 and (epoch + 1) < 20:
            checkpoints.append((epoch+1, copy.deepcopy(solver.G_f.state_dict())))

       
    solver.G_f.eval()
    z_vis = z[:8000]
    x_vis = x[:8000]
    visualize_transport_panel(solver, z_vis, x_vis, n=5000,title_prefix=f"Epoch {epoch+1}")
    visualize_interpolation_paths(solver, z_vis, x_vis, n_paths=200,n_steps=20,title=f"Epoch {epoch+1}: interpolation paths z -> G_f(z)")
    make_progress_panel(solver, z, x, checkpoints, device, n_cols=5)

    print("Done.")

if __name__ == "__main__":
    run_gaussian_to_swissroll()