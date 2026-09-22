import torch
from datasets import make_mnist_loader_filtered
from datasets import visualize_mapping
from solvers.solvers import BarycenterFlowSolver, get_schedules, load_config
from itertools import cycle
from tqdm import tqdm
import numpy as np


cfg = load_config("configs/models/mnist-ot.yaml")

# =========================================================
# MNIST Experiment
# =========================================================
def run_mnist_to_mnist():
    """0-4 → 5-9"""
    print("\n=== Running Experiment: MNIST 0-4 -> 5-9 ===")
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    BATCH_SIZE = cfg['training']['batch_size']
    EPOCHS     = cfg['training']['epochs']
    IMG_SIZE   = cfg['training']['img_size']

    loader_04 = make_mnist_loader_filtered(
        root="./datasets", batch_size=BATCH_SIZE,
        img_size=IMG_SIZE, classes=[0,1,2,3,4]
    )
    loader_59 = make_mnist_loader_filtered(
        root="./datasets", batch_size=BATCH_SIZE,
        img_size=IMG_SIZE, classes=[5,6,7,8,9]
    )

    solver = BarycenterFlowSolver(device, cfg)

    total_steps_per_epoch = len(loader_59)

    epoch_pbar = tqdm(range(EPOCHS), desc="Training", unit="epoch")

    for epoch in epoch_pbar:
        g_loss_acc, d_loss_acc, ot_loss_acc = 0.0, 0.0, 0.0

        for (x0, _), (x1, _) in zip(cycle(loader_04), loader_59):
            x0 = x0.to(device)
            x1 = x1.to(device)

            lambdas = get_schedules(epoch, cfg)
            weights = lambdas[0:3]

            lg, ld, lot= solver.train_step(x0, x1, weights)

            g_loss_acc += lg
            d_loss_acc += ld
            ot_loss_acc += lot

        epoch_pbar.set_postfix({
            "G": f"{g_loss_acc/total_steps_per_epoch:.3f}",
            "D": f"{d_loss_acc/total_steps_per_epoch:.3f}",
            "OT": f"{ot_loss_acc/total_steps_per_epoch:.3f}",
        })

        if (epoch + 1) % 5 == 0:
            solver.G_f.eval()
            visualize_mapping(solver.G_f, loader_04, device, epoch+1)
            

    solver.G_f.eval()
    visualize_mapping(solver.G_f, loader_04, device, epoch+1)

    def compute_transport_cost(model, loader, device):
        all_costs = []
        with torch.no_grad():
            for (x0, _) in loader:
                x0   = x0.to(device)
                T_x0 = model(x0)
                cost = ((x0 - T_x0) ** 2).sum(dim=[1, 2, 3])  # L2 squared per image
                all_costs.append(cost.cpu().numpy())
        return np.mean(np.concatenate(all_costs))

    loader_04_train = make_mnist_loader_filtered(
        root="./datasets", batch_size=BATCH_SIZE,
        img_size=IMG_SIZE, classes=[0,1,2,3,4], train=True
    )
    loader_04_test = make_mnist_loader_filtered(
        root="./datasets", batch_size=BATCH_SIZE,
        img_size=IMG_SIZE, classes=[0,1,2,3,4], train=False
    )

    tc_train = compute_transport_cost(solver.G_f, loader_04_train, device)
    tc_test  = compute_transport_cost(solver.G_f, loader_04_test,  device)

    print(f"\nTransport cost (train): {tc_train:.4f}  n={len(loader_04_train.dataset)}")
    print(f"Transport cost (test):  {tc_test:.4f}  n={len(loader_04_test.dataset)}")

    print("Done.")

def main():
    run_mnist_to_mnist()

if __name__ == "__main__":
    main()