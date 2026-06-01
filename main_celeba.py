import torch
from datasets import make_celeba_gender_loaders
from datasets import visualize_cycle, visualize_mccann_interpolation, visualize_source_and_target
from solvers.solvers import BarycenterFlowSolver, get_schedules, load_config
from itertools import cycle
from tqdm import tqdm
import matplotlib.pyplot as plt
import yaml
import os

cfg = load_config("configs/models/celeba-ot.yaml")

CHECKPOINT_DIR = "./results/celeba/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# =========================================================
# Save / Load helpers
# =========================================================
def save_checkpoint(solver, epoch, path):
    torch.save({
        "epoch": epoch,
        "G_f_state": solver.G_f.state_dict(),
        "G_g_state": solver.G_g.state_dict(),
        # save optimizers too so training can be resumed
        "opt_G_state": solver.opt_G.state_dict(),
        "opt_D_state": solver.opt_D.state_dict(),
    }, path)
    print(f"  [ckpt] Saved → {path}")
 
 
def load_checkpoint(solver, path, device):
    ckpt = torch.load(path, map_location=device)
    solver.G_f.load_state_dict(ckpt["G_f_state"])
    solver.G_g.load_state_dict(ckpt["G_g_state"])
    solver.opt_G.load_state_dict(ckpt["opt_G_state"])
    solver.opt_D.load_state_dict(ckpt["opt_D_state"])
    start_epoch = ckpt["epoch"] + 1
    print(f"  [ckpt] Resumed from epoch {ckpt['epoch']} → {path}")
    return start_epoch

# =========================================================
# Helper: collect first N images from a loader (no shuffle)
# =========================================================
def collect_fixed_images(loader, n=50, device='cpu'):
    imgs = []
    for batch, _ in loader:
        imgs.append(batch)
        if sum(b.shape[0] for b in imgs) >= n:
            break
    fixed = torch.cat(imgs, dim=0)[:n]   # (n, C, H, W)
    return fixed.to(device)

# =========================================================
# 4) Run Experiment
# =========================================================
def run_celeba_female_to_male_experiment(resume_path=None):
    print("\n=== Running Experiment: CelebA (x0=female, x1=male) ===")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    BATCH_SIZE = cfg['training']['batch_size']
    EPOCHS     = cfg['training']['epochs']
    IMG_SIZE   = cfg['training']['img_size']

    female_loader, male_loader = make_celeba_gender_loaders(
        root="./datasets", batch_size=BATCH_SIZE, num_workers=0, img_size=IMG_SIZE, split="train"
    )

    # fixed evaluation set: first 50 female images
    female_loader_eval, _ = make_celeba_gender_loaders(
        root="./datasets", batch_size=50, num_workers=0,
        img_size=IMG_SIZE, split="train", shuffle=False
    )
    fixed_x0 = collect_fixed_images(female_loader_eval, n=50, device=device)
    print(f"Fixed female eval set: {fixed_x0.shape}")

    solver = BarycenterFlowSolver(device, cfg)

    start_epoch = 0
    if resume_path and os.path.isfile(resume_path):
        start_epoch = load_checkpoint(solver, resume_path, device)
    elif resume_path:
        print(f"  [ckpt] Warning: {resume_path} not found, starting from scratch.")

    epoch_pbar = tqdm(range(start_epoch, EPOCHS), desc="Training", unit="epoch")
    history = {"G": [], "D": [], "Transport": []}
    steps = len(male_loader)

    for epoch in epoch_pbar:
        solver.G_f.train()
        solver.G_g.train()
        g_loss_acc, d_loss_acc, ot_loss_acc, transport_acc = 0, 0, 0, 0

        for (x0_f, _), (x1_m, _) in zip(cycle(female_loader), male_loader):
            x0_clean = x0_f.to(device)  # female clean
            x1_clean = x1_m.to(device)  # male clean

            lambdas = get_schedules(epoch, cfg)
            weights = lambdas[0:3]

            lg, ld, lot= solver.train_step(x0_clean, x1_clean, weights)

            with torch.no_grad():
                transport_cost = ((solver.G_f(x0_clean) - x0_clean) ** 2).sum(dim=[1, 2, 3]).mean()
            transport_acc += transport_cost.item()

            g_loss_acc += lg
            d_loss_acc += ld
            ot_loss_acc += lot

        
        epoch_pbar.set_postfix({
            'G':  f"{g_loss_acc/steps:.3f}",
            'D':  f"{d_loss_acc/steps:.3f}",
            'OT': f"{ot_loss_acc/steps:.3f}",
            'T':  f"{transport_acc/steps:.3f}",
        })

        history["G"].append(g_loss_acc / steps)
        history["D"].append(d_loss_acc / steps)
        history["Transport"].append(transport_acc / steps)

        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"ckpt_ep{epoch+1:04d}.pt")
            save_checkpoint(solver, epoch, ckpt_path)

            solver.G_f.eval()
            solver.G_g.eval()
            # -------------------------
            # 2) cycle maps
            # -------------------------
            visualize_cycle(
                solver.G_f, solver.G_g,
                x0_clean.to(device),
                n_show=10,
                title=f"Cycle_x0_f(x0)_g(f(x0))_ep{epoch+1}",
                row1_label="female $x_{0}$",
                row2_label="male? $G_f(x_{0})$",
                row3_label="female rec $G_g(G_f(x_{0}))$"
            )
            visualize_cycle(
                solver.G_g, solver.G_f,
                x1_clean.to(device),
                n_show=10,
                title=f"Cycle_x1_g(x1)_f(g(x1))_ep{epoch+1}",
                row1_label="male $x_{1}$",
                row2_label="female? $G_g(x_{1})$",
                row3_label="male rec $G_f(G_g(x_{1}))$"
            )
            visualize_source_and_target(
                solver.G_f, fixed_x0,
                n_show=50,
                title=f"Fixed50_src_tgt_ep{epoch+1}",
                row1_label="female $x_0$",
                row2_label="male $G_f(x_0)$",
                ncols=10
            )

    final_path = os.path.join(CHECKPOINT_DIR, "final_model.pt")
    save_checkpoint(solver, EPOCHS - 1, final_path)

    def plot_loss_curves(history, save_dir):
        epochs = range(1, len(history["G"]) + 1)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        for ax, (key, label) in zip(axes, [
            ("G",  "Generator Loss"),
            ("D",  "Discriminator Loss"),
            ("Transport", "L2 Per-Sample Squared Transport Cost"),
        ]):
            ax.plot(epochs, history[key], linewidth=1.5)
            ax.set_title(label)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(save_dir, "loss_curves.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  [plot] Loss curves saved → {path}")

    plot_loss_curves(history, "results/celeba/")
    
    solver.G_f.eval()
    solver.G_g.eval()

    x0_f, _ = next(iter(female_loader))
    x1_m, _ = next(iter(male_loader))
    x0 = x0_f.to(device)
    x1 = x1_m.to(device)

    # -------------------------
    # McCann Interpolation
    # -------------------------
    for lam in [0.5]:
        visualize_mccann_interpolation(
            solver.G_f, x0,
            n_show=10,
            lam=lam,
            title=f"McCann_interp_female_to_male_lam{lam}"
        )
        visualize_mccann_interpolation(
            solver.G_g, x1,
            n_show=10,
            lam=lam,
            title=f"McCann_interp_male_to_female_lam{lam}"
        )

    print("Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a checkpoint to resume training from")
    args = parser.parse_args()

    run_celeba_female_to_male_experiment(resume_path=args.resume)