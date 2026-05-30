import torch
from datasets import make_celeba_gender_loaders
from datasets import visualize_cycle, visualize_mccann_interpolation, visualize_source_and_target
from solvers.solvers import BarycenterFlowSolver, get_schedules, load_config
from itertools import cycle
from tqdm import tqdm
import yaml

cfg = load_config("configs/models/celeba-ot.yaml")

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
def run_celeba_female_to_male_experiment():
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

    epoch_pbar = tqdm(range(EPOCHS), desc="Training", unit="epoch")

    steps = len(male_loader)

    for epoch in epoch_pbar:
        g_loss_acc, d_loss_acc, ot_loss_acc= 0, 0, 0

        for (x0_f, _), (x1_m, _) in zip(cycle(female_loader), male_loader):
            x0_clean = x0_f.to(device)  # female clean
            x1_clean = x1_m.to(device)  # male clean

            lambdas = get_schedules(epoch, cfg)
            weights = lambdas[0:3]

            lg, ld, lot= solver.train_step(x0_clean, x1_clean, weights)

            g_loss_acc += lg
            d_loss_acc += ld
            ot_loss_acc += lot

        
        epoch_pbar.set_postfix({
            'G': f"{g_loss_acc/steps:.3f}",
            'D': f"{d_loss_acc/steps:.3f}",
            'OT': f"{ot_loss_acc/steps:.3f}",
        })

        if (epoch + 1) % 10 == 0:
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
    run_celeba_female_to_male_experiment()