import os
import numpy as np
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import math
import json

# =========================================================
# 3) CelebA loaders
# =========================================================
def make_celeba_attribute_loaders(
    attribute="Male",
    root="./datasets", batch_size=64,
    num_workers=4, img_size=64,
    split="train", download=False, shuffle=True
):
    tfm = transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    celeba_root = os.path.join(root, "celeba")
    print(f'CelebA root: {celeba_root}')
    required_files = [
        os.path.join(celeba_root, "identity_CelebA.txt"),
        os.path.join(celeba_root, "list_attr_celeba.txt"),
        os.path.join(celeba_root, "list_bbox_celeba.txt"),
        os.path.join(celeba_root, "list_eval_partition.txt"),
        os.path.join(celeba_root, "list_landmarks_align_celeba.txt"),
    ]
    image_dir = os.path.join(celeba_root, "img_align_celeba")

    if not download:
        missing = [p for p in required_files if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "CelebA annotation files are missing.\n"
                f"Expected under: {celeba_root}\n"
                f"Missing files:\n" + "\n".join(missing)
            )

        if not os.path.isdir(image_dir):
            raise FileNotFoundError(
                "CelebA image folder is missing.\n"
                f"Expected folder: {image_dir}\n"
                "Please manually download and extract img_align_celeba.zip "
                "into ./data/celeba/, then set download=False."
            )

    ds = datasets.CelebA(
        root=root,
        split=split,
        target_type="attr",
        download=download,
        transform=tfm,
    )

    if attribute not in ds.attr_names:
        raise ValueError(
            f"Attribute '{attribute}' not found in CelebA attr_names. "
            f"Available attributes: {ds.attr_names}"
        )
    attr_idx = ds.attr_names.index(attribute)

    pos_indices = []
    neg_indices = []

    # Faster than ds[i][1], because ds.attr is already loaded
    for i in range(len(ds)):
        if ds.attr[i, attr_idx].item() == 1:
            pos_indices.append(i)
        else:
            neg_indices.append(i)

    neg_ds = Subset(ds, neg_indices)
    pos_ds = Subset(ds, pos_indices)

    neg_loader = DataLoader(
        neg_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    pos_loader = DataLoader(
        pos_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    return neg_loader, pos_loader

def make_mnist_loader(root="./datasets", batch_size=128, num_workers=4, img_size=64, train=True, download=False,):
    tfm = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    mnist_root = os.path.join(root, "MNIST", "raw")
    print(f'MNIST root: {mnist_root}')
    if not download:
        mnist_root = os.path.join(root, "MNIST", "raw")
        required_files = [
            os.path.join(mnist_root, "train-images-idx3-ubyte"),
            os.path.join(mnist_root, "train-labels-idx1-ubyte"),
            os.path.join(mnist_root, "t10k-images-idx3-ubyte"),
            os.path.join(mnist_root, "t10k-labels-idx1-ubyte"),
        ]
        missing = [p for p in required_files if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "MNIST files are missing.\n"
                f"Expected under: {mnist_root}\n"
                "Missing files:\n" + "\n".join(missing) + "\n"
                "or set download=True."
            )

    ds = datasets.MNIST(root=root, train=train, download=download, transform=tfm)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=num_workers, pin_memory=True)
    return loader

def make_mnist_loader_filtered(root="./datasets", batch_size=128, num_workers=4, 
                                img_size=64, classes=None, train=True):
    tfm = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    ds = datasets.MNIST(root=root, train=train, download=False, transform=tfm)
    
    if classes is not None:
        indices = [i for i, (_, label) in enumerate(ds) if label in classes]
        ds = torch.utils.data.Subset(ds, indices)
    
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=num_workers, pin_memory=True)
    return loader


def denorm(x):
    # x in [-1,1] -> [0,1]
    return (x * 0.5 + 0.5).clamp(0, 1)

def sample_gaussian_2d(n, mean, cov=None, seed=0):
    rng = np.random.RandomState(seed)
    if cov is None:
        cov = np.eye(2)
    return rng.multivariate_normal(mean, cov, size=n).astype(np.float32)

def make_swiss_roll_2d(n, noise=0.35, seed=0):
    """
    Swiss roll (3D) projected to 2D: (t cos t, t sin t) + noise
    """
    rng = np.random.RandomState(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.rand(n))          # [1.5pi, 4.5pi]
    x = t * np.cos(t)
    y = t * np.sin(t)
    X = np.stack([x, y], axis=1).astype(np.float32)
    X += noise * rng.randn(n, 2).astype(np.float32)
    X = (X - X.mean(axis=0)) / X.std(axis=0) 
    return X

def collect_fixed_images(loader, n=50, device='cpu'):
    imgs = []
    for batch, _ in loader:
        imgs.append(batch)
        if sum(b.shape[0] for b in imgs) >= n:
            break
    fixed = torch.cat(imgs, dim=0)[:n]   # (n, C, H, W)
    return fixed.to(device)


# -----------------------------
# Visualization helpers
# -----------------------------

@torch.no_grad()
def visualize_cycle(G_ab, G_ba, x_a, n_show=10, title="Cycle visualization",
                    row1_label="x_a", row2_label="G_ab(x_a)", row3_label="G_ba(G_ab(x_a))"):
    """
    Show: x_a -> G_ab(x_a) -> G_ba(G_ab(x_a))
    """
    G_ab.eval()
    G_ba.eval()

    x_a = x_a[:n_show]
    x_b = G_ab(x_a)
    x_a_rec = G_ba(x_b)

    def denorm01(z):
        return (z * 0.5 + 0.5).clamp(0, 1)

    row1 = denorm01(x_a).cpu().permute(0,2,3,1).numpy()
    row2 = denorm01(x_b).cpu().permute(0,2,3,1).numpy()
    row3 = denorm01(x_a_rec).cpu().permute(0,2,3,1).numpy()

    plt.figure(figsize=(2*n_show, 6))
    for i in range(n_show):
        plt.subplot(3, n_show, i+1)
        plt.imshow(row1[i]); plt.axis("off")
        if i == 0: plt.ylabel(row1_label, fontsize=12)

        plt.subplot(3, n_show, n_show+i+1)
        plt.imshow(row2[i]); plt.axis("off")
        if i == 0: plt.ylabel(row2_label, fontsize=12)

        plt.subplot(3, n_show, 2*n_show+i+1)
        plt.imshow(row3[i]); plt.axis("off")
        if i == 0: plt.ylabel(row3_label, fontsize=12)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    os.makedirs("./results/celeba", exist_ok=True)
    safe_title = title.replace(' ', '_').replace(':', '').replace('>', '').replace('<', '').replace('$', '')
    plt.savefig(f"./results/celeba/{safe_title}.png")
    plt.close()


@torch.no_grad()
def visualize_source_and_target(G_ab, x_a, n_show=50, title="Source → Target",
                                 row1_label="x_a", row2_label="G_ab(x_a)",
                                 ncols=10):
    G_ab.eval()

    x_a  = x_a[:n_show]
    x_b  = G_ab(x_a)

    def denorm01(z):
        return (z * 0.5 + 0.5).clamp(0, 1)

    src = denorm01(x_a).cpu().permute(0, 2, 3, 1).numpy()   # (n_show, H, W, C)
    tgt = denorm01(x_b).cpu().permute(0, 2, 3, 1).numpy()

    n       = len(src)                          
    n_pairs = math.ceil(n / ncols)             
    nrows   = n_pairs * 2                       

    fig, axes = plt.subplots(nrows, ncols, figsize=(2 * ncols, 2.2 * nrows))
    axes = axes.reshape(nrows, ncols)           

    for idx in range(n):
        pair  = idx // ncols                    
        col   = idx  % ncols                    

        r_src = pair * 2                        
        r_tgt = pair * 2 + 1                    

        axes[r_src, col].imshow(src[idx])
        axes[r_src, col].axis("off")
        if col == 0:
            axes[r_src, col].set_ylabel(row1_label, fontsize=10)

        axes[r_tgt, col].imshow(tgt[idx])
        axes[r_tgt, col].axis("off")
        if col == 0: 
            axes[r_tgt, col].set_ylabel(row2_label, fontsize=10)

    # hide any unused axes in the last pair
    for col in range(n % ncols if n % ncols else ncols, ncols):
        pair  = n_pairs - 1
        axes[pair * 2,     col].axis("off")
        axes[pair * 2 + 1, col].axis("off")

    plt.tight_layout()

    os.makedirs("./results/celeba", exist_ok=True)
    safe_title = (title.replace(' ', '_').replace(':', '')
                       .replace('>', '').replace('<', '').replace('$', ''))
    plt.savefig(f"./results/celeba/{safe_title}.png", dpi=150)
    plt.close()

@torch.no_grad()
def visualize_mccann_interpolation(G_f, x0, n_show=10, lam=0.5, title="McCann interpolation"):
    G_f.eval()
    x0 = x0[:n_show]

    Tx0 = G_f(x0)
    x_mid = (1 - lam) * x0 + lam * Tx0

    def denorm(img):
        return (img * 0.5 + 0.5).clamp(0, 1)

    row1 = denorm(x0).cpu().permute(0,2,3,1).numpy() 
    row2 = denorm(x_mid).cpu().permute(0,2,3,1).numpy()
    row3 = denorm(Tx0).cpu().permute(0,2,3,1).numpy()

    plt.figure(figsize=(2*n_show, 6))
    for i in range(n_show):
        plt.subplot(3, n_show, i+1)
        plt.imshow(row1[i]); plt.axis("off")
        if i == 0: plt.ylabel("x0", fontsize=12)

        plt.subplot(3, n_show, n_show+i+1)
        plt.imshow(row2[i]); plt.axis("off")
        if i == 0: plt.ylabel(f"(1-{lam})·x0+{lam}·T(x0)", fontsize=12)

        plt.subplot(3, n_show, 2*n_show+i+1)
        plt.imshow(row3[i]); plt.axis("off")
        if i == 0: plt.ylabel("T(x0)", fontsize=12)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    os.makedirs("./results/celeba", exist_ok=True)
    safe_title = title.replace(' ', '_').replace(':', '').replace('>', '').replace('<', '').replace('$', '')
    plt.savefig(f"./results/celeba/{safe_title}.png")
    plt.close()


@torch.no_grad()
def show_grid(x, nrow=8, title=None, filename=None):
    """
    x: (B,1,H,W) in [-1,1]
    """
    x = x[: nrow * nrow].detach().cpu()
    x = (x * 0.5 + 0.5).clamp(0, 1)  # -> [0,1]
    B, C, H, W = x.shape
    grid = x.view(nrow, nrow, C, H, W).permute(0, 3, 1, 4, 2).reshape(nrow * H, nrow * W, C)
    plt.figure(figsize=(6, 6))
    plt.imshow(grid.squeeze(-1), cmap="gray")
    plt.axis("off")
    if title:
        plt.title(title)

    os.makedirs("./results/mnist/generation", exist_ok=True)
    save_name = filename if filename else title
    plt.savefig(f"./results/mnist/generation/{save_name}.png")
    plt.close()

def visualize_mapping(solver_G_f, loader, device, epoch, save_dir="./results/mnist", n=8):
    solver_G_f.eval()
    with torch.no_grad():
        x0_vis, _ = next(iter(loader))
        x0_vis = x0_vis[:n].to(device)
        x1_pred = solver_G_f(x0_vis)

    def denorm(t):
        return (t * 0.5 + 0.5).clamp(0, 1).cpu()

    x0_np = denorm(x0_vis)
    x1_np = denorm(x1_pred)

    fig, axes = plt.subplots(2, n, figsize=(2*n, 4))
    for i in range(n):
        axes[0, i].imshow(x0_np[i].squeeze(), cmap="gray")
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Source (0-4)", loc="left", fontsize=9)

        axes[1, i].imshow(x1_np[i].squeeze(), cmap="gray")
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Mapped (5-9)", loc="left", fontsize=9)

    plt.suptitle(f"Epoch {epoch}", fontsize=11)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/transfer_digit_epoch{epoch:03d}.png")
    plt.close()
    solver_G_f.train()


def set_equal_dynamic_limits(ax, arrays, margin=0.08):
    """
    arrays: list of numpy arrays, each shape (n, 2)
    """
    P = np.vstack(arrays)
    xmin, ymin = P.min(axis=0)
    xmax, ymax = P.max(axis=0)

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    half_range = 0.5 * max(xmax - xmin, ymax - ymin)
    half_range = half_range * (1.0 + margin)

    ax.set_xlim(cx - half_range, cx + half_range)
    ax.set_ylim(cy - half_range, cy + half_range)
    ax.set_aspect("equal", adjustable="box")
    
@torch.no_grad()
def visualize_interpolation_paths(solver, z_np, x_np=None, n_paths=80, n_steps=20, title="Interpolation z -> G_f(z)"):
    solver.G_f.eval()

    z = torch.from_numpy(z_np[:n_paths]).float().to(solver.device)
    x_fake = solver.G_f(z)

    z_cpu = z.detach().cpu().numpy()
    x_fake_cpu = x_fake.detach().cpu().numpy()

    ts = np.linspace(0, 1, n_steps)

    fig, ax = plt.subplots(figsize=(7, 7))

    if x_np is not None:
        ax.scatter(x_np[:4000, 0], x_np[:4000, 1], s=4, alpha=0.15, label="target Swiss roll")

    ax.scatter(z_cpu[:, 0], z_cpu[:, 1], s=20, alpha=0.8, label="source z")
    ax.scatter(x_fake_cpu[:, 0], x_fake_cpu[:, 1], s=20, alpha=0.8, label="mapped f(z)")

    for i in range(n_paths):
        path = np.array([(1 - t) * z_cpu[i] + t * x_fake_cpu[i] for t in ts])
        ax.plot(path[:, 0], path[:, 1], linewidth=0.8, alpha=0.45)

    arrays = [z_cpu, x_fake_cpu]
    if x_np is not None:
        arrays.append(x_np[:4000])

    set_equal_dynamic_limits(ax, arrays, margin=0.12)

    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.2)
    plt.tight_layout()
    os.makedirs("./results/swissroll", exist_ok=True)
    safe_name = title.replace(" ", "_").replace(":", "_").split("_paths")[0]
    plt.savefig(f"./results/swissroll/{safe_name}.png")
    plt.close()
    solver.G_f.train()
    solver.G_g.train()
    
@torch.no_grad()
def visualize_transport_panel(solver, z_np, x_np, n=4000, title_prefix=""):
    solver.G_f.eval()
    solver.G_g.eval()

    z = torch.from_numpy(z_np[:n]).float().to(solver.device)
    x = torch.from_numpy(x_np[:n]).float().to(solver.device)

    x_fake = solver.G_f(z)
    z_fake = solver.G_g(x)

    z_rec = solver.G_g(x_fake)
    x_rec = solver.G_f(z_fake)

    z_cpu = z.detach().cpu().numpy()
    x_cpu = x.detach().cpu().numpy()
    x_fake_cpu = x_fake.detach().cpu().numpy()
    z_fake_cpu = z_fake.detach().cpu().numpy()
    x_rec_cpu = x_rec.detach().cpu().numpy()
    z_rec_cpu = z_rec.detach().cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(11, 11))

    # 1. Source and target
    ax = axes[0, 0]
    ax.scatter(z_cpu[:, 0], z_cpu[:, 1], s=5, alpha=0.35, label="source z")
    ax.scatter(x_cpu[:, 0], x_cpu[:, 1], s=5, alpha=0.35, label="target x")
    ax.set_title("Source Gaussian and target Swiss roll")
    set_equal_dynamic_limits(ax, [z_cpu, x_cpu])
    ax.legend()
    ax.grid(alpha=0.2)

    # 2. Pushforward matching
    ax = axes[0, 1]
    ax.scatter(x_cpu[:, 0], x_cpu[:, 1], s=5, alpha=0.35, label="real target x")
    ax.scatter(x_fake_cpu[:, 0], x_fake_cpu[:, 1], s=5, alpha=0.35, label="mapped f(z)")
    ax.set_title("Marginal matching: target x vs f(z)")
    set_equal_dynamic_limits(ax, [x_cpu, x_fake_cpu])
    ax.legend()
    ax.grid(alpha=0.2)

    # 3. Reverse marginal
    ax = axes[1, 0]
    ax.scatter(z_cpu[:, 0], z_cpu[:, 1], s=5, alpha=0.35, label="real source z")
    ax.scatter(z_fake_cpu[:, 0], z_fake_cpu[:, 1], s=5, alpha=0.35, label="mapped g(x)")
    ax.set_title("Reverse marginal: source z vs g(x)")
    set_equal_dynamic_limits(ax, [z_cpu, z_fake_cpu])
    ax.legend()
    ax.grid(alpha=0.2)

    # 4. Cycle reconstruction
    ax = axes[1, 1]
    ax.scatter(x_cpu[:, 0], x_cpu[:, 1], s=5, alpha=0.35, label="x")
    ax.scatter(x_rec_cpu[:, 0], x_rec_cpu[:, 1], s=5, alpha=0.35, label="f(g(x))")
    ax.set_title("Cycle reconstruction in target domain")
    set_equal_dynamic_limits(ax, [x_cpu, x_rec_cpu])
    ax.legend()
    ax.grid(alpha=0.2)

    fig.suptitle(title_prefix, fontsize=14)
    plt.tight_layout()
    fig.suptitle(title_prefix, fontsize=14)
    plt.tight_layout()
    os.makedirs("./results/swissroll", exist_ok=True)
    safe_name = title_prefix.replace(" ", "_").replace(":", "_")
    plt.savefig(f"./results/swissroll/swissroll.png")
    plt.close()

def make_progress_panel(solver, z_np, x_np, checkpoints, device, n_cols=4, save_path="./results/swissroll/progress_panel.png"):
    n = len(checkpoints)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
    axes = axes.flatten() 

    z = torch.from_numpy(z_np[:3000]).float().to(device)

    for i, (epoch, state_dict) in enumerate(checkpoints):
        solver.G_f.load_state_dict(state_dict)
        solver.G_f.eval()
        with torch.no_grad():
            x_fake = solver.G_f(z).cpu().numpy()

        ax = axes[i]
        ax.scatter(x_fake[:, 0], x_fake[:, 1], s=5, alpha=0.35, label="mapped G_f(z)")
        ax.set_title(f"Epoch {epoch}")
        ax.legend()
        ax.grid(alpha=0.2)
        set_equal_dynamic_limits(ax, [x_fake])

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Training Progress", fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    solver.G_f.train()


@torch.no_grad()
def visualize_forward_comparison(solver_cycle, solver_nocycle, z_np, x_np,
                                  n=3000, n_arrows=40,
                                  title="Ablation on Cycle-Consistency Loss"):
    solver_cycle.G_f.eval()
    solver_nocycle.G_f.eval()

    z_np = z_np[:n]
    x_np = x_np[:n]
    z = torch.from_numpy(z_np).float().to(solver_cycle.device)

    pred_cycle = solver_cycle.G_f(z).detach().cpu().numpy()
    pred_nocycle = solver_nocycle.G_f(z).detach().cpu().numpy()

    rng = np.random.default_rng(0)
    arrow_idx = rng.choice(len(z_np), size=min(n_arrows, len(z_np)), replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    # 1. Source vs target
    ax = axes[0]
    ax.scatter(z_np[:, 0], z_np[:, 1], s=5, alpha=0.35, label="source z")
    ax.scatter(x_np[:, 0], x_np[:, 1], s=5, alpha=0.35, label="target x")
    ax.set_title("Source vs Target")
    set_equal_dynamic_limits(ax, [z_np, x_np])
    ax.legend()
    ax.grid(alpha=0.2)

    # 2 & 3. With / without cycle
    for ax, pred, name in [
        (axes[1], pred_cycle, "With cycle loss"),
        (axes[2], pred_nocycle, "Without cycle loss"),
    ]:
        ax.scatter(x_np[:, 0], x_np[:, 1], s=5, alpha=0.2, label="target x")
        ax.scatter(pred[:, 0], pred[:, 1], s=5, alpha=0.35, label="mapped f(z)")

        dx = pred[arrow_idx, 0] - z_np[arrow_idx, 0]
        dy = pred[arrow_idx, 1] - z_np[arrow_idx, 1]
        ax.quiver(
            z_np[arrow_idx, 0], z_np[arrow_idx, 1], dx, dy,
            angles="xy", scale_units="xy", scale=1,
            color="black", alpha=0.5, width=0.003,
            headwidth=4, headlength=5,
        )
        ax.scatter(z_np[arrow_idx, 0], z_np[arrow_idx, 1], s=10, color="black", alpha=0.6, zorder=5)

        ax.set_title(name)
        set_equal_dynamic_limits(ax, [z_np, x_np, pred_cycle, pred_nocycle])
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    os.makedirs("./results/gaussian_ablation", exist_ok=True)
    safe_name = title.replace(" ", "_").replace(":", "_")
    plt.savefig(f"./results/gaussian_ablation/{safe_name}.png")
    plt.close()

    solver_cycle.G_f.train()
    solver_nocycle.G_f.train()

def plot_loss_curves(history, save_dir):
    training_hours = np.asarray(
        history["training_time_hours"],
        dtype=float,
    )

    if len(training_hours) == 0:
        raise ValueError("history['training_time_hours'] is empty.")

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 10),
        sharex=True,
    )

    # ── Generator loss ────────────────────────────────────────────
    axes[0].plot(
        training_hours,
        history["G"],
        linewidth=0.8,
        color="steelblue",
    )
    axes[0].set_ylabel("Generator Loss", fontsize=12)
    axes[0].set_title(
        "Generator-Network Loss",
        fontsize=12,
    )
    axes[0].axhline(
        0,
        color="gray",
        linewidth=0.5,
        linestyle="--",
    )
    axes[0].grid(True, alpha=0.3)

    # ── Discriminator loss ────────────────────────────────────────
    axes[1].plot(
        training_hours,
        history["D"],
        linewidth=0.8,
        color="tomato",
    )
    axes[1].set_ylabel("Discriminator Loss", fontsize=12)
    axes[1].set_title(
        "Discriminator-Network Loss",
        fontsize=12,
    )
    axes[1].axhline(
        0,
        color="gray",
        linewidth=0.5,
        linestyle="--",
    )
    axes[1].grid(True, alpha=0.3)

    # ── L2² transport cost ────────────────────────────────────────
    axes[2].plot(
        training_hours,
        history["Transport"],
        linewidth=0.8,
        color="seagreen",
    )
    axes[2].set_ylabel(
        r"$\ell_2^2$ / sample",
        fontsize=12,
    )
    axes[2].set_title(
        r"Per-Sample Transport Cost: "
        r"$\mathbb{E}\!\left[\|T(X)-X\|_2^2\right]$",
        fontsize=12,
    )
    axes[2].set_xlabel(
        "Training Time (hours)",
        fontsize=12,
    )
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(
        save_dir,
        "loss_curves_time.png",
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"  [plot] Loss curves saved → {path}")


# =========================================================
# Save / Load helpers
# =========================================================
def save_checkpoint(solver, epoch, path):
    torch.save({
        "epoch": epoch,
        "G_f_state": solver.G_f.state_dict(),
        "G_g_state": solver.G_g.state_dict(),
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

def save_training_log(history, path):
    """Atomically save the training history as JSON."""
    temp_path = path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    os.replace(temp_path, path)


def load_training_log(path):
    if not os.path.isfile(path):
        return {
            "epoch": [],
            "G": [],
            "D": [],
            "OT": [],
            "Transport": [],
            "training_time_hours": [],
        }

    with open(path, "r", encoding="utf-8") as f:
        history = json.load(f)

    history.setdefault(
        "epoch",
        list(range(1, len(history.get("G", [])) + 1))
    )
    history.setdefault("G", [])
    history.setdefault("D", [])
    history.setdefault("OT", [])
    history.setdefault("Transport", [])
    history.setdefault("training_time_hours", [])


    return history

def format_seconds(seconds):
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"




