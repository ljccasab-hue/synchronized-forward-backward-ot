from torch.utils.data import DataLoader
from torchvision import transforms

import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from itertools import cycle
import os
from utils import RSNADataset

import pandas as pd
import numpy as np

@torch.no_grad()
def visualize_cycle(G_ab, x_a, n_show=10, title="Cycle visualization",
                    row1_label="x_a", row2_label="G_ab(x_a)", print=False):
    """
    Show: x_a -> G_ab(x_a)
    """
    G_ab.eval()

    with torch.no_grad():
        x_a = x_a[:n_show]
        x_b = G_ab(x_a)

    def denorm01(z):
        return (z * 0.5 + 0.5).clamp(0, 1)

    row1 = denorm01(x_a).cpu().permute(0,2,3,1).numpy()
    row2 = denorm01(x_b).cpu().permute(0,2,3,1).numpy()

    plt.figure(figsize=(2*n_show, 4))
    for i in range(n_show):
        plt.subplot(3, n_show, i+1)
        plt.imshow(row1[i], cmap='gray'); plt.axis("off")
        if i == 0: plt.ylabel(row1_label, fontsize=12)

        plt.subplot(3, n_show, n_show+i+1)
        plt.imshow(row2[i], cmap='gray'); plt.axis("off")
        if i == 0: plt.ylabel(row2_label, fontsize=12)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    if print:
        plt.show()
    else:
        os.makedirs("visualizations", exist_ok=True)
        plt.savefig(f"visualizations/{title.replace(' ', '_')}.png")
        plt.close()

def plot_losses(T_loss, f_loss, T_cost, title="Loss Curves", print=False):
    # Apply rolling average for smoother curves
    rolling_T = pd.Series(T_loss).rolling(window=10).mean().dropna()
    rolling_f = pd.Series(f_loss).rolling(window=10).mean().dropna()
    rolling_T_cost = pd.Series(T_cost).rolling(window=10).mean().dropna()

    # Filter out outliers for better visualization
    rolling_T = rolling_T[rolling_T < np.percentile(rolling_T, 99)]
    rolling_f = rolling_f[rolling_f < np.percentile(rolling_f, 99)]
    rolling_T_cost = rolling_T_cost[rolling_T_cost < np.percentile(rolling_T_cost, 99)]

    plt.figure(figsize=(10,5))
    plt.plot(rolling_T, label="Transport Loss")
    plt.plot(rolling_f, label="Flow Loss")
    plt.plot(rolling_T_cost, label="OT Loss")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    if print:
        plt.show()
    else:
        os.makedirs("visualizations", exist_ok=True)
        plt.savefig(f"visualizations/{title.replace(' ', '_')}.png")
        plt.close()

class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.GELU(),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class CNNMap(nn.Module):
    """
    Residual transport map T(x) = x + Net(x) for grayscale images.
    Input/Output: (B, 1, H, W)
    """
    def __init__(self, in_ch=1, base=64):
        super().__init__()
        # Encoder
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base, 3, 1, 1), nn.GELU())      # H
        self.enc2 = nn.Sequential(nn.Conv2d(base, base*2, 4, 2, 1), nn.GELU())     # H/2
        self.enc3 = nn.Sequential(nn.Conv2d(base*2, base*4, 4, 2, 1), nn.GELU())   # H/4
        self.enc4 = nn.Sequential(nn.Conv2d(base*4, base*4, 4, 2, 1), nn.GELU())   # H/8

        # Bottleneck
        self.bot = nn.Sequential(nn.Conv2d(base*4, base*4, 3, 1, 1), nn.GELU())

        # Decoder (no transposed conv)
        self.up1 = UpBlock(in_ch=base*4, skip_ch=base*4, out_ch=base*4)  # H/8 -> H/4
        self.up2 = UpBlock(in_ch=base*4, skip_ch=base*2, out_ch=base*2)  # H/4 -> H/2
        self.up3 = UpBlock(in_ch=base*2, skip_ch=base,   out_ch=base)    # H/2 -> H

        self.out = nn.Conv2d(base, in_ch, 3, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b = self.bot(e4)

        d1 = self.up1(b, e3)
        d2 = self.up2(d1, e2)
        d3 = self.up3(d2, e1)

        disp = self.out(d3)
        return x + disp

class CNNDiscriminator(nn.Module):
    """
    Patch-critic with global pooling. Input: RGB(3)
    """
    def __init__(self, img_ch=3, base=64):
        super().__init__()
        in_ch = img_ch
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base, base*2, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base*2, base*4, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(base*4, base*4, 3, 1, 1), nn.LeakyReLU(0.2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(base*4, 1)

    def forward(self, x):
        h = self.features(x)
        h = self.pool(h).flatten(1)
        return self.head(h)

# =========================================================
# 2) Solver
# =========================================================
class NeuralOTStrongBaseline:
    def __init__(self, device, lr_g=2e-4, lr_d=2e-4, base=64):
        self.device = device
        self.T = CNNMap(in_ch=1, base=base).to(device)  # healthy -> not healthy

        self.f = CNNDiscriminator(img_ch=1, base=base).to(device)  # judge

        self.opt_T = optim.Adam(list(self.T.parameters()), lr=lr_g, betas=(0.5, 0.999))
        self.opt_f = optim.Adam(list(self.f.parameters()), lr=lr_d, betas=(0.5, 0.999))
        self.mse = nn.MSELoss()

    def freeze(self, model):
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()


    def unfreeze(self, model):
        for p in model.parameters():
            p.requires_grad_(True)
        model.train()

    @torch.no_grad()
    def map_forward(self, x):
        self.T.eval()
        return self.T(x.to(self.device))

    def train_step(self, x0, x1, T_iters=10, cost_weight=1.0):

        # T optimization
        self.unfreeze(self.T)
        self.freeze(self.f)

        total_T_loss = None
        total_T_cost = None
        total_f_loss = None

        for _ in range(T_iters):

            x0 = x0.to(self.device)

            self.opt_T.zero_grad()

            Tx = self.T(x0)
            cost = self.mse(x0, Tx)
            T_loss = cost_weight * cost - self.f(Tx).mean()

            T_loss.backward()
            self.opt_T.step()

            total_T_loss = T_loss.item() if total_T_loss is None else total_T_loss + T_loss.item()
            total_T_cost = cost.item() if total_T_cost is None else total_T_cost + cost.item()

        # f optimization
        self.freeze(self.T)
        self.unfreeze(self.f)

        x0 = x0.to(self.device)
        x1 = x1.to(self.device)

        with torch.no_grad():
            Tx = self.T(x0)

        self.opt_f.zero_grad()
        f_loss = self.f(Tx).mean() - self.f(x1).mean()

        f_loss.backward()
        self.opt_f.step()

        total_f_loss = f_loss.item() if total_f_loss is None else total_f_loss + f_loss.item()

        return total_T_loss, total_f_loss, total_T_cost

class BarycenterFlowTrainer:
    def __init__(self, args):

        self.batch_size = args.batch_size
        num_workers = 0

        tfm = transforms.Compose([
            transforms.Resize(args.img_size, antialias=True),
            transforms.CenterCrop(args.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        print("Loading datasets...")
        lo_dataset = RSNADataset("LO", transform=tfm, subset=args.subset)
        n_dataset = RSNADataset("N", transform=tfm, subset=args.subset)

        self.positive_loader = DataLoader(
            n_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

        self.negative_loader = DataLoader(
            lo_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

    def train(self):

        EPOCHS = 50
        MODEL_BASE = 64
        CONDITION = "Pneumonia"  # Change this to test different conditions
        PRINT = False  # Set to True to display visualizations instead of saving

        # Random six character string for unique visualization names
        import random, string
        rand_str = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
        print(f"Unique ID for this run: {rand_str}")

        print(f"Length of positive ({CONDITION}) dataset:", len(self.positive_loader.dataset))
        print(f"Length of negative (non-{CONDITION}) dataset:", len(self.negative_loader.dataset))

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        solver = NeuralOTStrongBaseline(device, lr_g=args.lr_g, lr_d=args.lr_d, base=MODEL_BASE)
        epoch_pbar = tqdm(range(EPOCHS), desc="Training", unit="epoch")

        total_T_loss, total_f_loss, total_T_cost = [], [], []

        iter_count = 0
        for epoch in epoch_pbar:

            for x0, x1 in zip(cycle(self.positive_loader), self.negative_loader):
                x0 = x0.to(device)  # positive clean
                x1 = x1.to(device)  # negative clean

                T_loss, f_loss, T_cost = solver.train_step(x0, x1)

                total_T_loss.append(T_loss)
                total_f_loss.append(f_loss)
                total_T_cost.append(T_cost)
                iter_count += 1

            if (epoch + 1) % 10 == 0:
                solver.T.eval()
                # -------------------------
                # 2) cycle maps
                # -------------------------
                visualize_cycle(
                    solver.T,
                    x0.to(device),
                    n_show=min(x0.shape[0], 10),
                    title=f"neural_OT_reverse_PN-{epoch + 1}-subset-{args.subset}-{rand_str}",
                    row1_label="positive $x_{0}$",
                    row2_label="negative? $G_f(x_{0})$",
                    print=PRINT
                )
                solver.T.train()

        plot_losses(total_T_loss, total_f_loss, total_T_cost, title=f"neural_OT_reverse_curves-subset-{args.subset}-{rand_str}", print=PRINT)

        solver.T.eval()

        x0_f = next(iter(self.positive_loader))
        x1_m = next(iter(self.negative_loader))
        x0 = x0_f.to(device)
        x1 = x1_m.to(device)

        # --- Cycle visualizations ---
        visualize_cycle(
            solver.T,
            x0,
            n_show=min(x0.shape[0], 10),
            title=f"neural_OT_reverse_PN-{epoch + 1}-subset-{args.subset}-{rand_str}",
            row1_label="positive $x_0$",
            row2_label="negative? $G_f(x_0)$",
            print=PRINT
        )

        print("Done.")
        return solver, rand_str

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Barycenter Flow on RSNA Pneumonia Dataset")
    parser.add_argument("--img_size", type=int, default=256, help="Image size (default: 256)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--subset", type=int, default=None, help="Use only a subset of the data for faster testing (default: None, use all data)")
    parser.add_argument("--lr_d", type=float, default=1e-4, help="Learning rate for discriminator (default: 1e-4)")
    parser.add_argument("--lr_g", type=float, default=2e-4, help="Learning rate for generator (default: 2e-4)")
    args = parser.parse_args()

    print(f"Running with {args}")

    trainer = BarycenterFlowTrainer(args)
    solver, rand_str = trainer.train()

    # Save final models
    os.makedirs("saved_models", exist_ok=True)
    torch.save(solver.T.state_dict(), f"saved_models/neural_OT_reverse_T_final_subset_{args.subset}_{rand_str}.pth")
    torch.save(solver.f.state_dict(), f"saved_models/neural_OT_reverse_f_final_subset_{args.subset}_{rand_str}.pth")

