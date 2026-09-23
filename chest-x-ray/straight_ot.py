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

def plot_losses(g_loss, d_loss, ot_loss, cycle_loss, title="Loss Curves", print=False):
    # Apply rolling average for smoother curves
    rolling_g = pd.Series(g_loss).rolling(window=10).mean().dropna()
    rolling_d = pd.Series(d_loss).rolling(window=10).mean().dropna()
    rolling_ot = pd.Series(ot_loss).rolling(window=10).mean().dropna()
    rolling_cycle = pd.Series(cycle_loss).rolling(window=10).mean().dropna()

    # Filter out outliers for better visualization
    rolling_g = rolling_g[np.abs(rolling_g - rolling_g.mean()) <= (3 * rolling_g.std())]
    rolling_d = rolling_d[np.abs(rolling_d - rolling_d.mean()) <= (3 * rolling_d.std())]
    rolling_ot = rolling_ot[np.abs(rolling_ot - rolling_ot.mean()) <= (3 * rolling_ot.std())]
    rolling_cycle = rolling_cycle[np.abs(rolling_cycle - rolling_cycle.mean()) <= (3 * rolling_cycle.std())]

    plt.figure(figsize=(10,5))
    plt.plot(rolling_g, label="Generator Loss")
    plt.plot(rolling_d, label="Discriminator Loss")
    plt.plot(rolling_ot, label="Optimal Transport Loss")
    plt.plot(rolling_cycle, label="Cycle Loss")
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
class BarycenterFlowSolver:
    def __init__(self, device, lr_g=2e-4, lr_d=2e-4, base=64):
        self.device = device
        self.G_f = CNNMap(in_ch=1, base=base).to(device)  # healthy -> ards
        self.G_g = CNNMap(in_ch=1, base=base).to(device)  # ards -> healthy

        self.D_m = CNNDiscriminator(img_ch=1, base=base).to(device)  # judge ards
        self.D_f = CNNDiscriminator(img_ch=1, base=base).to(device)  # judge healthy

        self.opt_G = optim.Adam(list(self.G_f.parameters()) + list(self.G_g.parameters()),
                                lr=lr_g, betas=(0.5, 0.999))
        self.opt_D = optim.Adam(list(self.D_m.parameters()) + list(self.D_f.parameters()),
                                lr=lr_d, betas=(0.5, 0.999))
        self.mse = torch.nn.BCEWithLogitsLoss()

    def train_step(self, x0, x1, lambdas, gamma=10.0, update_d=True):
        l_ot, l_cycle, l_dyn = lambdas


        x1_pred = self.G_f(x0)
        x0_pred = self.G_g(x1)

        # -------------------------
        # 1) Update D
        # -------------------------
        loss_d = torch.tensor(0.0, device=self.device)
        if update_d:
            self.opt_D.zero_grad()

            with torch.no_grad():
                x1_fake = x1_pred.detach()
                x0_fake = x0_pred.detach()

            d_m_real = self.D_m(x1)
            d_m_fake = self.D_m(x1_fake)
            d_f_real = self.D_f(x0)
            d_f_fake = self.D_f(x0_fake)

            loss_d_m = 0.5 * (
                self.mse(d_m_real, torch.ones_like(d_m_real)) +
                self.mse(d_m_fake, -torch.ones_like(d_m_fake))
            )
            loss_d_f = 0.5 * (
                self.mse(d_f_real, torch.ones_like(d_f_real)) +
                self.mse(d_f_fake, -torch.ones_like(d_f_fake))
            )

            if gamma > 0:
                real_m = x1.detach().requires_grad_(True)
                real_f = x0.detach().requires_grad_(True)

                d_m_real_r1 = self.D_m(real_m)
                d_f_real_r1 = self.D_f(real_f)

                grad_m = torch.autograd.grad(d_m_real_r1.sum(), real_m, create_graph=True)[0]
                grad_f = torch.autograd.grad(d_f_real_r1.sum(), real_f, create_graph=True)[0]

                r1 = 0.5 * (
                    grad_m.pow(2).flatten(1).sum(1).mean() +
                    grad_f.pow(2).flatten(1).sum(1).mean()
                )
            else:
                r1 = 0.0

            loss_d = loss_d_m + loss_d_f + gamma * r1
            loss_d.backward()
            self.opt_D.step()

        # -------------------------
        # 2) Update G
        # -------------------------
        total_ot_loss = None
        total_cycle_loss = None
        self.opt_G.zero_grad()

        # Freeze D weights so autograd does not waste work computing D grads
        for p in self.D_m.parameters():
            p.requires_grad_(False)
        for p in self.D_f.parameters():
            p.requires_grad_(False)

        d_m_fake_for_g = self.D_m(x1_pred)
        d_f_fake_for_g = self.D_f(x0_pred)

        loss_g_adv = 0.5 * (
            self.mse(d_m_fake_for_g, torch.ones_like(d_m_fake_for_g)) +
            self.mse(d_f_fake_for_g, torch.ones_like(d_f_fake_for_g))
        )

        loss_cycle = torch.mean((x0 - self.G_g(x1_pred)) ** 2) + \
                    torch.mean((x1 - self.G_f(x0_pred)) ** 2)

        loss_ot = torch.mean((x1_pred - x0) ** 2) + torch.mean((x0_pred - x1) ** 2) if l_ot > 0 else torch.tensor(0.0, device=self.device)

        loss_total = (l_dyn * loss_g_adv) + (l_cycle * loss_cycle) + (l_ot * loss_ot)
        loss_total.backward()
        self.opt_G.step()

        total_ot_loss = loss_ot.item() if total_ot_loss is None else total_ot_loss + loss_ot.item()
        total_cycle_loss = loss_cycle.item() if total_cycle_loss is None else total_cycle_loss + loss_cycle.item()

        for p in self.D_m.parameters():
            p.requires_grad_(True)
        for p in self.D_f.parameters():
            p.requires_grad_(True)

        return loss_g_adv.item(), loss_d.item(), total_ot_loss / 5, total_cycle_loss / 5
    
def get_schedules(curr_epoch, cycle_warmup=5, ot=False):
    # ot = (0.5 ** curr_epoch) if ot else 0.0
    ot = 2.0 if ot else 0.0
    cycle = min(1.0, float(curr_epoch + 1) / cycle_warmup) if cycle_warmup > 0 else 1.0
    dyn = 1.0
    return ot, cycle, dyn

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
            lo_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

        self.negative_loader = DataLoader(
            n_dataset,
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
        solver = BarycenterFlowSolver(device, lr_g=args.lr_g, lr_d=args.lr_d, base=MODEL_BASE)
        epoch_pbar = tqdm(range(EPOCHS), desc="Training", unit="epoch")

        g_loss, d_loss, ot_loss, cycle_loss = [], [], [], []

        iter_count = 0
        for epoch in epoch_pbar:

            for x0, x1 in zip(cycle(self.positive_loader), self.negative_loader):
                x0 = x0.to(device)  # positive clean
                x1 = x1.to(device)  # negative clean

                lambdas = get_schedules(epoch, cycle_warmup=True, ot=True)

                lg, ld, lot, lc = solver.train_step(
                    x0, x1, lambdas[0:3], gamma=1.0
                )

                g_loss.append(lg)
                d_loss.append(ld)
                ot_loss.append(lot)
                cycle_loss.append(lc)
                iter_count += 1

                iter_count += 1

            if (epoch + 1) % 10 == 0:
                solver.G_f.eval()
                # -------------------------
                # 2) cycle maps
                # -------------------------
                visualize_cycle(
                    solver.G_f,
                    x0.to(device),
                    n_show=min(x0.shape[0], 10),
                    title=f"straight_OT_PN-{epoch + 1}-subset-{args.subset}-{rand_str}",
                    row1_label="positive $x_{0}$",
                    row2_label="negative? $G_f(x_{0})$",
                    print=PRINT
                )
                solver.G_f.train()

        plot_losses(g_loss, d_loss, ot_loss, cycle_loss, title=f"straight_OT_curves-subset-{args.subset}-{rand_str}", print=PRINT)

        solver.G_f.eval()

        x0_f = next(iter(self.positive_loader))
        x1_m = next(iter(self.negative_loader))
        x0 = x0_f.to(device)
        x1 = x1_m.to(device)

        # --- Cycle visualizations ---
        visualize_cycle(
            solver.G_f,
            x0,
            n_show=min(x0.shape[0], 10),
            title=f"straight_OT_PN-{epoch + 1}-subset-{args.subset}-{rand_str}",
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
    torch.save(solver.G_f.state_dict(), f"saved_models/straight_OT_G_f_final_subset_{args.subset}_{rand_str}.pth")
    torch.save(solver.G_g.state_dict(), f"saved_models/straight_OT_G_g_final_subset_{args.subset}_{rand_str}.pth")
    torch.save(solver.D_m.state_dict(), f"saved_models/straight_OT_D_m_final_subset_{args.subset}_{rand_str}.pth")
    torch.save(solver.D_f.state_dict(), f"saved_models/straight_OT_D_f_final_subset_{args.subset}_{rand_str}.pth")

