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

import pandas as pd
import numpy as np

from utils import RSNADataset

@torch.no_grad()
def visualize_cycle(G, x_a, n_show=10, title="Cycle visualization",
                    row1_label="x_a", row2_label="G_ab(x_a)", to_print=False):
    """
    Show: x_a -> G_ab(x_a)
    """
    G.eval()

    x_a = x_a[:n_show]
    x_b = G.map_forward(x_a)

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
    if to_print:
        plt.show()
    else:
        os.makedirs("visualizations", exist_ok=True)
        plt.savefig(f"visualizations/{title.replace(' ', '_')}.png")
        plt.close()

def plot_losses(g_loss, f_loss, title="Loss Curves", print=False):
    # Apply rolling average for smoother curves
    rolling_g = pd.Series(g_loss).rolling(window=10).mean().dropna()
    rolling_f = pd.Series(f_loss).rolling(window=10).mean().dropna()

    # Filter out outliers for better visualization
    rolling_g = rolling_g[np.abs(rolling_g) < np.percentile(np.abs(rolling_g), 99)]
    rolling_f = rolling_f[np.abs(rolling_f) < np.percentile(np.abs(rolling_f), 99)]

    plt.figure(figsize=(10,5))
    plt.plot(rolling_g, label="Generator Loss")
    plt.plot(rolling_f, label="Flow Loss")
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

class NonnegativeLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__()

        self.weight = nn.Parameter(
            0.1 * torch.rand(out_features, in_features)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)

    @torch.no_grad()
    def project_nonnegative(self):
        self.weight.clamp_(min=0.0)

    def negative_weight_penalty(self):
        return F.relu(-self.weight).pow(2).sum()


class KantorovichPotentialICNN(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=64, num_layers=4):
        super().__init__()

        hidden_sizes = [hidden_dim for _ in range(num_layers)] + [1]

        self.input_dim = input_dim
        self.hidden_sizes = hidden_sizes
        self.num_hidden_layers = len(hidden_sizes)

        self.A = nn.ModuleList()
        self.b = nn.ParameterList()

        for h in hidden_sizes:
            layer = nn.Linear(input_dim, h, bias=False)
            nn.init.uniform_(layer.weight, a=0.0, b=0.1)
            self.A.append(layer)
            self.b.append(nn.Parameter(torch.zeros(1, h)))

        self.W = nn.ModuleList()

        for k in range(1, self.num_hidden_layers):
            self.W.append(
                NonnegativeLinear(
                    hidden_sizes[k - 1],
                    hidden_sizes[k],
                    bias=False,
                )
            )

    def forward(self, x):
        z = F.leaky_relu(self.A[0](x) + self.b[0], negative_slope=0.2)
        z = z * z

        for k in range(1, self.num_hidden_layers):
            z = F.leaky_relu(
                self.A[k](x) + self.b[k] + self.W[k - 1](z),
                negative_slope=0.2,
            )

        return z.view(-1)

    def positive_constraint_loss(self):
        loss = 0.0
        for layer in self.W:
            loss = loss + layer.negative_weight_penalty()
        return loss

    @torch.no_grad()
    def project_nonnegative(self):
        for layer in self.W:
            layer.project_nonnegative()


def grad_potential(potential, x, create_graph=True):
    x = x.requires_grad_(True)
    value = potential(x).sum()

    grad = torch.autograd.grad(
        outputs=value,
        inputs=x,
        create_graph=create_graph,
        retain_graph=True,
        only_inputs=True,
    )[0]

    return grad


class ICNNOTBaseline(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=64, num_layers=4):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.f_model = KantorovichPotentialICNN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )

        self.g_model = KantorovichPotentialICNN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )

    def transport_X_to_Y_flat(self, x_flat, create_graph=True):
        return grad_potential(self.f_model, x_flat, create_graph=create_graph)

    def transport_Y_to_X_flat(self, y_flat, create_graph=True):
        return grad_potential(self.g_model, y_flat, create_graph=create_graph)

    @torch.no_grad()
    def map_forward(self, x):
        self.eval()
        B = x.size(0)
        x_flat = x.to(self.device).view(B, -1)

        with torch.enable_grad():
            x_flat_req = x_flat.detach().requires_grad_(True)
            Tx_flat = self.transport_X_to_Y_flat(
                x_flat_req,
                create_graph=False,
            )

        Tx = Tx_flat.view(B, 1, 256, 256)
        return torch.clamp(Tx, -1.0, 1.0)

    @torch.no_grad()
    def map_backward(self, y):
        self.eval()
        B = y.size(0)
        y_flat = y.to(self.device).view(B, -1)

        with torch.enable_grad():
            y_flat_req = y_flat.detach().requires_grad_(True)
            Ty_flat = self.transport_Y_to_X_flat(
                y_flat_req,
                create_graph=False,
            )

        Ty = Ty_flat.view(B, 1, 256, 256)
        return torch.clamp(Ty, -1.0, 1.0)

    def project_nonnegative(self):
        self.f_model.project_nonnegative()
        self.g_model.project_nonnegative()

# =========================================================
# 2) Solver
# =========================================================
class ICNNOTSolver:
    def __init__(self, device, lr_g=1e-4, lr_d=1e-4, hidden_dim=64):
        self.device = device
        
        self.model = ICNNOTBaseline(
            input_dim=256*256,
            hidden_dim=hidden_dim,
            num_layers=4,
        ).to(device)

        self.f_optimizer = optim.Adam(
            self.model.f_model.parameters(),
            lr=lr_d,
            betas=(0.5, 0.9),
        )

        self.g_optimizer = optim.Adam(
            self.model.g_model.parameters(),
            lr=lr_g,
            betas=(0.5, 0.9),
        )
        self.mse = nn.MSELoss()

    def train_step(self, x0, x1, lambda_positive=1.0, n_generator_iters=10,):

        total_f_loss = 0.0
        total_g_loss = 0.0

        # Train g
        self.model.train()

        for _ in range(n_generator_iters):

            x0 = x0.to(self.device)
            x1 = x1.to(self.device)

            y_flat = x1.view(x1.size(0), -1)

            self.g_optimizer.zero_grad()

            grad_g_y = self.model.transport_Y_to_X_flat(
                y_flat,
                create_graph=True,
            )

            f_grad_g_y = self.model.f_model(grad_g_y)

            y_dot_grad_g_y = torch.sum(
                y_flat * grad_g_y,
                dim=1,
            )

            g_loss = torch.mean(f_grad_g_y - y_dot_grad_g_y)

            if lambda_positive > 0:
                g_loss = (
                    g_loss
                    +
                    lambda_positive * self.model.g_model.positive_constraint_loss()
                )

            g_loss.backward()
            self.g_optimizer.step()
            self.model.g_model.project_nonnegative()
            total_g_loss += g_loss.item()

        # Train f

        x0 = x0.to(self.device)
        x1 = x1.to(self.device)

        x_flat = x0.view(x0.size(0), -1)
        y_flat = x1.view(x1.size(0), -1)

        self.f_optimizer.zero_grad()

        f_x = self.model.f_model(x_flat)

        for p in self.model.g_model.parameters():
            p.requires_grad_(False)

        with torch.enable_grad():
            y_flat_req = y_flat.detach().requires_grad_(True)
            grad_g_y = self.model.transport_Y_to_X_flat(
                y_flat_req,
                create_graph=False,
            ).detach()

        for p in self.model.g_model.parameters():
            p.requires_grad_(True)

        f_grad_g_y = self.model.f_model(grad_g_y)

        f_loss = torch.mean(f_x - f_grad_g_y)

        f_loss.backward()
        self.f_optimizer.step()
        self.model.f_model.project_nonnegative()
        total_f_loss += f_loss.item()
        return total_g_loss, total_f_loss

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
        solver = ICNNOTSolver(device, lr_d=0.002, lr_g=0.002, hidden_dim=MODEL_BASE)
        epoch_pbar = tqdm(range(EPOCHS), desc="Training", unit="epoch")

        total_g_loss, total_f_loss = [], []

        iter_count = 0
        for epoch in epoch_pbar:

            for x0, x1 in zip(cycle(self.positive_loader), self.negative_loader):
                x0 = x0.to(device)  # positive clean
                x1 = x1.to(device)  # negative clean

                g_loss, f_loss = solver.train_step(x0, x1)

                total_g_loss.append(g_loss)
                total_f_loss.append(f_loss)
                iter_count += 1

            if (epoch + 1) % 10 == 0:
                solver.model.eval()
                # -------------------------
                # 2) cycle maps
                # -------------------------
                visualize_cycle(
                    solver.model,
                    x0,
                    n_show=min(x0.shape[0], 10),
                    title=f"ICNN_reverse_PN-{epoch + 1}-subset-{args.subset}-{rand_str}",
                    row1_label="positive $x_{0}$",
                    row2_label="negative? $G_f(x_{0})$",
                    to_print=PRINT
                )
                solver.model.train()

        plot_losses(total_g_loss, total_f_loss, title=f"ICNN_reverse_curves-subset-{args.subset}-{rand_str}", print=PRINT)

        solver.model.eval()

        x0_f = next(iter(self.positive_loader))
        x1_m = next(iter(self.negative_loader))
        x0 = x0_f.to(device)
        x1 = x1_m.to(device)

        # --- Cycle visualizations ---
        visualize_cycle(
            solver.model,
            x0,
            n_show=min(x0.shape[0], 10),
            title=f"ICNN_reverse_PN-{epoch + 1}-subset-{args.subset}-{rand_str}",
            row1_label="positive $x_0$",
            row2_label="negative? $G_f(x_0)$",
            to_print=PRINT
        )

        print("Done.")
        return solver, rand_str

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Barycenter Flow on RSNA Pneumonia Dataset")
    parser.add_argument("--img_size", type=int, default=256, help="Image size (default: 256)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--subset", type=int, default=None, help="Use only a subset of the data for faster testing (default: None, use all data)")
    args = parser.parse_args()

    print(f"Running with {args}")

    trainer = BarycenterFlowTrainer(args)
    solver, rand_str = trainer.train()

    # Save final models
    os.makedirs("saved_models", exist_ok=True)
    torch.save(solver.model.g_model.state_dict(), f"saved_models/ICNN_reverse_g_final_subset_{args.subset}_{rand_str}.pth")
    torch.save(solver.model.f_model.state_dict(), f"saved_models/ICNN_reverse_f_final_subset_{args.subset}_{rand_str}.pth")

