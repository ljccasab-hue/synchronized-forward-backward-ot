from models.cellotflow import MLPMap, MLPDiscriminator
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import cycle
from tqdm import tqdm
from sklearn.metrics.pairwise import rbf_kernel
import numpy as np 

def mmd_distance(x, y, gamma):
        xx = rbf_kernel(x, x, gamma)
        xy = rbf_kernel(x, y, gamma)
        yy = rbf_kernel(y, y, gamma)

        return xx.mean() + yy.mean() - 2 * xy.mean()


def compute_scalar_mmd(target, transport, gammas=None):
    if gammas is None:
        gammas = [2, 1, 0.5, 0.1, 0.01, 0.005]

    def safe_mmd(*args):
        try:
            mmd = mmd_distance(*args)
        except ValueError:
            mmd = np.nan
        return mmd

    return np.mean(list(map(lambda x: safe_mmd(target, transport, x), gammas)))

# =========================================================
# 2) Solver
# =========================================================

class BarycenterFlowSolver:
    def __init__(self, device, config, input_dim=48, lr_g=1e-4, lr_d=1e-4):

        self.device = device
        self.G_f = MLPMap(input_dim=input_dim, hidden_dim=config.model.hidden_dim, num_layers=config.model.num_layers).to(device)
        self.G_g = MLPMap(input_dim=input_dim, hidden_dim=config.model.hidden_dim, num_layers=config.model.num_layers).to(device)
        self.D_m = MLPDiscriminator(input_dim=input_dim, hidden_dim=config.model.discriminator.hidden_dim, num_layers=config.model.discriminator.num_layers).to(device)
        self.D_f = MLPDiscriminator(input_dim=input_dim, hidden_dim=config.model.discriminator.hidden_dim, num_layers=config.model.discriminator.num_layers).to(device)


        self.opt_G = optim.Adam(list(self.G_f.parameters()) + list(self.G_g.parameters()),
                                lr=lr_g, betas=(0.9, 0.95))
        self.opt_D = optim.Adam(list(self.D_m.parameters()) + list(self.D_f.parameters()),
                                lr=lr_d, betas=(0.9, 0.95))

        self.mse = nn.MSELoss()
        self.bce = torch.nn.BCEWithLogitsLoss()

    def train_step(self, x0, x1, lambdas):
        l_ot, l_cycle, l_dyn = lambdas
    
        # -------------------------
        # 1) Update D (marginal)
        # -------------------------
        self.opt_D.zero_grad()
        with torch.no_grad():
            x1_pred = self.G_f(x0)    
            x0_pred = self.G_g(x1)
    
        d_m_real = self.D_m(x1)
        d_m_pred = self.D_m(x1_pred)

        loss_d_m = 0.5 * (
            self.bce(d_m_real, torch.ones_like(d_m_real)) +
            self.bce(d_m_pred, torch.zeros_like(d_m_pred))
        )
    
        d_f_real = self.D_f(x0)
        d_f_pred = self.D_f(x0_pred)

        loss_d_f = 0.5 * (
            self.bce(d_f_real, torch.ones_like(d_f_real)) +
            self.bce(d_f_pred, torch.zeros_like(d_f_pred))
        )

    
        loss_d = loss_d_m + loss_d_f
        loss_d.backward()
        self.opt_D.step()
    
        # -------------------------
        # 2) Update G
        # -------------------------
        self.opt_G.zero_grad()
        x1_pred = self.G_f(x0)
        x0_pred = self.G_g(x1)
    
        # marginal GAN (generator wants "real" label)
        loss_g_adv = 0.5 * (self.bce(self.D_m(x1_pred), torch.ones_like(self.D_m(x1_pred))) +
                            self.bce(self.D_f(x0_pred), torch.ones_like(self.D_f(x0_pred))))
        # cycle
        loss_cycle = torch.mean((x0 - self.G_g(x1_pred))**2) + \
                     torch.mean((x1 - self.G_f(x0_pred))**2)
        
        loss_ot = torch.mean((x1_pred - x0)**2) + torch.mean((x0_pred - x1)**2)
        
        # total
        loss_total = (l_dyn * loss_g_adv) + (l_cycle * loss_cycle) + (l_ot * loss_ot)
    
        loss_total.backward()
        self.opt_G.step()
    
        return loss_total.item(), loss_d.item(), loss_ot.item()
    
    def evaluate_step(self, x0, x1):
        with torch.no_grad():
            x1_pred = self.G_f(x0)
            x0_pred = self.G_g(x1)
            mmd = compute_scalar_mmd(
                x1.detach().cpu().numpy(),
                x1_pred.detach().cpu().numpy()
            )

        transport_dist = torch.mean((x1_pred - x0)**2) 
        cycle_loss = torch.mean((x0 - self.G_g(x1_pred))**2) + torch.mean((x1 - self.G_f(x0_pred))**2)

        return transport_dist.item(), cycle_loss.item(), mmd.item()

    

def get_schedules(curr_epoch, ot_decay=0.5):
    ot = ot_decay ** curr_epoch
    cycle = 1.0
    dyn = 1.0
    return ot, cycle, dyn