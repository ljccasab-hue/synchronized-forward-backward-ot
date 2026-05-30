from models.models_2d import MLPMap, MLPDiscriminator
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import cycle
from tqdm import tqdm
from sklearn.metrics.pairwise import rbf_kernel
import numpy as np 

# =========================================================
# 2) Solver
# =========================================================

class BarycenterFlowSolver:
    def __init__(self, device, lr_g=2e-4, lr_d=2e-4):
        self.device = device

        # z -> x  (Gaussian -> Swiss)
        self.G_f = MLPMap(dim=2, width=256, depth=4).to(device)
        # x -> z  (Swiss -> Gaussian)
        self.G_g = MLPMap(dim=2, width=256, depth=4).to(device)

        self.D_x = MLPDiscriminator(dim=2, width=256, depth=3).to(device)  # judge swiss domain
        self.D_z = MLPDiscriminator(dim=2, width=256, depth=3).to(device)  # judge gaussian domain

        self.opt_G = optim.Adam(list(self.G_f.parameters()) + list(self.G_g.parameters()),
                                lr=lr_g, betas=(0.5, 0.999))
        self.opt_D = optim.Adam(list(self.D_x.parameters()) + list(self.D_z.parameters()),
                                lr=lr_d, betas=(0.5, 0.999))

        self.bce = nn.BCEWithLogitsLoss()
    

    def train_step(self, x0, x1, lambdas):
        l_ot, l_cycle, l_dyn = lambdas
    
        # -------------------------
        # 1) Update D (marginal)
        # -------------------------
        self.opt_D.zero_grad()
        with torch.no_grad():
            x1_pred = self.G_f(x0)    
            x0_pred = self.G_g(x1) 
    
        d_x_real = self.D_x(x1)
        d_x_pred = self.D_x(x1_pred)

        loss_d_x = 0.5 * (
            self.bce(d_x_real, torch.ones_like(d_x_real)) +
            self.bce(d_x_pred, torch.zeros_like(d_x_pred))
        )
    
        d_z_real = self.D_z(x0)
        d_z_pred = self.D_z(x0_pred)

        loss_d_z = 0.5 * (
            self.bce(d_z_real, torch.ones_like(d_z_real)) +
            self.bce(d_z_pred, torch.zeros_like(d_z_pred))
        )

        loss_d = loss_d_x + loss_d_z
        loss_d.backward()
        self.opt_D.step()
    
        # -------------------------
        # 2) Update G
        # -------------------------
        self.opt_G.zero_grad()
        x1_pred = self.G_f(x0)
        x0_pred = self.G_g(x1)
        
    
        # marginal GAN (generator wants "real" label)
        loss_g_adv = 0.5 * (self.bce(self.D_x(x1_pred), torch.ones_like(self.D_x(x1_pred))) +
                            self.bce(self.D_z(x0_pred), torch.ones_like(self.D_z(x0_pred))))

        
        # cycle consistency
        loss_cycle = torch.mean((x0 - self.G_g(x1_pred))**2) + \
                     torch.mean((x1 - self.G_f(x0_pred))**2)

        loss_ot = torch.mean((x1_pred - x0)**2) + torch.mean((x0_pred - x1)**2)
        
        # total
        loss_total = (l_dyn * loss_g_adv) + (l_cycle * loss_cycle) + (l_ot * loss_ot)
        loss_total.backward()
        self.opt_G.step()
    
        return loss_total.item(), loss_d.item(), loss_ot.item()

    

def get_schedules(curr_epoch):
    ot = 0.97 ** curr_epoch
    cycle = 1.0
    dyn = 1.0
    return ot, cycle, dyn