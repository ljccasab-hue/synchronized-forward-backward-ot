from models.models  import CNNMap, CNNDiscriminator
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import cycle
from tqdm import tqdm
import yaml

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


# =========================================================
# 2) Solver
# =========================================================
class BarycenterFlowSolver:
    def __init__(self, device, cfg):
        self.cfg = cfg
        self.device = device
        self.G_f = CNNMap(
            in_ch=cfg['model']['map']['in_ch'],
            base=cfg['model']['map']['base'],
        ).to(device)
        self.G_g = CNNMap(
            in_ch=cfg['model']['map']['in_ch'],
            base=cfg['model']['map']['base'],
        ).to(device)

        self.D_m = CNNDiscriminator(
            img_ch=cfg['model']['discriminator']['img_ch'],
            base=cfg['model']['discriminator']['base'],
        ).to(device)
        self.D_f = CNNDiscriminator(
            img_ch=cfg['model']['discriminator']['img_ch'],
            base=cfg['model']['discriminator']['base'],
        ).to(device)

        self.opt_G = optim.Adam(
            list(self.G_f.parameters()) + list(self.G_g.parameters()),
            lr=cfg['training']['lr_g'], betas=(0.5, 0.999)
        )
        self.opt_D = optim.Adam(
            list(self.D_m.parameters()) + list(self.D_f.parameters()),
            lr=cfg['training']['lr_d'], betas=(0.5, 0.999)
        )
        self.bce = torch.nn.BCEWithLogitsLoss()

    def train_step(self, x0, x1, lambdas):
        l_ot, l_cycle, l_dyn = lambdas
    
        # -------------------------
        # 1) Update D
        # -------------------------

        self.opt_D.zero_grad()
        with torch.no_grad():
            x1_pred = self.G_f(x0)   
            x0_pred = self.G_g(x1)   
    
        d_m_real = self.D_m(x1)
        d_m_pred = self.D_m(x1_pred)
        loss_d_m = 0.5 * (self.bce(d_m_real, torch.ones_like(d_m_real)) +
                          self.bce(d_m_pred, torch.zeros_like(d_m_pred)))
    
        d_f_real = self.D_f(x0)
        d_f_pred = self.D_f(x0_pred)
        loss_d_f = 0.5 * (self.bce(d_f_real, torch.ones_like(d_f_real)) +
                          self.bce(d_f_pred, torch.zeros_like(d_f_pred)))
    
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
    
        # -------------------------
        # 3) OT loss (your original one, unchanged)
        # -------------------------
        loss_ot = torch.mean((x1_pred - x0)**2) + torch.mean((x0_pred - x1)**2)
    
        # total
        loss_total = (l_dyn * loss_g_adv) + (l_cycle * loss_cycle) + (l_ot * loss_ot)
    
        loss_total.backward()
        self.opt_G.step()
    
        return loss_g_adv.item(), loss_d.item(), loss_ot.item()


def get_schedules(curr_epoch, cfg):
    ot    = cfg['schedule']['ot_base'] ** curr_epoch
    cycle = cfg['schedule']['cycle']
    dyn   = cfg['schedule']['dyn']
    return ot, cycle, dyn