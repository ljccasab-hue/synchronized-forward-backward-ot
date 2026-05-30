import torch
import torch.nn as nn

class MLPMap(nn.Module):
    """
    Residual map T(x)=x+Net(x), x in R^2
    """
    def __init__(self, dim=2, width=256, depth=4):
        super().__init__()
        layers = []
        in_dim = dim
        for _ in range(depth):
            layers += [nn.Linear(in_dim, width), nn.GELU()]
            in_dim = width
        layers += [nn.Linear(width, dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)

class MLPDiscriminator(nn.Module):
    """
    Scalar critic for 2D points (LSGAN style).
    """
    def __init__(self, dim=2, width=256, depth=3):
        super().__init__()
        layers = []
        in_dim = dim
        for _ in range(depth):
            layers += [nn.Linear(in_dim, width), nn.LeakyReLU(0.2)]
            in_dim = width
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)