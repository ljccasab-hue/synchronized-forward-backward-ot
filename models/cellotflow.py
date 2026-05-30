import torch
import torch.nn as nn

class MLPMap(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        layers = []
        d = input_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU()]
            d = hidden_dim
        layers += [nn.Linear(d, input_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)


class MLPDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        layers = []
        d = input_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.LeakyReLU(0.2)]
            d = hidden_dim
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)