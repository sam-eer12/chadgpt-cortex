
import torch
import torch.nn as nn


class RadialConnection(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.proj = nn.Linear(cfg["emb_dim"], cfg["emb_dim"], bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, inner_x):
        # the information from the inner and outer rings is added at the same token position
        return x + torch.sigmoid(self.gate) * self.proj(inner_x)
