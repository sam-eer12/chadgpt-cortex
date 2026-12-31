
import torch
import torch.nn as nn
from model.layer_norm import LayerNorm


'''
the router reads a graph prompt once and selects a computation plan before the worker rings run
the mean is masked at the answer position so right padding cannot affect the decision
the same plan is pinned for the whole cached decoding request
'''

class DecisionModel(nn.Module):
    def __init__(self, emb_dim, n_plans):
        super().__init__()
        self.layers = nn.Sequential(
            LayerNorm(2 * emb_dim),
            nn.Linear(2 * emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, n_plans),
        )

    def forward(self, x, positions):
        if positions.shape != (x.shape[0],) or torch.any(positions < 0) or torch.any(positions >= x.shape[1]):
            raise ValueError("Invalid prompt positions for routing")
        mask = torch.arange(x.shape[1], device=x.device)[None, :] <= positions[:, None]
        pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / (positions + 1).unsqueeze(-1)
        last = x[torch.arange(x.shape[0], device=x.device), positions]
        return self.layers(torch.cat([pooled, last], dim=-1))
