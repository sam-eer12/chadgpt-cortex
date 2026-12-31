
import torch.nn as nn
from model.gelu import GELU


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]), # expands the embedding dimension to capture more details
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]), # brings it back to the original dimension
        )

    def forward(self, x):
        return self.layers(x)
