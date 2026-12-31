
import torch.nn as nn


'''
the adapter is a small residual network that changes the output of a ring
we initialize the up projection with zeros so at the start the backbone behaves exactly as before
only these adapter weights are updated in the four state continual learning experiment
'''

class RingAdapter(nn.Module):
    def __init__(self, emb_dim, adapter_dim):
        super().__init__()
        if adapter_dim < 1:
            raise ValueError("adapter_dim must be positive")
        self.down = nn.Linear(emb_dim, adapter_dim, bias=False)
        self.up = nn.Linear(adapter_dim, emb_dim, bias=False)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(nn.functional.gelu(self.down(x)))
