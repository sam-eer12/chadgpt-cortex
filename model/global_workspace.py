
import math
import torch
import torch.nn as nn


'''
the workspace compresses the outputs of the active rings into B latent slots per token
the slots for one token only use the messages from that same token
the next global round reads those slots so there is no circular dependency in the current round
'''

class GlobalWorkspace(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.B = cfg["B"]
        self.M = cfg["M"]
        emb_dim = cfg["emb_dim"]
        n_rings = cfg["R"] * cfg["M"]
        if self.B < 1:
            raise ValueError("Workspace must have at least one latent slot")

        self.slot_queries = nn.Parameter(torch.randn(self.B, emb_dim) * 0.02)
        self.key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.value = nn.Linear(emb_dim, emb_dim, bias=False)
        self.read_weights = nn.Parameter(torch.randn(n_rings, self.B) * 0.02)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.gates = nn.Parameter(torch.zeros(n_rings))

    def forward(self, outputs):
        ring_ids = list(outputs)
        # (batch, tokens, rings, emb_dim) -> (batch, tokens, slots, emb_dim)
        messages = torch.stack(list(outputs.values()), dim=2)
        keys = self.key(messages)
        values = self.value(messages)
        scores = torch.einsum("sd,blnd->blsn", self.slot_queries, keys) / math.sqrt(keys.shape[-1])
        slots = torch.einsum("blsn,blnd->blsd", torch.softmax(scores, dim=-1), values)

        feedback = {}
        for r, m in ring_ids:
            i = r * self.M + m
            weights = torch.softmax(self.read_weights[i], dim=-1)
            message = torch.einsum("s,blsd->bld", weights, slots)
            feedback[r, m] = torch.sigmoid(self.gates[i]) * self.out_proj(message)

        return slots, feedback
