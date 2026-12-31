
import torch
import torch.nn as nn
from model.feed_forward import FeedForward


'''
each token goes through only the top k feed forward experts selected by the router
the attention heads stay the same as in ChadGPT
the router looks at the current token's hidden state so it never looks at future tokens
'''

class MixtureOfExperts(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_experts = cfg["n_experts"]
        self.top_k = cfg["expert_top_k"]
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("expert_top_k must be between 1 and n_experts")

        self.router = nn.Linear(cfg["emb_dim"], self.n_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(cfg) for _ in range(self.n_experts)])

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        probs = torch.softmax(self.router(flat), dim=-1)
        weights, expert_ids = probs.topk(self.top_k, dim=-1)
        if self.top_k > 1:
            weights = weights / weights.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            token_ids, choices = torch.where(expert_ids == i)
            if len(token_ids) == 0:
                continue

            # gather just the tokens assigned to this expert and add their weighted outputs back
            message = expert(flat[token_ids]) * weights[token_ids, choices].unsqueeze(-1)
            out = out.index_add(0, token_ids, message.to(out.dtype))

        return out.view_as(x)
