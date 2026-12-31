
import torch.nn as nn
from model.grouped_query_attention import GroupedQueryAttention
from model.layer_norm import LayerNorm
from model.feed_forward import FeedForward


'''
the spine carries the final hidden states from one ring to the next
attention allows the message at each token to also use the earlier tokens
for the ablation we can pass the states directly or use a feed forward network
'''

class Spine(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg["spine"]

        if self.kind == "attention":
            self.norm = LayerNorm(cfg["emb_dim"])
            self.att = GroupedQueryAttention(
                cfg["emb_dim"], cfg["emb_dim"], cfg["context_length"],
                cfg["drop_rate"], cfg["n_heads"], cfg["n_kv_heads"], cfg["qkv_bias"],
            )
        elif self.kind == "feedforward":
            self.norm = LayerNorm(cfg["emb_dim"])
            self.ff = FeedForward(cfg)
        elif self.kind != "identity":
            raise ValueError(f"Unknown spine type: {self.kind}")

    def forward(self, x, past_kv=None, start_pos=0):
        if self.kind == "attention":
            message, new_kv = self.att(self.norm(x), past_kv=past_kv, start_pos=start_pos)
            return x + message, new_kv
        if self.kind == "feedforward":
            return x + self.ff(self.norm(x)), None
        return x, None
