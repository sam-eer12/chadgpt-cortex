
import torch
import torch.nn as nn
from model.rope_embedding import RoPEEmbedding


'''
GQA is the same as the original ChadGPT implementation
we have fewer K and V heads than Q heads, hence a group of Q heads share the same K and V
the cache stores the smaller unrepeated K and V matrices
'''

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, n_heads, n_kv_heads, qkv_bias=False):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        assert d_out % n_heads == 0

        self.n_heads    = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep      = n_heads // n_kv_heads
        self.head_dim   = d_out // n_heads

        self.W_query  = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key    = nn.Linear(d_in, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.W_value  = nn.Linear(d_in, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout  = nn.Dropout(dropout)
        self.rope     = RoPEEmbedding(d_out, n_heads)

    def forward(self, x, past_kv=None, start_pos=0):
        B, T, _ = x.shape

        # (batch, tokens, emb_dim) -> (batch, heads, tokens, head_dim)
        q = self.W_query(x).view(B, T, self.n_heads,    self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(B, T,   self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.rope(q, start_pos=start_pos)
        k = self.rope(k, start_pos=start_pos)

        if past_kv is not None:
            past_k, past_v = past_kv
            expected_shape = (B, self.n_kv_heads, start_pos, self.head_dim)
            if past_k.shape != expected_shape or past_v.shape != expected_shape:
                raise ValueError("KV cache shape does not match the input or start_pos")
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        elif start_pos != 0:
            raise ValueError("KV cache is required when start_pos is greater than 0")

        new_kv = (k, v)

        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # with a cached prefix of 5 and 3 new tokens the queries are at positions 5, 6, 7
        # so the first new query can see keys 0 to 5, the second 0 to 6 and so on
        attn_mask = None
        if start_pos > 0 and T > 1:
            query_pos = torch.arange(start_pos, start_pos + T, device=x.device)
            key_pos = torch.arange(k.shape[-2], device=x.device)
            attn_mask = key_pos.unsqueeze(0) <= query_pos.unsqueeze(1)

        out = nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=start_pos == 0 and T > 1,
        )

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out), new_kv
