
import torch.nn as nn
from model.transformer_block import TransformerBlock
from model.layer_norm import LayerNorm
from model.init_weights import init_weights
from model.init_block import init_block
from model.check_input import check_input


class GPTModel(nn.Module):
    def __init__(self, cfg, block_class=TransformerBlock):
        super().__init__()
        self.context_length = cfg["context_length"]
        self.tok_emb   = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb  = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList(
            [block_class(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head   = self.tok_emb.weight

        self.apply(init_weights)
        for block in self.trf_blocks:
            init_block(block, cfg["n_layers"])

    def forward(self, in_idx, past_key_values=None, start_pos=0, return_cache=True):
        check_input(in_idx, start_pos, self.context_length, past_key_values)
        if past_key_values is not None and len(past_key_values) != len(self.trf_blocks):
            raise ValueError("KV cache does not match the decoder")

        x = self.drop_emb(self.tok_emb(in_idx))
        new_key_values = []

        for i, block in enumerate(self.trf_blocks):
            layer_past = past_key_values[i] if past_key_values is not None else None
            x, layer_kv = block(x, past_kv=layer_past, start_pos=start_pos)
            if return_cache:
                new_key_values.append(layer_kv)

        x = self.final_norm(x)
        logits = x @ self.tok_emb.weight.T
        return logits, new_key_values if return_cache else None
