
import torch.nn as nn
from model.transformer_block import TransformerBlock


'''
the same K transformer blocks are used for each of the T revolutions
each revolution works with a different hidden state, so the K and V values will also be different
we store them using (radial level, stack position, revolution, block index)
'''

class Ring(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["K"])]
        )

    def forward(self, x, radial, stack, revolutions, past_key_values, new_key_values, start_pos, round_id=None):
        for t in range(revolutions):
            for i, block in enumerate(self.trf_blocks):
                cache_id = (radial, stack, t, i)
                if round_id is not None:
                    cache_id = (round_id,) + cache_id
                layer_past = None if past_key_values is None else past_key_values[cache_id]
                x, layer_kv = block(x, past_kv=layer_past, start_pos=start_pos)

                if new_key_values is not None:
                    new_key_values[cache_id] = layer_kv

        return x
