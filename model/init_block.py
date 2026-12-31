
import math
import torch.nn as nn


def init_block(block, n_layers):
    std = 0.02 / math.sqrt(2 * n_layers)
    nn.init.normal_(block.att.out_proj.weight, mean=0.0, std=std)
    for ff in getattr(block.ff, "experts", (block.ff,)):
        nn.init.normal_(ff.layers[2].weight, mean=0.0, std=std)
