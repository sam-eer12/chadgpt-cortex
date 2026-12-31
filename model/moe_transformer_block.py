
from model.transformer_block import TransformerBlock
from model.mixture_of_experts import MixtureOfExperts


class MoETransformerBlock(TransformerBlock):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.ff = MixtureOfExperts(cfg)
