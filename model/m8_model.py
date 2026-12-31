
import torch.nn as nn
from model.adaptive_cortex_model import AdaptiveCortexModel
from model.ring_adapter import RingAdapter


class M8Model(AdaptiveCortexModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.adapters = nn.ModuleList([
            nn.ModuleList([RingAdapter(cfg["emb_dim"], cfg["adapter_dim"]) for _ in range(self.M)])
            for _ in range(self.R)
        ])

    def adapt_ring(self, x, radial, stack):
        return self.adapters[radial][stack](x)

    def freeze_backbone(self):
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.adapters.parameters():
            p.requires_grad_(True)

    def load_parent_weights(self, parent):
        if not isinstance(parent, AdaptiveCortexModel) or self.plans != parent.plans or self.global_rounds != parent.global_rounds:
            raise ValueError("M8 requires a parent with the same adaptive routing and global rounds")
        parent_state = parent.state_dict()
        own_state = self.state_dict()
        backbone = {name: tensor for name, tensor in own_state.items() if not name.startswith("adapters.")}
        if set(backbone) != set(parent_state) or any(backbone[k].shape != parent_state[k].shape for k in backbone):
            raise ValueError("Parent checkpoint must match the M8 backbone configuration")

        self.load_state_dict(parent_state, strict=False)
