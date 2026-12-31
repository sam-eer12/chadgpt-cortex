
import torch
import torch.nn as nn
from model.ring import Ring
from model.spine import Spine
from model.radial_connection import RadialConnection
from model.layer_norm import LayerNorm
from model.init_weights import init_weights
from model.init_block import init_block
from model.check_input import check_input


class CortexModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.K, self.M, self.R, self.T = cfg["K"], cfg["M"], cfg["R"], cfg["T"]
        self.context_length = cfg["context_length"]
        self.independent = cfg.get("independent", False)
        if any(n < 1 for n in (self.K, self.M, self.R, self.T)):
            raise ValueError("K, M, R and T must be greater than 0")

        self.tok_emb  = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.rings = nn.ModuleList([
            nn.ModuleList([Ring(cfg) for _ in range(self.M)]) for _ in range(self.R)
        ])
        self.spines = nn.ModuleList([
            nn.ModuleList([Spine(cfg) for _ in range(self.M - 1)] if not self.independent else [])
            for _ in range(self.R)
        ])
        self.radial_connections = nn.ModuleList([
            nn.ModuleList([RadialConnection(cfg) for _ in range(self.M)])
            for _ in range(self.R - 1) if cfg["radial"] and not self.independent
        ])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head   = self.tok_emb.weight

        self.apply(init_weights)
        n_layers = self.K * self.M * self.R * self.T
        for stack in self.rings:
            for ring in stack:
                for block in ring.trf_blocks:
                    init_block(block, n_layers)

    def active_rings(self, ring_ids=None):
        all_rings = {(r, m) for r in range(self.R) for m in range(self.M)}
        active = all_rings if ring_ids is None else set(ring_ids)
        required = {(self.R - 1, m) for m in range(self.M)}
        if not active <= all_rings or not required <= active:
            raise ValueError("The final outer stack must remain active")
        return active

    def expected_cache_keys(self, revolutions, active, round_id=None):
        expected = {(r, m, t, i) for r, m in active
                    for t in range(revolutions) for i in range(self.K)}
        if not self.independent:
            expected.update((r, m, "spine") for r, m in active if m > 0 and (r, m - 1) in active
                            and self.spines[r][m - 1].kind == "attention")
        return expected if round_id is None else {(round_id,) + key for key in expected}

    def adapt_ring(self, x, radial, stack):
        return x

    def run_grid(self, tok_embeds, revolutions, active, past_key_values, new_key_values, start_pos,
                 round_id=None, feedback=None):
        outputs = {}

        for r in range(self.R):
            for m in range(self.M):
                if (r, m) not in active:
                    continue

                # a skipped axial predecessor means that this ring starts from the embedding stream
                if self.independent or (r, m - 1) not in outputs:
                    x = tok_embeds
                else:
                    cache_id = (r, m, "spine")
                    if round_id is not None:
                        cache_id = (round_id,) + cache_id
                    layer_past = None if past_key_values is None else past_key_values.get(cache_id)
                    x, layer_kv = self.spines[r][m - 1](outputs[r, m - 1], past_kv=layer_past, start_pos=start_pos)
                    if new_key_values is not None and layer_kv is not None:
                        new_key_values[cache_id] = layer_kv

                if (r - 1, m) in outputs and len(self.radial_connections) > 0:
                    x = self.radial_connections[r - 1][m](x, outputs[r - 1, m])

                if feedback is not None:
                    x = x + feedback[r, m]

                x = self.rings[r][m](x, r, m, revolutions, past_key_values, new_key_values, start_pos, round_id)
                outputs[r, m] = self.adapt_ring(x, r, m)

        return outputs

    def readout(self, outputs):
        # in M3 each ring gets its own input and all the final states have equal weight in the readout
        x = torch.stack(list(outputs.values())).mean(dim=0) if self.independent else outputs[self.R - 1, self.M - 1]
        return self.final_norm(x) @ self.tok_emb.weight.T

    def forward(self, in_idx, past_key_values=None, start_pos=0, return_cache=True, revolutions=None, ring_ids=None):
        check_input(in_idx, start_pos, self.context_length, past_key_values)
        revolutions = self.T if revolutions is None else revolutions
        if revolutions < 1:
            raise ValueError("revolutions must be greater than 0")

        active = self.active_rings(ring_ids)
        if past_key_values is not None and set(past_key_values) != self.expected_cache_keys(revolutions, active):
            raise ValueError("KV cache does not match the rings, spines and revolutions")

        tok_embeds = self.drop_emb(self.tok_emb(in_idx))
        new_key_values = {} if return_cache else None
        outputs = self.run_grid(tok_embeds, revolutions, active, past_key_values, new_key_values, start_pos)
        logits = self.readout(outputs)
        return logits, new_key_values

    def load_serial_weights(self, model):
        # at R=1, T=1 and identity spine the execution order is the same as the original decoder
        if self.independent or self.R != 1 or self.T != 1 or any(spine.kind != "identity" for spine in self.spines[0]):
            raise ValueError("Serial parity requires R=1, T=1 and an identity spine")
        if len(model.trf_blocks) != self.K * self.M:
            raise ValueError("Decoder and Cortex must have the same number of blocks")

        self.tok_emb.load_state_dict(model.tok_emb.state_dict())
        self.final_norm.load_state_dict(model.final_norm.state_dict())
        for m, ring in enumerate(self.rings[0]):
            for i, block in enumerate(ring.trf_blocks):
                block.load_state_dict(model.trf_blocks[m * self.K + i].state_dict())
