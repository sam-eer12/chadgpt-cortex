
from model.cortex_model import CortexModel
from model.global_workspace import GlobalWorkspace
from model.check_input import check_input
from model.init_weights import init_weights


class WorkspaceCortexModel(CortexModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.global_rounds = cfg.get("global_rounds", 1)
        self.B = cfg.get("B", 0)
        if self.global_rounds < 1 or (self.global_rounds > 1 and self.B < 1):
            raise ValueError("Multiple global rounds require a workspace with B >= 1")
        if self.B > 0 and self.global_rounds < 2:
            raise ValueError("Workspace feedback needs at least two global rounds")

        self.workspace = GlobalWorkspace(cfg) if self.B > 0 else None
        if self.workspace is not None:
            self.workspace.apply(init_weights)

    def forward(self, in_idx, past_key_values=None, start_pos=0, return_cache=True, revolutions=None, ring_ids=None):
        if self.workspace is None:
            return super().forward(in_idx, past_key_values, start_pos, return_cache, revolutions, ring_ids)

        check_input(in_idx, start_pos, self.context_length, past_key_values)
        revolutions = self.T if revolutions is None else revolutions
        if revolutions < 1:
            raise ValueError("revolutions must be greater than 0")
        active = self.active_rings(ring_ids)

        if past_key_values is not None:
            expected = set().union(*(self.expected_cache_keys(revolutions, active, g)
                                     for g in range(self.global_rounds)))
            if set(past_key_values) != expected:
                raise ValueError("KV cache does not match the workspace schedule")

        tok_embeds = self.drop_emb(self.tok_emb(in_idx))
        new_key_values = {} if return_cache else None
        feedback = None

        for g in range(self.global_rounds):
            outputs = self.run_grid(tok_embeds, revolutions, active, past_key_values, new_key_values,
                                    start_pos, round_id=g, feedback=feedback)
            if g + 1 < self.global_rounds:
                _, feedback = self.workspace(outputs)  # available to the next round only

        return self.readout(outputs), new_key_values
