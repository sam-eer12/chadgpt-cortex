
import torch
import torch.nn as nn
from model.workspace_cortex_model import WorkspaceCortexModel
from model.decision_model import DecisionModel
from model.adaptive_cache import AdaptiveCache
from model.init_weights import init_weights


class AdaptiveCortexModel(WorkspaceCortexModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        depths = tuple(sorted(set(cfg["depth_options"])))
        if not depths or depths[0] < 1 or depths[-1] > self.T:
            raise ValueError("Depth options must be inside the configured T limit")

        # M7 isolates adaptive depth; with route_inner enabled the decision can also skip inner stacks
        self.plans = tuple((depth, inner) for depth in depths
                           for inner in ((True, False) if cfg.get("route_inner", False) and self.R > 1 else (True,)))
        self.decision_model = DecisionModel(cfg["emb_dim"], len(self.plans))
        self.decision_model.apply(init_weights)
        self.cost_weight = cfg.get("cost_weight", 0.02)
        if self.cost_weight < 0:
            raise ValueError("cost_weight must be nonnegative")

        costs = [depth * self.K * self.M * (self.R if inner else 1) * self.global_rounds
                 for depth, inner in self.plans]
        # the cost in the training objective is a normalized worker execution count, with measured FLOPs separate
        self.register_buffer("plan_costs", torch.tensor(costs, dtype=torch.float32), persistent=False)

    def plan_ring_ids(self, plan_id):
        _, inner = self.plans[plan_id]
        return None if inner else {(self.R - 1, m) for m in range(self.M)}

    def routing_logits(self, in_idx, positions):
        return self.decision_model(self.tok_emb(in_idx), positions)

    def fixed_forward(self, in_idx, plan_id, past_key_values=None, start_pos=0, return_cache=True):
        if not 0 <= plan_id < len(self.plans):
            raise ValueError("Unknown computation plan")
        depth, _ = self.plans[plan_id]
        return super().forward(in_idx, past_key_values, start_pos, return_cache,
                               revolutions=depth, ring_ids=self.plan_ring_ids(plan_id))

    def forward(self, in_idx, past_key_values=None, start_pos=0, return_cache=True,
                prompt_positions=None, plan_ids=None):
        if in_idx.ndim != 2 or in_idx.shape[0] == 0 or in_idx.shape[1] == 0:
            raise ValueError("Expected a non-empty batch of token sequences")
        batch_size, seq_len = in_idx.shape
        if past_key_values is not None:
            if not isinstance(past_key_values, AdaptiveCache) or past_key_values.prefix_length != start_pos:
                raise ValueError("Adaptive cache does not match the cached prefix")
            if len(past_key_values.plan_ids) != batch_size or len(past_key_values.states) != batch_size:
                raise ValueError("Adaptive cache does not match the batch")
            if plan_ids is not None and tuple(plan_ids) != past_key_values.plan_ids:
                raise ValueError("Cannot switch routing plans during cached decoding")
            plan_ids = past_key_values.plan_ids
        elif start_pos != 0:
            raise ValueError("Adaptive cached decoding needs the original computation plan")
        elif plan_ids is None:
            if prompt_positions is None:
                prompt_positions = torch.full((batch_size,), seq_len - 1, device=in_idx.device, dtype=torch.long)
            plan_ids = self.routing_logits(in_idx, prompt_positions).argmax(dim=-1).tolist()

        plan_ids = tuple(int(i) for i in plan_ids)
        if len(plan_ids) != batch_size:
            raise ValueError("Each example needs one routing plan")

        # execute only the selected plan for each example so we really skip inactive rings and extra passes
        logits, states = [], []
        for i, plan_id in enumerate(plan_ids):
            past = None if past_key_values is None else past_key_values.states[i]
            out, cache = self.fixed_forward(in_idx[i:i + 1], plan_id, past, start_pos, return_cache)
            logits.append(out)
            if return_cache:
                states.append(cache)

        new_cache = AdaptiveCache(plan_ids, tuple(states), start_pos + seq_len) if return_cache else None
        return torch.cat(logits, dim=0), new_cache

    def answer_logits(self, x, positions, n_answers, return_routes=False):
        plan_ids = self.routing_logits(x, positions).argmax(dim=-1).tolist()
        logits, _ = self(x, return_cache=False, plan_ids=plan_ids)
        answers = logits[torch.arange(x.shape[0], device=x.device), positions, :n_answers]
        if return_routes:
            routes = [(i, self.plans[i][0], self.plans[i][1], int(self.plan_costs[i].item())) for i in plan_ids]
            return answers, routes
        return answers

    def training_objective(self, x, positions, y, n_answers):
        # the hard routing function is used in evaluation. during training every fixed plan gives a
        # supervised loss and the router learns to trade the expected answer loss against worker cost
        probabilities = torch.softmax(self.routing_logits(x, positions), dim=-1)
        losses = []
        for i in range(len(self.plans)):
            logits, _ = self.fixed_forward(x, i, return_cache=False)
            logits = logits[torch.arange(x.shape[0], device=x.device), positions, :n_answers]
            losses.append(nn.functional.cross_entropy(logits, y, reduction="none"))

        costs = self.plan_costs / self.plan_costs.max()
        losses = torch.stack(losses, dim=-1) + self.cost_weight * costs
        return (probabilities * losses).sum()
