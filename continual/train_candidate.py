
import copy
import torch
import torch.nn as nn
from torch.utils.data import default_collate
from training.calc_logits_batch import calc_logits_batch
from continual.state_hash import state_hash


'''
P2 uses a smaller learning rate and more old examples, P3 explores with a larger learning rate
both candidates start from the same P1 model and get the same number of optimizer steps and examples
only their ring adapters are trained, the original worker and decision weights are frozen
'''

def train_candidate(active, adaptation, replay, cfg, label, device):
    model = copy.deepcopy(active).to(device)
    model.freeze_backbone()
    model.eval()  # the frozen backbone stays deterministic while adapter gradients are enabled
    backbone_hash = state_hash(model, backbone_only=True)
    policy = cfg[label]
    optimizer = torch.optim.AdamW(model.adapters.parameters(), lr=policy["lr"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    n_replay = min(cfg["batch_size"] - 1, round(cfg["batch_size"] * policy["replay_fraction"])) if replay is not None else 0
    n_new = cfg["batch_size"] - n_replay
    losses = []

    for _ in range(cfg["steps"]):
        new_ids = torch.randint(len(adaptation), (n_new,), generator=generator).tolist()
        records = [adaptation[i] for i in new_ids]
        if n_replay:
            old_ids = torch.randint(len(replay), (n_replay,), generator=generator).tolist()
            records += [replay[i] for i in old_ids]

        optimizer.zero_grad(set_to_none=True)
        batch = default_collate(records)
        logits, y, _ = calc_logits_batch(model, batch, device)
        loss = nn.functional.cross_entropy(logits, y)
        if n_replay:
            old_batch = tuple(t[n_new:] for t in batch)
            with torch.no_grad():
                teacher_logits, _, _ = calc_logits_batch(active, old_batch, device)
            align = nn.functional.kl_div(nn.functional.log_softmax(logits[n_new:], dim=-1),
                                         torch.softmax(teacher_logits, dim=-1), reduction="batchmean")
            loss = loss + policy["alignment_weight"] * align

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss in {label}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.adapters.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())

    if state_hash(model, backbone_only=True) != backbone_hash:
        raise RuntimeError("Candidate modified frozen backbone weights")
    if not all(torch.isfinite(p).all() for p in model.adapters.parameters()):
        raise FloatingPointError(f"Nonfinite adapter weights in {label}")
    model.eval().requires_grad_(False)
    return model, {"steps": cfg["steps"], "new_examples": cfg["steps"] * n_new,
                   "replay_examples": cfg["steps"] * n_replay, "losses": losses}
