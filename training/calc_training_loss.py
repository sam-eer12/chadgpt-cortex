
import torch.nn as nn
from dataset.config import N_NODES
from training.prepare_graph_batch import prepare_graph_batch
from training.calc_logits_batch import calc_logits_batch


def calc_training_loss(model, batch, device):
    if hasattr(model, "training_objective"):
        x, positions, y, tokens = prepare_graph_batch(batch, device)
        return model.training_objective(x, positions, y, N_NODES), len(y), tokens

    logits, y, tokens = calc_logits_batch(model, batch, device)
    return nn.functional.cross_entropy(logits, y, reduction="sum"), len(y), tokens
