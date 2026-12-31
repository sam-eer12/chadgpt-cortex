
import torch
from dataset.config import N_NODES
from training.prepare_graph_batch import prepare_graph_batch


'''
we calculate the loss at the position of the answer marker for each graph problem
the prompt lengths are different because of the number of steps
the padding is on the right so the causal attention mask prevents the answer position from seeing it
only the 32 node tokens are possible answers in this task
'''

def calc_logits_batch(model, batch, device, return_routes=False):
    x, positions, y, tokens = prepare_graph_batch(batch, device)

    routes = None
    if hasattr(model, "answer_logits"):
        logits, routes = model.answer_logits(x, positions, N_NODES, return_routes=True)
    else:
        logits, _ = model(x, return_cache=False)
        logits = logits[torch.arange(x.shape[0], device=device), positions, :N_NODES]
    if return_routes:
        return logits, y, tokens, routes
    return logits, y, tokens
