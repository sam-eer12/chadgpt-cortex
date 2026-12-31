
import csv
import torch
import torch.nn as nn
from training.calc_logits_batch import calc_logits_batch


@torch.no_grad()
def evaluate(model, val_loader, device, predictions_path=None):
    was_training = model.training
    model.eval()

    total_loss, total_examples = 0.0, 0
    correct_by_hop = {}
    total_by_hop = {}
    predictions = []

    for batch in val_loader:
        logits, y, _, routes = calc_logits_batch(model, batch, device, return_routes=True)
        total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        total_examples += len(y)

        probs = torch.softmax(logits, dim=-1)
        confidence, predicted = probs.max(dim=-1)
        labels = y.cpu().tolist()
        predicted = predicted.cpu().tolist()
        confidence = confidence.cpu().tolist()
        hops, graph_seeds = batch[3].tolist(), batch[4].tolist()

        if routes is None:
            routes = [(None, None, None, None)] * len(labels)
        for hop, graph_seed, target, pred, conf, route in zip(hops, graph_seeds, labels, predicted, confidence, routes):
            correct = int(target == pred)
            correct_by_hop[hop] = correct_by_hop.get(hop, 0) + correct
            total_by_hop[hop] = total_by_hop.get(hop, 0) + 1
            if predictions_path is not None:
                predictions.append([graph_seed, hop, target, pred, correct, conf, *route])

    accuracy_by_hop = {h: correct_by_hop[h] / total_by_hop[h] for h in sorted(total_by_hop)}
    macro_accuracy = sum(accuracy_by_hop.values()) / len(accuracy_by_hop)

    if predictions_path is not None:
        with open(predictions_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["example_id", "difficulty", "target", "prediction", "correct", "confidence",
                             "plan_id", "revolutions", "inner_rings", "worker_executions"])
            writer.writerows(predictions)

    model.train(was_training)
    return total_loss / total_examples, macro_accuracy, accuracy_by_hop
