
from torch.utils.data import DataLoader
from training.evaluate import evaluate


def score_model(model, target, protected, device, batch_size):
    _, accuracy, by_hop = evaluate(model, DataLoader(target, batch_size=batch_size), device)
    scores = {"target": accuracy, "target_by_hop": by_hop, "protected": {}}
    for name, data in protected.items():
        _, accuracy, by_hop = evaluate(model, DataLoader(data, batch_size=batch_size), device)
        scores["protected"][name] = accuracy
        for hop, score in by_hop.items():
            scores["protected"][f"{name}/hop_{hop}"] = score
    return scores
