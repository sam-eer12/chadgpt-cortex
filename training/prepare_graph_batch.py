

def prepare_graph_batch(batch, device):
    x, positions, y, hops, graph_seeds = batch
    x = x[:, :int(positions.max()) + 1]
    tokens = int((positions + 1).sum())
    return x.to(device), positions.to(device), y.to(device), tokens
