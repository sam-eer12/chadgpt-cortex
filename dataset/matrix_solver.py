
import numpy as np
from dataset.config import N_NODES


def matrix_solver(edges, start, hops):
    # the independent solver uses the adjacency matrix A, where A^h gives the paths of length h
    adjacency = np.zeros((N_NODES, N_NODES), dtype=np.int64)
    for source, destination in edges:
        adjacency[source, destination] = 1

    reachable = np.linalg.matrix_power(adjacency, hops)[start]
    if reachable.sum() != 1:
        raise ValueError("The graph must have exactly one reachable node after h hops")
    return int(reachable.argmax())
