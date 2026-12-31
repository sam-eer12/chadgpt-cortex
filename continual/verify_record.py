
import torch
from dataset.config import N_NODES, PAD_TOKEN, START_TOKEN, STEP_TOKEN, ANSWER_TOKEN
from dataset.matrix_solver import matrix_solver


def verify_record(record):
    x, position, answer, hops, graph_seed = record
    integer_types = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    if x.ndim != 1 or x.dtype not in integer_types or any(t.ndim != 0 or t.dtype not in integer_types
                                                        for t in (position, answer, hops, graph_seed)):
        raise ValueError("Graph records require integer tokens and scalar integer labels")
    position, answer, hops, graph_seed = map(int, (position, answer, hops, graph_seed))
    tokens = x.tolist()
    edge_end = N_NODES * 2
    if not 1 <= hops <= 12 or position != edge_end + 2 + hops or position >= len(tokens):
        raise ValueError("Invalid graph prompt length or number of hops")
    if not 0 <= answer < N_NODES or graph_seed < 0:
        raise ValueError("Invalid answer or graph seed")
    if tokens[edge_end] != START_TOKEN or tokens[position] != ANSWER_TOKEN:
        raise ValueError("Missing start or answer marker")
    if tokens[edge_end + 2:position] != [STEP_TOKEN] * hops or any(t != PAD_TOKEN for t in tokens[position + 1:]):
        raise ValueError("Invalid step markers or padding")

    edges = list(zip(tokens[:edge_end:2], tokens[1:edge_end:2]))
    destinations = dict(edges)
    if set(destinations) != set(range(N_NODES)) or set(destinations.values()) != set(range(N_NODES)):
        raise ValueError("Graph must be a permutation of all node labels")
    start = tokens[edge_end + 1]
    if start not in destinations:
        raise ValueError("Invalid start node")

    # verify that the permutation is a single cycle and not a graph of several short cycles
    node = start
    visited = set()
    for _ in range(N_NODES):
        visited.add(node)
        node = destinations[node]
    if len(visited) != N_NODES or node != start:
        raise ValueError("Graph must contain exactly one cycle")

    graph_id = tuple(destinations[i] for i in range(N_NODES))
    query_id = (graph_id, start, hops)
    return graph_id, query_id, matrix_solver(edges, start, hops), answer
