
import random
from dataset.config import N_NODES, START_TOKEN, STEP_TOKEN, ANSWER_TOKEN


'''
we create a graph having one outgoing edge from each node
the shuffled nodes form a single cycle so there are no shorter cycles in the graph

the prompt consists of the shuffled edge pairs followed by the start node and the step markers
eg: C D A C B A D B <start> A <step> <step> <answer>
the target is D in this case, since A -> C -> D

each node and special marker has its own token id and the number of steps is represented
by repeating the same step token so the longer hop tests use the same vocabulary as training
'''

def generate_example(graph_seed, hops):
    rng = random.Random(graph_seed)
    nodes = list(range(N_NODES))
    rng.shuffle(nodes)

    edges = list(zip(nodes, nodes[1:] + nodes[:1]))
    destinations = dict(edges)
    rng.shuffle(edges)
    start = rng.randrange(N_NODES)

    path = [start]
    for _ in range(hops):
        path.append(destinations[path[-1]])

    prompt = [node for edge in edges for node in edge]
    prompt.extend([START_TOKEN, start] + [STEP_TOKEN] * hops + [ANSWER_TOKEN])
    return prompt, path, edges
