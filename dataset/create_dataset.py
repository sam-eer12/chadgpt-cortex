
import os
import json
import numpy as np
from dataset.config import N_NODES, PAD_TOKEN, CONTEXT_LENGTH
from dataset.generate_example import generate_example
from dataset.matrix_solver import matrix_solver
from dataset.file_hash import file_hash


def create_dataset(split_config, output_dir, seed):
    if seed < 0:
        raise ValueError("Generator seed must be nonnegative")
    os.makedirs(output_dir, exist_ok=True)
    if os.listdir(output_dir):
        raise ValueError(f"Dataset directory must be empty: {output_dir}")

    manifest = {"generator_seed": seed, "nodes": N_NODES, "splits": {}}
    seen_graphs = set()
    for split_id, (split, (count, min_hops, max_hops)) in enumerate(split_config.items()):
        if count <= 0 or count >= 1_000_000 or not 1 <= min_hops <= max_hops <= 12:
            raise ValueError("Invalid split configuration")

        prompts = np.full((count, CONTEXT_LENGTH), PAD_TOKEN, dtype=np.uint8)
        positions = np.empty(count, dtype=np.uint8)
        answers = np.empty(count, dtype=np.uint8)
        hop_counts = np.empty(count, dtype=np.uint8)
        graph_seeds = np.empty(count, dtype=np.int64)
        paths = np.full((count, 13), PAD_TOKEN, dtype=np.uint8)

        for i in range(count):
            graph_seed = seed * 10_000_000 + split_id * 1_000_000 + i
            hops = min_hops + i % (max_hops - min_hops + 1)
            prompt, path, edges = generate_example(graph_seed, hops)

            # sorting by source gives the same signature even if the edge list was shuffled differently
            graph = tuple(destination for _, destination in sorted(edges))
            if graph in seen_graphs:
                raise ValueError(f"Duplicate labelled graph in {split}, example {i}")
            seen_graphs.add(graph)

            answer = matrix_solver(edges, path[0], hops)
            if answer != path[-1]:
                raise ValueError(f"Solvers disagree for graph seed {graph_seed}")

            prompts[i, :len(prompt)] = prompt
            positions[i] = len(prompt) - 1  # the model predicts the node from the <answer> position
            answers[i] = answer
            hop_counts[i] = hops
            graph_seeds[i] = graph_seed
            paths[i, :len(path)] = path    # kept outside the prompt for verification

        split_path = os.path.join(output_dir, f"{split}.npz")
        np.savez_compressed(split_path, prompts=prompts, positions=positions, answers=answers,
                            hops=hop_counts, graph_seeds=graph_seeds, paths=paths)

        manifest["splits"][split] = {
            "count": count,
            "hops": [min_hops, max_hops],
            "first_graph_seed": int(graph_seeds[0]),
            "last_graph_seed": int(graph_seeds[-1]),
            "sha256": file_hash(split_path),
        }
        print(f"  {split}: {count:,} examples | hops {min_hops}-{max_hops} | verified with matrix solver")

    with open(os.path.join(output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=4)
