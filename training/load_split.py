
import os
import json
from dataset.graph_dataset import GraphDataset
from dataset.file_hash import file_hash


def load_split(data_dir, split):
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    path = os.path.join(data_dir, f"{split}.npz")
    if file_hash(path) != manifest["splits"][split]["sha256"]:
        raise ValueError(f"Dataset hash mismatch: {split}")
    dataset = GraphDataset(path)
    if len(dataset) != manifest["splits"][split]["count"]:
        raise ValueError(f"Dataset count mismatch: {split}")
    return dataset
