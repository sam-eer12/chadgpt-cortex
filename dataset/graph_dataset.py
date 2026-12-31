
import numpy as np
import torch
from torch.utils.data import Dataset


class GraphDataset(Dataset):
    def __init__(self, path):
        super().__init__()
        with np.load(path, allow_pickle=False) as data:
            self.prompts = torch.tensor(data["prompts"], dtype=torch.long)
            self.positions = torch.tensor(data["positions"], dtype=torch.long)
            self.answers = torch.tensor(data["answers"], dtype=torch.long)
            self.hops = torch.tensor(data["hops"], dtype=torch.long)
            self.graph_seeds = torch.tensor(data["graph_seeds"], dtype=torch.long)

    def __len__(self):
        return len(self.answers)

    def __getitem__(self, idx):
        return self.prompts[idx], self.positions[idx], self.answers[idx], self.hops[idx], self.graph_seeds[idx]
