
from torch.utils.data import Dataset
from continual.verify_record import verify_record


class VerifiedGraphDataset(Dataset):
    def __init__(self, dataset):
        super().__init__()
        self.counts = {"accepted": 0, "malformed": 0, "unverified": 0, "duplicates": 0, "conflicts": 0}
        self.quarantine = []
        candidates = {}
        labels = {}
        conflicts = set()

        for i in range(len(dataset)):
            try:
                record = tuple(value.detach().cpu().clone() for value in dataset[i])
                graph_id, query_id, expected, answer = verify_record(record)
            except (ValueError, TypeError, AttributeError, IndexError, RuntimeError) as error:
                self.counts["malformed"] += 1
                self.quarantine.append((i, str(error)))
                continue

            if query_id in labels and labels[query_id] != answer:
                conflicts.add(query_id)
                self.counts["conflicts"] += 1
                self.quarantine.append((i, "conflicting label"))
            labels[query_id] = answer

            if answer != expected:
                self.counts["unverified"] += 1
                self.quarantine.append((i, "independent solver disagrees"))
                continue
            if query_id in candidates:
                self.counts["duplicates"] += 1
                continue
            candidates[query_id] = (graph_id, record, i)

        self.records = []
        self.graphs = set()
        for query_id, (graph_id, record, i) in candidates.items():
            if query_id in conflicts:
                self.quarantine.append((i, "query has conflicting labels"))
                continue
            if graph_id in self.graphs:
                self.counts["duplicates"] += 1
                continue
            self.graphs.add(graph_id)
            self.records.append(record)
        self.counts["accepted"] = len(self.records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return tuple(value.clone() for value in self.records[idx])
