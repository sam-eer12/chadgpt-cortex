
import hashlib
from continual.verified_graph_dataset import VerifiedGraphDataset


def prepare_cycle_data(adaptation, replay, target, protected):
    if not protected or any(not name or "/" in name for name in protected):
        raise ValueError("At least one named protected dataset is required")
    source = {"adaptation": adaptation, "target": target}
    if replay is not None:
        source["replay"] = replay
    source.update({f"protected/{name}": data for name, data in protected.items()})

    verified = {}
    stats = {}
    seen = set()
    for name, data in source.items():
        records = VerifiedGraphDataset(data)
        if len(records) == 0:
            raise ValueError(f"No verified records in {name}")
        if name == "target" or name.startswith("protected/"):
            if len(records) != len(data):
                raise ValueError(f"Promotion dataset {name} contains invalid or duplicate records")
        if seen.intersection(records.graphs):
            raise ValueError(f"Labelled graphs overlap between adaptation, replay and evaluation: {name}")
        seen.update(records.graphs)
        verified[name] = records
        digest = hashlib.sha256()
        for record in records.records:
            for tensor in record:
                digest.update(tensor.contiguous().numpy().tobytes())
        stats[name] = dict(records.counts, sha256=digest.hexdigest(), quarantined=records.quarantine,
                           graph_hashes=sorted(hashlib.sha256(bytes(graph)).hexdigest() for graph in records.graphs))
    return (verified["adaptation"], verified.get("replay"), verified["target"],
            {name: verified[f"protected/{name}"] for name in protected}, stats)
