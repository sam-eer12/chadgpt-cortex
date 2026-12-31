
import os
import json
import uuid
import fcntl
from pathlib import Path
from contextlib import contextmanager
import torch
from model.build_model import build_model
from dataset.file_hash import file_hash
from continual.state_hash import state_hash


'''
P0 and P1 are pointers to immutable checkpoints, and P2/P3 are the most recent candidates
we write the checkpoint files first and update the manifest atomically
if a cycle fails before the manifest update the last active checkpoint is still recoverable
'''

class VersionStore:
    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.versions = self.root / "versions"
        self.versions.mkdir(exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.lock_path = self.root / ".lock"

    @contextmanager
    def locked(self):
        with open(self.lock_path, "a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def manifest(self):
        with open(self.manifest_path) as f:
            return json.load(f)

    def write_manifest(self, manifest):
        temp = self.root / f"manifest-{uuid.uuid4().hex}.tmp"
        try:
            with open(temp, "w") as f:
                json.dump(manifest, f, indent=4, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.manifest_path)
        finally:
            temp.unlink(missing_ok=True)

    def save_version(self, model, parent, model_cfg):
        version = uuid.uuid4().hex
        path = self.versions / f"{version}.pt"
        temp = path.with_suffix(".tmp")
        checkpoint = {"model_cfg": model_cfg, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
        try:
            with open(temp, "wb") as f:
                torch.save(checkpoint, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return version, {"sha256": file_hash(path), "parent": parent,
                         "state_hash": state_hash(model), "backbone_hash": state_hash(model, backbone_only=True)}

    def initialize(self, model, model_cfg):
        with self.locked():
            if self.manifest_path.exists():
                raise ValueError("Continual learning store is already initialized")
            version, record = self.save_version(model, None, model_cfg)
            manifest = {"revision": 0, "model_cfg": model_cfg,
                        "P0": version, "P1": version, "P2": None, "P3": None,
                        "data_partitions": {"training": [], "promotion": [], "audit": []},
                        "versions": {version: record},
                        "history": [{"event": "initialize", "active": version}]}
            self.write_manifest(manifest)
            return manifest

    def cycle_partitions(self, manifest, data):
        previous = manifest.get("data_partitions", {})
        training = set(previous.get("training", []))
        promotion = set(previous.get("promotion", []))
        audit = set(previous.get("audit", []))
        for name, stats in data.items():
            graphs = set(stats.get("graph_hashes", []))
            if name in ("adaptation", "replay"):
                training.update(graphs)
            else:
                promotion.update(graphs)
        if training & promotion or training & audit or promotion & audit:
            raise ValueError("Training, promotion and final audit graph sets must remain disjoint across cycles")
        return {"training": sorted(training), "promotion": sorted(promotion), "audit": sorted(audit)}

    def load_model(self, version, device, manifest=None):
        manifest = self.manifest() if manifest is None else manifest
        if version not in manifest["versions"]:
            raise ValueError("Unknown saved model version")
        path = self.versions / f"{version}.pt"
        if file_hash(path) != manifest["versions"][version]["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for version {version}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if json.dumps(checkpoint["model_cfg"], sort_keys=True) != json.dumps(manifest["model_cfg"], sort_keys=True):
            raise ValueError("Checkpoint model configuration does not match the manifest")
        model = build_model("M8", manifest["model_cfg"])
        model.load_state_dict(checkpoint["model"])
        if state_hash(model) != manifest["versions"][version]["state_hash"]:
            raise ValueError("Checkpoint tensors do not match the manifest")
        return model.to(device).eval().requires_grad_(False)

    def commit_cycle(self, revision, parent, candidates, winner, scores, decisions, cycle_cfg, data):
        with self.locked():
            manifest = self.manifest()
            if manifest["revision"] != revision or manifest["P1"] != parent:
                raise RuntimeError("Active version changed during candidate training")
            if set(candidates) != {"P2", "P3"} or (winner is not None and
                    (winner not in candidates or not decisions[winner]["eligible"])):
                raise ValueError("Invalid candidate promotion decision")
            manifest["data_partitions"] = self.cycle_partitions(manifest, data)
            for model, _ in candidates.values():
                if state_hash(model, backbone_only=True) != manifest["versions"][parent]["backbone_hash"]:
                    raise ValueError("Candidate changed the frozen backbone")

            for label, (model, training) in candidates.items():
                version, record = self.save_version(model, parent, manifest["model_cfg"])
                record.update({"training": training, "scores": scores[label]})
                manifest["versions"][version] = record
                manifest[label] = version

            if winner is not None:
                manifest["P0"] = parent
                manifest["P1"] = manifest[winner]
            manifest["revision"] += 1
            data_summary = {name: {k: v for k, v in stats.items() if k != "graph_hashes"}
                            for name, stats in data.items()}
            manifest["history"].append({"event": "cycle", "revision": manifest["revision"], "parent": parent,
                                        "P2": manifest["P2"], "P3": manifest["P3"], "winner": winner,
                                        "active": manifest["P1"], "scores": scores, "decisions": decisions,
                                        "config": cycle_cfg, "data": data_summary})
            self.write_manifest(manifest)
            return manifest

    def record_audit(self, revision, version, graph_hashes, results):
        with self.locked():
            manifest = self.manifest()
            if manifest["revision"] != revision or manifest["P1"] != version:
                raise RuntimeError("Active model changed during audit")
            partitions = self.cycle_partitions(manifest, {})
            graphs = set(graph_hashes)
            if graphs.intersection(partitions["training"]) or graphs.intersection(partitions["promotion"]):
                raise ValueError("Audit graphs overlap with previous training or promotion data")
            partitions["audit"] = sorted(set(partitions["audit"]) | graphs)
            manifest["data_partitions"] = partitions
            manifest["revision"] += 1
            manifest["history"].append({"event": "audit", "revision": manifest["revision"],
                                        "active": version, "results": results})
            self.write_manifest(manifest)
            return manifest

    def rollback(self, revision):
        with self.locked():
            manifest = self.manifest()
            if manifest["revision"] != revision:
                raise RuntimeError("Active version changed before rollback")
            if manifest["P0"] == manifest["P1"]:
                raise ValueError("There is no previous active version to restore")
            # verify the previous checkpoint before changing either pointer
            self.load_model(manifest["P0"], "cpu", manifest)
            manifest["P0"], manifest["P1"] = manifest["P1"], manifest["P0"]
            manifest["revision"] += 1
            manifest["history"].append({"event": "rollback", "revision": manifest["revision"],
                                        "active": manifest["P1"], "previous": manifest["P0"]})
            self.write_manifest(manifest)
            return manifest
