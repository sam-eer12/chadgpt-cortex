
import threading
from concurrent.futures import ThreadPoolExecutor
from continual.version_store import VersionStore
from continual.inference_session import InferenceSession
from continual.prepare_cycle_data import prepare_cycle_data
from continual.train_candidate import train_candidate
from continual.score_model import score_model
from continual.select_candidate import select_candidate
from continual.state_hash import state_hash


class ContinualController:
    def __init__(self, directory, device="cpu"):
        self.store = VersionStore(directory)
        self.device = device
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.busy = False
        self.manifest = self.store.manifest()
        self.active = self.store.load_model(self.manifest["P1"], self.device, self.manifest)

    def refresh(self):
        manifest = self.store.manifest()
        if manifest["P1"] != self.manifest["P1"]:
            self.active = self.store.load_model(manifest["P1"], self.device, manifest)
        self.manifest = manifest

    def open_session(self):
        with self.lock:
            self.refresh()
            return InferenceSession(self.active, self.manifest["P1"])

    def run_cycle(self, adaptation, replay, target, protected, cfg):
        if min(cfg["steps"], cfg["batch_size"]) < 1 or cfg["grad_clip"] <= 0:
            raise ValueError("Invalid candidate training budget")
        for label in ("P2", "P3"):
            policy = cfg[label]
            if policy["lr"] <= 0 or not 0 <= policy["replay_fraction"] < 1 or policy["alignment_weight"] < 0:
                raise ValueError(f"Invalid {label} policy")

        with self.lock:
            if self.busy:
                raise RuntimeError("A continual learning cycle is already running")
            self.refresh()
            self.busy = True
            active = self.active
            parent = self.manifest["P1"]
            revision = self.manifest["revision"]

        try:
            adaptation, replay, target, protected, data_stats = prepare_cycle_data(adaptation, replay, target, protected)
            self.store.cycle_partitions(self.manifest, data_stats)
            active_hash = state_hash(active)
            scores = {"P1": score_model(active, target, protected, self.device, cfg["batch_size"])}
            candidates = {}

            # the candidates are trained independently from the same P1 snapshot, while P1 serves requests
            for label in ("P2", "P3"):
                candidate, training = train_candidate(active, adaptation, replay, cfg, label, self.device)
                scores[label] = score_model(candidate, target, protected, self.device, cfg["batch_size"])
                candidates[label] = (candidate, training)

            if state_hash(active) != active_hash:
                raise RuntimeError("Active model was modified while candidates were training")
            winner, decisions = select_candidate(scores["P1"], {k: scores[k] for k in candidates},
                                                 cfg["target_improvement"], cfg["max_protected_regression"])

            with self.lock:
                manifest = self.store.commit_cycle(revision, parent, candidates, winner, scores, decisions, cfg, data_stats)
                if winner is not None:
                    self.active = candidates[winner][0]
                self.manifest = manifest
                return manifest["history"][-1]
        finally:
            with self.lock:
                self.busy = False

    def start_cycle(self, adaptation, replay, target, protected, cfg):
        with self.lock:
            if self.busy or (self.future is not None and not self.future.done()):
                raise RuntimeError("A continual learning cycle is already running")
            self.future = self.executor.submit(self.run_cycle, adaptation, replay, target, protected, cfg)
            return self.future

    def rollback(self):
        with self.lock:
            if self.busy or (self.future is not None and not self.future.done()):
                raise RuntimeError("Wait for the candidate cycle before rolling back")
            self.refresh()
            self.manifest = self.store.rollback(self.manifest["revision"])
            self.active = self.store.load_model(self.manifest["P1"], self.device, self.manifest)
            return self.manifest["P1"]

    def close(self):
        self.executor.shutdown(wait=True)
