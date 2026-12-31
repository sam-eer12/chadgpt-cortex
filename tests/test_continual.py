
import copy
import tempfile
import unittest
from pathlib import Path
import torch
from model.config import MODEL_CONFIGS
from model.build_model import build_model
from dataset.create_dataset import create_dataset
from training.load_split import load_split
from continual.config import CONTINUAL_CONFIG
from continual.version_store import VersionStore
from continual.continual_controller import ContinualController
from continual.verified_graph_dataset import VerifiedGraphDataset
from continual.select_candidate import select_candidate
from continual.state_hash import state_hash


class TestContinual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.cfg = dict(MODEL_CONFIGS["M8"], emb_dim=16, n_heads=4, n_kv_heads=2,
                        K=1, M=1, R=2, T=1, depth_options=(1,), B=2, adapter_dim=4)
        self.model = build_model("M8", self.cfg).eval()
        self.store = VersionStore(self.path / "versions")
        self.manifest = self.store.initialize(self.model, self.cfg)
        data_cfg = {"train": (4, 1, 4), "dev": (4, 1, 4)}
        create_dataset(data_cfg, self.path / "adaptation", 101)
        create_dataset(data_cfg, self.path / "anchor", 102)

    def test_T32_promotion_criteria(self):
        base = {"target": .40, "protected": {"old": .90, "old/hop_1": .80}}
        candidates = {
            "P2": {"target": .45, "protected": {"old": .90, "old/hop_1": .80}},
            "P3": {"target": .60, "protected": {"old": .90, "old/hop_1": .75}},
        }
        winner, decisions = select_candidate(base, candidates, .02, .01)
        self.assertEqual(winner, "P2")
        self.assertFalse(decisions["P3"]["eligible"])
        tie = {"P2": base, "P3": candidates["P3"]}
        self.assertIsNone(select_candidate(base, tie, .02, .01)[0])

    def test_T37_T38_verified_records(self):
        data = load_split(self.path / "adaptation", "train")
        records = [data[i] for i in range(len(data))]
        conflict = list(records[0])
        conflict[2] = (conflict[2] + 1) % 32
        malformed = list(records[1])
        malformed[1] = torch.tensor(-1)
        verified = VerifiedGraphDataset(records + [records[2], tuple(conflict), tuple(malformed)])
        self.assertEqual(len(verified), 3)
        self.assertEqual(verified.counts["conflicts"], 1)
        self.assertEqual(verified.counts["unverified"], 1)
        self.assertEqual(verified.counts["malformed"], 1)
        self.assertEqual(verified.counts["duplicates"], 1)

    def test_T19_T33_T40_session_and_rollback(self):
        controller = ContinualController(self.store.root)
        self.addCleanup(controller.close)
        session = controller.open_session()
        x = torch.randint(36, (1, 8))
        initial_hash = state_hash(session.model)
        first = session.prefill(x[:, :5])
        plan = session.cache.plan_ids
        with torch.no_grad():
            expected, _ = session.model(x, plan_ids=plan)

        # the scores in this fixture exercise the promotion mechanism; they are not training measurements
        p2, p3 = copy.deepcopy(session.model), copy.deepcopy(session.model)
        with torch.no_grad():
            for adapter in p2.adapters[-1]:
                adapter.up.weight.add_(0.5)
        baseline = {"target": .40, "protected": {"old": .8}}
        scores = {"P1": baseline, "P2": {"target": .60, "protected": {"old": .8}}, "P3": baseline}
        winner, decisions = select_candidate(baseline, {k: scores[k] for k in ("P2", "P3")}, .02, .01)
        manifest = self.store.commit_cycle(0, self.manifest["P1"], {"P2": (p2, {}), "P3": (p3, {})},
                                           winner, scores, decisions, CONTINUAL_CONFIG, {})
        new_session = controller.open_session()
        self.assertEqual(new_session.version, manifest["P2"])
        self.assertNotEqual(state_hash(new_session.model), initial_hash)
        last = session.append(x[:, 5:])
        torch.testing.assert_close(torch.cat([first, last], dim=1), expected, atol=1e-5, rtol=1e-4)
        self.assertEqual(state_hash(session.model), initial_hash)

        self.assertEqual(controller.rollback(), self.manifest["P1"])
        self.assertEqual(state_hash(controller.open_session().model), initial_hash)
        restored = self.store.manifest()
        for label in ("P0", "P1", "P2", "P3"):
            self.store.load_model(restored[label], "cpu", restored)
        self.assertEqual(restored["history"][-1]["event"], "rollback")

    def test_T31_background_candidate_updates(self):
        controller = ContinualController(self.store.root)
        self.addCleanup(controller.close)
        active = controller.open_session()
        before = state_hash(active.model)
        adaptation = load_split(self.path / "adaptation", "train")
        target = load_split(self.path / "adaptation", "dev")
        replay = load_split(self.path / "anchor", "train")
        protected = {"old": load_split(self.path / "anchor", "dev")}
        cfg = dict(CONTINUAL_CONFIG, steps=1, batch_size=2, target_improvement=1.0)
        future = controller.start_cycle(adaptation, replay, target, protected, cfg)
        active.prefill(torch.randint(36, (1, 3)))
        result = future.result(timeout=60)
        self.assertEqual(result["event"], "cycle")
        self.assertEqual(state_hash(active.model), before)
        manifest = self.store.manifest()
        backbone_hash = manifest["versions"][self.manifest["P1"]]["backbone_hash"]
        train_graph = manifest["data_partitions"]["training"][0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.store.cycle_partitions(manifest, {"target": {"graph_hashes": [train_graph]}})
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.store.record_audit(manifest["revision"], manifest["P1"], [train_graph], {})
        for label in ("P2", "P3"):
            candidate = self.store.load_model(manifest[label], "cpu", manifest)
            self.assertEqual(state_hash(candidate, backbone_only=True), backbone_hash)
            self.assertNotEqual(state_hash(candidate), before)
            training = manifest["versions"][manifest[label]]["training"]
            self.assertEqual(training["steps"], 1)
            self.assertEqual(training["new_examples"] + training["replay_examples"], 2)
