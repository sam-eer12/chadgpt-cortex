
import argparse
import hashlib
import json
import os
import torch
from torch.utils.data import DataLoader

from model.build_model import build_model
from model.config import MODEL_CONFIGS
from continual.config import CONTINUAL_CONFIG
from continual.version_store import VersionStore
from continual.continual_controller import ContinualController
from continual.verified_graph_dataset import VerifiedGraphDataset
from training.get_device import get_device
from training.load_split import load_split
from training.evaluate import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--store-dir", default="runs/continual_m8")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=None)
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init")
    init.add_argument("--checkpoint", required=True)
    cycle = commands.add_parser("cycle")
    cycle.add_argument("--adapt-data-dir", required=True)
    cycle.add_argument("--anchor-data-dir", action="append", required=True)
    cycle.add_argument("--replay-data-dir", default=None)
    cycle.add_argument("--no-replay", action="store_true")
    cycle.add_argument("--steps", type=int, default=CONTINUAL_CONFIG["steps"])
    cycle.add_argument("--batch-size", type=int, default=CONTINUAL_CONFIG["batch_size"])
    cycle.add_argument("--seed", type=int, default=CONTINUAL_CONFIG["seed"])
    cycle.add_argument("--target-improvement", type=float, default=CONTINUAL_CONFIG["target_improvement"])
    cycle.add_argument("--max-protected-regression", type=float, default=CONTINUAL_CONFIG["max_protected_regression"])
    commands.add_parser("status")
    commands.add_parser("rollback")
    audit = commands.add_parser("audit")
    audit.add_argument("--data-dir", required=True)
    audit.add_argument("--split", choices=("test", "longer", "stress"), required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = get_device(args.device)
    store = VersionStore(args.store_dir)

    if args.command == "init":
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        parent_id = checkpoint["train_cfg"]["model"]
        model_cfg = dict(checkpoint["model_cfg"])
        if parent_id == "M7":
            parent = build_model("M7", model_cfg)
            parent.load_state_dict(checkpoint["model"])
            model_cfg.setdefault("adapter_dim", MODEL_CONFIGS["M8"]["adapter_dim"])
            model = build_model("M8", model_cfg)
            model.load_parent_weights(parent)
        elif parent_id == "M8":
            model = build_model("M8", model_cfg)
            model.load_state_dict(checkpoint["model"])
        else:
            raise ValueError("Initialize continual learning from an M7 parent or M8 checkpoint")
        manifest = store.initialize(model, model_cfg)
        print(f"Initialized P0 and P1: {manifest['P1']}")
    elif args.command == "status":
        manifest = store.manifest()
        print(json.dumps({key: manifest[key] for key in ("revision", "P0", "P1", "P2", "P3")}, indent=4))
    elif args.command == "audit":
        manifest = store.manifest()
        model = store.load_model(manifest["P1"], device, manifest)
        dataset = load_split(args.data_dir, args.split)
        verified = VerifiedGraphDataset(dataset)
        if len(verified) != len(dataset) or not len(verified):
            raise ValueError("Audit dataset contains invalid or duplicate records")
        graphs = {hashlib.sha256(bytes(graph)).hexdigest() for graph in verified.graphs}
        partitions = store.cycle_partitions(manifest, {})
        if graphs.intersection(partitions["training"]) or graphs.intersection(partitions["promotion"]):
            raise ValueError("Audit graphs overlap with previous training or promotion data")
        os.makedirs(args.output_dir, exist_ok=True)
        if os.listdir(args.output_dir):
            raise ValueError("Audit directory must be empty")
        loss, accuracy, by_hop = evaluate(model, DataLoader(verified, batch_size=args.batch_size), device,
                                          os.path.join(args.output_dir, "predictions.csv"))
        results = {"version": manifest["P1"], "split": args.split, "loss": loss,
                   "macro_accuracy": accuracy, "accuracy_by_hop": by_hop}
        store.record_audit(manifest["revision"], manifest["P1"], graphs, results)
        with open(os.path.join(args.output_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=4)
        print(json.dumps(results, indent=4))
    else:
        controller = ContinualController(args.store_dir, device)
        try:
            if args.command == "rollback":
                print(f"Active version restored to {controller.rollback()}")
            else:
                cfg = dict(CONTINUAL_CONFIG, steps=args.steps, batch_size=args.batch_size, seed=args.seed,
                           target_improvement=args.target_improvement, max_protected_regression=args.max_protected_regression)
                adaptation = load_split(args.adapt_data_dir, "train")
                target = load_split(args.adapt_data_dir, "dev")
                protected = {f"anchor_{i}": load_split(path, "dev") for i, path in enumerate(args.anchor_data_dir)}
                replay_dir = args.replay_data_dir or args.anchor_data_dir[0]
                replay = None if args.no_replay else load_split(replay_dir, "train")
                result = controller.start_cycle(adaptation, replay, target, protected, cfg).result()
                print(json.dumps(result, indent=4))
        finally:
            controller.close()
