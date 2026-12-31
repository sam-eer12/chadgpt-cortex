
import os
import csv
import json
import argparse
from collections import Counter
import torch
from torch.utils.data import DataLoader

from model.build_model import build_model
from dataset.config import DATA_CONFIG
from dataset.file_hash import file_hash
from training.get_device import get_device
from training.load_split import load_split
from training.evaluate import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split", choices=DATA_CONFIG, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = get_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["train_cfg"]

    # evaluate the checkpoint on the same frozen dataset revision used during training
    manifest_hash = file_hash(os.path.join(args.data_dir, "manifest.json"))
    if manifest_hash != cfg["data_manifest_hash"]:
        raise ValueError("Data manifest does not match the trained checkpoint")

    model = build_model(cfg["model"], ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model"])
    dataset = load_split(args.data_dir, args.split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    os.makedirs(args.output_dir, exist_ok=True)
    if os.listdir(args.output_dir):
        raise ValueError(f"Evaluation directory must be empty: {args.output_dir}")

    predictions_path = os.path.join(args.output_dir, "predictions.csv")
    loss, accuracy, by_hop = evaluate(model, loader, device, predictions_path)

    results = {
        "model": cfg["model"],
        "seed": cfg["seed"],
        "step": ckpt["step"],
        "checkpoint_hash": file_hash(args.checkpoint),
        "data_manifest_hash": manifest_hash,
        "split": args.split,
        "examples": len(dataset),
        "loss": loss,
        "macro_accuracy": accuracy,
        "accuracy_by_hop": by_hop,
    }
    with open(predictions_path, newline="") as f:
        routes = [row for row in csv.DictReader(f) if row["plan_id"] != ""]
    if routes:
        results["plan_counts"] = dict(Counter(row["plan_id"] for row in routes))
        results["mean_revolutions"] = sum(int(row["revolutions"]) for row in routes) / len(routes)
        results["mean_worker_executions"] = sum(int(row["worker_executions"]) for row in routes) / len(routes)
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"{args.split} | loss {loss:.4f} | accuracy {accuracy:.2%}")
    for hop, score in by_hop.items():
        print(f"  {hop} hops: {score:.2%}")
