
import os
import csv
import json
import math
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model.build_model import build_model
from dataset.file_hash import file_hash
from training.get_device import get_device
from training.get_lr import get_lr
from training.load_split import load_split
from training.calc_training_loss import calc_training_loss
from training.evaluate import evaluate
from training.save_checkpoint import save_checkpoint


def train(cfg, model_cfg):
    if min(cfg["batch_size"], cfg["grad_accum_steps"], cfg["epochs"], cfg["eval_interval"]) < 1:
        raise ValueError("Batch sizes, epochs and evaluation interval must be positive")
    if cfg["max_steps"] is not None and cfg["max_steps"] < 1:
        raise ValueError("max_steps must be positive")

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = get_device(cfg["device"])
    print(f"Using device: {device}")

    cfg = dict(cfg, data_manifest_hash=file_hash(os.path.join(cfg["data_dir"], "manifest.json")))
    train_ds = load_split(cfg["data_dir"], "train")
    if cfg["overfit"]:
        if len(train_ds) != 128:
            raise ValueError("For the overfit check, generate the 128-example debug dataset")
        val_ds = train_ds
    else:
        val_ds = load_split(cfg["data_dir"], "dev")

    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

    model = build_model(cfg["model"], model_cfg).to(device)
    if cfg.get("init_checkpoint") is not None:
        checkpoint = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=True)
        if cfg["model"] == "M8" and checkpoint["train_cfg"]["model"] != "M8":
            parent = build_model(checkpoint["train_cfg"]["model"], checkpoint["model_cfg"])
            parent.load_state_dict(checkpoint["model"])
            model.load_parent_weights(parent)
        else:
            model.load_state_dict(checkpoint["model"])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model {cfg['model']} | Total parameters: {total_params:,}")

    decay_params    = [p for p in model.parameters() if p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay_params,    "weight_decay": cfg["weight_decay"]},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=cfg["lr"], betas=cfg["betas"])

    steps_per_epoch = math.ceil(len(train_loader) / cfg["grad_accum_steps"])
    max_steps = steps_per_epoch * cfg["epochs"]
    if cfg["max_steps"] is not None:
        max_steps = min(max_steps, cfg["max_steps"])

    run_id = os.path.basename(os.path.normpath(cfg["run_dir"]))
    os.makedirs(cfg["run_dir"], exist_ok=True)
    if os.listdir(cfg["run_dir"]):
        raise ValueError(f"Run directory must be empty: {cfg['run_dir']}")

    # save the resolved config and data hash so that we can identify the exact run later
    manifest = {
        "run_id": run_id,
        "train_cfg": cfg,
        "model_cfg": model_cfg,
        "parameters": total_params,
        "device": str(device),
        "torch_version": torch.__version__,
        "precision": "float32",
        "data_manifest_hash": cfg["data_manifest_hash"],
        "eval_split": "train" if cfg["overfit"] else "dev",
        "max_steps": max_steps,
    }
    with open(os.path.join(cfg["run_dir"], "config.json"), "w") as f:
        json.dump(manifest, f, indent=4)

    step, tokens_seen = 0, 0
    t0 = time.time()
    best_accuracy, best_loss = -1.0, float("inf")
    stop = False

    with open(os.path.join(cfg["run_dir"], "train.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", "step", "tokens", "seconds", "train_loss", "val_loss",
                         "val_accuracy", "gradient_norm", "lr"])

        for epoch in range(cfg["epochs"]):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_loss, examples = 0.0, 0

            for i, batch in enumerate(train_loader):
                loss, batch_examples, tokens = calc_training_loss(model, batch, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss before step {step + 1}")
                loss.backward()
                accum_loss += loss.item()
                examples += batch_examples
                tokens_seen += tokens

                # sum the loss for the micro batches and divide the gradients by the actual number of examples
                # this also handles the last smaller batch of an epoch
                if (i + 1) % cfg["grad_accum_steps"] != 0 and i + 1 != len(train_loader):
                    continue

                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.div_(examples)

                lr = get_lr(step, cfg, max_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                train_loss = accum_loss / examples
                accum_loss, examples = 0.0, 0
                val_loss, val_accuracy = None, None

                if step % cfg["eval_interval"] == 0 or step == max_steps:
                    val_loss, val_accuracy, by_hop = evaluate(model, val_loader, device)
                    print(f"  [EVAL @ step {step}] loss {val_loss:.4f} | accuracy {val_accuracy:.2%} | {by_hop}")

                    if val_accuracy > best_accuracy or (val_accuracy == best_accuracy and val_loss < best_loss):
                        best_accuracy, best_loss = val_accuracy, val_loss
                        save_checkpoint(os.path.join(cfg["run_dir"], "best.pt"), model, optimizer,
                                        cfg, model_cfg, step, val_loss, val_accuracy)

                    save_checkpoint(os.path.join(cfg["run_dir"], "latest.pt"), model, optimizer,
                                    cfg, model_cfg, step, val_loss, val_accuracy)

                    if cfg["overfit"] and val_accuracy >= 0.99:
                        stop = True

                writer.writerow([run_id, step, tokens_seen, time.time() - t0, train_loss, val_loss,
                                 val_accuracy, grad_norm.item(), lr])
                f.flush()
                print(f"epoch {epoch+1:>2} | step {step:>5} | loss {train_loss:.4f} | "
                      f"grad {grad_norm.item():.4f} | lr {lr:.2e}", flush=True)

                if step >= max_steps or stop:
                    break

            if step >= max_steps or stop:
                break

    print(f"Done. Best {'training' if cfg['overfit'] else 'development'} accuracy: {best_accuracy:.2%}")
    return best_accuracy
