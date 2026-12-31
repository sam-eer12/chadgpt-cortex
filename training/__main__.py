
import argparse
import torch
from model.config import MODEL_CONFIGS
from training.config import TRAIN_CONFIG
from training.train import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CONFIGS, default=TRAIN_CONFIG["model"])
    parser.add_argument("--data-dir", default=TRAIN_CONFIG["data_dir"])
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--seed", type=int, default=TRAIN_CONFIG["seed"])
    parser.add_argument("--batch-size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--grad-accum-steps", type=int, default=TRAIN_CONFIG["grad_accum_steps"])
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=TRAIN_CONFIG["eval_interval"])
    parser.add_argument("--device", default=TRAIN_CONFIG["device"])
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--m8-parent", action="store_true", help="Train M7 with the M8 workspace and routing config")
    args = parser.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if args.m8_parent and args.model != "M7":
        parser.error("--m8-parent requires --model M7")
    cfg = dict(TRAIN_CONFIG, **{k: v for k, v in vars(args).items() if k not in ("threads", "m8_parent")})
    cfg["run_dir"] = args.run_dir or f"runs/{args.model.lower()}_seed{args.seed}"
    model_cfg = MODEL_CONFIGS["M8"] if args.m8_parent else MODEL_CONFIGS[args.model]
    train(cfg, model_cfg)
