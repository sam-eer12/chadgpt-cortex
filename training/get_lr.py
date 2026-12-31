
import math


def get_lr(step, cfg, max_steps):
    warmup = max(1, int(max_steps * cfg["warmup_ratio"]))
    lr = cfg["lr"]
    min_lr = lr * cfg["min_lr_ratio"]

    if step < warmup:
        return lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup - 1))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))
