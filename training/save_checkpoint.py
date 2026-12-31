
import os
import torch


def save_checkpoint(path, model, optimizer, cfg, model_cfg, step, val_loss, val_accuracy):
    ckpt = {
        "step":         step,
        "model":        model.state_dict(),
        "optimizer":    optimizer.state_dict(),
        "train_cfg":    cfg,
        "model_cfg":    model_cfg,
        "val_loss":     val_loss,
        "val_accuracy": val_accuracy,
    }
    torch.save(ckpt, path + ".tmp")
    os.replace(path + ".tmp", path)
