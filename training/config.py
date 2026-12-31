
TRAIN_CONFIG = {
    "model":            "M4",
    "data_dir":         "data/graphs",
    "run_dir":          "runs/m4_seed17",
    "seed":             17,

    "lr":               3e-4,
    "weight_decay":     0.1,
    "betas":            (0.9, 0.95),
    "grad_clip":        1.0,
    "warmup_ratio":     0.05,
    "min_lr_ratio":     0.1,

    "batch_size":       16,
    "grad_accum_steps": 8,          # effective batch size = 128 graph problems
    "epochs":           10,
    "max_steps":        None,
    "eval_interval":    100,
    "overfit":          False,
    "device":           "auto",
    "init_checkpoint":  None,
}
