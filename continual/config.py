
CONTINUAL_CONFIG = {
    "seed":                    17,
    "steps":                   20,
    "batch_size":              8,
    "grad_clip":               1.0,
    "target_improvement":      0.02,
    "max_protected_regression": 0.01,
    "P2": {"lr": 1e-4, "replay_fraction": 0.5,  "alignment_weight": 0.5},
    "P3": {"lr": 5e-4, "replay_fraction": 0.25, "alignment_weight": 0.1},
}
