
N_NODES = 32
PAD_TOKEN = 32
START_TOKEN = 33
STEP_TOKEN = 34
ANSWER_TOKEN = 35
CONTEXT_LENGTH = N_NODES * 2 + 2 + 12 + 1

DATA_CONFIG = {
    "train":       (100_000, 1, 4),
    "dev":         (5_000,   1, 4),
    "test":        (5_000,   1, 4),
    "longer":      (10_000,  5, 8),
    "stress":      (5_000,   9, 12),
}

DEBUG_CONFIG = {
    "train":       (128, 1, 4),
    "dev":         (64,  1, 4),
    "test":        (64,  1, 4),
    "longer":      (64,  5, 8),
    "stress":      (64,  9, 12),
}
