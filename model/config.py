
GPT_CONFIG = {
    "vocab_size":     36,
    "context_length": 80,
    "emb_dim":        192,
    "n_heads":        6,
    "n_kv_heads":     2,
    "n_layers":       4,
    "drop_rate":      0.0,
    "qkv_bias":       False,
}


'''
K is the number of different transformer blocks inside one ring
M is the number of rings connected by the spine
R is the number of concentric stacks of rings
T is the number of times we pass through the same blocks inside a ring

number of worker blocks = K * M * R
number of times the worker blocks are executed = K * M * R * T
the spine and radial connections have their own weights which are counted separately
'''

CORTEX_CONFIG = {
    **GPT_CONFIG,
    "K":      2,
    "M":      2,
    "R":      1,
    "T":      2,
    "spine":  "attention",
    "radial": True,
}

MODEL_CONFIGS = {
    "M0": dict(GPT_CONFIG),
    "M1": dict(CORTEX_CONFIG, K=4, M=1, R=1),
    "M2": dict(GPT_CONFIG, n_experts=4, expert_top_k=2),
    "M3": dict(CORTEX_CONFIG, independent=True, spine="identity", radial=False),
    "M4": dict(CORTEX_CONFIG),
    "M5": dict(CORTEX_CONFIG, M=3, R=2),
    "M6": dict(CORTEX_CONFIG, M=3, R=2, B=4, global_rounds=2),
    "M7": dict(CORTEX_CONFIG, M=3, R=2, T=8, B=0, global_rounds=1,
               depth_options=(1, 2, 4, 8), route_inner=False, cost_weight=0.02),
    "M8": dict(CORTEX_CONFIG, M=3, R=2, T=8, B=4, global_rounds=2,
               depth_options=(1, 2, 4, 8), route_inner=True, cost_weight=0.02,
               adapter_dim=16),
}
