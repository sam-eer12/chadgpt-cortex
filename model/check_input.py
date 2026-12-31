def check_input(in_idx, start_pos, context_length, past_key_values):
    if in_idx.ndim != 2 or in_idx.shape[1] == 0 or start_pos < 0:
        raise ValueError("Expected a non-empty (batch, tokens) input and start_pos >= 0")
    if start_pos + in_idx.shape[1] > context_length:
        raise ValueError("Input exceeds context_length")
    if start_pos > 0 and past_key_values is None:
        raise ValueError("Missing KV cache")
