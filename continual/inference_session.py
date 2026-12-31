
import torch


'''
a request keeps a reference to the pinned P1 model instead of looking up P1 again on every token
therefore a promotion or rollback cannot change its weights or its exact KV cache halfway through generation
'''

class InferenceSession:
    def __init__(self, model, version):
        self.model = model
        self.version = version
        self.cache = None
        self.position = 0

    @torch.no_grad()
    def prefill(self, tokens, prompt_positions=None):
        if self.model is None:
            raise ValueError("Inference session is closed")
        device = next(self.model.parameters()).device
        tokens = tokens.to(device)
        if prompt_positions is not None:
            prompt_positions = prompt_positions.to(device)
        logits, cache = self.model(tokens, prompt_positions=prompt_positions)
        self.cache = cache
        self.position = tokens.shape[1]
        return logits

    @torch.no_grad()
    def append(self, tokens):
        if self.model is None or self.cache is None:
            raise ValueError("Prefill the request before appending tokens")
        tokens = tokens.to(next(self.model.parameters()).device)
        logits, cache = self.model(tokens, past_key_values=self.cache, start_pos=self.position)
        self.cache = cache
        self.position += tokens.shape[1]
        return logits

    def close(self):
        self.cache = None
        self.position = 0
        self.model = None
