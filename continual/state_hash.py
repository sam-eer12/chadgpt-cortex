
import hashlib
import torch


def state_hash(model, backbone_only=False):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if backbone_only and name.startswith("adapters."):
            continue
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
