
from model.gpt_model import GPTModel
from model.cortex_model import CortexModel
from model.moe_transformer_block import MoETransformerBlock
from model.workspace_cortex_model import WorkspaceCortexModel
from model.adaptive_cortex_model import AdaptiveCortexModel
from model.m8_model import M8Model


def build_model(model_id, cfg):
    if model_id == "M0":
        return GPTModel(cfg)
    if model_id == "M2":
        return GPTModel(cfg, block_class=MoETransformerBlock)
    if model_id in ("M1", "M3", "M4", "M5"):
        return CortexModel(cfg)
    if model_id == "M6":
        return WorkspaceCortexModel(cfg)
    if model_id == "M7":
        return AdaptiveCortexModel(cfg)
    if model_id == "M8":
        return M8Model(cfg)
    raise ValueError(f"Unknown model: {model_id}")
