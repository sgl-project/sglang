"""Checkpoint naming contract for Unlimited-OCR fused experts."""

import re
from typing import Optional, Tuple


def resolve_expert_weight(name: str) -> Optional[Tuple[str, int, str]]:
    """Map a checkpoint projection to FusedMoE storage; shared experts bypass it."""
    match = re.fullmatch(
        r"(.*\.mlp\.)experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight", name
    )
    if match is None:
        return None
    prefix, expert, projection = match.groups()
    target, shard = {
        "gate_proj": ("w13_weight", "w1"),
        "up_proj": ("w13_weight", "w3"),
        "down_proj": ("w2_weight", "w2"),
    }[projection]
    return f"{prefix}experts.{target}", int(expert), shard


def load_unlimited_ocr_expert_weight(params_dict, name, loaded_weight):
    """Load via FusedMoE's TP/EP loader; None keeps the legacy loader."""
    mapping = resolve_expert_weight(name)
    if mapping is None:
        return None
    target, expert_id, shard_id = mapping
    if target not in params_dict:
        return None
    param = params_dict[target]
    param.weight_loader(
        param, loaded_weight, target, shard_id=shard_id, expert_id=expert_id
    )
    return target
