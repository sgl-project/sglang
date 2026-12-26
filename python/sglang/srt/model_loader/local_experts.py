"""Find the checkpoint tensors of routed experts that other ranks store.

With expert parallelism each rank stores only its own routed experts, yet every
rank's loader goes through every tensor of every shard and leaves the MoE layers
to drop the experts they do not store. The safetensors iterators hand the
tensors selected here over unread, as views of the mapped file. A wrong guess
costs only speed: a weight loader that uses such a view reads its bytes then.
That assumes weight loaders copy or drop the tensors they get: a view kept
alive keeps its whole shard mapped.
"""

import logging
import re
from typing import Dict, FrozenSet, Optional, Set

from torch import nn

logger = logging.getLogger(__name__)

# Layer and expert ids of a per-expert checkpoint tensor, e.g.
# `model.layers.3.mlp.experts.17.gate_proj.weight`.
_CHECKPOINT_EXPERT = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:[^.]+\.)*?experts\.(\d+)\.")
_MODULE_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class OtherRankExperts:
    """Selects a checkpoint tensor name if it is a routed-expert tensor of an
    expert that no MoE layer of this rank stores."""

    def __init__(self, stored: Dict[int, FrozenSet[int]]):
        self._stored = stored
        self._logged = False

    def __call__(self, name: str) -> bool:
        match = _CHECKPOINT_EXPERT.search(name)
        if match is None:
            return False
        experts = self._stored.get(int(match.group(1)))
        if experts is None or int(match.group(2)) in experts:
            return False
        # Logged on the first selected tensor: a checkpoint that stores all
        # experts of a layer as one tensor has nothing to leave unread.
        if not self._logged:
            self._logged = True
            logger.info(
                "Leaving the routed experts other ranks store unread in %d MoE layers.",
                len(self._stored),
            )
        return True


def other_rank_experts(model: nn.Module) -> Optional[OtherRankExperts]:
    """Built from the model's MoE layers, or None if no layer leaves any
    expert to another rank."""
    # The MoE layer module imports this package's weight_utils.
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    stored: Dict[int, FrozenSet[int]] = {}
    read_all: Set[int] = set()
    for name, module in model.named_modules():
        if not isinstance(module, FusedMoE):
            continue
        # The checkpoint names carry the same `layers.N` as the module names;
        # `layer_id` need not equal it, so it is only the fallback.
        match = _MODULE_LAYER.search(name + ".")
        layer = int(match.group(1)) if match else getattr(module, "layer_id", None)
        if not isinstance(layer, int):
            continue
        ids = module.stored_checkpoint_expert_ids()
        if ids is None:
            read_all.add(layer)
        else:
            stored[layer] = stored.get(layer, frozenset()) | ids
    for layer in read_all:
        stored.pop(layer, None)
    return OtherRankExperts(stored) if stored else None
