"""Skip the checkpoint tensors of routed experts that another rank stores.

With expert parallelism each rank keeps only its own routed experts, yet the
safetensors iterators read every tensor of every shard on every rank and leave
the MoE layers to drop the experts they do not store. For a large MoE with
several ranks per host that turns into one full checkpoint read per rank.
"""

import logging
import re
from typing import Dict, FrozenSet, Optional, Set, Tuple

from torch import nn

logger = logging.getLogger(__name__)

# Layer and expert ids of a per-expert checkpoint tensor, e.g.
# `model.layers.3.mlp.experts.17.gate_proj.weight`.
_CHECKPOINT_EXPERT = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:[^.]+\.)*?experts\.(\d+)\.")
_MODULE_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class LocalExpertFilter:
    """Accepts a checkpoint tensor name unless it is a routed-expert tensor of
    an expert that no MoE layer of this rank stores."""

    def __init__(self, stored: Dict[int, FrozenSet[int]]):
        self._stored = stored
        self._named_layers: Set[int] = set()
        self._seen: Set[Tuple[int, int]] = set()

    def __call__(self, name: str) -> bool:
        match = _CHECKPOINT_EXPERT.search(name)
        if match is None:
            return True
        layer, expert = int(match.group(1)), int(match.group(2))
        experts = self._stored.get(layer)
        if experts is None:
            return True
        self._named_layers.add(layer)
        if expert not in experts:
            return False
        self._seen.add((layer, expert))
        return True

    def check_complete(self) -> None:
        """Raise if a layer named its experts per expert but some expert this
        rank stores never appeared: its checkpoint layer numbering does not
        match the model's, so a skipped tensor may have been needed."""
        missing = sorted(
            (layer, expert)
            for layer in self._named_layers
            for expert in self._stored[layer]
            if (layer, expert) not in self._seen
        )
        if missing:
            raise RuntimeError(
                f"Routed experts this rank stores never appeared in the checkpoint "
                f"(layer, expert): {missing[:8]}. Load them all with "
                f"--model-loader-extra-config '{{\"load_only_local_experts\": false}}'."
            )


def local_expert_filter(model: nn.Module) -> Optional[LocalExpertFilter]:
    """A filter for the model's MoE layers that report the experts they store,
    or None if no layer does."""
    stored: Dict[int, FrozenSet[int]] = {}
    load_all: Set[int] = set()
    for name, module in model.named_modules():
        stored_ids = getattr(module, "stored_checkpoint_expert_ids", None)
        match = _MODULE_LAYER.search(name + ".")
        if stored_ids is None or match is None:
            continue
        layer = int(match.group(1))
        ids = stored_ids()
        if ids is None:
            load_all.add(layer)
        else:
            stored[layer] = stored.get(layer, frozenset()) | ids
    for layer in load_all:
        stored.pop(layer, None)
    if not stored:
        return None
    logger.info(
        "Reading only the routed experts this rank stores in %d MoE layers.",
        len(stored),
    )
    return LocalExpertFilter(stored)
