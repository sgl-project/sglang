"""Skip nonlocal K3 experts before materializing safetensors storage views."""

import logging
import re

from safetensors import safe_open

logger = logging.getLogger(__name__)
_EXPERT = re.compile(r"(?:^|\.)layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.")


def local_expert_filter(count, size, rank, mapping):
    """Use the exact static physical-to-logical layout of this EP rank."""
    if size <= 0 or count <= 0 or count % size or not 0 <= rank < size:
        raise ValueError(f"Invalid expert layout: {count=} {size=} {rank=}")
    width = count // size
    start = rank * width
    end = start + width
    local = range(start, end)
    by_layer = []
    if mapping is not None:
        if mapping.ndim != 2 or mapping.shape[1] != count:
            raise ValueError("Expected a static EP layout with no redundant experts")
        by_layer = [set(row) for row in mapping[:, start:end].tolist()]

    def keep(key):
        match = _EXPERT.search(key)
        if match is None:
            return True
        layer, expert = map(int, match.groups())
        if expert >= count:
            raise ValueError(f"Out-of-range K3 expert: {key}")
        return expert in (by_layer[layer] if layer < len(by_layer) else local)

    return keep


def paged_k3_weights(files, count, *, drop_cache_after_load=False):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.model_loader.weight_utils import _drop_file_cache_after_load
    from sglang.srt.runtime_context import get_parallel

    meta = get_global_expert_location_metadata()
    mapping = None if meta is None else meta.physical_to_logical_map_cpu
    rank = get_parallel().moe_ep_rank
    keep = local_expert_filter(count, get_parallel().moe_ep_size, rank, mapping)
    loaded = skipped = 0
    for i, path in enumerate(files, 1):
        rank_read_experts = False
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in sorted(handle.keys()):
                if keep(key):
                    rank_read_experts |= bool(_EXPERT.search(key))
                    loaded += 1
                    yield key, handle.get_tensor(key)
                else:
                    skipped += 1
        if drop_cache_after_load and rank_read_experts:
            _drop_file_cache_after_load(path)
        if rank == 0 and (i <= 3 or i % 10 == 0 or i == len(files)):
            logger.info(
                "K3 EP load %d/%d kept=%d skipped=%d", i, len(files), loaded, skipped
            )
