"""Sliced decode projections for Muse Spark on SM90 at TP 8 (opt-in).

The pre-expert and post-expert projections (4,096 x 8,192 and 8,192 x 4,096) have the
same input on every rank. Each rank computes only its eighth of the output columns
with the slice variant of the decode projection kernels
(``decode_projection.decode_dense_slice``, which keeps the full product's split of K,
so every column has the bits of the full product), and the slices are gathered with
the existing multicast all-gather (``muse_spark_all_gather.all_gather``) through the
Muse Spark lease on the TP symmetric workspace.

Which (shape, rows) are sliced is agreed ONCE, at construction: every rank publishes
the slice entries its device validated and the intersection is used, so the forward
holds no collective and every rank takes the same branch.
"""

from __future__ import annotations

import logging
from typing import FrozenSet, Optional, Tuple

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import all_gather
from sglang.kernels.ops.gemm import decode_projection
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Measured row ranges of the two shapes (weight rows N, weight columns K).
ROW_LIMITS = {(4096, 8192): (2, 112), (8192, 4096): (9, 96)}

# Agreed (N, K, rows); None until agree_slice_plans() ran on this process.
_AGREED: Optional[FrozenSet[Tuple[int, int, int]]] = None
_USED = set()  # shapes whose first use was logged


def _local_plans(lease) -> list:
    """The (N, K, rows) this rank can slice: validated on its device, inside the limits."""
    if (
        not envs.SGLANG_ENABLE_MUSE_SPARK_DECODE_PROJECTION_KERNEL.get()
        or lease is None
        or not lease.has_multicast
        or lease.world_size != 8
        or not torch.cuda.is_available()
    ):
        return []
    device = torch.cuda.current_device()
    if not decode_projection.decode_projection_supported(device):
        return []
    try:
        if not decode_projection.prebuild_decode_projection():
            return []
    except RuntimeError as error:
        logger.warning("Sliced projections off on this rank: %s", error)
        return []
    plans = []
    for kind, n, k, rows in decode_projection._validated.get(device, ()):
        limits = ROW_LIMITS.get((n, k))
        if (
            kind == "slice"
            and limits is not None
            and limits[0] <= rows <= limits[1]
            and rows * n * 2 <= lease.request.push_slot_bytes
        ):
            plans.append((n, k, rows))
    return sorted(plans)


def agree_slice_plans(group, lease) -> int:
    """Collective, once per process, at model construction: every rank of the TP group
    reaches it (a rank outside the layout votes the empty set). Returns the number of
    agreed plans."""
    global _AGREED
    if _AGREED is None:
        votes = group.all_gather_object(_local_plans(lease))
        agreed = set(map(tuple, votes[0]))
        for vote in votes[1:]:
            agreed &= set(map(tuple, vote))
        _AGREED = frozenset(agreed)
        if group.rank_in_group == 0 and any(votes):
            logger.info(
                "Muse Spark sliced projections: %d (shape, rows) plans agreed by %d ranks",
                len(_AGREED),
                len(votes),
            )
    return len(_AGREED)


def sliced_projection(lease, x: torch.Tensor, weight: torch.Tensor):
    """``x @ weight.T`` from per-rank column slices, or None to decline.

    A decline depends only on the agreed plans and on properties every rank shares
    (shapes, dtypes), so all ranks decline together.
    """
    if not _AGREED or lease is None or x.dim() != 2 or weight.dim() != 2:
        return None
    n, k = weight.shape
    rows = x.shape[0]
    if (
        (n, k, rows) not in _AGREED
        or x.shape[1] != k
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or torch.compiler.is_compiling()
    ):
        return None
    local = decode_projection.decode_dense_slice(
        x.contiguous(), weight, lease.rank, lease.world_size
    )
    if local is None:
        # The peers are about to gather this rank's slice: taking another path here
        # would leave them waiting.
        raise RuntimeError(
            f"Agreed sliced projection ({n}, {k}, rows={rows}) is unavailable on rank {lease.rank}"
        )
    if (n, k) not in _USED and lease.rank == 0:
        _USED.add((n, k))
        logger.info(
            "Muse Spark sliced projection: first use for N=%d K=%d at %d rows",
            n,
            k,
            rows,
        )
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    return all_gather(lease, local, out)
