"""DSA sparse MLA prefill over a BF16 KV pool on gfx942 (MI300X, MI325X), in FlyDSL:
the contract of ``triton_sparse_mla_fwd`` for up to 16 heads and rows of 512 latent and
64 rope columns.

A row is served by one wave that walks its whole top-k, so its output does not depend on
the batch. The products are the ones of the Triton kernel in another order; the outputs
differ by rounding.
"""

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

__all__ = ["sparse_mla_prefill_gfx942", "supports_sparse_mla_prefill_gfx942"]

HEADS = 16  # at most: the rows of an MFMA
LATENT = 512
ROPE = 64
TILE = 16  # keys a step: the top-k is a multiple of it
# Below this many rows most of the GPU would idle, and the split-K Triton kernel is as
# fast. Measured on MI300X at top-2048: 0.8x at 64 rows, 1.2x at 128, 2.0x at 256.
MIN_ROWS = 256
MIN_ROWS_TWO_BANKS = 128

_launchers: dict = {}


# The launcher of this device, compiled once a process; None when it cannot be had.
def _launcher(device: torch.device, two_banks: bool = False) -> Optional[Any]:
    if (device, two_banks) not in _launchers:
        launcher = None
        try:
            import flydsl.compiler as flyc

            from .kernel import build

            # flyc.compile also runs the launch: of zero rows, it reads no address.
            stream = torch.cuda.current_stream(device)
            launcher = flyc.compile(build(two_banks), *[0] * 17, 1, 1, 0.0, 1, stream)
        except ImportError as e:
            logger.info("sparse_mla_prefill_gfx942 is not used: no FlyDSL (%s)", e)
        except Exception:  # whatever the compiler raises: Triton keeps serving
            logger.warning(
                "sparse_mla_prefill_gfx942 did not build: sparse MLA prefill stays on "
                "Triton",
                exc_info=True,
            )
        _launchers[device, two_banks] = launcher
    return _launchers[device, two_banks]


def supports_sparse_mla_prefill_gfx942(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    d_v: int,
    two_banks: bool = False,
) -> bool:
    from sglang.kernels.arch import current_arch

    min_rows = MIN_ROWS_TWO_BANKS if two_banks else MIN_ROWS
    hip = current_arch().hip
    return (
        hip is not None
        and hip.gcn_arch == "gfx942"
        and q_nope.shape[0] >= min_rows
        and q_nope.shape[1] <= HEADS
        and d_v == q_nope.shape[-1] == LATENT
        and q_rope.shape[-1] == ROPE
        and kv.shape[1:] == (1, LATENT + ROPE)
        and q_nope.dtype == q_rope.dtype == kv.dtype == torch.bfloat16
        and q_nope.stride(-1) == q_rope.stride(-1) == kv.stride(-1) == 1
        # 16-byte loads
        and all(
            t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:-1])
            for t in (q_nope, q_rope, kv)
        )
        and indices.shape[-1] % TILE == 0
        and _launcher(q_nope.device, two_banks) is not None
    )


def sparse_mla_prefill_gfx942(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    max_topk_length: Optional[int] = None,
    *,
    kv_b: Optional[torch.Tensor] = None,
    indices_b: Optional[torch.Tensor] = None,
    valid_rows: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """q_nope [T, H, 512] / q_rope [T, H, 64] BF16, kv [N, 1, 576] BF16, indices
    [T, 1, topk] or [T, topk] int32 (-1 = no key). No row has a key at or past
    max_topk_length, a host value. Returns [1, T, H, 512] BF16.

    kv_b and indices_b add a second bank of keys, with the row stride of the first, to the
    same softmax; with them, rows where valid_rows (bool [T]) is False come back zero.

    The caller has checked supports_sparse_mla_prefill_gfx942 for each bank."""
    rows, heads = q_nope.shape[:2]
    idx = indices.squeeze(1) if indices.dim() == 3 else indices
    idx = idx.to(torch.int32).contiguous()
    keys = idx.shape[1]
    if max_topk_length is not None:
        keys = min(keys, max(max_topk_length, 1))
    out = torch.empty(
        (1, rows, heads, LATENT), dtype=torch.bfloat16, device=q_nope.device
    )
    tiles_a = tiles = -(-keys // TILE)
    kv_b_ptr = idx_b_ptr = idx_b_stride = valid_ptr = 0
    two_banks = kv_b is not None
    if two_banks:
        assert kv_b.stride(0) == kv.stride(0)
        idx_b = indices_b.squeeze(1) if indices_b.dim() == 3 else indices_b
        idx_b = idx_b.to(torch.int32).contiguous()
        kv_b_ptr, idx_b_ptr = kv_b.data_ptr(), idx_b.data_ptr()
        idx_b_stride = 4 * idx_b.stride(0)
        tiles += idx_b.shape[1] // TILE
        if valid_rows is None:
            valid_rows = torch.ones(rows, dtype=torch.bool, device=q_nope.device)
        valid = valid_rows.reshape(-1).to(torch.bool).contiguous()
        valid_ptr = valid.data_ptr()
    from .kernel import WAVES

    _launcher(q_nope.device, two_banks)(
        *(t.data_ptr() for t in (q_nope, q_rope, kv, idx)),
        *(kv_b_ptr, idx_b_ptr, valid_ptr, out.data_ptr()),
        *(2 * s for s in (*q_nope.stride()[:2], *q_rope.stride()[:2], kv.stride(0))),
        4 * idx.stride(0),
        idx_b_stride,
        rows,
        heads,
        tiles_a,
        tiles,
        float(sm_scale),
        -(-rows // WAVES),
        torch.cuda.current_stream(q_nope.device),
    )
    return out
