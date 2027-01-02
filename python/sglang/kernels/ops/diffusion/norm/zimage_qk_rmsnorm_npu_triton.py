# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU Triton fused Q/K ZImageRMSNorm + interleaved RoPE kernel.

Replaces the unfused ``ZImageRMSNorm`` + ``RotaryEmbedding`` path on Ascend NPU
across all 34 Z-Image DiT attention blocks (2 noise refiners + 2 context
refiners + 30 main layers) with a single persistent, token-looped head-tiled
(``BLOCK_H=8``) Triton kernel that:

- Reads strided fused-QKV slices directly (eliminating ``.contiguous()`` copies)
- Matches Z-Image's native BF16 RMSNorm statistics (BF16 squares, mean, ``+ eps``,
  ``rsqrt``, weight multiply) before FP32 interleaved RoPE
- Loads 1D ``cos``/``sin`` vectors once per token tile and broadcasts across
  ``BLOCK_H=8`` heads (zero 2D row-gather scalarization on Ascend NPU)
- Supports both 2D ``[S, D]`` caches (``positions=None``) and 3D flattened
  ``[B*S, D]`` caches with explicit ``int32``/``int64`` ``positions``
- Supports GQA (``q_nheads != k_nheads``) via two zero-branch persistent loops,
  ``int64`` pointer arithmetic, and ``<= 65535`` grid bounds.

Because ATen's BF16 reduction order on Ascend 910B4 can differ by up to 1 ULP on
long sequences, callers gate this path under ``request_allows_lossless()`` and
disable it when ``SGLANG_ENABLE_DETERMINISTIC_INFERENCE`` is set.
"""

from __future__ import annotations

import math

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional on non-NPU hosts
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on non-Triton hosts
    triton = None
    tl = None

_NPU_PLAIN_FORMATS = (0, 2)  # ACL_FORMAT_NCHW (0), ACL_FORMAT_ND (2)
_HEAD_DIM = 128
_HALF_DIM = 64
_BLOCK_H = 8
_MAX_GRID = 65535

_NPU_TRITON_READY = False
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_WARMED_SPECS: set[tuple[int, int, int, torch.dtype | None, tuple[bool, ...]]] = set()


def _has_ascend_triton() -> bool:
    """Return True iff Triton's active driver targets Ascend NPU (positive-only cache)."""
    global _NPU_TRITON_READY
    if _NPU_TRITON_READY:
        return True
    if triton is None or not hasattr(torch, "npu") or not torch.npu.is_available():
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        if target.backend == "npu":
            _NPU_TRITON_READY = True
            return True
    except Exception:
        return False
    return False


def _resolve_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.npu.current_device())


def _get_num_vectorcore(dev_idx: int) -> int:
    cached = _NUM_VECTORCORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        nvc = int(props["num_vectorcore"])
        if nvc > 0:
            _NUM_VECTORCORE_CACHE[dev_idx] = nvc
            return nvc
    except Exception:
        pass
    return 40


def _is_plain_npu_tensor(
    t: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    if type(t) not in (torch.Tensor, torch.nn.Parameter):
        return False
    if t.device.type != "npu":
        return False
    if device is not None and t.device != device:
        return False
    if dtype is not None and t.dtype != dtype:
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if t.is_neg():
        return False
    if torch_npu is None or torch_npu.get_npu_format(t) not in _NPU_PLAIN_FORMATS:
        return False
    return True


def _valid_eps(eps: float) -> bool:
    return (
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0.0
    )


def _valid_qk_view(x: torch.Tensor, head_dim: int) -> bool:
    return (
        x.ndim == 4
        and x.shape[-1] == head_dim
        and x.numel() > 0
        and x.stride(-1) == 1
        and x.stride(-2) == head_dim
        and x.stride(1) >= x.shape[2] * head_dim
        and (x.shape[0] == 1 or x.stride(0) >= 0)
    )


def can_use_zimage_qk_rmsnorm_rope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    head_dim: int,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> bool:
    """Return True if ``zimage_qk_rmsnorm_rope_npu`` supports the operands."""
    if (
        cos_sin_cache is None
        or head_dim != _HEAD_DIM
        or torch.compiler.is_compiling()
        or not _has_ascend_triton()
        or not _valid_eps(eps)
    ):
        return False
    if not (
        _is_plain_npu_tensor(q, dtype=torch.bfloat16)
        and _is_plain_npu_tensor(k, device=q.device, dtype=torch.bfloat16)
        and _is_plain_npu_tensor(q_weight, device=q.device, dtype=torch.bfloat16)
        and _is_plain_npu_tensor(k_weight, device=q.device, dtype=torch.bfloat16)
        and _is_plain_npu_tensor(cos_sin_cache, device=q.device, dtype=torch.float32)
    ):
        return False
    if not (
        _valid_qk_view(q, head_dim)
        and _valid_qk_view(k, head_dim)
        and q.shape[:2] == k.shape[:2]
        and q_weight.shape == (head_dim,)
        and k_weight.shape == (head_dim,)
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape[-1] == head_dim
        and cos_sin_cache.stride(-1) == 1
        and cos_sin_cache.stride(0) >= head_dim
    ):
        return False
    if positions is not None:
        if not (
            _is_plain_npu_tensor(positions, device=q.device)
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and positions.numel() == q.shape[0] * q.shape[1]
            and cos_sin_cache.shape[0] > 0
        ):
            return False
    elif cos_sin_cache.shape[0] < q.shape[1]:
        return False

    dev_idx = _resolve_device_index(q.device)
    q_tiles = (q.shape[2] + _BLOCK_H - 1) // _BLOCK_H
    k_tiles = (k.shape[2] + _BLOCK_H - 1) // _BLOCK_H
    pos_dtype = positions.dtype if positions is not None else None
    align_key = (
        q.data_ptr() % 16 == 0,
        k.data_ptr() % 16 == 0,
        q_weight.data_ptr() % 16 == 0,
        k_weight.data_ptr() % 16 == 0,
        cos_sin_cache.data_ptr() % 16 == 0,
        positions.data_ptr() % 16 == 0 if positions is not None else True,
    )
    spec_key = (dev_idx, q_tiles, k_tiles, pos_dtype, align_key)
    if spec_key not in _WARMED_SPECS:
        with torch.npu.device(dev_idx):
            if torch.npu.is_current_stream_capturing():
                return False
    return True


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "q_batch_stride",
            "q_tok_stride",
            "k_batch_stride",
            "k_tok_stride",
            "cs_row_stride",
            "cs_rows",
            "seq_len",
            "n_toks",
            "q_nheads",
            "k_nheads",
            "eps",
            "num_programs",
        ]
    )
    def _zimage_qk_rmsnorm_rope_npu_kernel(
        q_out_ptr,
        k_out_ptr,
        q_ptr,
        k_ptr,
        q_w_ptr,
        k_w_ptr,
        cs_ptr,
        pos_ptr,
        q_batch_stride,
        q_tok_stride,
        k_batch_stride,
        k_tok_stride,
        cs_row_stride,
        cs_rows,
        seq_len,
        n_toks,
        q_nheads,
        k_nheads,
        eps,
        num_programs,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        Q_HEAD_TILES: tl.constexpr,
        K_HEAD_TILES: tl.constexpr,
        HAS_POSITIONS: tl.constexpr,
    ):
        """Token-looped head-tiled persistent Q/K ZImageRMSNorm + interleaved RoPE.

        Two zero-branch loops (Q then K) split directly on ``tl.load(...).to(fp32)``
        and re-interleave via ``tl.interleave`` to stay free of Ascend
        ``bishengir-compile`` ``expand_shape`` issues while loading 1D ``cos``/``sin``
        vectors once per token tile (zero 2D row-gather).
        """
        pid = tl.program_id(0).to(tl.int64)
        n_progs = num_programs.to(tl.int64)
        qbs = q_batch_stride.to(tl.int64)
        qts = q_tok_stride.to(tl.int64)
        kbs = k_batch_stride.to(tl.int64)
        kts = k_tok_stride.to(tl.int64)
        cs_rs = cs_row_stride.to(tl.int64)
        cs_n = cs_rows.to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        nt64 = n_toks.to(tl.int64)
        qh64 = q_nheads.to(tl.int64)
        kh64 = k_nheads.to(tl.int64)

        offs_d = tl.arange(0, HEAD_DIM)
        half_d = tl.arange(0, HALF_DIM)
        offs_h = tl.arange(0, BLOCK_H)

        qw0 = tl.load(q_w_ptr + half_d * 2).to(tl.float32)
        qw1 = tl.load(q_w_ptr + half_d * 2 + 1).to(tl.float32)
        kw0 = tl.load(k_w_ptr + half_d * 2).to(tl.float32)
        kw1 = tl.load(k_w_ptr + half_d * 2 + 1).to(tl.float32)

        q_work = nt64 * Q_HEAD_TILES
        for work in range(pid, q_work, n_progs):
            tok = work // Q_HEAD_TILES
            ht = work % Q_HEAD_TILES
            b_idx = tok // seq64
            s_idx = tok % seq64
            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < q_nheads

            src_base = (
                b_idx * qbs
                + s_idx * qts
                + h_idx[:, None].to(tl.int64) * HEAD_DIM
                + offs_d[None, :]
            )
            dst_base = (tok * qh64 + h_idx[:, None].to(tl.int64)) * HEAD_DIM + offs_d[
                None, :
            ]

            x_raw = tl.load(q_ptr + src_base, mask=h_mask[:, None], other=0.0)
            x0_f, x1_f = tl.split(
                tl.reshape(x_raw.to(tl.float32), (BLOCK_H, HALF_DIM, 2))
            )
            sq0 = (x0_f * x0_f).to(tl.bfloat16).to(tl.float32)
            sq1 = (x1_f * x1_f).to(tl.bfloat16).to(tl.float32)
            ms = (
                ((tl.sum(sq0, axis=1) + tl.sum(sq1, axis=1)) / HEAD_DIM)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            rstd = (
                tl.rsqrt((ms + eps).to(tl.bfloat16).to(tl.float32))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            y0_f = (
                ((x0_f * rstd[:, None]).to(tl.bfloat16).to(tl.float32) * qw0[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            y1_f = (
                ((x1_f * rstd[:, None]).to(tl.bfloat16).to(tl.float32) * qw1[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )

            if HAS_POSITIONS:
                pos = tl.load(pos_ptr + tok).to(tl.int64)
                pos = tl.where(pos < 0, pos + cs_n, pos)
                in_bounds = (pos >= 0) & (pos < cs_n)
                safe_pos = tl.where(in_bounds, pos, 0)
                cs_off = safe_pos * cs_rs
                # Batched explicit-position NPU fallback casts cos/sin to BF16
                # (rotary_embedding/utils.py:196-197) and rotates in BF16.
                c_b = (
                    tl.load(cs_ptr + cs_off + half_d, mask=in_bounds, other=1.0)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                s_b = (
                    tl.load(
                        cs_ptr + cs_off + HALF_DIM + half_d, mask=in_bounds, other=0.0
                    )
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                o0 = (
                    (y0_f * c_b[None, :]).to(tl.bfloat16).to(tl.float32)
                    - (y1_f * s_b[None, :]).to(tl.bfloat16).to(tl.float32)
                ).to(tl.bfloat16)
                o1 = (
                    (y1_f * c_b[None, :]).to(tl.bfloat16).to(tl.float32)
                    + (y0_f * s_b[None, :]).to(tl.bfloat16).to(tl.float32)
                ).to(tl.bfloat16)
            else:
                cs_off = s_idx * cs_rs
                c = tl.load(cs_ptr + cs_off + half_d).to(tl.float32)
                s = tl.load(cs_ptr + cs_off + HALF_DIM + half_d).to(tl.float32)
                o0 = (y0_f * c[None, :] - y1_f * s[None, :]).to(tl.bfloat16)
                o1 = (y1_f * c[None, :] + y0_f * s[None, :]).to(tl.bfloat16)
            tl.store(q_out_ptr + dst_base, tl.interleave(o0, o1), mask=h_mask[:, None])

        k_work = nt64 * K_HEAD_TILES
        for work in range(pid, k_work, n_progs):
            tok = work // K_HEAD_TILES
            ht = work % K_HEAD_TILES
            b_idx = tok // seq64
            s_idx = tok % seq64
            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < k_nheads

            src_base = (
                b_idx * kbs
                + s_idx * kts
                + h_idx[:, None].to(tl.int64) * HEAD_DIM
                + offs_d[None, :]
            )
            dst_base = (tok * kh64 + h_idx[:, None].to(tl.int64)) * HEAD_DIM + offs_d[
                None, :
            ]

            x_raw = tl.load(k_ptr + src_base, mask=h_mask[:, None], other=0.0)
            x0_f, x1_f = tl.split(
                tl.reshape(x_raw.to(tl.float32), (BLOCK_H, HALF_DIM, 2))
            )
            sq0 = (x0_f * x0_f).to(tl.bfloat16).to(tl.float32)
            sq1 = (x1_f * x1_f).to(tl.bfloat16).to(tl.float32)
            ms = (
                ((tl.sum(sq0, axis=1) + tl.sum(sq1, axis=1)) / HEAD_DIM)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            rstd = (
                tl.rsqrt((ms + eps).to(tl.bfloat16).to(tl.float32))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            y0_f = (
                ((x0_f * rstd[:, None]).to(tl.bfloat16).to(tl.float32) * kw0[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            y1_f = (
                ((x1_f * rstd[:, None]).to(tl.bfloat16).to(tl.float32) * kw1[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )

            if HAS_POSITIONS:
                pos = tl.load(pos_ptr + tok).to(tl.int64)
                pos = tl.where(pos < 0, pos + cs_n, pos)
                in_bounds = (pos >= 0) & (pos < cs_n)
                safe_pos = tl.where(in_bounds, pos, 0)
                cs_off = safe_pos * cs_rs
                c_b = (
                    tl.load(cs_ptr + cs_off + half_d, mask=in_bounds, other=1.0)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                s_b = (
                    tl.load(
                        cs_ptr + cs_off + HALF_DIM + half_d, mask=in_bounds, other=0.0
                    )
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                o0 = (
                    (y0_f * c_b[None, :]).to(tl.bfloat16).to(tl.float32)
                    - (y1_f * s_b[None, :]).to(tl.bfloat16).to(tl.float32)
                ).to(tl.bfloat16)
                o1 = (
                    (y1_f * c_b[None, :]).to(tl.bfloat16).to(tl.float32)
                    + (y0_f * s_b[None, :]).to(tl.bfloat16).to(tl.float32)
                ).to(tl.bfloat16)
            else:
                cs_off = s_idx * cs_rs
                c = tl.load(cs_ptr + cs_off + half_d).to(tl.float32)
                s = tl.load(cs_ptr + cs_off + HALF_DIM + half_d).to(tl.float32)
                o0 = (y0_f * c[None, :] - y1_f * s[None, :]).to(tl.bfloat16)
                o1 = (y1_f * c[None, :] + y0_f * s[None, :]).to(tl.bfloat16)
            tl.store(k_out_ptr + dst_base, tl.interleave(o0, o1), mask=h_mask[:, None])


def zimage_qk_rmsnorm_rope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend NPU ZImageRMSNorm + interleaved RoPE over strided Q/K."""
    head_dim = q.shape[-1] if q.ndim > 0 else -1
    if not can_use_zimage_qk_rmsnorm_rope_npu(
        q, k, q_weight, k_weight, head_dim, cos_sin_cache, positions, eps=eps
    ):
        raise ValueError(
            "zimage_qk_rmsnorm_rope_npu requires Ascend NPU BF16 [B, S, H, 128] "
            "plain-ND Q/K tensors with float32 cos_sin_cache and finite eps > 0."
        )
    batch, seq_len, q_nheads, _ = q.shape
    k_nheads = k.shape[2]
    n_toks = batch * seq_len
    q_tiles = (q_nheads + _BLOCK_H - 1) // _BLOCK_H
    k_tiles = (k_nheads + _BLOCK_H - 1) // _BLOCK_H
    max_work = n_toks * max(q_tiles, k_tiles)

    dev_idx = _resolve_device_index(q.device)
    grid = min(_get_num_vectorcore(dev_idx), max_work, _MAX_GRID)

    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    with torch.npu.device(dev_idx):
        _zimage_qk_rmsnorm_rope_npu_kernel[(grid,)](
            q_out,
            k_out,
            q,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions if positions is not None else q_out,
            q.stride(0) if batch > 1 else 0,
            q.stride(1),
            k.stride(0) if batch > 1 else 0,
            k.stride(1),
            cos_sin_cache.stride(0),
            cos_sin_cache.shape[0],
            seq_len,
            n_toks,
            q_nheads,
            k_nheads,
            float(eps),
            grid,
            HEAD_DIM=_HEAD_DIM,
            HALF_DIM=_HALF_DIM,
            BLOCK_H=_BLOCK_H,
            Q_HEAD_TILES=q_tiles,
            K_HEAD_TILES=k_tiles,
            HAS_POSITIONS=positions is not None,
        )
    pos_dtype = positions.dtype if positions is not None else None
    align_key = (
        q.data_ptr() % 16 == 0,
        k.data_ptr() % 16 == 0,
        q_weight.data_ptr() % 16 == 0,
        k_weight.data_ptr() % 16 == 0,
        cos_sin_cache.data_ptr() % 16 == 0,
        positions.data_ptr() % 16 == 0 if positions is not None else True,
    )
    _WARMED_SPECS.add((dev_idx, q_tiles, k_tiles, pos_dtype, align_key))
    return q_out, k_out


__all__ = [
    "can_use_zimage_qk_rmsnorm_rope_npu",
    "zimage_qk_rmsnorm_rope_npu",
]
