# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import msgspec
import torch
from torch import nn
from torch.utils.weak import WeakTensorKeyDictionary

try:
    from sglang.kernels.ops.diffusion.gemm import (
        magi2_tma_swiglu7_triton as _sm120_tma_swiglu7,
    )
except ImportError:
    _sm120_tma_swiglu7 = None

from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    SpShard,
    build_shard_plan,
)
from sglang.multimodal_gen.runtime.managers.forward_context import request_allows
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_triton_ops import (
    fused_swiglu7_interleaved,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

# Coordinate columns are (t, h, w, T, H, W, ref_T, ref_H, ref_W).
MAGI2_COORD_COLUMNS = 9
MAGI2_COORD_AXES = 3

MAGI2_MODALITY_VIDEO = 0
MAGI2_MODALITY_AUDIO = 1
MAGI2_MODALITY_TEXT = 2


class Magi2SegmentLayout(msgspec.Struct, frozen=True):
    total_tokens: int
    video_index: torch.Tensor
    audio_index: torch.Tensor
    text_index: torch.Tensor
    modality_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    video_latent_thw: tuple[int, int, int]

    ref_special_index: torch.Tensor = msgspec.field(
        default_factory=lambda: torch.empty(0, dtype=torch.long)
    )
    ref_patch_index: torch.Tensor = msgspec.field(
        default_factory=lambda: torch.empty(0, dtype=torch.long)
    )


def freq_bands(num_bands: int, temperature: float = 10000.0) -> torch.Tensor:
    exp = torch.arange(num_bands, dtype=torch.float32) / num_bands
    return 1.0 / (temperature**exp)


class Magi2FourierRope(nn.Module):
    """16 bands give a 96-channel rotary span; the trailing 32 of a 128-wide head stay unrotated, intentionally."""

    def __init__(self, num_bands: int) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.bands = nn.Parameter(freq_bands(num_bands))
        self._cache = WeakTensorKeyDictionary()

    def clear_cache(self) -> None:
        """Drop the memoized projections.

        The loader and the weight updater write with ``param.data.copy_``, which
        neither moves the storage nor bumps the version the cache key watches, so
        a reload is invisible to the fingerprint and has to be pushed through here.
        """
        self._cache.clear()

    def forward(
        self, coords: torch.Tensor, lo: int = 0, hi: int | None = None
    ) -> torch.Tensor:
        """Rotary terms for rows ``[lo, hi)``.

        The range is part of the key rather than sliced by the caller: a slice is
        a fresh tensor object every forward, so caching on it would never hit.
        """
        hi = coords.shape[0] if hi is None else hi
        # Coords are per branch and per request, reused by every step of both passes.
        # Bands are not: a reload or a park swap swaps the storage under them.
        if torch.is_grad_enabled():
            return _fourier_rope(coords=coords[lo:hi], bands=self.bands)
        fingerprint = (
            id(self.bands),
            self.bands.data_ptr(),
            _version_counter(self.bands),
            lo,
            hi,
        )
        entry = self._cache.get(coords)
        if entry is not None and entry[0] == fingerprint:
            return entry[1]
        rope = _fourier_rope(coords=coords[lo:hi], bands=self.bands)
        self._cache[coords] = (fingerprint, rope)
        return rope


def _version_counter(t: torch.Tensor) -> int:
    # Inference tensors carry no version counter (and cannot be mutated in place).
    try:
        return t._version
    except RuntimeError:
        return 0


def _fourier_rope(*, coords: torch.Tensor, bands: torch.Tensor) -> torch.Tensor:
    positions = coords[:, 0:3]
    sizes = coords[:, 3:6]
    refs = coords[:, 6:9]

    scales = (refs - 1) / (sizes - 1)
    scales = torch.where((refs == 1) & (sizes == 1), torch.ones_like(scales), scales)

    centers = (sizes - 1) / 2
    centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=1)

    proj = (positions - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
    return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """fp32 cos/sin in, ``out_dtype`` (default ``x.dtype``) out. Channels past the rotary span pass through."""
    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > x.shape[-1]:
        raise ValueError(f"rotary_dim {rotary_dim} exceeds head_dim {x.shape[-1]}")
    target_dtype = out_dtype or x.dtype
    if (
        _TRITON_AVAILABLE
        and x.is_cuda
        and x.ndim == 3
        and x.numel() > 0
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
        and cos.is_cuda
        and sin.is_cuda
        and x.stride(-1) == 1
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
    ):
        tokens, heads, head_dim = x.shape
        out = torch.empty(
            (tokens, heads, head_dim), dtype=target_dtype, device=x.device
        )
        block_d = triton.next_power_of_2(head_dim)
        block_h = min(triton.next_power_of_2(heads), 8)
        grid = (tokens, triton.cdiv(heads, block_h))
        _apply_partial_rope_kernel[grid](
            x,
            cos,
            sin,
            out,
            x.stride(0),
            x.stride(1),
            cos.stride(0),
            sin.stride(0),
            out.stride(0),
            out.stride(1),
            H=heads,
            D=head_dim,
            ROTARY_DIM=rotary_dim,
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out

    rotated, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    # Tile, not interleave: the rotation pairs channel i with i + rotary_dim // 2.
    cos = cos.repeat(1, 2).unsqueeze(1)
    sin = sin.repeat(1, 2).unsqueeze(1)
    if _use_npu_rope(rotated, cos):
        # Ascend's elementwise rotary kernel: same math as below, one launch.
        # Inputs are fp32 here (q_norm / k_norm emit fp32), which is also the
        # precision the native path computes in.
        from sgl_kernel_npu.operators import rope as npu_rope_ops

        out = npu_rope_ops.rotary_mul(
            rotated.unsqueeze(0),
            cos.unsqueeze(0).to(rotated.dtype),
            sin.unsqueeze(0).to(rotated.dtype),
        ).squeeze(0)
        out = out.to(target_dtype)
        if passthrough.numel():
            return torch.cat((out, passthrough.to(target_dtype)), dim=-1)
        return out
    first, second = rotated.chunk(2, dim=-1)
    half_rotated = torch.cat((-second, first), dim=-1)
    out = (rotated * cos + half_rotated * sin).to(target_dtype)
    if passthrough.numel():
        return torch.cat((out, passthrough.to(target_dtype)), dim=-1)
    return out


def _use_npu_rope(rotated: torch.Tensor, cos: torch.Tensor) -> bool:
    """Whether the Ascend rotary kernel can take this call.

    The kernel is a plain elementwise ``x*cos + rotate(x)*sin`` over a
    ``[1, tokens, heads, rotary_dim]`` tensor with ``[1, tokens, 1, rotary_dim]``
    cos/sin. It needs the tokens axis to be the second one, which is how the
    Base model calls ``apply_partial_rope`` (``[tokens, heads, dim]``).
    """
    if rotated.device.type != "npu" or rotated.dim() != 3:
        return False
    if (
        cos.dim() != 3
        or cos.shape[0] != rotated.shape[0]
        or cos.shape[2] != rotated.shape[2]
    ):
        return False
    from sglang.kernels.ops.diffusion.common.fallback_npu import (
        NPU_ROTARY_MUL_MAX_HEAD_SIZE,
        NPU_ROTARY_MUL_MAX_NUM_HEADS,
    )

    # [tokens, heads, dim]: the limits are on heads and head size.
    return (
        rotated.shape[1] < NPU_ROTARY_MUL_MAX_NUM_HEADS
        and rotated.shape[2] < NPU_ROTARY_MUL_MAX_HEAD_SIZE
    )


def swiglu7_interleaved(x: torch.Tensor) -> torch.Tensor:
    """Interleaved spelling; the MoE kernel uses the chunked one. Not interchangeable."""
    if x.device.type == "npu":
        from sgl_kernel_npu.operators.activation import swiglu_oai

        return swiglu_oai(x, x.shape[-1], SWIGLU7_ALPHA, SWIGLU7_LIMIT)
    if request_allows("lossless"):
        fused = fused_swiglu7_interleaved(x, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT)
        if fused is not None:
            return fused
    # fp32 in, input dtype out: bf16 spacing is coarse at the +/-7.0 clamp.
    dtype = x.dtype
    x = x.float()
    gate, up = x[..., ::2], x[..., 1::2]
    gate = gate.clamp(max=SWIGLU7_LIMIT)
    up = up.clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
    return (gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (up + 1)).to(dtype)


def shard_packed_rows(
    *tensors: torch.Tensor,
) -> tuple[list[torch.Tensor], object]:
    from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
        build_shard_plan,
        shard_like,
    )

    plan = build_shard_plan(tensors[0].shape[0])
    sharded = [shard_like(t, plan, dim=0, pad_mode="repeat_last") for t in tensors]
    return sharded, plan


def local_row_range(total_tokens: int) -> tuple[SpShard, tuple[int, int] | None]:
    """This rank's packed rows ``[lo, hi)``, so the adapters touch only those; None
    without sequence parallelism."""
    plan = build_shard_plan(total_tokens)
    if plan.sp_size <= 1:
        return plan, None
    lo = plan.sp_rank * plan.local_len
    return plan, (lo, lo + plan.local_real_len)


def pad_local_rows(plan: SpShard, *tensors: torch.Tensor) -> list[torch.Tensor]:
    """The last rank's tail pad repeats its last real row, as ``shard_like`` does."""
    if not plan.local_pad:
        return list(tensors)
    return [
        torch.cat([t, t[-1:].expand(plan.local_pad, *t.shape[1:])]) for t in tensors
    ]


_LOCAL_ROWS = WeakTensorKeyDictionary()


def local_rows(
    index: torch.Tensor, lo: int, hi: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The inputs whose packed position falls in ``[lo, hi)``, and that position minus
    ``lo``. Memoized per index tensor, since the selection syncs with the host and every
    step of a request reuses the layout."""
    cached = _LOCAL_ROWS.get(index)
    if cached is not None and cached[0] == (lo, hi):
        return cached[1]
    keep = ((index >= lo) & (index < hi)).nonzero().flatten()
    rows = keep, index.index_select(0, keep) - lo
    _LOCAL_ROWS[index] = ((lo, hi), rows)
    return rows


def pad_rows_to_multiple(
    *tensors: torch.Tensor, multiple: int
) -> tuple[list[torch.Tensor], int]:
    """Repeat-last rather than zero-fill, because a zeroed coordinate row is a valid grid position."""
    num_pad = -tensors[0].shape[0] % multiple
    if num_pad == 0:
        return list(tensors), 0
    padded = [
        torch.cat(
            [t, t.narrow(0, t.shape[0] - 1, 1).expand(num_pad, *t.shape[1:])], dim=0
        )
        for t in tensors
    ]
    return padded, num_pad


def sharded_cu_seqlens(*, plan, device: torch.device) -> tuple[torch.Tensor, int]:
    """Pad rows become their own varlen segment so real tokens cannot attend to them."""
    total = plan.sp_size * plan.local_len
    if plan.num_pad == 0:
        return (
            torch.tensor([0, total], dtype=torch.int32, device=device),
            total,
        )
    valid = plan.orig_len
    return (
        torch.tensor([0, valid, total], dtype=torch.int32, device=device),
        max(valid, plan.num_pad),
    )


def gather_packed_rows(local: torch.Tensor, *, plan) -> torch.Tensor:
    from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
        gather_seq,
    )

    if plan.sp_size <= 1:
        return local
    return gather_seq(local.unsqueeze(0), plan.orig_len, dim=1).squeeze(0)


_MODALITY_RUNS = WeakTensorKeyDictionary()


def register_modality_runs(
    modality_ids: torch.Tensor, runs: list[tuple[int, int, int]]
) -> None:
    """Register precomputed modality runs for ``modality_ids`` to avoid host syncs."""
    _MODALITY_RUNS[modality_ids] = list(runs)


def _single_modality_id(modality_ids: torch.Tensor) -> int:
    cached = _MODALITY_RUNS.get(modality_ids)
    return cached[0][2] if cached else int(modality_ids[0])


def modality_runs(modality_ids: torch.Tensor) -> list[tuple[int, int, int]]:
    """Memoized per tensor, since the scan syncs with the host and every block of a
    forward reads the same layout. Weak keys, so a finished request is not retained."""
    runs = _MODALITY_RUNS.get(modality_ids)
    if runs is not None:
        return runs
    # Only the boundary positions cross to the host, not the tags themselves.
    changes = (modality_ids[1:] != modality_ids[:-1]).nonzero().flatten() + 1
    edges = [0, *changes.tolist(), int(modality_ids.numel())]
    runs = [
        (start, end - start, int(modality_ids[start]))
        for start, end in zip(edges, edges[1:])
        if end > start
    ]
    _MODALITY_RUNS[modality_ids] = runs
    return runs


def slice_modality_ids(
    modality_ids: torch.Tensor | None, start: int, end: int
) -> torch.Tensor | None:
    """Slice ``modality_ids[start:end]`` while propagating cached runs with zero host sync."""
    if modality_ids is None or modality_ids.numel() <= 1:
        return modality_ids
    sliced = modality_ids[start:end]
    runs = _MODALITY_RUNS.get(modality_ids)
    if runs is not None:
        sub_runs: list[tuple[int, int, int]] = []
        for run_start, run_len, tag in runs:
            lo = max(run_start, start)
            hi = min(run_start + run_len, end)
            if lo < hi:
                sub_runs.append((lo - start, hi - lo, tag))
        register_modality_runs(sliced, sub_runs)
    return sliced


class Magi2ModalityRMSNorm(nn.Module):
    """Modality selects which weight applies; it is not a batch axis."""

    def __init__(self, width: int, *, num_modality: int = 1, eps: float = 1e-6) -> None:
        super().__init__()
        self.width = width
        self.num_modality = num_modality
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_modality * width))

    def forward(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dtype = out_dtype or x.dtype
        if (
            current_platform.is_npu()
            and x.device.type == "npu"
            and not torch.is_grad_enabled()
            and x.dtype == torch.float32
            and self.weight.dtype == torch.float32
        ):
            from sgl_kernel_npu.operators import norm as npu_norm_ops

            if self.num_modality == 1:
                out = npu_norm_ops.rms_norm(x, self.weight, self.eps)[0]
                return out.to(dtype)
            out = torch.empty_like(x, dtype=dtype)
            for start, count, modality in modality_runs(modality_ids):
                weight = self.weight.view(self.num_modality, self.width)[modality]
                out[start : start + count] = npu_norm_ops.rms_norm(
                    x.narrow(0, start, count), weight, self.eps
                )[0].to(dtype)
            return out
        if (
            x.is_cuda
            and x.ndim in (2, 3)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("high")
        ):
            from sglang.kernels.ops.diffusion import magi2_modality_rmsnorm

            return magi2_modality_rmsnorm(
                x,
                self.weight,
                modality_ids,
                num_modality=self.num_modality,
                eps=self.eps,
                out_dtype=dtype,
            )
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.num_modality == 1:
            return (x * self.weight.float()).to(dtype)

        weight = self.weight.float().view(self.num_modality, self.width)

        if modality_ids.numel() == 1:
            return (x * weight[_single_modality_id(modality_ids)]).to(dtype)

        # Gathered, not a run loop: the loop's boundary scan crosses to the host,
        # which both syncs and breaks the compiled graph in every MoE layer.
        gathered = weight.index_select(0, modality_ids)
        # q_norm/k_norm pass [T, heads, dim], so the gather needs the head axis.
        return (x * gathered.reshape(-1, *(1,) * (x.dim() - 2), self.width)).to(dtype)


_IS_ROCM = torch.version.hip is not None
_FP8_E4M3_DTYPE = torch.float8_e4m3fn
_FP8_E4M3_MAX = float(torch.finfo(_FP8_E4M3_DTYPE).max)

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_cuda_libdevice = None
if _TRITON_AVAILABLE and torch.version.cuda is not None:
    try:
        from triton.language.extra.cuda import libdevice as _cuda_libdevice
    except (ImportError, OSError):
        pass

try:
    import aiter as _aiter_mod

    _AITER_DYNAMIC_PER_TOKEN_QUANT = getattr(
        _aiter_mod, "dynamic_per_token_scaled_quant", None
    )
    _AITER_GEMM_A16W16_ASM = getattr(_aiter_mod, "gemm_a16w16_asm", None)
except Exception:
    _AITER_DYNAMIC_PER_TOKEN_QUANT = None
    _AITER_GEMM_A16W16_ASM = None


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M"])
    def _w8a16_rowwise_linear_kernel(
        x_ptr,
        w_ptr,
        ws_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        USE_XCD_SWIZZLE: tl.constexpr,
        NUM_XCDS: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pids = num_pid_m * num_pid_n
        if USE_XCD_SWIZZLE and num_pids >= NUM_XCDS:
            pids_per_xcd = num_pids // NUM_XCDS
            rem = num_pids % NUM_XCDS
            xcd = pid % NUM_XCDS
            local_pid = pid // NUM_XCDS
            swizzled = xcd * pids_per_xcd + tl.minimum(xcd, rem) + local_pid
        else:
            swizzled = pid
        if GROUP_M > 1 and num_pid_m > 1:
            num_pid_in_group = GROUP_M * num_pid_n
            group_id = swizzled // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (swizzled % group_size_m)
            pid_n = (swizzled % num_pid_in_group) // group_size_m
        else:
            pid_m = swizzled // num_pid_n
            pid_n = swizzled % num_pid_n

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK).to(tl.int64)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k_idx = k0 + offs_k
            a_ptrs = x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk
            b_ptrs = w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk
            if EVEN_K:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                if EVEN_N:
                    b_q = tl.load(b_ptrs)
                else:
                    b_q = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
            else:
                mask_k = k_idx < K
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                if EVEN_N:
                    b_q = tl.load(b_ptrs, mask=mask_k[None, :], other=0.0)
                else:
                    b_q = tl.load(
                        b_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0
                    )
            acc = tl.dot(a, tl.trans(b_q.to(tl.bfloat16)), acc=acc)

        if EVEN_N:
            ws = tl.load(ws_ptr + offs_n)
        else:
            ws = tl.load(ws_ptr + offs_n, mask=mask_n, other=0.0)
        y = (acc * ws[None, :]).to(out_ptr.dtype.element_ty)
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        if EVEN_N:
            tl.store(out_ptrs, y, mask=mask_m[:, None])
        else:
            tl.store(out_ptrs, y, mask=mask_m[:, None] & mask_n[None, :])


def w8a16_rowwise_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-extra-VRAM W8A16 linear: BF16 activations × rowwise FP8 e4m3fn weights.

    Computes ``(x @ w_q.to(bf16).T) * w_s`` on the fly without materializing a
    dequantized weight buffer. Bitwise deterministic (one CTA per output tile,
    no atomics). Used to bypass FP8 activation quantization for tiny non-video
    modality runs (audio/text) while keeping persistent VRAM identical to FP8.
    """
    lead = x.shape[:-1]
    k = x.shape[-1]
    n = w_q.shape[0]
    target_dtype = out.dtype if out is not None else (out_dtype or x.dtype)
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if out is None:
        out_2d = torch.empty((m, n), dtype=target_dtype, device=x.device)
    else:
        out_2d = out.reshape(m, n)
    if m == 0 or n == 0:
        return out if out is not None else out_2d.view(*lead, n)

    w_s_1d = w_s.reshape(-1)
    if (
        _TRITON_AVAILABLE
        and x_2d.is_cuda
        and w_q.is_cuda
        and x_2d.dtype == torch.bfloat16
        and w_q.dtype == _FP8_E4M3_DTYPE
        and target_dtype in (torch.bfloat16, torch.float32)
    ):
        x_in = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
        w_in = w_q if w_q.stride(1) == 1 else w_q.contiguous()
        ws_in = w_s_1d if w_s_1d.stride(0) == 1 else w_s_1d.contiguous()
        if m <= 160:
            bm, bn, nw, gm = 32, 64, 4, 1
        else:
            bm, bn, nw, gm = 64, 128, 8, 4
        if k >= 128:
            bk = 128
        elif k >= 64:
            bk = 64
        elif k >= 32:
            bk = 32
        else:
            bk = 16
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        extra_kwargs = (
            {"waves_per_eu": 2, "matrix_instr_nonkdim": 16} if _IS_ROCM else {}
        )
        _w8a16_rowwise_linear_kernel[grid](
            x_in,
            w_in,
            ws_in,
            out_2d,
            m,
            n,
            k,
            x_in.stride(0),
            x_in.stride(1),
            w_in.stride(0),
            w_in.stride(1),
            out_2d.stride(0),
            out_2d.stride(1),
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_M=gm,
            USE_XCD_SWIZZLE=_IS_ROCM,
            NUM_XCDS=8,
            EVEN_K=(k % bk == 0),
            EVEN_N=(n % bn == 0),
            num_warps=nw,
            num_stages=2,
            **extra_kwargs,
        )
        return out if out is not None else out_2d.view(*lead, n)

    y = (
        torch.nn.functional.linear(
            x_2d.to(torch.bfloat16), w_q.to(torch.bfloat16)
        ).float()
        * w_s_1d.float().unsqueeze(0)
    ).to(target_dtype)
    if out is not None:
        out_2d.copy_(y)
        return out
    return y.view(*lead, n)


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["v_len", "nv_len", "total_len"])
    def _merge_modality_attn_sink_pad_kernel(
        oa_ptr,
        lsea_ptr,
        ob_ptr,
        lseb_ptr,
        onv_ptr,
        lsenv_ptr,
        sink_ptr,
        qv_ptr,
        km_ptr,
        out_ptr,
        v_len,
        nv_len,
        total_len,
        oa_stride_r,
        oa_stride_h,
        lsea_stride_h,
        ob_stride_r,
        ob_stride_h,
        lseb_stride_h,
        onv_stride_r,
        onv_stride_h,
        lsenv_stride_h,
        qv_stride_r,
        qv_stride_h,
        km_stride_h,
        out_stride_r,
        out_stride_h,
        softmax_scale,
        BLOCK_R: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        GQA_RATIO: tl.constexpr = 1,
        HAS_K_MEAN: tl.constexpr = False,
    ):
        """Zero-copy fuse:
        - rows [0, v_len): optional ``k_mean`` LSE shift restoration on ``lsea``,
          2-way online-softmax LSE merge of ``(oa, lsea) + (ob, lseb)``, then
          per-head attention sink rescaling ``sigmoid(lse_merged - sink[h])``.
        - rows [v_len, v_len + nv_len): sink rescaling on exact BF16 ``(onv, lsenv)``.
        - rows [v_len + nv_len, total_len): zero-pad.
        """
        h = tl.program_id(0).to(tl.int64)
        r_start = tl.program_id(1).to(tl.int64) * BLOCK_R
        r_offs = r_start + tl.arange(0, BLOCK_R).to(tl.int64)
        d = tl.arange(0, HEAD_DIM).to(tl.int64)
        sink_h = tl.load(sink_ptr + h).to(tl.float32)
        valid = v_len.to(tl.int64) + nv_len.to(tl.int64)
        v_len64 = v_len.to(tl.int64)
        total64 = total_len.to(tl.int64)

        out_ptrs = (
            out_ptr + r_offs[:, None] * out_stride_r + h * out_stride_h + d[None, :]
        )
        # Fast path: entire tile inside video prefix [0, v_len).
        if r_start + BLOCK_R <= v_len64:
            la = tl.load(lsea_ptr + h * lsea_stride_h + r_offs).to(tl.float32)
            if HAS_K_MEAN:
                kv_h = h // GQA_RATIO
                km = tl.load(km_ptr + kv_h * km_stride_h + d).to(tl.float32)
                if tl.max(tl.abs(km)) != 0.0:
                    qv = tl.load(
                        qv_ptr
                        + r_offs[:, None] * qv_stride_r
                        + h * qv_stride_h
                        + d[None, :]
                    ).to(tl.float32)
                    km_q = km.to(qv_ptr.dtype.element_ty).to(tl.float32)
                    dot = (
                        tl.sum(qv * km_q[None, :], axis=1)
                        .to(qv_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    la = la + dot * softmax_scale
            lb = tl.load(lseb_ptr + h * lseb_stride_h + r_offs).to(tl.float32)
            m = tl.maximum(la, lb)
            m_safe = tl.where(m == float("-inf"), 0.0, m)
            wa = tl.exp(la - m_safe)
            wb = tl.exp(lb - m_safe)
            denom = wa + wb
            lse_m = tl.where(m == float("-inf"), float("-inf"), m + tl.log(denom))
            s_scale = tl.sigmoid(lse_m - sink_h)
            inv_d = tl.where(denom > 0.0, s_scale / denom, 0.0)
            oa = tl.load(
                oa_ptr + r_offs[:, None] * oa_stride_r + h * oa_stride_h + d[None, :]
            ).to(tl.float32)
            ob = tl.load(
                ob_ptr + r_offs[:, None] * ob_stride_r + h * ob_stride_h + d[None, :]
            ).to(tl.float32)
            y = ((wa[:, None] * oa + wb[:, None] * ob) * inv_d[:, None]).to(
                out_ptr.dtype.element_ty
            )
            tl.store(out_ptrs, y)
            return

        # Boundary / non-video / pad tile.
        in_total = r_offs < total64
        in_vid = r_offs < v_len64
        in_nv = (r_offs >= v_len64) & (r_offs < valid)

        y = tl.zeros((BLOCK_R, HEAD_DIM), dtype=tl.float32)
        if r_start < v_len64:
            la = tl.load(
                lsea_ptr + h * lsea_stride_h + r_offs, mask=in_vid, other=float("-inf")
            ).to(tl.float32)
            if HAS_K_MEAN:
                kv_h = h // GQA_RATIO
                km = tl.load(km_ptr + kv_h * km_stride_h + d).to(tl.float32)
                if tl.max(tl.abs(km)) != 0.0:
                    qv = tl.load(
                        qv_ptr
                        + r_offs[:, None] * qv_stride_r
                        + h * qv_stride_h
                        + d[None, :],
                        mask=in_vid[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    km_q = km.to(qv_ptr.dtype.element_ty).to(tl.float32)
                    dot = (
                        tl.sum(qv * km_q[None, :], axis=1)
                        .to(qv_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    la = tl.where(in_vid, la + dot * softmax_scale, float("-inf"))
            lb = tl.load(
                lseb_ptr + h * lseb_stride_h + r_offs, mask=in_vid, other=float("-inf")
            ).to(tl.float32)
            m = tl.maximum(la, lb)
            m_safe = tl.where(m == float("-inf"), 0.0, m)
            wa = tl.exp(la - m_safe)
            wb = tl.exp(lb - m_safe)
            denom = wa + wb
            lse_m = tl.where(m == float("-inf"), float("-inf"), m + tl.log(denom))
            s_scale = tl.sigmoid(lse_m - sink_h)
            inv_d = tl.where(denom > 0.0, s_scale / denom, 0.0)
            oa = tl.load(
                oa_ptr + r_offs[:, None] * oa_stride_r + h * oa_stride_h + d[None, :],
                mask=in_vid[:, None],
                other=0.0,
            ).to(tl.float32)
            ob = tl.load(
                ob_ptr + r_offs[:, None] * ob_stride_r + h * ob_stride_h + d[None, :],
                mask=in_vid[:, None],
                other=0.0,
            ).to(tl.float32)
            y = tl.where(
                in_vid[:, None],
                (wa[:, None] * oa + wb[:, None] * ob) * inv_d[:, None],
                y,
            )

        if r_start < valid and r_start + BLOCK_R > v_len64:
            r_nv = tl.where(in_nv, r_offs - v_len64, 0)
            lnv = tl.load(
                lsenv_ptr + h * lsenv_stride_h + r_nv, mask=in_nv, other=float("-inf")
            ).to(tl.float32)
            s_nv = tl.sigmoid(lnv - sink_h)
            onv = tl.load(
                onv_ptr + r_nv[:, None] * onv_stride_r + h * onv_stride_h + d[None, :],
                mask=in_nv[:, None],
                other=0.0,
            ).to(tl.float32)
            y = tl.where(in_nv[:, None], onv * s_nv[:, None], y)

        tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=in_total[:, None])


def magi2_merge_modality_attn_sink_pad(
    o_vv: torch.Tensor,
    lse_vv: torch.Tensor,
    o_vn: torch.Tensor,
    lse_vn: torch.Tensor,
    o_nv: torch.Tensor,
    lse_nv: torch.Tensor,
    sink: torch.Tensor,
    total_len: int,
    *,
    q_v: torch.Tensor | None = None,
    k_mean: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Zero-copy fused LSE merge + sink rescaling + zero-pad for modality-split attention.

    Merges video-to-video ``(o_vv, lse_vv)`` with video-to-nonvideo ``(o_vn, lse_vn)``,
    appends exact BF16 nonvideo-to-all ``(o_nv, lse_nv)``, applies per-head attention
    sink ``sigmoid(lse - sink)``, and zero-pads trailing rows to ``total_len``.
    When ``q_v`` and ``k_mean`` (``[1, H_kv, D]``) are provided, fuses the
    ``(q_v @ k_mean) * softmax_scale`` LSE shift restoration into ``lse_vv``
    (zero-CPU-sync skip when ``k_mean == 0``).
    """
    _, v_len, heads, head_dim = o_vv.shape
    nv_len = o_nv.shape[1]
    if k_mean is not None and q_v is None:
        raise ValueError("q_v must be provided when k_mean is specified")
    has_k_mean = k_mean is not None
    gqa_ratio = 1
    km_c: torch.Tensor | None = None
    eff_scale = 0.0
    if has_k_mean:
        if q_v.shape != o_vv.shape:
            raise ValueError(
                f"q_v shape {tuple(q_v.shape)} must match o_vv shape {tuple(o_vv.shape)}"
            )
        if (
            k_mean.ndim != 3
            or k_mean.shape[0] != 1
            or k_mean.shape[1] <= 0
            or k_mean.shape[2] != head_dim
            or heads % k_mean.shape[1] != 0
        ):
            raise ValueError(
                f"Invalid k_mean shape {tuple(k_mean.shape)} for o_vv {tuple(o_vv.shape)}"
            )
        gqa_ratio = heads // k_mean.shape[1]
        km_c = k_mean if k_mean.is_contiguous() else k_mean.contiguous()
        eff_scale = float(
            softmax_scale if softmax_scale is not None else head_dim**-0.5
        )
    out = torch.empty(
        (1, total_len, heads, head_dim), dtype=o_vv.dtype, device=o_vv.device
    )
    if (
        _TRITON_AVAILABLE
        and o_vv.is_cuda
        and (head_dim & (head_dim - 1)) == 0
        and o_vv.stride(-1) == 1
        and o_vn.stride(-1) == 1
        and o_nv.stride(-1) == 1
        and lse_vv.stride(-1) == 1
        and lse_vn.stride(-1) == 1
        and lse_nv.stride(-1) == 1
        and (not has_k_mean or q_v.stride(-1) == 1)
    ):
        sink_f32 = sink.float().contiguous()
        block_r = 16
        grid = (heads, triton.cdiv(total_len, block_r))
        _merge_modality_attn_sink_pad_kernel[grid](
            o_vv,
            lse_vv,
            o_vn,
            lse_vn,
            o_nv,
            lse_nv,
            sink_f32,
            q_v if has_k_mean else o_vv,
            km_c if has_k_mean else sink_f32,
            out,
            v_len,
            nv_len,
            total_len,
            o_vv.stride(1),
            o_vv.stride(2),
            lse_vv.stride(1),
            o_vn.stride(1),
            o_vn.stride(2),
            lse_vn.stride(1),
            o_nv.stride(1),
            o_nv.stride(2),
            lse_nv.stride(1),
            q_v.stride(1) if has_k_mean else 0,
            q_v.stride(2) if has_k_mean else 0,
            km_c.stride(1) if has_k_mean else 0,
            out.stride(1),
            out.stride(2),
            eff_scale,
            BLOCK_R=block_r,
            HEAD_DIM=head_dim,
            GQA_RATIO=gqa_ratio,
            HAS_K_MEAN=has_k_mean,
            num_warps=4,
        )
        return out

    # Portable PyTorch fallback.
    la = lse_vv[0].float()
    if has_k_mean:
        km_rep = km_c.repeat_interleave(gqa_ratio, dim=1) if gqa_ratio > 1 else km_c
        la = (
            la
            + torch.einsum("bshd,bhd->bhs", q_v, km_rep.to(q_v.dtype))[0].float()
            * eff_scale
        )
    lb = lse_vn[0].float()
    m = torch.maximum(la, lb)
    m_safe = torch.where(torch.isneginf(m), torch.zeros_like(m), m)
    wa = torch.exp(la - m_safe)
    wb = torch.exp(lb - m_safe)
    denom = wa + wb
    lse_m = torch.where(torch.isneginf(m), m, m + torch.log(denom))
    sink_f = sink.float().view(heads, 1)
    s_v = torch.sigmoid(lse_m - sink_f)
    inv_d = torch.where(denom > 0, s_v / denom, torch.zeros_like(denom))
    out[0, :v_len] = (
        (
            wa.transpose(0, 1).unsqueeze(-1) * o_vv[0].float()
            + wb.transpose(0, 1).unsqueeze(-1) * o_vn[0].float()
        )
        * inv_d.transpose(0, 1).unsqueeze(-1)
    ).to(o_vv.dtype)
    s_nv = torch.sigmoid(lse_nv[0].float() - sink_f).transpose(0, 1).unsqueeze(-1)
    out[0, v_len : v_len + nv_len] = (o_nv[0].float() * s_nv).to(o_vv.dtype)
    if v_len + nv_len < total_len:
        out[0, v_len + nv_len :].zero_()
    return out


if _TRITON_AVAILABLE:

    @triton.jit
    def _apply_partial_rope_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        x_stride_t,
        x_stride_h,
        cos_stride_t,
        sin_stride_t,
        out_stride_t,
        out_stride_h,
        H: tl.constexpr,
        D: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        HALF: tl.constexpr = ROTARY_DIM // 2
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        lo = d_offs < HALF
        hi = (d_offs >= HALF) & (d_offs < ROTARY_DIM)
        rot_mask = d_offs < ROTARY_DIM
        angle_idx = tl.where(lo, d_offs, tl.where(hi, d_offs - HALF, 0))
        partner = tl.where(lo, d_offs + HALF, tl.where(hi, d_offs - HALF, d_offs))

        cos_d = tl.load(
            cos_ptr + t * cos_stride_t + angle_idx, mask=rot_mask, other=0.0
        ).to(tl.float32)
        sin_d = tl.load(
            sin_ptr + t * sin_stride_t + angle_idx, mask=rot_mask, other=0.0
        ).to(tl.float32)

        mask = h_mask[:, None] & d_mask[None, :]
        x_row = x_ptr + t * x_stride_t + h_offs[:, None] * x_stride_h
        xd = tl.load(x_row + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        xp = tl.load(x_row + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        y = tl.where(
            lo[None, :],
            xd * cos_d[None, :] - xp * sin_d[None, :],
            tl.where(hi[None, :], xd * cos_d[None, :] + xp * sin_d[None, :], xd),
        )
        out_row = out_ptr + t * out_stride_t + h_offs[:, None] * out_stride_h
        tl.store(
            out_row + d_offs[None, :],
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit(do_not_specialize=["seq_len"])
    def _merge_two_lse_with_sink_kernel(
        oa_ptr,
        lsea_ptr,
        ob_ptr,
        lseb_ptr,
        sink_ptr,
        out_ptr,
        seq_len,
        oa_stride_b,
        oa_stride_r,
        oa_stride_h,
        lsea_stride_b,
        lsea_stride_h,
        ob_stride_b,
        ob_stride_r,
        ob_stride_h,
        lseb_stride_b,
        lseb_stride_h,
        out_stride_b,
        out_stride_r,
        out_stride_h,
        BLOCK_R: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_CUDA_LIBDEV: tl.constexpr = False,
    ):
        """Fused single-pass FP32 online-softmax 2-way LSE merge + attention sink."""
        r_start = tl.program_id(0).to(tl.int64) * BLOCK_R
        h = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        r_offs = r_start + tl.arange(0, BLOCK_R).to(tl.int64)
        r_mask = r_offs < seq_len.to(tl.int64)
        d = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d < HEAD_DIM

        la = tl.load(
            lsea_ptr + b * lsea_stride_b + h * lsea_stride_h + r_offs,
            mask=r_mask,
            other=float("-inf"),
        ).to(tl.float32)
        lb = tl.load(
            lseb_ptr + b * lseb_stride_b + h * lseb_stride_h + r_offs,
            mask=r_mask,
            other=float("-inf"),
        ).to(tl.float32)
        sink_h = tl.load(sink_ptr + h).to(tl.float32)

        m = tl.maximum(la, lb)
        is_neginf = m == float("-inf")
        m_safe = tl.where(is_neginf, 0.0, m)
        if USE_CUDA_LIBDEV:
            wa = _cuda_libdevice.exp(la - m_safe)
            wb = _cuda_libdevice.exp(lb - m_safe)
            denom = wa + wb
            lse_tot = tl.where(is_neginf, float("-inf"), m + _cuda_libdevice.log(denom))
            one = tl.full((BLOCK_R,), 1.0, tl.float32)
            s_tot = tl.div_rn(one, one + _cuda_libdevice.exp(-(lse_tot - sink_h)))
            inv_d = tl.where(denom > 0.0, tl.div_rn(s_tot, denom), 0.0)
        else:
            wa = tl.exp(la - m_safe)
            wb = tl.exp(lb - m_safe)
            denom = wa + wb
            lse_tot = tl.where(is_neginf, float("-inf"), m + tl.log(denom))
            s_tot = tl.sigmoid(lse_tot - sink_h)
            inv_d = tl.where(denom > 0.0, s_tot / denom, 0.0)

        mask = r_mask[:, None] & d_mask[None, :]
        oa = tl.load(
            oa_ptr
            + b * oa_stride_b
            + r_offs[:, None] * oa_stride_r
            + h * oa_stride_h
            + d[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        ob = tl.load(
            ob_ptr
            + b * ob_stride_b
            + r_offs[:, None] * ob_stride_r
            + h * ob_stride_h
            + d[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        y = ((wa[:, None] * oa + wb[:, None] * ob) * inv_d[:, None]).to(
            out_ptr.dtype.element_ty
        )
        tl.store(
            out_ptr
            + b * out_stride_b
            + r_offs[:, None] * out_stride_r
            + h * out_stride_h
            + d[None, :],
            y,
            mask=mask,
        )


def magi2_merge_two_lse_with_sink(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Fused single-pass FP32 online-softmax merge of two KV partitions plus attention sink.

    Inputs:
        o_a, o_b: ``[B, S_q, H, D]`` attention outputs over disjoint KV ranges.
        lse_a, lse_b: ``[B, H, S_q]`` FP32 log-sum-exp tensors.
        sink: ``[H]`` per-head attention sink logits.
    Returns:
        ``[B, S_q, H, D]`` merged output with ``sigmoid(lse_tot - sink)`` applied.
    """
    batch, seq_len, heads, head_dim = o_a.shape
    if (
        _TRITON_AVAILABLE
        and o_a.is_cuda
        and seq_len > 0
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
        and o_a.stride(-1) == 1
        and o_b.stride(-1) == 1
        and lse_a.stride(-1) == 1
        and lse_b.stride(-1) == 1
    ):
        sink_f32 = (
            sink
            if (
                sink.dtype == torch.float32
                and sink.is_contiguous()
                and sink.device == o_a.device
            )
            else sink.to(device=o_a.device, dtype=torch.float32).contiguous()
        )
        out = torch.empty(
            (batch, seq_len, heads, head_dim), dtype=o_a.dtype, device=o_a.device
        )
        block_r = 8 if seq_len <= 128 else 16
        block_d = triton.next_power_of_2(head_dim)
        grid = (triton.cdiv(seq_len, block_r), heads, batch)
        _merge_two_lse_with_sink_kernel[grid](
            o_a,
            lse_a,
            o_b,
            lse_b,
            sink_f32,
            out,
            seq_len,
            o_a.stride(0),
            o_a.stride(1),
            o_a.stride(2),
            lse_a.stride(0),
            lse_a.stride(1),
            o_b.stride(0),
            o_b.stride(1),
            o_b.stride(2),
            lse_b.stride(0),
            lse_b.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BLOCK_R=block_r,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            USE_CUDA_LIBDEV=(
                torch.version.cuda is not None and _cuda_libdevice is not None
            ),
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out

    # Portable PyTorch fallback.
    la = lse_a.float()
    lb = lse_b.float()
    m = torch.maximum(la, lb)
    m_safe = torch.where(torch.isneginf(m), torch.zeros_like(m), m)
    wa = torch.exp(la - m_safe)
    wb = torch.exp(lb - m_safe)
    denom = wa + wb
    lse_tot = torch.where(torch.isneginf(m), m, m + torch.log(denom))
    s_tot = torch.sigmoid(lse_tot - sink.float().view(1, heads, 1))
    inv_d = torch.where(denom > 0, s_tot / denom, torch.zeros_like(denom))
    out = (
        (
            wa.transpose(1, 2).unsqueeze(-1) * o_a.float()
            + wb.transpose(1, 2).unsqueeze(-1) * o_b.float()
        )
        * inv_d.transpose(1, 2).unsqueeze(-1)
    ).to(o_a.dtype)
    return out


if _TRITON_AVAILABLE:

    @triton.jit
    def _quantize_rowwise_fp8_single_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        stride_x,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FP8_MAX: tl.constexpr,
        CLAMP_AFTER_DIV: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        # Match PyTorch's ``tensor / float_const`` reciprocal-multiply rounding
        # so exact-floor weight scales and tie-breaking match eager bitwise.
        inv_fp8_max = tl.div_rn(1.0, FP8_MAX)
        if CLAMP_AFTER_DIV:
            scale = tl.maximum(amax * inv_fp8_max, 1e-12)
        else:
            scale = tl.maximum(amax, 1e-12) * inv_fp8_max
        tl.store(s_ptr + row, scale)
        q = tl.minimum(tl.maximum(tl.div_rn(x, scale), -FP8_MAX), FP8_MAX).to(
            tl.float8e4nv
        )
        tl.store(q_ptr + row * K + offs, q, mask=mask)

    @triton.jit
    def _quantize_rowwise_fp8_tiled_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        stride_x,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FP8_MAX: tl.constexpr,
        CLAMP_AFTER_DIV: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * stride_x
        q_row = q_ptr + row * K
        amax = 0.0
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            blk_max = tl.max(tl.abs(x), axis=0)
            amax = tl.maximum(amax, blk_max)
        inv_fp8_max = tl.div_rn(1.0, FP8_MAX)
        if CLAMP_AFTER_DIV:
            scale = tl.maximum(amax * inv_fp8_max, 1e-12)
        else:
            scale = tl.maximum(amax, 1e-12) * inv_fp8_max
        tl.store(s_ptr + row, scale)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.minimum(tl.maximum(tl.div_rn(x, scale), -FP8_MAX), FP8_MAX).to(
                tl.float8e4nv
            )
            tl.store(q_row + offs, q, mask=mask)


def _is_gfx95_rocm() -> bool:
    if not _IS_ROCM:
        return False
    from sglang.srt.utils import is_gfx95_supported

    return bool(is_gfx95_supported())


def _supports_triton_fp8_e4m3fn(device: torch.device) -> bool:
    if device.type != "cuda" or _FP8_E4M3_DTYPE != torch.float8_e4m3fn:
        return False
    if _IS_ROCM:
        return _is_gfx95_rocm()
    return torch.cuda.get_device_capability(device) >= (8, 9)


def quantize_rowwise_fp8(
    x: torch.Tensor, *, clamp_after_div: bool = False, exact_floor: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rowwise FP8 e4m3fn quantization for 2D/ND tensors (activations or weights).

    Returns ``(x_fp8, x_scale)`` with ``x_fp8`` contiguous ``[*lead, K]`` in
    ``float8_e4m3fn`` and ``x_scale`` contiguous ``[M, 1]`` in ``float32`` where
    ``M = x.numel() // x.shape[-1]``. When ``exact_floor=False`` on ROCm gfx95x,
    uses AITER's fused HIP kernel for activations; when ``exact_floor=True`` (or
    on SM89+ CUDA), uses a fused Triton kernel enforcing the exact ``1e-12``
    scale floor with zero FP32 tensor copy, falling back to eager elsewhere.
    """
    k = x.shape[-1]
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if m == 0:
        return (
            torch.empty(x.shape, dtype=_FP8_E4M3_DTYPE, device=x.device),
            torch.empty((0, 1), dtype=torch.float32, device=x.device),
        )
    if (
        _IS_ROCM
        and not exact_floor
        and not clamp_after_div
        and _AITER_DYNAMIC_PER_TOKEN_QUANT is not None
        and x_2d.is_cuda
        and x_2d.dtype == torch.bfloat16
        and _supports_triton_fp8_e4m3fn(x.device)
    ):
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        x_q = torch.empty((m, k), dtype=_FP8_E4M3_DTYPE, device=x.device)
        x_s = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        _AITER_DYNAMIC_PER_TOKEN_QUANT(x_q, x_c, x_s)
        return x_q.view(x.shape), x_s

    if (
        _TRITON_AVAILABLE
        and x_2d.is_cuda
        and x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not torch.compiler.is_compiling()
        and _supports_triton_fp8_e4m3fn(x.device)
    ):
        x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
        x_q = torch.empty((m, k), dtype=_FP8_E4M3_DTYPE, device=x.device)
        x_s = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        with torch.cuda.device(x.device):
            if k <= 4096:
                block_k = max(16, triton.next_power_of_2(k))
                num_warps = 8 if block_k >= 2048 else 4
                _quantize_rowwise_fp8_single_kernel[(m,)](
                    x_c,
                    x_q,
                    x_s,
                    x_c.stride(0),
                    K=k,
                    BLOCK_K=block_k,
                    FP8_MAX=_FP8_E4M3_MAX,
                    CLAMP_AFTER_DIV=clamp_after_div,
                    num_warps=num_warps,
                )
            else:
                _quantize_rowwise_fp8_tiled_kernel[(m,)](
                    x_c,
                    x_q,
                    x_s,
                    x_c.stride(0),
                    K=k,
                    BLOCK_K=2048,
                    FP8_MAX=_FP8_E4M3_MAX,
                    CLAMP_AFTER_DIV=clamp_after_div,
                    num_warps=8,
                )
        return x_q.view(x.shape), x_s

    x_f = x_2d.float()
    if clamp_after_div:
        x_s = (
            (x_f.abs().amax(dim=-1, keepdim=True) / _FP8_E4M3_MAX)
            .clamp_min(1e-12)
            .contiguous()
        )
    else:
        x_s = (
            x_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / _FP8_E4M3_MAX
        ).contiguous()
    x_q = (
        (x_f / x_s)
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(_FP8_E4M3_DTYPE)
        .contiguous()
    )
    return x_q.view(x.shape), x_s


def quantize_activation_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token rowwise FP8 e4m3fn quantization for 2D/ND activations."""
    return quantize_rowwise_fp8(x, clamp_after_div=False, exact_floor=False)


# AITER bf16gemm_bf16_tn_256x256.co uses 32-bit MUBUF byte offsets and wraps
# when M * N * 2 >= 4 GiB (e.g., 30s M~84k or 20s+multi-ref with N=32768).
_AITER_A16W16_MAX_BYTES = 3 << 30
# Row trigger for chunking BF16 -> FP32 gate projections on long (30s+) sequences.
_LONG_SEQ_FP32_GATE_CHUNK_ROWS = 32768


def _bf16_safe_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``F.linear`` with ROCm gfx950 fast paths, direct-write ``out``, and workarounds:

    1. For large BF16 dense projections (``M >= 16384``, ``N >= 4096``,
       ``3072 <= K <= (8192 if M >= 40960 else 6144)``, ``N % 256 == 0``,
       ``K % 64 == 0``) under ``request_allows("lossless")``, dispatches to
       AITER's hand-tuned ``gemm_a16w16_asm`` (``bpreshuffle=False``, zero
       extra weight VRAM, 0-ULP / ``torch.equal`` parity to ``F.linear``,
       bitwise deterministic), chunking ``M`` into 256-row-aligned slices
       within ``_AITER_A16W16_MAX_BYTES`` to avoid 32-bit MUBUF address wrap
       and writing straight into ``out`` when provided.
    2. Works around the ROCm 7.15 / gfx950 hipBLASLt broken
       ``(N=6144, K=16384, M in [385, 480))`` solution table entry (hit by 10s
       MAGI-2 ``mm_layers`` dense ``down_proj`` with ``audio_len=431``) by
       padding ``M`` up to 480.
    3. When ``out`` is a contiguous 2D BF16 slice on ROCm or CUDA
       SM90/SM10x/SM120 with ``N % 8 == 0``, writes directly via
       ``torch.mm(..., out=out)`` so multi-modality runs avoid allocating and
       copying a full temporary output (bit-exact ``torch.equal`` parity).
    """
    can_direct_out = (
        out is not None
        and x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and out.device == x.device
        and out.shape == (x.shape[0], weight.shape[0])
        and out.is_contiguous()
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not torch.compiler.is_compiling()
        and request_allows("lossless")
    )
    if (
        _IS_ROCM
        and x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        m, k = x.shape
        n = weight.shape[0]
        if m == 0 and can_direct_out:
            return out
        max_k = 8192 if m >= 40960 else 6144
        if (
            _AITER_GEMM_A16W16_ASM is not None
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
            and m >= 16384
            and n >= 4096
            and 3072 <= k <= max_k
            and n % 256 == 0
            and k % 64 == 0
            and x.is_contiguous()
            and weight.is_contiguous()
            and (out is None or can_direct_out)
        ):
            max_m = (_AITER_A16W16_MAX_BYTES // (max(n, k) * 2)) & ~255
            if max_m >= 256:
                dst = (
                    torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
                    if out is None
                    else out
                )
                if m <= max_m:
                    _AITER_GEMM_A16W16_ASM(x, weight, dst, bpreshuffle=False)
                else:
                    n_chunks = (m + max_m - 1) // max_m
                    chunk_m = min(
                        max_m, (((m + n_chunks - 1) // n_chunks) + 255) & ~255
                    )
                    for off in range(0, m, chunk_m):
                        end = min(off + chunk_m, m)
                        _AITER_GEMM_A16W16_ASM(
                            x[off:end], weight, dst[off:end], bpreshuffle=False
                        )
                return dst
        if weight.shape == (6144, 16384) and 385 <= m < 480:
            x_pad = torch.zeros(480, k, dtype=x.dtype, device=x.device)
            x_pad[:m].copy_(x)
            y = torch.nn.functional.linear(x_pad, weight)[:m]
            if out is not None:
                out.copy_(y)
                return out
            return y
    cuda_direct = False
    if (
        can_direct_out
        and not _IS_ROCM
        and torch.version.cuda is not None
        and weight.shape[0] % 8 == 0
    ):
        cap = torch.cuda.get_device_capability(x.device)
        cuda_direct = cap[0] in (9, 10) or cap == (12, 0)
    if can_direct_out and (_IS_ROCM or cuda_direct):
        if x.shape[0] == 0:
            return out
        torch.mm(x, weight.t(), out=out)
        return out
    y = torch.nn.functional.linear(x, weight)
    if out is not None:
        out.copy_(y)
        return out
    return y


class Magi2ModalityLinear(nn.Module):
    """Modality selects which block of weight rows applies; it is not a batch axis."""

    def __init__(
        self, in_features: int, out_features: int, *, num_modality: int = 1
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = nn.Parameter(
            torch.empty(num_modality * out_features, in_features)
        )
        # Opt-in quantized weight caches (plain attributes so state_dict()
        # and meta-init contracts stay 100% unchanged).
        self._w_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self._w_bf16_modalities: dict[int, torch.Tensor] = {}
        self._w8a16_bypass_modalities: frozenset[int] = frozenset()
        self._npu_quant_scheme: str | None = None
        self._npu_quant_linears = nn.ModuleList()
        self._w_bf16x3: (
            tuple[tuple[int, int, tuple[int, ...], torch.device], torch.Tensor] | None
        ) = None
        # Optional TP shard layout (tp_size, tp_rank, col_parts) and pre-mutation hook
        # (e.g. unpermuting QKV subgroup rows before in-place LoRA merge/unmerge).
        self._tp_shard_spec: tuple[int, int, tuple[int, ...]] | None = None
        self._pre_weight_mutate = None
        self._register_load_state_dict_pre_hook(self._on_load_state_dict_pre_hook)

    def _on_load_state_dict_pre_hook(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        key = prefix + "weight"
        if key not in state_dict:
            return
        incoming = state_dict[key]
        if incoming.numel() == 0 and self._w_fp8 is not None:
            raise RuntimeError(
                "Cannot load empty released weight into a quantized Magi2ModalityLinear"
            )
        self.clear_quant_cache()

    def clear_quant_cache(self) -> None:
        """Drop all derived weight caches (FP8, BF16x3, retained BF16)."""
        self._w_fp8 = None
        self._w_bf16_modalities = {}
        self._w8a16_bypass_modalities = frozenset()
        self._w_bf16x3 = None

    def offload_derived_weights_to_pinned_cpu(self) -> None:
        """Release lazy GPU-only BF16x3 split during serving sleep."""
        # Rebuilding the small [3, N_pad, K] split on wake takes <0.1 ms, so
        # dropping it avoids pinning host memory while guaranteeing 0 GPU bytes.
        self._w_bf16x3 = None

    def release_workspaces(self) -> None:
        """Drop lazy GPU-only BF16x3 split on sleep (including layerwise offload)."""
        self._w_bf16x3 = None

    @torch.no_grad()
    def refresh_bf16x3_cache(self) -> None:
        """Refresh cached BF16x3 split in place after ``param.data.copy_()`` updates.

        Updating the existing GPU tensor in place preserves its device pointer
        so any already-captured CUDA/HIP graph replays with the updated weights.
        """
        cached = self._w_bf16x3
        if cached is None:
            return
        w = self.weight
        expected_numel = self.num_modality * self.out_features * self.in_features
        if (
            w.device.type != "cuda"
            or w.dtype != torch.float32
            or w.numel() != expected_numel
            or w.is_inference()
        ):
            self._w_bf16x3 = None
            return
        from sglang.kernels.ops.diffusion import prepare_magi2_bf16x3_weight

        with torch.inference_mode(False), torch.no_grad():
            w_3d = w.view(self.num_modality, self.out_features, self.in_features)
            w3_new = prepare_magi2_bf16x3_weight(w_3d)
            key = (w.data_ptr(), _version_counter(w), tuple(w.shape), w.device)
            w3_buf = cached[1]
            if (
                not w3_buf.is_inference()
                and w3_buf.shape == w3_new.shape
                and w3_buf.dtype == w3_new.dtype
                and w3_buf.device == w3_new.device
            ):
                w3_buf.copy_(w3_new)
                self._w_bf16x3 = (key, w3_buf)
            else:
                self._w_bf16x3 = (key, w3_new)

    def _apply(self, fn, recurse: bool = True):
        old_dev = self.weight.device
        old_dtype = self.weight.dtype
        super()._apply(fn, recurse=recurse)
        new_dev = self.weight.device
        if new_dev.type == "meta":
            self.clear_quant_cache()
            return self
        if (
            new_dev.type != "cuda"
            or new_dev != old_dev
            or self.weight.dtype != old_dtype
        ):
            # Drop lazy BF16x3 split whenever the weight is not resident on the
            # same GPU/dtype (including weight-snapshot CPU swaps).
            self._w_bf16x3 = None
        if new_dev != old_dev:
            # Move derived quantized caches by device only (never alter uint8/fp8/fp32 dtypes).
            if self._w_fp8 is not None:
                self._w_fp8 = (
                    self._w_fp8[0].to(device=new_dev),
                    self._w_fp8[1].to(device=new_dev),
                )
            if self._w_bf16_modalities:
                self._w_bf16_modalities = {
                    m: t.to(device=new_dev) for m, t in self._w_bf16_modalities.items()
                }
        return self

    def _validate_linear_inputs(
        self,
        m_rows: int,
        k_dim: int | None,
        modality_ids: torch.Tensor | None,
    ) -> None:
        if k_dim is not None and k_dim != self.in_features:
            raise ValueError(f"Expected last dim {self.in_features}, got {k_dim}")
        if self.num_modality > 1 and m_rows > 0:
            if modality_ids is None:
                raise ValueError("modality_ids is required when num_modality > 1")
            if modality_ids.ndim != 1 or modality_ids.numel() not in (1, m_rows):
                raise ValueError(
                    f"Expected 1D modality_ids with 1 or {m_rows} elements, "
                    f"got shape {tuple(modality_ids.shape)}"
                )

    @torch.no_grad()
    def quantize_fp8(
        self,
        *,
        release_bf16: bool = True,
        keep_bf16_modalities: tuple[int, ...] = (),
        w8a16_bypass_modalities: tuple[int, ...] = (),
    ) -> None:
        """Quantize BF16 weights rowwise to FP8 e4m3fn for ``torch._scaled_mm``.

        Keeps FP32 layers untouched (raises if called on non-BF16 weights) and
        requires ``in_features`` and ``out_features`` divisible by 16. Optional
        ``keep_bf16_modalities`` retains selected modality slices (e.g. audio
        and text) in BF16 on multi-modality linears, while
        ``w8a16_bypass_modalities`` keeps activations in BF16 via zero-extra-VRAM
        on-the-fly W8A16 GEMM (including ``num_modality == 1`` shared projections).
        """
        if self.weight.device.type == "meta":
            raise ValueError("Cannot quantize meta weights for FP8")
        if self.weight.dtype != torch.bfloat16:
            raise ValueError(
                f"Magi2ModalityLinear.quantize_fp8 requires bfloat16 weights, "
                f"got {self.weight.dtype}"
            )
        if self.in_features % 16 != 0 or self.out_features % 16 != 0:
            raise ValueError(
                f"FP8 scaled_mm requires in/out dims divisible by 16, "
                f"got ({self.in_features}, {self.out_features})"
            )
        self.clear_quant_cache()
        self._w8a16_bypass_modalities = frozenset(
            int(mod) for mod in w8a16_bypass_modalities
        )
        if self.num_modality > 1 and keep_bf16_modalities:
            w_3d = self.weight.detach().view(
                self.num_modality, self.out_features, self.in_features
            )
            for mod in keep_bf16_modalities:
                if 0 <= mod < self.num_modality:
                    self._w_bf16_modalities[int(mod)] = w_3d[mod].clone().contiguous()
        w_q, w_s = quantize_rowwise_fp8(
            self.weight.detach(), clamp_after_div=False, exact_floor=True
        )
        # View as [num_modality, out_features, in_features] and [num_modality, 1, out_features]
        w_q_3d = w_q.view(self.num_modality, self.out_features, self.in_features)
        w_s_3d = w_s.view(self.num_modality, 1, self.out_features).contiguous()
        self._w_fp8 = (w_q_3d, w_s_3d)
        if release_bf16:
            dev = self.weight.device
            self.weight = nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False
            )

    @torch.no_grad()
    def quantize_npu(self, scheme: str, *, release_bf16: bool = True) -> None:
        """Use SGLang's existing NPU linear method for every modality slice."""
        if self._npu_quant_scheme is not None:
            if self._npu_quant_scheme != scheme:
                raise ValueError(
                    f"Magi2ModalityLinear is already quantized as "
                    f"{self._npu_quant_scheme!r}, cannot requantize as {scheme!r}"
                )
            return
        if self.weight.numel() == 0 or self.weight.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError(
                "NPU quantization requires resident BF16/FP16 weights, got "
                f"dtype={self.weight.dtype} numel={self.weight.numel()}"
            )
        if self.in_features % 64:
            raise ValueError(
                f"{scheme} requires in_features ({self.in_features}) divisible by 64"
            )

        from sglang.multimodal_gen.runtime.layers.quantization.magi2_mx import (
            Magi2NpuQuantLinear,
        )

        weights = self.weight.detach().view(
            self.num_modality, self.out_features, self.in_features
        )
        self._npu_quant_linears.extend(
            Magi2NpuQuantLinear(weights[modality], scheme)
            for modality in range(self.num_modality)
        )
        self._npu_quant_scheme = scheme
        if release_bf16:
            self.weight = nn.Parameter(
                torch.empty(0, dtype=self.weight.dtype, device=self.weight.device),
                requires_grad=False,
            )

    def _can_run_fp8(self, x: torch.Tensor) -> bool:
        return (
            self._w_fp8 is not None
            and x.is_cuda
            and not torch.is_grad_enabled()
            and (self.weight.numel() == 0 or request_allows("high"))
        )

    def _scaled_mm_block(
        self,
        x_q_2d: torch.Tensor,
        x_s_2d: torch.Tensor,
        modality: int,
        out_dtype: torch.dtype,
        col_start: int = 0,
        col_width: int | None = None,
    ) -> torch.Tensor:
        w_q_3d, w_s_3d = self._w_fp8
        width = self.out_features if col_width is None else col_width
        if x_q_2d.shape[0] == 0:
            return torch.empty((0, width), dtype=out_dtype, device=x_q_2d.device)
        if col_start == 0 and width == self.out_features:
            w_q = w_q_3d[modality]
            w_s = w_s_3d[modality]
        else:
            w_q = w_q_3d[modality].narrow(0, col_start, width)
            w_s = w_s_3d[modality].narrow(1, col_start, width)
            if col_start % 4:
                w_s = w_s.clone()
        return torch._scaled_mm(
            x_q_2d,
            w_q.t(),
            scale_a=x_s_2d,
            scale_b=w_s,
            out_dtype=out_dtype,
        )

    def _w8a16_block(
        self,
        x_bf16_2d: torch.Tensor,
        modality: int,
        out_dtype: torch.dtype,
        col_start: int = 0,
        col_width: int | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q_3d, w_s_3d = self._w_fp8
        width = self.out_features if col_width is None else col_width
        if col_start == 0 and width == self.out_features:
            w_q = w_q_3d[modality]
            w_s = w_s_3d[modality]
        else:
            w_q = w_q_3d[modality].narrow(0, col_start, width)
            w_s = w_s_3d[modality].narrow(1, col_start, width)
        return w8a16_rowwise_linear(x_bf16_2d, w_q, w_s, out=out, out_dtype=out_dtype)

    def _forward_prequant_fp8_range(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        col_start: int,
        col_width: int,
        modality_ids: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        x_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._w_fp8 is None:
            raise RuntimeError("forward_prequant_fp8 requires quantize_fp8() first")
        lead = x_q.shape[:-1]
        x_q_2d = x_q.reshape(-1, self.in_features).contiguous()
        x_s_2d = x_s.reshape(-1, 1).contiguous()
        shared = self.num_modality == 1
        bypass = self._w8a16_bypass_modalities
        has_bypass = bool(self._w_bf16_modalities or bypass)
        raw = (
            x_bf16.reshape(-1, self.in_features)
            if x_bf16 is not None and has_bypass
            else None
        )
        rows = x_q_2d.size(0)
        if shared and (not bypass or modality_ids is None or raw is None):
            return self._scaled_mm_block(
                x_q_2d, x_s_2d, 0, out_dtype, col_start, col_width
            ).view(*lead, col_width)

        if modality_ids.numel() == 1:
            runs = [(0, rows, _single_modality_id(modality_ids))]
        else:
            runs = modality_runs(modality_ids)
        if shared and len(runs) > 1:
            # Adjacent audio/text can share one W8A16 launch only when
            # their weight matrix is also shared.
            merged = []
            for start, count, mod in runs:
                if merged and (merged[-1][2] in bypass) == (mod in bypass):
                    lo, n, prev = merged[-1]
                    merged[-1] = (lo, n + count, prev)
                else:
                    merged.append((start, count, mod))
            runs = merged

        single = len(runs) == 1
        if not single:
            out = torch.empty((rows, col_width), dtype=out_dtype, device=x_q.device)
        for start, count, mod in runs:
            weight_id = 0 if shared else mod
            retained = None if shared else self._w_bf16_modalities.get(mod)
            if raw is not None and (retained is not None or mod in bypass):
                src = raw if single else raw.narrow(0, start, count)
                dest = None if single else out.narrow(0, start, count)
                if retained is None:
                    result = self._w8a16_block(
                        src, weight_id, out_dtype, col_start, col_width, out=dest
                    )
                else:
                    if col_start or col_width != self.out_features:
                        retained = retained.narrow(0, col_start, col_width)
                    if dest is not None and out_dtype == raw.dtype:
                        _bf16_safe_linear(src, retained, out=dest)
                        continue
                    result = _bf16_safe_linear(src, retained).to(out_dtype)
                if single:
                    return result.view(*lead, col_width)
                if retained is not None:
                    dest.copy_(result)
                del result
                continue
            # cuBLASLt requires the scale pointer to be 16-byte aligned.
            scale = x_s_2d if single else x_s_2d.narrow(0, start, count)
            result = self._scaled_mm_block(
                x_q_2d if single else x_q_2d.narrow(0, start, count),
                scale.clone() if start % 4 else scale,
                weight_id,
                out_dtype,
                col_start,
                col_width,
            )
            if single:
                return result.view(*lead, col_width)
            out[start : start + count] = result
            del result
        return out.view(*lead, col_width)

    def forward_prequant_fp8(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        modality_ids: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        x_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run rowwise FP8 linear from pre-quantized ``(x_q, x_s)``."""
        return self._forward_prequant_fp8_range(
            x_q,
            x_s,
            0,
            self.out_features,
            modality_ids,
            out_dtype=out_dtype,
            x_bf16=x_bf16,
        )

    def forward_prequant_fp8_col_slice(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        start: int,
        width: int,
        modality_ids: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        x_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Zero-copy contiguous output column-slice projection from pre-quantized FP8."""
        return self._forward_prequant_fp8_range(
            x_q,
            x_s,
            start,
            width,
            modality_ids,
            out_dtype=out_dtype,
            x_bf16=x_bf16,
        )

    def _can_run_bf16x3(self, x: torch.Tensor) -> bool:
        return (
            _is_gfx95_rocm()
            and _TRITON_AVAILABLE
            and x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and self.weight.is_cuda
            and self.weight.device == x.device
            and self.weight.dtype == torch.float32
            and self.weight.numel()
            == self.num_modality * self.out_features * self.in_features
            and self.in_features > 0
            and self.in_features % 64 == 0
            and 1 <= self.out_features <= 64
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
        )

    def _get_w_bf16x3(self) -> torch.Tensor:
        from sglang.kernels.ops.diffusion import prepare_magi2_bf16x3_weight

        w = self.weight
        if w.is_inference():
            w_3d = w.view(self.num_modality, self.out_features, self.in_features)
            return prepare_magi2_bf16x3_weight(w_3d)
        key = (w.data_ptr(), _version_counter(w), tuple(w.shape), w.device)
        cached = self._w_bf16x3
        if cached is not None and cached[0] == key:
            return cached[1]
        # Allocate outside InferenceMode so later in-place refresh_bf16x3_cache()
        # under torch.no_grad() never trips inference-tensor mutation errors.
        with torch.inference_mode(False), torch.no_grad():
            w_3d = w.view(self.num_modality, self.out_features, self.in_features)
            w3_new = prepare_magi2_bf16x3_weight(w_3d)
            if (
                cached is not None
                and not cached[1].is_inference()
                and cached[1].shape == w3_new.shape
                and cached[1].dtype == w3_new.dtype
                and cached[1].device == w3_new.device
                and not torch.cuda.is_current_stream_capturing()
            ):
                cached[1].copy_(w3_new)
                self._w_bf16x3 = (key, cached[1])
                return cached[1]
            self._w_bf16x3 = (key, w3_new)
            return w3_new

    def forward_bf16x3(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor | None = None,
        *,
        apply_sigmoid: bool = False,
    ) -> torch.Tensor:
        """FP32 gate projection directly from BF16 ``x`` without materializing ``x.float()``.

        On ROCm gfx95x under ``request_allows("lossless")``, evaluates the FP32
        weight via its lazy 3-term BF16 decomposition on MFMA cores (within
        ``~3e-6`` of FP32 SGEMM) with optional fused sigmoid epilogue. Falls back
        to ``self.forward(x.float(), modality_ids)`` (+ ``.sigmoid()``) for
        ``quality="exact"``, CPU, CUDA, autograd, or unsupported shapes.
        """
        lead = x.shape[:-1]
        m_rows = math.prod(lead)
        if m_rows == 0 and not torch.is_grad_enabled():
            self._validate_linear_inputs(0, x.shape[-1], modality_ids)
            return torch.empty(
                (*lead, self.out_features), dtype=torch.float32, device=x.device
            )
        if self._can_run_bf16x3(x):
            from sglang.kernels.ops.diffusion import magi2_bf16x3_linear

            self._validate_linear_inputs(m_rows, x.shape[-1], modality_ids)
            w3_all = self._get_w_bf16x3()
            if self.num_modality == 1:
                mod = 0
            elif modality_ids.numel() == 1:
                mod = _single_modality_id(modality_ids)
            else:
                runs = modality_runs(modality_ids)
                mod = runs[0][2] if len(runs) == 1 else None
            if mod is not None:
                return magi2_bf16x3_linear(
                    x,
                    w3_all[mod],
                    out_features=self.out_features,
                    apply_sigmoid=apply_sigmoid,
                )
            out = torch.empty(
                (m_rows, self.out_features), dtype=torch.float32, device=x.device
            )
            for start, count, mod in runs:
                magi2_bf16x3_linear(
                    x.narrow(0, start, count),
                    w3_all[mod],
                    out_features=self.out_features,
                    apply_sigmoid=apply_sigmoid,
                    out=out.narrow(0, start, count),
                )
            return out
        if (
            x.is_cuda
            and x.ndim == 2
            and m_rows > _LONG_SEQ_FP32_GATE_CHUNK_ROWS
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and request_allows("lossless")
        ):
            out = torch.empty(
                (m_rows, self.out_features), dtype=torch.float32, device=x.device
            )
            for start in range(0, m_rows, _LONG_SEQ_FP32_GATE_CHUNK_ROWS):
                end = min(start + _LONG_SEQ_FP32_GATE_CHUNK_ROWS, m_rows)
                out[start:end] = self.forward(
                    x[start:end].float(), slice_modality_ids(modality_ids, start, end)
                )
            return out.sigmoid() if apply_sigmoid else out
        out = self.forward(x.float(), modality_ids)
        return out.sigmoid() if apply_sigmoid else out

    def forward(
        self, x: torch.Tensor, modality_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self._npu_quant_scheme is not None:
            lead = x.shape[:-1]
            rows = math.prod(lead)
            self._validate_linear_inputs(rows, x.shape[-1], modality_ids)
            if not rows:
                return x.new_empty((*lead, self.out_features))
            x_2d = x.reshape(-1, self.in_features)
            if self.num_modality == 1 or modality_ids.numel() == 1:
                modality = (
                    0
                    if self.num_modality == 1 or modality_ids is None
                    else int(modality_ids[0])
                )
                return self._npu_quant_linears[modality](x_2d).view(
                    *lead, self.out_features
                )
            out = torch.empty(
                (x_2d.shape[0], self.out_features),
                dtype=x.dtype,
                device=x.device,
            )
            for start, count, modality in modality_runs(modality_ids):
                out[start : start + count] = self._npu_quant_linears[modality](
                    x_2d.narrow(0, start, count)
                )
            return out.view(*lead, self.out_features)
        if self._can_run_fp8(x):
            x_in = x if x.dtype == torch.bfloat16 else x.bfloat16()
            bypass = self._w8a16_bypass_modalities
            if self.num_modality == 1 and bypass and modality_ids is not None:
                all_bypassed = (
                    _single_modality_id(modality_ids) in bypass
                    if modality_ids.numel() == 1
                    else all(mod in bypass for _, _, mod in modality_runs(modality_ids))
                )
                if all_bypassed:
                    return self._w8a16_block(
                        x_in.reshape(-1, self.in_features), 0, torch.bfloat16
                    ).view(*x_in.shape[:-1], self.out_features)
            x_q, x_s = quantize_activation_fp8(x_in)
            return self.forward_prequant_fp8(
                x_q, x_s, modality_ids, out_dtype=torch.bfloat16, x_bf16=x_in
            )

        # Precision boundary: callers pass fp32, cross-dtype matmul raises.
        if x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)

        if self.num_modality == 1:
            return _bf16_safe_linear(x, self.weight)

        weight = self.weight.view(
            self.num_modality, self.out_features, self.in_features
        )
        if modality_ids.numel() == 1:
            return _bf16_safe_linear(x, weight[_single_modality_id(modality_ids)])

        runs = modality_runs(modality_ids)
        if len(runs) == 1:
            # A single run spans every row, so its slice is x itself.
            _, _, modality = runs[0]
            return _bf16_safe_linear(x, weight[modality])

        out = x.new_empty(x.shape[:-1] + (self.out_features,))
        # The video run can be almost the whole sequence. Write each run's
        # projection straight into its destination slice instead of allocating
        # and copying a second full QKV / gate-up tensor.
        for start, count, modality in runs:
            _bf16_safe_linear(
                x.narrow(0, start, count),
                weight[modality],
                out=out.narrow(0, start, count),
            )
        return out


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    position = position.float()
    div = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, dtype=torch.float32, device=position.device)
        / half
    )
    angles = position.unsqueeze(-1) * div.unsqueeze(0)
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class Magi2PreAdapter(nn.Module):
    """Kept fp32: this is where the raw latent enters the network."""

    def __init__(self, config) -> None:
        super().__init__()
        self.stream_dim = config.residual_stream_dim
        self.time_channel_dim = config.time_channel_dim

        self.video_embedder = nn.Linear(
            config.video_in_channels, self.stream_dim, dtype=torch.float32
        )
        self.audio_embedder = nn.Linear(
            config.audio_in_channels, self.stream_dim, dtype=torch.float32
        )
        self.text_embedder = nn.Linear(
            config.text_in_channels, self.stream_dim, dtype=torch.float32
        )
        self.rope = Magi2FourierRope(config.rope_bands)

    def forward(
        self,
        *,
        video: torch.Tensor,
        audio: torch.Tensor | None,
        text: torch.Tensor,
        layout: Magi2SegmentLayout,
        coords: torch.Tensor,
        timestep: torch.Tensor,
        ref_patches: torch.Tensor | None = None,
        ref_special: torch.Tensor | None = None,
        row_range: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embeds the packed rows ``row_range`` (all of them by default)."""
        lo, hi = row_range or (0, layout.total_tokens)
        rows = torch.zeros(
            hi - lo, self.stream_dim, device=video.device, dtype=torch.float32
        )

        def embed(index, inputs, embedder):
            if row_range is not None:
                keep, index = local_rows(index, lo, hi)
                inputs = inputs.index_select(0, keep)
            rows.index_copy_(0, index, embedder(inputs.float()))

        embed(layout.video_index, video, self.video_embedder)
        embed(layout.text_index, text, self.text_embedder)
        if audio is not None:
            embed(layout.audio_index, audio, self.audio_embedder)
        if ref_special is not None and layout.ref_special_index.numel():
            embed(layout.ref_special_index, ref_special, self.text_embedder)
        if ref_patches is not None and layout.ref_patch_index.numel():
            embed(layout.ref_patch_index, ref_patches, self.video_embedder)

        # The timestep embedding is not a token: it overwrites the leading channels of
        # every row, which is what allows a per-token schedule. time_channel_dim is 0
        # on the refiner, where it would discard 64 real embedded channels.
        if self.time_channel_dim:
            time_embed = sinusoidal_embedding_1d(self.time_channel_dim, timestep[lo:hi])
            rows[:, : self.time_channel_dim] = time_embed.to(rows.dtype)

        return rows, self.rope(coords, lo=lo, hi=hi)


class Magi2PostAdapter(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        stream_dim = config.residual_stream_dim
        self.final_norm_video = Magi2ModalityRMSNorm(stream_dim)
        self.final_norm_audio = Magi2ModalityRMSNorm(stream_dim)
        self.final_linear_video = nn.Linear(
            stream_dim, config.video_in_channels, bias=False, dtype=torch.float32
        )
        self.final_linear_audio = nn.Linear(
            stream_dim, config.audio_in_channels, bias=False, dtype=torch.float32
        )

    def project(self, rows: torch.Tensor) -> torch.Tensor:
        """Both output heads on every row, ``[rows, video + audio channels]``: a rank
        projects its own rows, so only these narrow outputs cross ranks."""
        rows = rows.float()
        video = self.final_linear_video(self.final_norm_video(rows))
        audio = self.final_linear_audio(self.final_norm_audio(rows))
        return torch.cat((video, audio), dim=1)

    def forward(
        self, projected: torch.Tensor, *, layout: Magi2SegmentLayout
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Picks each modality's rows out of ``project``'s output."""
        num_video = self.final_linear_video.out_features
        video = projected[:, :num_video].index_select(0, layout.video_index)
        audio = None
        if layout.audio_index.numel():
            audio = projected[:, num_video:].index_select(0, layout.audio_index)
        return video, audio


@torch._dynamo.disable()
def _run_modality_sm120_tma_swiglu7_linear(
    proj: Magi2ModalityLinear,
    x: torch.Tensor,
    modality_ids: torch.Tensor,
) -> torch.Tensor | None:
    mod = _sm120_tma_swiglu7
    w = proj.weight
    if proj.num_modality == 1:
        return mod.launch_sm120_tma_swiglu7_linear(
            x, w, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT
        )
    w3d = w.view(proj.num_modality, proj.out_features, proj.in_features)
    if modality_ids.numel() == 1:
        return mod.launch_sm120_tma_swiglu7_linear(
            x,
            w3d[_single_modality_id(modality_ids)],
            alpha=SWIGLU7_ALPHA,
            limit=SWIGLU7_LIMIT,
        )
    runs = modality_runs(modality_ids)
    if len(runs) == 1:
        return mod.launch_sm120_tma_swiglu7_linear(
            x, w3d[runs[0][2]], alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT
        )
    if not any(count >= mod.SM120_TMA_MIN_ROWS for _, count, _ in runs):
        return None
    inter = proj.out_features // 2
    out = torch.empty((x.shape[0], inter), dtype=x.dtype, device=x.device)
    for start, count, mod_id in runs:
        x_slice = x.narrow(0, start, count)
        out_slice = out.narrow(0, start, count)
        if count >= mod.SM120_TMA_MIN_ROWS:
            mod.launch_sm120_tma_swiglu7_linear(
                x_slice,
                w3d[mod_id],
                alpha=SWIGLU7_ALPHA,
                limit=SWIGLU7_LIMIT,
                out=out_slice,
            )
        else:
            mod.fallback_swiglu7_linear(
                x_slice,
                w3d[mod_id],
                alpha=SWIGLU7_ALPHA,
                limit=SWIGLU7_LIMIT,
                out=out_slice,
            )
    return out


def try_modality_sm120_tma_swiglu7_linear(
    proj: Magi2ModalityLinear,
    x: torch.Tensor,
    modality_ids: torch.Tensor,
) -> torch.Tensor | None:
    """Run SM120 persistent TMA BF16 GEMM + contiguous SwiGLU7 per modality slice.

    Returns ``None`` when the device, dtypes, shapes, or modality run lengths do not
    qualify so the caller can keep its standard ``_swiglu_linear`` path without extra
    allocations or Dynamo graph breaks on non-SM120 GPUs.
    """
    mod = _sm120_tma_swiglu7
    if mod is None:
        return None
    w = proj.weight
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.device != x.device
        or x.shape[0] < mod.SM120_TMA_MIN_ROWS
        or x.shape[1] != proj.in_features
        or proj.in_features <= 0
        or proj.out_features <= 0
        or proj.in_features % 64 != 0
        or proj.out_features % 256 != 0
        or not mod.is_sm120_nvidia_device(
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
    ):
        return None
    return _run_modality_sm120_tma_swiglu7_linear(proj, x, modality_ids)
