"""Fused per-head RMS norm of the Q and K slices of a QKV projection.

Fuses, per attention layer:
    q = rms_norm(qkv[:, :q_size].reshape(-1, head_dim)).reshape_as(q)
    k = rms_norm(qkv[:, q_size:q_size + kv_size].reshape(-1, head_dim)).reshape_as(k)

``q`` and ``k`` are strided slices of ``qkv``, so ``reshape(-1, head_dim)``
materializes a contiguous copy of each before either norm starts. This op reads
the slices in place and writes the two contiguous normed tensors.

Used in MuseSpark1x attention. The caller folds the query scale into the
attention softmax scale, so no scale is applied here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

if TYPE_CHECKING:
    from tvm_ffi.module import Module

FP8_E4M3_MAX = 448.0


@cache_once
def _jit_qk_norm_rope_store_module(dtype: torch.dtype, head_dim: int) -> Module:
    if dtype not in (torch.bfloat16, torch.float16) or head_dim not in (64, 128, 256):
        raise ValueError(
            "qk_norm_rope_store JIT requires FP16/BF16 and head_dim in (64, 128, 256)"
        )
    args = make_cpp_args(dtype, head_dim, is_arch_support_pdl())
    return load_jit(
        "qk_norm_rope_store",
        *args,
        cuda_files=["attention/qk_norm_rope_store.cuh"],
        cuda_wrappers=[
            ("run_norm", f"QKNormRopeStoreKernel<{args}>::run_norm"),
            ("run_norm_rope", f"QKNormRopeStoreKernel<{args}>::run_norm_rope"),
            (
                "qk_norm_rope_neox_no_store",
                f"QKNormRopeStoreKernel<{args}>::run_norm_rope_neox",
            ),
            ("run_norm_store", f"QKNormRopeStoreKernel<{args}>::run_norm_store"),
            (
                "run_norm_rope_store",
                f"QKNormRopeStoreKernel<{args}>::run_norm_rope_store",
            ),
            (
                "qk_norm_rope_neox_store",
                f"QKNormRopeStoreKernel<{args}>::run_norm_rope_neox_store",
            ),
        ],
    )


@triton.jit
def _qk_rms_norm_fwd_kernel(
    QKV,  # [T, qkv_width] source projection output
    Q_OUT,  # [T, NUM_Q_HEADS * D]
    K_OUT,  # [T, NUM_KV_HEADS * D]
    POS,  # [T] positions; only read when HAS_ROPE
    COS_SIN,  # [max_pos, D] fp32, cos then sin halves; only read when HAS_ROPE
    K_CACHE,  # [N, NUM_KV_HEADS * D] BF16/FP8 pool, or HND pages; written when HAS_KV_STORE
    V_CACHE,  # same layout as K_CACHE
    CACHE_LOC,  # [T] pool row per token
    eps,
    stride_qkv,  # row stride of QKV, in elements
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    HALF_BD: tl.constexpr,
    Q_CHUNK: tl.constexpr,
    KV_BLOCK: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_KV_STORE: tl.constexpr,
    FP8_KV_STORE: tl.constexpr,
    IS_NEOX: tl.constexpr = False,
    PAGE: tl.constexpr = 1,  # HND page size; 1 = slot rows
    USE_PDL: tl.constexpr = False,
    INDICES_READY: tl.constexpr = False,
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
):
    # One CTA per token: loads POS, COS_SIN, and CACHE_LOC once across all heads
    # and computes interleaved RoPE in registers via tl.split/tl.join (no 2nd QKV load).
    # NeoX RoPE loads each column's partner from QKV instead.
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    col_mask = cols < D

    if USE_PDL and not INDICES_READY:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    # When INDICES_READY is True, caller confirmed POS/CACHE_LOC were produced >=2 kernels back.
    if HAS_ROPE:
        pos = tl.load(POS + tok).to(tl.int64)
        if IS_NEOX:
            # Column pairs sit D // 2 apart: HALF_BD differs when D is not a power of 2.
            is_first = cols < (D // 2)
            pcols = tl.where(is_first, cols + D // 2, cols - D // 2)
            hcols = tl.where(is_first, cols, pcols)
            hmask = col_mask
        else:
            hcols = tl.arange(0, HALF_BD)
            hmask = hcols < (D // 2)
        cos = tl.load(COS_SIN + pos * D + hcols, mask=hmask, other=1.0)[None, :]
        sin = tl.load(COS_SIN + pos * D + D // 2 + hcols, mask=hmask, other=0.0)[
            None, :
        ]
    if HAS_KV_STORE:
        loc = tl.load(CACHE_LOC + tok).to(tl.int64)
    if USE_PDL and INDICES_READY:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    qkv_base = QKV + tok * stride_qkv

    for h0 in tl.static_range(0, NUM_Q_HEADS, Q_CHUNK):
        qh = h0 + tl.arange(0, Q_CHUNK)
        q_mask = (qh < NUM_Q_HEADS)[:, None] & col_mask[None, :]
        x = tl.load(
            qkv_base + qh[:, None] * D + cols[None, :], mask=q_mask, other=0.0
        ).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(tl.where(q_mask, x * x, 0.0), axis=1) / D + eps)[:, None]
        x *= rstd
        if HAS_ROPE:
            x = x.to(QKV.dtype.element_ty).to(tl.float32)
            if IS_NEOX:
                xp = tl.load(
                    qkv_base + qh[:, None] * D + pcols[None, :], mask=q_mask, other=0.0
                ).to(tl.float32)
                xp = (xp * rstd).to(QKV.dtype.element_ty).to(tl.float32)
                x = tl.where(is_first[None, :], x * cos - xp * sin, xp * sin + x * cos)
            else:
                x0, x1 = tl.split(tl.reshape(x, (Q_CHUNK, HALF_BD, 2)))
                x = tl.reshape(
                    tl.join(x0 * cos - x1 * sin, x1 * cos + x0 * sin), (Q_CHUNK, BD)
                )
        if FP8_KV_STORE:
            x = x.to(QKV.dtype.element_ty).to(tl.float32)
            x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        tl.store(
            Q_OUT + (tok * NUM_Q_HEADS + qh[:, None]) * D + cols[None, :],
            x,
            mask=q_mask,
        )

    kh = tl.arange(0, KV_BLOCK)
    k_mask = (kh < NUM_KV_HEADS)[:, None] & col_mask[None, :]
    kx = tl.load(
        qkv_base + (NUM_Q_HEADS + kh[:, None]) * D + cols[None, :],
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)
    k_rstd = tl.rsqrt(tl.sum(tl.where(k_mask, kx * kx, 0.0), axis=1) / D + eps)[:, None]
    kx *= k_rstd
    if HAS_ROPE:
        kx = kx.to(QKV.dtype.element_ty).to(tl.float32)
        if IS_NEOX:
            kxp = tl.load(
                qkv_base + (NUM_Q_HEADS + kh[:, None]) * D + pcols[None, :],
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            kxp = (kxp * k_rstd).to(QKV.dtype.element_ty).to(tl.float32)
            kx = tl.where(is_first[None, :], kx * cos - kxp * sin, kxp * sin + kx * cos)
        else:
            kx0, kx1 = tl.split(tl.reshape(kx, (KV_BLOCK, HALF_BD, 2)))
            kx = tl.reshape(
                tl.join(kx0 * cos - kx1 * sin, kx1 * cos + kx0 * sin), (KV_BLOCK, BD)
            )
    if FP8_KV_STORE:
        kx = kx.to(QKV.dtype.element_ty).to(tl.float32)
    tl.store(
        K_OUT + (tok * NUM_KV_HEADS + kh[:, None]) * D + cols[None, :],
        kx,
        mask=k_mask,
    )

    if HAS_KV_STORE:
        # Slot zero is CUDA-graph padding; negative slots are SWA skip sentinels.
        if loc > 0:
            kv_dst = (
                (loc // PAGE) * (NUM_KV_HEADS * PAGE * D)
                + kh[:, None] * (PAGE * D)
                + (loc % PAGE) * D
                + cols[None, :]
            )
            if FP8_KV_STORE:
                kx = tl.minimum(tl.maximum(kx, -FP8_MAX), FP8_MAX)
            tl.store(K_CACHE + kv_dst, kx, mask=k_mask)
            vx = tl.load(
                qkv_base
                + (NUM_Q_HEADS + NUM_KV_HEADS + kh[:, None]) * D
                + cols[None, :],
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            if FP8_KV_STORE:
                vx = tl.minimum(tl.maximum(vx, -FP8_MAX), FP8_MAX)
            tl.store(V_CACHE + kv_dst, vx, mask=k_mask)


def _triton_config(num_q_heads: int) -> tuple[int, int]:
    """``(q_chunk, num_warps)`` for ``_qk_rms_norm_fwd_kernel``."""
    return min(triton.next_power_of_2(num_q_heads), 16), 2


class FusedQKNorm(BaseFusedOp):
    """Per-head RMS norm of the Q and K slices of a QKV projection output."""

    op = "attention.muse_spark_qk_norm_rope_store"
    priority = (KernelBackend.TRITON, KernelBackend.HELION)
    capabilities = {
        KernelBackend.JIT: {CapabilityRequirement.CUDA},
        KernelBackend.HELION: {CapabilityRequirement.CUDA},
        KernelBackend.TRITON: {
            CapabilityRequirement.CUDA,
            CapabilityRequirement.HIP,
        },
    }

    def __init__(
        self,
        *,
        head_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float,
        prefer_jit: bool = False,
    ):
        super().__init__()
        if prefer_jit:
            self.priority = (KernelBackend.JIT, *self.priority)
        self._head_dim = head_dim
        self._num_q_heads = num_q_heads
        self._num_kv_heads = num_kv_heads
        self._eps = eps

    def _slices(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_size = self._num_q_heads * self._head_dim
        kv_size = self._num_kv_heads * self._head_dim
        return qkv[:, :q_size], qkv[:, q_size : q_size + kv_size]

    def forward_native(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
        indices_ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-head norm of q and k, optionally with GPT-J or NeoX rope and a
        KV-cache store of the final k and the raw v at ``cache_loc``.

        An FP8 cache also returns FP8 q, matching the TRT-LLM quantization the
        attention backend would otherwise do in its own kernel. Cache scales
        must be unity. The returned k includes all tokens, even skipped slots.
        """
        q, k = self._slices(qkv)
        d = self._head_dim
        normed = [
            torch.nn.functional.rms_norm(
                t.reshape(-1, d), (d,), None, self._eps
            ).reshape(t.shape)
            for t in (q, k)
        ]
        if positions is not None:
            normed = list(
                self._rope_native(
                    normed, positions, cos_sin_cache, is_neox_style=is_neox_style
                )
            )
        if kv_store is not None:
            self._store_kv(qkv, normed, kv_store)
        return normed[0], normed[1]

    def _store_kv(self, qkv, normed: list, kv_store) -> None:
        """Reference KV-cache write; an FP8 pool saturates as the kernel does.

        Rewrites ``normed[0]`` to FP8 for an FP8 pool, as the kernel does.
        """
        k_cache, v_cache, cache_loc = kv_store
        page = k_cache.shape[2] if k_cache.dim() == 4 else 1
        slots = cache_loc[: qkv.shape[0]].long()
        if torch.any(slots >= k_cache.shape[0] * page):
            raise ValueError("KV cache slot out of bounds")
        # Slot zero is CUDA-graph padding; negative slots are SWA skip sentinels.
        live = slots > 0
        fp8 = k_cache.dtype == torch.float8_e4m3fn

        def cast(value):
            if fp8:
                value = value.float().clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            return value.to(k_cache.dtype)

        # HND pages [pages, heads, page, D]; slot rows are pages of one slot.
        pages = (-1, self._num_kv_heads, page, self._head_dim)
        heads = (-1, self._num_kv_heads, self._head_dim)
        p, o = slots[live] // page, slots[live] % page
        k_cache.view(pages)[p, :, o] = cast(normed[1][live]).view(heads)
        v_cache.view(pages)[p, :, o] = cast(self._v_slice(qkv)[live]).view(heads)
        if fp8:
            normed[0] = cast(normed[0])

    def _v_slice(self, qkv: torch.Tensor) -> torch.Tensor:
        q_size = self._num_q_heads * self._head_dim
        kv_size = self._num_kv_heads * self._head_dim
        return qkv[:, q_size + kv_size : q_size + 2 * kv_size]

    def forward_cpu(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
        indices_ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``forward_native`` with the per-head norm on sgl-kernel.

        Only the norm moves; rope and the KV store stay on the reference path,
        which is where the remaining CPU work for this op is.
        """
        if qkv.dtype not in (torch.bfloat16, torch.float16):
            return self.forward_native(
                qkv,
                positions,
                cos_sin_cache,
                kv_store,
                is_neox_style=is_neox_style,
            )

        q, k = self._slices(qkv)
        d = self._head_dim
        normed = [
            torch.ops.sgl_kernel.l2norm_cpu(t.reshape(-1, d), self._eps).reshape(
                t.shape
            )
            for t in (q, k)
        ]
        if positions is not None:
            normed = list(
                self._rope_native(
                    normed, positions, cos_sin_cache, is_neox_style=is_neox_style
                )
            )
        if kv_store is not None:
            self._store_kv(qkv, normed, kv_store)
        return normed[0], normed[1]

    def _rope_native(
        self, normed, positions, cos_sin_cache, is_neox_style: bool = False
    ):
        d = self._head_dim
        cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)  # [T, d/2]
        out = []
        for t in normed:
            if is_neox_style:
                x = t.float().reshape(t.shape[0], -1, d)
                x0, x1 = x.chunk(2, dim=-1)
                c = cos[:, None, :]
                s_ = sin[:, None, :]
                rot = torch.cat([x0 * c - x1 * s_, x1 * c + x0 * s_], dim=-1)
            else:
                x = t.float().reshape(t.shape[0], -1, d // 2, 2)
                c = cos[:, None, :, None]
                s_ = sin[:, None, :, None]
                x0, x1 = x[..., 0:1], x[..., 1:2]
                rot = torch.cat([x0 * c - x1 * s_, x0 * s_ + x1 * c], dim=-1)
            out.append(rot.reshape(t.shape).to(t.dtype))
        return out[0], out[1]

    def backend_eligible(
        self,
        backend: KernelBackend,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
        indices_ready: bool = False,
    ) -> bool:
        if not super().backend_eligible(backend, qkv):
            return False
        if backend is KernelBackend.JIT:
            return self._jit_eligible(qkv, positions, cos_sin_cache, kv_store)
        if backend is KernelBackend.HELION:
            return self._helion_eligible(
                qkv, positions, cos_sin_cache, kv_store, is_neox_style=is_neox_style
            )
        if backend is not KernelBackend.TRITON:
            return True
        if not (qkv.dim() == 2 and qkv.numel() > 0 and qkv.stride(-1) == 1):
            return False
        if kv_store is not None:
            # This store takes slot rows or HND pages [pages, heads, page, D].
            cache, heads, dim = kv_store[0], self._num_kv_heads, self._head_dim
            is_slot_rows = cache.dim() == 2 and cache.shape[1] == heads * dim
            is_hnd = (
                cache.dim() == 4 and cache.shape[1] == heads and cache.shape[3] == dim
            )
            if not (
                cache.dtype in (qkv.dtype, torch.float8_e4m3fn)
                and (is_slot_rows or is_hnd)
                and kv_store[1].shape == cache.shape
                and kv_store[1].dtype == cache.dtype
                and kv_store[2].shape[0] >= tokens_of(qkv)
            ):
                return False
        return positions is None or (
            cos_sin_cache.dtype == torch.float32
            and cos_sin_cache.shape[-1] == self._head_dim
            and self._head_dim % 2 == 0
        )

    def _jit_eligible(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> bool:
        if not (
            qkv.is_cuda
            and qkv.dim() == 2
            and qkv.stride(-1) == 1
            and qkv.dtype in (torch.bfloat16, torch.float16)
            and self._head_dim in (64, 128, 256)
        ):
            return False
        align = 8 if self._head_dim == 64 else 16
        elem_bytes = qkv.element_size()
        min_cols = (
            self._num_q_heads + self._num_kv_heads * (2 if kv_store is not None else 1)
        ) * self._head_dim
        if qkv.shape[1] < min_cols or qkv.data_ptr() % align != 0:
            return False
        if qkv.shape[0] > 1 and (
            qkv.stride(0) < qkv.shape[1] or (qkv.stride(0) * elem_bytes) % align != 0
        ):
            return False
        if positions is not None:
            if cos_sin_cache is None or not (
                positions.is_cuda
                and positions.device == qkv.device
                and positions.dim() == 1
                and positions.shape[0] == qkv.shape[0]
                and positions.is_contiguous()
                and positions.dtype in (torch.int32, torch.int64)
                and cos_sin_cache.is_cuda
                and cos_sin_cache.device == qkv.device
                and cos_sin_cache.dtype == torch.float32
                and cos_sin_cache.dim() == 2
                and cos_sin_cache.shape[0] > 0
                and cos_sin_cache.shape[1] == self._head_dim
                and cos_sin_cache.is_contiguous()
                and cos_sin_cache.data_ptr() % align == 0
            ):
                return False
        if kv_store is not None:
            k_cache, v_cache, cache_loc = kv_store
            kv_width = self._num_kv_heads * self._head_dim
            if not (
                k_cache.is_cuda
                and v_cache.is_cuda
                and cache_loc.is_cuda
                and k_cache.device == qkv.device
                and v_cache.device == qkv.device
                and cache_loc.device == qkv.device
                and k_cache.dtype == qkv.dtype
                and v_cache.dtype == qkv.dtype
                and k_cache.dim() == 2
                and v_cache.dim() == 2
                and k_cache.shape == v_cache.shape
                and k_cache.shape[1] == kv_width
                and k_cache.stride(-1) == 1
                and v_cache.stride(-1) == 1
                and k_cache.stride(0) == v_cache.stride(0)
                and k_cache.data_ptr() % align == 0
                and v_cache.data_ptr() % align == 0
                and cache_loc.dim() == 1
                and cache_loc.shape[0] >= qkv.shape[0]
                and cache_loc.is_contiguous()
                and cache_loc.dtype in (torch.int32, torch.int64)
            ):
                return False
            if k_cache.shape[0] > 1 and (
                k_cache.stride(0) < kv_width
                or (k_cache.stride(0) * elem_bytes) % align != 0
            ):
                return False
        return True

    def forward_jit(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
        indices_ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = qkv.shape[0]
        d = self._head_dim
        q_out = torch.empty(
            tokens, self._num_q_heads * d, dtype=qkv.dtype, device=qkv.device
        )
        k_out = torch.empty(
            tokens, self._num_kv_heads * d, dtype=qkv.dtype, device=qkv.device
        )
        if tokens == 0:
            return q_out, k_out
        module = _jit_qk_norm_rope_store_module(qkv.dtype, d)
        has_rope = positions is not None
        if kv_store is not None:
            k_cache, v_cache, cache_loc = kv_store
            slots = cache_loc if cache_loc.shape[0] == tokens else cache_loc[:tokens]
            if has_rope:
                fn = (
                    module.qk_norm_rope_neox_store
                    if is_neox_style
                    else module.run_norm_rope_store
                )
                fn(
                    qkv,
                    q_out,
                    k_out,
                    positions,
                    cos_sin_cache,
                    k_cache,
                    v_cache,
                    slots,
                    self._eps,
                )
            else:
                module.run_norm_store(
                    qkv, q_out, k_out, k_cache, v_cache, slots, self._eps
                )
        else:
            if has_rope:
                fn = (
                    module.qk_norm_rope_neox_no_store
                    if is_neox_style
                    else module.run_norm_rope
                )
                fn(qkv, q_out, k_out, positions, cos_sin_cache, self._eps)
            else:
                module.run_norm(qkv, q_out, k_out, self._eps)
        return q_out, k_out

    def forward_triton(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
        indices_ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_triton(
            qkv,
            positions,
            cos_sin_cache,
            kv_store,
            is_neox_style=is_neox_style,
            indices_ready=indices_ready,
        )

    def _forward_triton(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
        indices_ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the Triton implementation without model-specific dispatch."""

        tokens = qkv.shape[0]
        d = self._head_dim
        fp8_kv = kv_store is not None and kv_store[0].dtype == torch.float8_e4m3fn
        q_out = torch.empty(
            tokens,
            self._num_q_heads * d,
            dtype=torch.float8_e4m3fn if fp8_kv else qkv.dtype,
            device=qkv.device,
        )
        k_out = torch.empty(
            tokens, self._num_kv_heads * d, dtype=qkv.dtype, device=qkv.device
        )
        has_kv = kv_store is not None
        has_rope = positions is not None
        pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
        if has_rope:
            assert cos_sin_cache.is_contiguous() and positions.is_contiguous()
        if has_kv:
            k_cache, v_cache, cache_loc = kv_store
            assert k_cache.is_contiguous() and v_cache.is_contiguous()
            if not cache_loc.is_contiguous():
                # A contiguity copy launches immediately before this kernel, so
                # CACHE_LOC cannot be read ahead of gdc_wait().
                cache_loc = cache_loc.contiguous()
                indices_ready = False
            page = k_cache.shape[2] if k_cache.dim() == 4 else 1
        bd = triton.next_power_of_2(d)
        q_chunk, num_warps = _triton_config(self._num_q_heads)
        _qk_rms_norm_fwd_kernel[(tokens,)](
            qkv,
            q_out,
            k_out,
            positions if has_rope else qkv,
            cos_sin_cache if has_rope else qkv,
            k_cache if has_kv else qkv,
            v_cache if has_kv else qkv,
            cache_loc if has_kv else qkv,
            self._eps,
            qkv.stride(0),
            self._num_q_heads,
            self._num_kv_heads,
            d,
            bd,
            max(1, bd // 2),
            q_chunk,
            triton.next_power_of_2(self._num_kv_heads),
            HAS_ROPE=has_rope,
            HAS_KV_STORE=has_kv,
            FP8_KV_STORE=fp8_kv,
            IS_NEOX=is_neox_style,
            PAGE=page if has_kv else 1,
            INDICES_READY=indices_ready,
            num_warps=num_warps,
            **pdl,
        )
        return q_out, k_out

    def _helion_eligible(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
    ) -> bool:
        if is_neox_style:
            return False
        from sglang.kernels.jit.utils.helion_runtime import helion_supported

        return (
            helion_supported(qkv)
            and (
                kv_store is None
                or (kv_store[0].dtype == qkv.dtype and kv_store[0].dim() == 2)
            )
            and qkv.shape[0] > 0
            and qkv.dtype == torch.bfloat16
            and qkv.dim() == 2
            and qkv.stride(-1) == 1
            and self._head_dim == 64
            and positions is not None
            and cos_sin_cache is not None
            and self.backend_eligible(
                KernelBackend.TRITON,
                qkv,
                positions,
                cos_sin_cache,
                kv_store,
                is_neox_style=is_neox_style,
            )
        )

    def forward_helion(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
        kv_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_neox_style: bool = False,
        indices_ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Helion behind the existing fused operation boundary."""
        if is_neox_style:
            raise ValueError("Helion backend does not support NeoX RoPE")

        from sglang.kernels.jit.utils.helion_runtime import (
            run_pinned_helion,
        )
        from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store_helion import (
            QK_NORM_CONFIGS,
            _qk_norm_helion_kernel,
        )

        if kv_store is None:
            k_cache = v_cache = cache_loc = None
        else:
            k_cache, v_cache, cache_loc = kv_store
        return run_pinned_helion(
            _qk_norm_helion_kernel,
            QK_NORM_CONFIGS,
            (
                qkv,
                positions,
                cos_sin_cache,
                k_cache,
                v_cache,
                cache_loc,
                self._eps,
                self._num_q_heads,
                self._num_kv_heads,
                self._head_dim,
            ),
            num_tokens=qkv.shape[0],
            launch_pdl=is_arch_support_pdl(),
        )


def tokens_of(qkv: torch.Tensor) -> int:
    return qkv.shape[0]
