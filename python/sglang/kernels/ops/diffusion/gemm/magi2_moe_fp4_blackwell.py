# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 NVFP4 routed experts for SM100 and SM103 via FlashInfer CuTe DSL.

One set of packed weights serves both W4A4 and W4A16. The caller selects
protected steps and supplies audio/text spans in sequence-token coordinates.
"""

from __future__ import annotations

import functools
import threading
from contextlib import ExitStack, contextmanager
from typing import Literal

import torch
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.diffusion.common.platform import cuda_device_capability

MAGI2_SWIGLU7_ALPHA = 1.702
MAGI2_SWIGLU7_BETA = 1.0
MAGI2_SWIGLU7_LIMIT = 7.0

_NVFP4_E4M3_MAX = 448.0
_NVFP4_MAX = _NVFP4_E4M3_MAX * 6.0

# Blackwell (SM100/SM103) tuned CuTe-DSL tactics for MAGI-2 Base (D=512, I=2048, K=8).
_PREFERRED_W4A4_TACTIC = (
    128,
    ((128, 256), (1, 1), False),
    ((128, 128), (1, 2), False),
)

# Chunk size (in experts) for streaming w13 row reordering during load-time quantization.
# 64 experts of [4096, 512] BF16 uses ~256 MiB temporary VRAM regardless of total expert count.
_QUANT_EXPERT_CHUNK = 64

_EXACT_FP4_MATH_LOCK = threading.Lock()
_EXACT_FP4_MATH_USERS = 0
_EXACT_FP4_MATH_STACK = ExitStack()


@contextmanager
def _exact_fp4_weight_quant_scope():
    """Pin FlashInfer exact-math FP4 rounding during load-time weight quantization."""
    import os

    global _EXACT_FP4_MATH_USERS
    with _EXACT_FP4_MATH_LOCK:
        if _EXACT_FP4_MATH_USERS == 0:
            old = os.environ.get("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH")

            def _restore(prev: str | None = old) -> None:
                if prev is None:
                    os.environ.pop("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", None)
                else:
                    os.environ["FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"] = prev

            os.environ["FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"] = "1"
            _EXACT_FP4_MATH_STACK.callback(_restore)
        _EXACT_FP4_MATH_USERS += 1
    try:
        yield
    finally:
        with _EXACT_FP4_MATH_LOCK:
            _EXACT_FP4_MATH_USERS -= 1
            if _EXACT_FP4_MATH_USERS == 0:
                _EXACT_FP4_MATH_STACK.close()


@functools.lru_cache(maxsize=1)
def _flashinfer_blackwell_fp4_available() -> bool:
    try:
        from flashinfer import (  # noqa: F401
            CuteDslMoEWrapper,
            SfLayout,
            nvfp4_quantize,
        )
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout  # noqa: F401
        from flashinfer.fused_moe import ActivationType  # noqa: F401
        from flashinfer.quantization.nvfp4_quantization_utils import (  # noqa: F401
            NVFP44Over6Config,
        )

        return True
    except ImportError:
        return False


def _is_blackwell_datacenter(device: torch.device | int | None = None) -> bool:
    """True on NVIDIA SM100 (B200/GB200) and SM103 (B300/GB300) CUDA GPUs."""
    cap = cuda_device_capability(device)
    return cap in ((10, 0), (10, 3))


def magi2_blackwell_fp4_supported(
    device: torch.device | int | None = None,
    head_dim: int | None = None,
    intermediate_size: int | None = None,
) -> bool:
    return (
        _is_blackwell_datacenter(device)
        and all(
            n is None or (n > 0 and n % 128 == 0) for n in (head_dim, intermediate_size)
        )
        and _flashinfer_blackwell_fp4_available()
    )


def _nvfp4_4over6_weight_recipe():
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    return NVFP44Over6Config(e4m3_max=448, err_mode="MSE", err_use_fast_math=False)


def _nvfp4_4over6_act_recipe():
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    return NVFP44Over6Config(e4m3_max=448, err_mode="MSE", err_use_fast_math=True)


@triton.jit
def _reorder_w13_and_amax_kernel(
    w13_ptr,
    out_ptr,
    amax_ptr,
    two_i,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BF16_MAX: tl.constexpr = 3.3895313892515355e38,
):
    """Fused [gate|up] -> [up_grp, gate_grp] reorder + per-expert abs amax (nan_to_num)."""
    e = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    r = tl.arange(0, GROUP).to(tl.int64)
    d = tl.arange(0, BLOCK_D).to(tl.int64)
    local_max = 0.0
    base = e * two_i * D
    in_row_g = (g * GROUP + r) * 2
    in_row_u = in_row_g + 1
    out_row_u = g * (2 * GROUP) + r
    out_row_g = out_row_u + GROUP
    for d0 in tl.static_range(0, D, BLOCK_D):
        dd = d0 + d
        mask_d = dd < D
        vg = tl.load(
            w13_ptr + base + in_row_g[:, None] * D + dd[None, :],
            mask=mask_d[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        vu = tl.load(
            w13_ptr + base + in_row_u[:, None] * D + dd[None, :],
            mask=mask_d[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        tl.store(
            out_ptr + base + out_row_u[:, None] * D + dd[None, :],
            vu,
            mask=mask_d[None, :],
        )
        tl.store(
            out_ptr + base + out_row_g[:, None] * D + dd[None, :],
            vg,
            mask=mask_d[None, :],
        )
        ag = tl.abs(vg.to(tl.float32))
        au = tl.abs(vu.to(tl.float32))
        ag = tl.where(ag == ag, tl.minimum(ag, BF16_MAX), 0.0)
        au = tl.where(au == au, tl.minimum(au, BF16_MAX), 0.0)
        local_max = tl.maximum(local_max, tl.max(tl.maximum(ag, au)))
    # Non-negative FP32 shares strict total order with uint32.
    tl.atomic_max(amax_ptr + e, local_max.to(tl.uint32, bitcast=True))


@triton.jit
def _amax_3d_bf16_kernel(
    w_ptr,
    amax_ptr,
    n_elems_per_e,
    BLOCK: tl.constexpr,
    BF16_MAX: tl.constexpr = 3.3895313892515355e38,
):
    """Single-pass per-expert abs amax (nan_to_num) without materializing abs() copies."""
    e = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems_per_e
    v = (
        tl.load(w_ptr + e * n_elems_per_e + offs, mask=m, other=0.0)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    av = tl.abs(v)
    av = tl.where(av == av, tl.minimum(av, BF16_MAX), 0.0)
    mx = tl.max(av, axis=0)
    tl.atomic_max(amax_ptr + e, mx.to(tl.uint32, bitcast=True))


def _swizzled_sf_bytes_per_expert(m: int, k: int, sf_vec_size: int) -> int:
    m_tiles = (m + 127) // 128
    k_tiles = (k // sf_vec_size + 3) // 4
    return m_tiles * k_tiles * 512


def _pack_projection(weight: torch.Tensor, *, gate_up: bool):
    """Pack [experts, M, K] with one global scale per expert and 128x4 block scales."""
    from flashinfer import SfLayout, nvfp4_quantize

    try:
        from flashinfer import scaled_fp4_grouped_quantize
    except ImportError:
        scaled_fp4_grouped_quantize = None

    experts, m, k = weight.shape
    device = weight.device
    q = torch.empty((experts, m, k // 2), dtype=torch.uint8, device=device)
    sf = torch.empty(
        (experts, _swizzled_sf_bytes_per_expert(m, k, 16)),
        dtype=torch.uint8,
        device=device,
    )
    scale = torch.empty(experts, dtype=torch.float32, device=device)
    recipe = _nvfp4_4over6_weight_recipe()
    chunk = min(_QUANT_EXPERT_CHUNK, experts)
    if gate_up:
        reordered = torch.empty((chunk, m, k), device=device, dtype=torch.bfloat16)
    amax = torch.empty(chunk, device=device, dtype=torch.uint32)
    lengths = torch.full((chunk,), m, device=device, dtype=torch.int32)
    for start in range(0, experts, _QUANT_EXPERT_CHUNK):
        src = weight[start : start + chunk].contiguous()
        n = src.shape[0]
        dst = slice(start, start + n)
        peak = amax[:n].zero_()
        if gate_up:
            # Convert alternating gate/up rows to [64 up, 64 gate] blocks.
            w = reordered[:n]
            _reorder_w13_and_amax_kernel[(n, m // 128)](
                src,
                w,
                peak,
                m,
                D=k,
                GROUP=64,
                BLOCK_D=128,
                num_warps=4,
            )
        else:
            w = src.bfloat16()
            _amax_3d_bf16_kernel[(n, triton.cdiv(m * k, 4096))](
                w,
                peak,
                m * k,
                BLOCK=4096,
                num_warps=4,
            )
        scale[dst].copy_(peak.view(torch.float32).clamp_min(1e-12) / _NVFP4_MAX)
        inv = 1.0 / scale[dst]
        if scaled_fp4_grouped_quantize is not None:
            codes, blocks = scaled_fp4_grouped_quantize(
                w, lengths[:n], inv, nvfp4_4over6=recipe
            )
            q[dst].copy_(codes.permute(2, 0, 1))
            sf[dst].copy_(
                blocks.view(torch.uint8).permute(5, 2, 4, 0, 1, 3).reshape(n, -1)
            )
            del codes, blocks
        else:
            # FlashInfer builds without grouped quantization use the same recipe.
            for i in range(n):
                codes, blocks = nvfp4_quantize(
                    w[i],
                    inv[i : i + 1],
                    sfLayout=SfLayout.layout_128x4,
                    backend="cute-dsl",
                    nvfp4_4over6=recipe,
                )
                q[start + i].copy_(codes)
                sf[start + i].copy_(blocks.view(torch.uint8).reshape(-1))
    return q, sf.view(experts * m, k // 16), scale


@torch.no_grad()
def quantize_magi2_experts_nvfp4(w13: torch.Tensor, w2: torch.Tensor):
    """Stream expert weights in batches of 64, bounding the BF16 reorder workspace."""
    if w13.ndim != 3 or not w13.is_cuda or w2.device != w13.device:
        raise ValueError("Expected expert weights on one CUDA device")
    e, rows, d = w13.shape
    if rows % 256 or d % 128 or w2.shape != (e, d, rows // 2):
        raise ValueError(
            f"Expected 128-aligned [E,2I,D] and [E,D,I], got {w13.shape} and {w2.shape}"
        )
    with _exact_fp4_weight_quant_scope():
        return (
            *_pack_projection(w13, gate_up=True),
            *_pack_projection(w2, gate_up=False),
        )


@functools.lru_cache(maxsize=None)
def _get_cutedsl_moe_wrapper(
    device_index: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    quant_mode: Literal["w4a4", "w4a16"],
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
):
    """Reuse the runner across sequential layers with the same shape and device."""
    from flashinfer import CuteDslMoEWrapper
    from flashinfer.fused_moe import ActivationType

    # Fused finalize uses unordered atomic reductions. The separate unpermute
    # is deterministic and does not require FlashInfer's internal CUDA graphs.
    with torch.inference_mode(False):
        return CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            quant_mode=quant_mode,
            use_cuda_graph=False,
            use_fused_finalize=False,
            swap_ab=False,
            sf_vec_size=16,
            activation_type=ActivationType.Swiglu.value,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            device=f"cuda:{device_index}",
        )


_MOE_TACTIC_CACHE = {}


def _w4a4_tactic(wrapper, inputs):
    key = (id(wrapper), inputs[0].shape[0] >= 1024)
    if key not in _MOE_TACTIC_CACHE:
        try:
            valid = wrapper._runner.get_valid_tactics(inputs, None)
        except (AttributeError, TypeError, RuntimeError, ValueError):
            # The private tactic query varies across FlashInfer releases.
            valid = ()
        _MOE_TACTIC_CACHE[key] = (
            _PREFERRED_W4A4_TACTIC if _PREFERRED_W4A4_TACTIC in valid else None
        )
    return _MOE_TACTIC_CACHE[key]


class Magi2BlackwellFp4Experts(nn.Module):
    """One rank's experts, routed with token-major rank-local expert IDs."""

    # FlashInfer unpermute indexes rows * top_k * D with signed int32.
    # The 480k bound also keeps W4A16 below the CuTe DSL kernel grid limit.
    _DET_MAX_ROWS = 480_000

    def __init__(
        self,
        *,
        num_heads: int,
        num_experts_per_head: int,
        head_dim: int,
        intermediate_size: int,
        packed: tuple[torch.Tensor, ...],
        swiglu_alpha: float = MAGI2_SWIGLU7_ALPHA,
        swiglu_beta: float = MAGI2_SWIGLU7_BETA,
        swiglu_limit: float = MAGI2_SWIGLU7_LIMIT,
        w4a16_early_steps: int,
    ):
        super().__init__()
        w1_q, w1_sf_swizzled, w1_scale_2, w2_q, w2_sf_swizzled, w2_scale_2 = packed
        self.num_heads = num_heads
        self.num_experts_per_head = num_experts_per_head
        self.num_local_experts = num_heads * num_experts_per_head
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.swiglu_alpha = float(swiglu_alpha)
        self.swiglu_beta = float(swiglu_beta)
        self.swiglu_limit = float(swiglu_limit)
        self.w4a16_early_steps = max(0, int(w4a16_early_steps))

        dev = w1_q.device
        self.register_buffer("w1_q", w1_q.contiguous())
        self.register_buffer("w1_sf_swizzled", w1_sf_swizzled.contiguous())
        self.register_buffer("w2_q", w2_q.contiguous())
        self.register_buffer("w2_sf_swizzled", w2_sf_swizzled.contiguous())

        # Bake the exact SwiGLU7 output bound into fc2_input_scale and w2_alpha
        # for steady-state W4A4, and retain w2_scale_2 (4 KiB) for zero-VRAM W4A16.
        bound = self.swiglu_limit * (self.swiglu_limit + self.swiglu_beta)
        fc2_s2 = bound / _NVFP4_MAX
        w2_s2_f = w2_scale_2.float().contiguous()
        self.register_buffer("w1_scale_2", w1_scale_2.float().contiguous())
        self.register_buffer("w2_scale_2", w2_s2_f)
        self.register_buffer("w2_alpha", (w2_s2_f * fc2_s2).contiguous())
        self.register_buffer(
            "fc2_input_scale",
            torch.full((1,), 1.0 / fc2_s2, device=dev, dtype=torch.float32),
        )
        self._act_4over6_recipe = _nvfp4_4over6_act_recipe()

        # Cached zero-copy 6D MMA views (invalidated automatically if data_ptr changes).
        self._mma_cache_key: tuple[int, int] | None = None
        self._w1_sf_mma: torch.Tensor | None = None
        self._w2_sf_mma: torch.Tensor | None = None

    def _mma_scale_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        key = (self.w1_sf_swizzled.data_ptr(), self.w2_sf_swizzled.data_ptr())
        if key != self._mma_cache_key:
            from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

            self._w1_sf_mma = convert_sf_to_mma_layout(
                self.w1_sf_swizzled,
                m=2 * self.intermediate_size,
                k=self.head_dim,
                num_groups=self.num_local_experts,
                sf_vec_size=16,
            )
            self._w2_sf_mma = convert_sf_to_mma_layout(
                self.w2_sf_swizzled,
                m=self.head_dim,
                k=self.intermediate_size,
                num_groups=self.num_local_experts,
                sf_vec_size=16,
            )
            self._mma_cache_key = key
        return self._w1_sf_mma, self._w2_sf_mma

    def _apply(self, fn, recurse: bool = True):
        # Probe fn on a 0-element uint8 tensor per buffer so device moves, meta
        # moves, and share_memory_() work cleanly while NEVER altering packed
        # uint8 / FP32 scale dtypes (e.g. .bfloat16()).
        moved = False
        for key, buf in list(self._buffers.items()):
            if buf is None:
                continue
            probe = fn(torch.empty(0, dtype=torch.uint8, device=buf.device))
            new_buf = buf
            if probe.device != buf.device:
                moved = True
                if probe.device.type == "meta" or buf.is_meta:
                    new_buf = torch.empty_like(buf, device=probe.device)
                else:
                    new_buf = buf.to(device=probe.device)
            if probe.is_shared() and not new_buf.is_shared():
                new_buf = new_buf.share_memory_()
            self._buffers[key] = new_buf
        if moved:
            self._mma_cache_key = None
            self._w1_sf_mma = None
            self._w2_sf_mma = None
        return self

    def _run_chunk(self, x, ids, weights, *, w4a16: bool):
        w1_sf, w2_sf = self._mma_scale_views()
        wrapper = _get_cutedsl_moe_wrapper(
            x.device.index,
            self.num_local_experts,
            ids.shape[1],
            self.head_dim,
            self.intermediate_size,
            "w4a16" if w4a16 else "w4a4",
            self.swiglu_alpha,
            self.swiglu_beta,
            self.swiglu_limit,
        )
        if w4a16:
            return wrapper.run(
                x,
                None,
                ids,
                weights,
                self.w1_q,
                w1_sf,
                self.w1_scale_2,
                None,
                self.w2_q,
                w2_sf,
                self.w2_scale_2,
            )
        from flashinfer import SfLayout, nvfp4_quantize

        # Avoid a full BF16 abs() copy. Each chunk uses its own activation scale.
        amax = (
            torch.linalg.vector_norm(x.reshape(-1), ord=float("inf"))
            .float()
            .clamp_min(1e-12)
        )
        x_s2 = amax * (1.0 / _NVFP4_MAX)
        x_q, x_sf = nvfp4_quantize(
            x,
            (1.0 / x_s2).reshape(1),
            sfLayout=SfLayout.layout_linear,
            backend="cute-dsl",
            nvfp4_4over6=self._act_4over6_recipe,
        )
        inputs = [
            x_q,
            x_sf.unsqueeze(-1),
            ids,
            weights,
            self.w1_q,
            w1_sf,
            self.w1_scale_2 * x_s2,
            self.fc2_input_scale,
            self.w2_q,
            w2_sf,
            self.w2_alpha,
        ]
        return wrapper.run(
            *inputs, tactic=_w4a4_tactic(wrapper, inputs), nvfp4_4over6=None
        )

    def _run(self, x, ids, weights, *, w4a16: bool):
        max_rows = min(
            self._DET_MAX_ROWS, ((1 << 31) - 1) // (self.head_dim * ids.shape[1])
        )
        if len(x) <= max_rows:
            return self._run_chunk(x, ids, weights, w4a16=w4a16)
        out = torch.empty_like(x)
        for start in range(0, len(x), max_rows):
            sl = slice(start, start + max_rows)
            out[sl] = self._run_chunk(x[sl], ids[sl], weights[sl], w4a16=w4a16)
        return out

    @staticmethod
    def _normalize_nonvideo_ranges(
        num_seq: int,
        tail_start: int = 0,
        tail_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> tuple[tuple[int, int], ...]:
        """Normalize ``(tail_start, tail_ranges)`` into sorted disjoint spans in ``[0, num_seq)``."""
        if num_seq <= 0:
            return ()
        if tail_ranges is not None:
            merged: list[tuple[int, int]] = []
            for lo, hi in sorted(tail_ranges):
                lo_c = max(0, min(int(lo), num_seq))
                hi_c = max(0, min(int(hi), num_seq))
                if lo_c >= hi_c:
                    continue
                if merged and lo_c <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], hi_c))
                else:
                    merged.append((lo_c, hi_c))
            return tuple(merged)
        if 0 < tail_start < num_seq:
            return ((int(tail_start), num_seq),)
        return ()

    def forward(
        self,
        tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        early_step: bool = False,
        nonvideo_tail_start: int = 0,
        nonvideo_tail_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> torch.Tensor:
        """Run [T*H, D] rows with rank-local [T*H, K] routing and token spans in [0,T)."""
        if not tokens.numel():
            return torch.empty_like(tokens)
        if not (
            tokens.is_cuda
            and tokens.dtype == torch.bfloat16
            and self.w1_q.device == tokens.device
        ):
            raise ValueError(
                "NVFP4 experts and BF16 tokens must reside on the same CUDA device"
            )
        if (
            tokens.ndim != 2
            or tokens.shape[1] != self.head_dim
            or len(tokens) % self.num_heads
        ):
            raise ValueError("Expected token-major [T*H,D] activations")
        if (
            topk_ids.ndim != 2
            or len(topk_ids) != len(tokens)
            or topk_ids.shape != topk_weights.shape
            or not topk_ids.shape[1]
        ):
            raise ValueError("Expected token-major [T*H,K] routing")
        x = tokens.contiguous()
        ids = topk_ids.int().contiguous()
        weights = topk_weights.float().contiguous()
        if early_step:
            return self._run(x, ids, weights, w4a16=True)

        h = self.num_heads
        n = len(x) // h
        protected = self._normalize_nonvideo_ranges(
            n, nonvideo_tail_start, nonvideo_tail_ranges
        )
        if not protected or protected == ((0, n),):
            return self._run(x, ids, weights, w4a16=bool(protected))

        # Keep video spans together so they share the same W4A4 scale and
        # chunk boundaries, even when a reference splits the video sequence.
        video = []
        cursor = 0
        for lo, hi in protected:
            if cursor < lo:
                video.append((cursor, lo))
            cursor = hi
        if cursor < n:
            video.append((cursor, n))

        out = torch.empty_like(x)
        for spans, w4a16 in ((video, False), (protected, True)):
            slices = [slice(lo * h, hi * h) for lo, hi in spans]
            if len(slices) == 1:
                # The common [video | audio | text] case requires no gather.
                sl = slices[0]
                out[sl] = self._run(x[sl], ids[sl], weights[sl], w4a16=w4a16)
                continue
            gathered = [torch.cat([a[sl] for sl in slices]) for a in (x, ids, weights)]
            result = self._run(*gathered, w4a16=w4a16)
            offset = 0
            for sl in slices:
                length = sl.stop - sl.start
                out[sl] = result[offset : offset + length]
                offset += length
            del gathered, result
        return out
