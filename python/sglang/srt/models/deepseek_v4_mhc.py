"""DeepSeek-V4.1 manifold-constrained hyper-connections (mHC).

The residual is ``R [T, hc_mult, hidden]`` -- hc_mult parallel streams per token --
and each sublayer is wrapped in a hyper-connection (DeepSeek's ``attn_hc`` and
``ffn_hc``) carrying a ``(pre, post, comb)`` triplet. Per hyper-connection:

    1. mix stats  predict ``(pre, post, comb)`` from ``R``
    2. combine    collapse the streams with the PREVIOUS triplet's ``pre``, then norm
    3. sublayer   attention or MoE, including its tensor-parallel reduction
    4. post       ``R'[i] = post[i] * y + sum_j comb[j][i] * R[j]``

Step 1's ``pre`` is consumed by step 2 of the *next* hyper-connection -- the lag
that lets step 1 run beside steps 2-3 and makes V4's fused post+pre inexpressible.
``attn_hc -> ffn_hc`` stays inside a layer; ``ffn_hc -> attn_hc`` crosses layers,
where an Engram or a row selection can replace ``R`` (`with_residual`/`take_rows`).

The layer owns parameters, parallelism and token-range policy; this module owns
the kernel dispatch.

TODO: move dsv4 MHC into the same abstraction
"""

from __future__ import annotations

import os
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    NamedTuple,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.layernorm.mhc_mega import mhc_mega_boundary
from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
    MAX_ROWS as DECODE_POST_COMBINE_MAX_ROWS,
)
from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import (
    mhc_post_combine_norm_decode,
)
from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.communication import ar_fusion
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    deepgemm_mxfp8_linear_input,
    deepgemm_pair_takes_flashinfer,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner import compile_in_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.models.deepseek_v2 import MoEOutput
from sglang.srt.runtime_context import get_forward, get_parallel, get_platform
from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu, is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.communication.dp_moe_scatter_mhc import MoeScatteredSlots

_is_gfx95_supported = is_gfx95_supported()
_is_hip = is_hip()
_is_npu = is_npu()
_is_xpu = is_xpu()


# The fused all-reduce epilogues have world-size-templated kernels for TP2 and TP4.
_FUSED_MHC_TP_SIZES = (2, 4)
FUSED_MXFP8_PRODUCER_MAX_ROWS = 2048


def fused_mxfp8_rows(rows: int) -> bool:
    """Batches the fused MXFP8 producers cover: decode and verify, and prefill
    (a prefill graph captures with the extend flag cleared, so its scope counts)."""
    fwd = get_forward()
    if rows <= 0 or fwd.sp_active:
        return False
    if fwd.is_extend_in_batch or is_in_prefill_graph_scope():
        return True
    return rows <= FUSED_MXFP8_PRODUCER_MAX_ROWS


def empty_deepgemm_mxfp8_scales(
    rows: int, cols: int, device, flashinfer: bool = False
) -> torch.Tensor:
    """Empty UE8M0 scales for ``rows`` x ``cols`` fp8 data from a DeepGEMM producer:
    DeepGEMM-packed, or ``[ceil(rows / 128), cols / 128, 32, 4]`` int32 in
    FlashInfer's 128x4 layout."""
    if flashinfer:
        return torch.empty(
            (-(-rows // 128), cols // 128, 32, 4), device=device, dtype=torch.int32
        )
    return create_per_token_group_quant_fp8_output_scale(
        (rows, cols),
        device,
        32,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def empty_deepgemm_mxfp8_pair(
    rows: int, cols: int, device, flashinfer: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Empty fp8 rows and UE8M0 scales for a DeepGEMM producer to fill."""
    data = torch.empty((rows, cols), device=device, dtype=torch.float8_e4m3fn)
    return data, empty_deepgemm_mxfp8_scales(rows, cols, device, flashinfer=flashinfer)


def fused_mhc_tp_ok(tp_size: int) -> bool:
    return tp_size in _FUSED_MHC_TP_SIZES


# ---------------------------------------------------------------------------
# What a layer hands this module
# ---------------------------------------------------------------------------

HcTriplet = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


MHC_POST_MULT_VALUE = 2.0


class Sm90HcRows(msgspec.Struct, frozen=True):
    """Row thresholds of the DeepSeek-V4.1 SM90 mHC path (`HcConfig.sm90`). Each
    picks between kernels that write the same bits, so it moves only time; a
    None minimum never takes the kernel."""

    partial_v2_min: Optional[int]
    partial_wgmma_min: Optional[int]
    stats_stream_max: int
    combine_norm_min: Optional[int]
    post_combine_norm_min: Optional[int]
    post_split_h_max: int


# Measured on H20 at the V4.1 shapes (hidden 5120, hc_mult 4); kernels on Triton 3.8.
_SM90_ROWS_H20 = Sm90HcRows(
    partial_v2_min=2,
    partial_wgmma_min=128,
    stats_stream_max=384,
    combine_norm_min=1024,
    post_combine_norm_min=2048,
    post_split_h_max=384,
)
_SM90_ROWS = {"NVIDIA H20": _SM90_ROWS_H20, "NVIDIA H20-3e": _SM90_ROWS_H20}
# Untuned SM90 parts: the production partial, upstream's 64-row stats stream and
# split-h post, and no norm folds.
_SM90_ROWS_DEFAULT = Sm90HcRows(
    partial_v2_min=None,
    partial_wgmma_min=None,
    stats_stream_max=64,
    combine_norm_min=None,
    post_combine_norm_min=None,
    post_split_h_max=64,
)


def sm90_hc_rows(device_name: str) -> Sm90HcRows:
    return _SM90_ROWS.get(device_name, _SM90_ROWS_DEFAULT)


class HcConfig(NamedTuple):
    """Everything about a layer's mHC that is fixed for the model's lifetime."""

    mult: int
    sinkhorn_iters: int
    eps: float
    rms_eps: float
    hidden: int
    pre_from_prev: bool
    cp_prefill: bool
    # Set with dsv41_sm90_on("mhc"): exact tf32x3 stats with the TileLang sinkhorn
    # and posts fused with the next collapse; None keeps the upstream kernels.
    sm90: Optional[Sm90HcRows] = None


class HcSubLayer(NamedTuple):
    """One hyper-connection's fixed material. Holds the layer's Parameters by
    reference; a plain tuple registers nothing, so checkpoint keys stay put."""

    cfg: HcConfig
    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    norm: RMSNorm
    tf32_parts: Optional[Any] = None
    bf16_parts: Optional[Any] = None


# ---------------------------------------------------------------------------
# How far the previous hyper-connection got toward the next sublayer's input
# ---------------------------------------------------------------------------


class HcNormed(NamedTuple):
    """Summed and normed; the sublayer can take these rows as they are."""

    rows: torch.Tensor


class HcQuantized(NamedTuple):
    """Normed, and already quantized for the sublayer's first projection."""

    rows: torch.Tensor
    # An Mxfp8SwizzledInput (FlashInfer 128x4), a DeepGEMM-packed (fp8, scale) pair,
    # or a block-32 UE8M0 (fp8, fp32 MN-major scale) pair.
    pair: Tuple[torch.Tensor, torch.Tensor]


def _is_block32_ue8m0_pair(pair: Tuple[torch.Tensor, torch.Tensor]) -> bool:
    # The MXFP8 layouts pack UE8M0 bytes (uint8 / int32); only block-32 scales are fp32.
    return not isinstance(pair, Mxfp8SwizzledInput) and pair[1].dtype == torch.float32


class HcCombined(NamedTuple):
    """Summed but not normed (the SM90 fused post below the norm-fold rows); the
    receiver applies its own norm."""

    rows: torch.Tensor


HcPreOutput: TypeAlias = Union[HcNormed, HcQuantized, HcCombined]
"""The next sublayer's input, built by the previous post; a receiver skips the
collapse (and ``pre``). Normed unless it is an `HcCombined`."""


class AttnOutput(NamedTuple):
    """Attention's wo_b rows with the TP reduction left to the fused post."""

    partial: torch.Tensor


# ---------------------------------------------------------------------------
# The real parameters: what crosses from one hyper-connection to the next
# ---------------------------------------------------------------------------


class HcPending(NamedTuple):
    """A post not run yet; the residual it would produce is implied. The backward
    counterpart of `HcPreOutput`: the HIP boundary kernel takes both and runs the
    previous post, this triplet and this collapse in one launch."""

    rows: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


class HcState(msgspec.Struct):
    """The mHC state of the stream between two hyper-connections.

    ``streams`` is the residual ``R``, or -- out of the HIP fused boundary -- the
    post that would rebuild it, still outstanding. Mutable for one reason:
    `release` must empty a consumed state in every frame that still binds it.
    """

    streams: Union[torch.Tensor, HcPending, None]
    pre: Optional[torch.Tensor] = None
    input: Optional[HcPreOutput] = None
    stats: Optional[HcTriplet] = None

    def release(self) -> None:
        """Empty the state at its last reader, the combine; the residual the post
        still needs lives on through the caller's alias. Stale holders -- above
        all the model loop's binding across the layer call -- then stop pinning
        the dead residual through the next sublayer."""
        self.streams = None
        self.pre = None
        self.input = None
        self.stats = None

    @property
    def residual(self) -> torch.Tensor:
        """The materialized streams; run an outstanding post first (`materialized`)."""
        assert isinstance(self.streams, torch.Tensor)
        return self.streams

    def materialized(self, cfg: HcConfig) -> HcState:
        """Run the outstanding post, if any; residual readers call this first."""
        if not isinstance(self.streams, HcPending):
            return self
        p = self.streams
        return HcState(post(cfg, p.rows, p.residual, p.post, p.comb), self.pre)

    def with_residual(self, residual: torch.Tensor) -> HcState:
        """The residual was rewritten: drop ``input`` and ``stats``, both computed
        from the old rows; ``pre`` weights streams, not rows, so it survives."""
        return HcState(residual, self.pre)

    def take_rows(self, rows: Callable[[torch.Tensor], torch.Tensor]) -> HcState:
        """Keep only the rows ``rows`` selects -- the late-layer tail's narrowing.
        A normed or combined ``input`` and the ``stats`` are per row, so they are
        narrowed with the residual; a quantized input is dropped (its MXFP8 scales
        are swizzled per 128-row tile) and the next combine rebuilds it. A block-32
        pair is dropped alone (its scale columns are padded to the old row count);
        its rows are narrowed like a normed input, as they were before the pair."""
        pre = None if self.pre is None else rows(self.pre)
        assert self.streams is not None
        if isinstance(self.streams, HcPending):  # HIP-only path
            return HcState(HcPending(*(rows(t) for t in self.streams)), pre)
        input = None
        if isinstance(self.input, (HcNormed, HcCombined)):
            input = type(self.input)(rows(self.input.rows))
        elif isinstance(self.input, HcQuantized) and _is_block32_ue8m0_pair(
            self.input.pair
        ):
            input = HcNormed(rows(self.input.rows))
        stats = None if self.stats is None else tuple(rows(t) for t in self.stats)
        return HcState(rows(self.streams), pre, input, stats)


# ---------------------------------------------------------------------------
# The plan: how a hyper-connection intends to run its post
# ---------------------------------------------------------------------------


class HcNextBoundary(NamedTuple):
    """What the next hyper-connection can take off this one's post; resolved after
    weights load. None where the seam is closed (last layer, Engram)."""

    # None: the receiver takes the collapse as it is and applies no norm.
    norm: Optional[RMSNorm]
    accepts_mxfp8: bool
    norm_fusable: bool
    hc: Optional[HcSubLayer] = None
    accepts_mxfp8_deepgemm: bool = False
    mega_moe_input: Optional[Callable[[torch.Tensor], Any]] = None
    extend: bool = False
    # The sublayer's first projection takes block32_act_quant_ue8m0_mn_major's pair.
    accepts_block32_ue8m0: bool = False


def is_local_extend(forward_batch: Optional[ForwardBatch]) -> bool:
    if forward_batch is None:
        return False
    mode = forward_batch.forward_mode
    return mode.is_extend() and not mode.is_target_verify()


def fused_block32_quant_on(cfg: HcConfig) -> bool:
    """Whether the SM90 decode post may also quantize the next attention's input
    (`_post_fusion_sm90`); the attention then says whether it takes the pair."""
    return (
        cfg.sm90 is not None
        and dsv41_sm90_on("mhc")
        and dsv41_sm90_on("fp8_gemm")
        and os.environ.get("SGLANG_OPT_DSV41_SM90_MHC_FUSED_B32_QUANT", "1")
        .strip()
        .lower()
        not in ("0", "false", "no", "off")
        # Compiling, a bf16 block-32 linear takes its Triton GEMM and a pair does not.
        and not torch._dynamo.is_compiling()
    )


# The V4.1 draft head: its input is the collapse of the last FFN's streams.
HEAD_COLLAPSE = HcNextBoundary(norm=None, accepts_mxfp8=False, norm_fusable=False)


def is_deferred_finalize(routed) -> bool:
    """Whether a `MoEOutput` really carries an unfinalized handle for the post."""
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
    )

    return isinstance(routed, FlashInferTrtllmDeferredFinalizeOutput)


def mega_moe_input_of(
    layer, forward_batch: Optional[ForwardBatch]
) -> Optional[Callable[[torch.Tensor], Any]]:
    if not envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get():
        return None
    mlp = getattr(layer, "mlp", None)
    if not hasattr(mlp, "mega_shared_l1_weights"):
        return None
    from sglang.srt.layers.moe.mega_moe import mega_moe_input_target

    return partial(mega_moe_input_target, mlp, forward_batch=forward_batch)


def make_boundary(
    norm: RMSNorm,
    *,
    accepts_mxfp8: bool,
    hc: Optional[HcSubLayer] = None,
    accepts_mxfp8_deepgemm: bool = False,
    mega_moe_input: Optional[Callable[[torch.Tensor], Any]] = None,
    extend: bool = False,
    accepts_block32_ue8m0: bool = False,
) -> HcNextBoundary:
    """Can this hyper-connection's norm fold into the previous post, and does its
    sublayer take a pre-quantized input."""
    return HcNextBoundary(
        norm=norm,
        accepts_mxfp8=accepts_mxfp8,
        norm_fusable=(
            not norm.cast_x_before_out_mul
            and norm.variance_size_override is None
            and norm.weight.dtype == torch.bfloat16
            # TODO: support other norm shape
            and norm.weight.shape == (5120,)
            and norm.weight.is_contiguous()
        ),
        hc=hc,
        accepts_mxfp8_deepgemm=accepts_mxfp8_deepgemm,
        mega_moe_input=mega_moe_input,
        extend=extend,
        accepts_block32_ue8m0=accepts_block32_ue8m0,
    )


# ---------------------------------------------------------------------------
# Step 1 -- the mix GEMM and the triplet it splits into
# ---------------------------------------------------------------------------


def use_stats_stream(cfg: HcConfig, forward_batch: ForwardBatch, x: torch.Tensor):
    if not cfg.pre_from_prev:
        return False
    decode_like = forward_batch.forward_mode.is_decode() or (
        forward_batch.forward_mode.is_target_verify() and x.shape[0] > 0
    )
    if cfg.sm90 is not None:
        return decode_like and 0 < x.shape[0] <= cfg.sm90.stats_stream_max
    return decode_like and (
        not get_platform().is_sm90
        or x.shape[0] == 1
        or (forward_batch.forward_mode.is_decode() and 1 < x.shape[0] <= 64)
    )


def mix_stats(
    hc: HcSubLayer, x: torch.Tensor, stats_stream: Optional[torch.cuda.Stream] = None
) -> HcTriplet:
    """Predict the triplet on the caller's stream or the stats stream."""
    if stats_stream is None:
        return _mix_stats_impl(hc, x)
    main_stream = torch.cuda.current_stream()
    # x is the residual, alive until the post that joins this stream; the SM90 path
    # does not record it, which would pin every layer's residual in the graph pool.
    if hc.cfg.sm90 is None:
        x.record_stream(stats_stream)
    with torch.cuda.stream(stats_stream):
        coefficients = _mix_stats_impl(hc, x)
    for coefficient in coefficients:
        coefficient.record_stream(main_stream)
    return coefficients


def mix_stats_from_state(
    hc: HcSubLayer,
    residual: torch.Tensor,
    state: HcState,
    stats_stream: Optional[torch.cuda.Stream] = None,
) -> HcTriplet:
    """``mix_stats``, unless the combine already stashed the triplet.

    The NPU combine (``mhc_pre_dpskv4``, see ``_npu_combine_premix``) predicts
    this sublayer's ``(pre, post, comb)`` as a by-product and parks it on
    ``state.stats``.  This consumes the fused operator's coefficients exactly
    like the target model does (``precomputed=state.stats`` through
    ``run_attn_post`` / ``run_moe_post``), so the draft and the target run the
    same operator; re-predicting would take the CUDA-only sinkhorn path, which
    has no Ascend implementation.  Every other platform leaves ``state.stats``
    unset, so this lands on plain ``mix_stats`` there.
    """
    if state.stats is not None:
        return state.stats
    return mix_stats(hc, residual, stats_stream)


def _mix_stats_impl(hc: HcSubLayer, x: torch.Tensor) -> HcTriplet:
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats,
        hc_mix_stats_sinkhorn,
        hc_split_sinkhorn,
    )

    cfg = hc.cfg

    x_flat = x.flatten(1)
    if cfg.sm90 is not None and x.shape[0] > 1 and x.dtype == torch.bfloat16:
        return _mix_stats_sm90(hc, x_flat)

    from sglang.srt.batch_invariant_ops import (
        is_batch_invariant_mode_enabled,
    )

    parts = bf16_parts = None
    hopper_medium = get_platform().is_sm90 and 32 <= x_flat.shape[0] < 4096
    if (
        x.is_cuda
        and x_flat.shape[0] >= 32
        and x_flat.is_contiguous()
        and (
            get_platform().is_sm100 or get_platform().is_sm90 or get_platform().is_sm120
        )
        and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        and not is_batch_invariant_mode_enabled()
    ):
        parts, bf16_parts = hc.tf32_parts, hc.bf16_parts

    bf16_decode_grid = (
        bf16_parts is not None
        and get_platform().is_sm100
        and get_platform().device_sm != 107
        and x_flat.shape[0] <= 256
    )
    use_bf16_projection = bf16_parts is not None and (
        hopper_medium or bf16_decode_grid or 4096 <= x_flat.shape[0] <= 65536
    )
    hopper_fused_stats = get_platform().is_sm90 and (
        x.shape[0] == 1 or (bf16_parts is not None and 32 <= x.shape[0] <= 65536)
    )
    # gfx950 uses the fused Triton port at every row count (MI350X).
    use_fused_stats = _is_gfx95_supported or (
        torch.version.cuda is not None
        and (get_platform().is_blackwell or hopper_fused_stats)
    )
    if x.is_cuda and use_fused_stats and x.dtype == torch.bfloat16:
        # The default split-K/Sinkhorn fusion preserves batch invariance;
        # compensated projections above are disabled in batch-invariant mode.
        if use_bf16_projection:
            from sglang.kernels.ops.layernorm.mhc import (
                hc_mix_stats_sinkhorn_bf16x3,
            )

            pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
                x_flat,
                bf16_parts,
                hc.scale,
                hc.base,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
                decode_grid=bf16_decode_grid,
            )
        elif parts is not None:
            from sglang.kernels.ops.layernorm.mhc import (
                hc_mix_stats_sinkhorn_deepgemm,
            )

            pre, post, comb = hc_mix_stats_sinkhorn_deepgemm(
                x_flat,
                parts,
                hc.scale,
                hc.base,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
            )
        else:
            pre, post, comb = hc_mix_stats_sinkhorn(
                x_flat,
                hc.fn,
                hc.scale,
                hc.base,
                cfg.mult,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
            )
        return pre, post, comb
    if x.is_cuda and torch.version.cuda is not None:
        # cuBLAS/torch reductions can change order with num_tokens; this kernel
        # keeps the mixing and RMS reductions batch-invariant.
        mixes = hc_mix_stats(x_flat, hc.fn, cfg.rms_eps).unsqueeze(1)
    else:
        x_flat = x_flat.float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + cfg.rms_eps)
        mixes = (F.linear(x_flat, hc.fn) * rsqrt).unsqueeze(1)
    if _is_xpu:
        from sglang.srt.models.deepseek_v4 import get_mhc_ops

        split_sinkhorn = get_mhc_ops().hc_split_sinkhorn
    else:
        split_sinkhorn = hc_split_sinkhorn
    pre, post, comb = split_sinkhorn(
        mixes,
        hc.scale,
        hc.base,
        cfg.mult,
        cfg.sinkhorn_iters,
        cfg.eps,
    )
    return pre.squeeze(1), post.squeeze(1), comb.squeeze(1)


def _mix_stats_sm90(hc: HcSubLayer, x_flat: torch.Tensor) -> HcTriplet:
    """The multi-row triplet bitwise the split-K stats and the TileLang sinkhorn,
    whatever the batch size (one row keeps the fused Triton sinkhorn above)."""
    from sglang.kernels.ops.layernorm.mhc_mix_sm90 import (
        hc_mix_stats_split_sinkhorn,
        mhc_single_launch_enabled,
    )

    cfg = hc.cfg
    return hc_mix_stats_split_sinkhorn(
        x_flat,
        hc.fn,
        hc.scale,
        hc.base,
        cfg.mult,
        cfg.sinkhorn_iters,
        cfg.rms_eps,
        cfg.eps,
        v2_min_rows=cfg.sm90.partial_v2_min,
        wgmma_min_rows=cfg.sm90.partial_wgmma_min,
        single_launch=mhc_single_launch_enabled(),
    )


# ---------------------------------------------------------------------------
# Step 2 -- collapse the streams and normalize
# ---------------------------------------------------------------------------


_deferred_attn_fork: Optional[torch.cuda.Stream] = None


def defer_attn_stats_fork(stats_stream: torch.cuda.Stream) -> None:
    """Hold the attention mix's fork until the attention core starts (its idle SMs),
    instead of beside the full-grid projection GEMMs."""
    global _deferred_attn_fork
    assert _deferred_attn_fork is None
    _deferred_attn_fork = stats_stream


def run_deferred_attn_stats_fork() -> None:
    global _deferred_attn_fork
    if _deferred_attn_fork is not None:
        fork_stats_stream(_deferred_attn_fork)
        _deferred_attn_fork = None


def fork_stats_stream(stats_stream: Optional[torch.cuda.Stream]) -> None:
    """Let the side stream pick up from here; reads call it right before the
    combine, except MegaAttention attention reads, which defer it to the core
    (``defer_attn_stats_fork``)."""
    if stats_stream is not None:
        stats_stream.wait_stream(torch.cuda.current_stream())


def combine(
    hc: HcSubLayer,
    state: HcState,
    quantized: Optional[list] = None,
) -> torch.Tensor:
    """The sublayer's input: ``norm(sum_k pre[k] * R[k])``, short-circuited by
    whatever the previous post left in ``state.input``."""
    shortcut = state.input
    if isinstance(shortcut, HcQuantized):
        if quantized is not None:
            quantized.append(shortcut.pair)
        return shortcut.rows
    if isinstance(shortcut, HcNormed):
        return shortcut.rows
    if isinstance(shortcut, HcCombined):
        return hc.norm(shortcut.rows)
    return _combine(hc, state, quantized)


def _npu_combine_premix(
    hc: HcSubLayer,
    state: HcState,
    x: torch.Tensor,
    apply_pre: Optional[torch.Tensor],
) -> torch.Tensor:
    """Fold the previous pre-mix and cache the current triplet in one NPU call."""
    cfg = hc.cfg
    if x.shape[0] == 0:
        # Idle / DP-padding rank: nothing to mix, and the coefficient writers
        # below accept empty batches.
        state.stats = (
            x.new_empty((0, cfg.mult), dtype=torch.float32),
            x.new_empty((0, cfg.mult), dtype=torch.float32),
            x.new_empty((0, cfg.mult, cfg.mult), dtype=torch.float32),
        )
        return hc.norm(x[:, 0, :])
    if apply_pre is None:
        # The first sublayer has no previous pre-mix to fold; seed the identity
        # one-hot (stream 0 on its own).
        apply_pre = x.new_zeros((x.shape[0], cfg.mult), dtype=torch.float32)
        apply_pre[:, 0] = 1.0
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    y, post_mix, comb, pre = mhc_pre_dpskv4(
        x,
        hc.fn,
        hc.scale,
        hc.base,
        cfg.mult,
        cfg.sinkhorn_iters,
        cfg.eps,
        cfg.rms_eps,
        pre_mix=apply_pre,
        return_pre=True,
    )
    state.stats = (pre, post_mix, comb)
    return hc.norm(y)


def _combine(
    hc: HcSubLayer,
    state: HcState,
    quantized: Optional[list],
) -> torch.Tensor:
    """The combine computed from the residual's rows."""
    cfg, norm = hc.cfg, hc.norm
    x, apply_pre = state.residual, state.pre
    if _is_npu and cfg.pre_from_prev:
        return _npu_combine_premix(hc, state, x, apply_pre)
    from sglang.kernels.ops.layernorm.mhc import mhc_combine

    quantize = quantized is not None
    x_flat = x.flatten(1)

    if apply_pre is None:
        return norm(x[:, 0, :])
    if cfg.sm90 is not None:
        return _combine_sm90(cfg, norm, x, apply_pre)
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    hopper_fused = (
        get_platform().is_sm90
        and not quantize
        and (0 < x.shape[0] <= 96 or 4096 <= x.shape[0] <= 65536)
        and not is_batch_invariant_mode_enabled()
    )
    if (
        x.is_cuda
        and (get_platform().is_blackwell or hopper_fused)
        and x.dtype == torch.bfloat16
        and apply_pre.stride(1) == 1
        and cfg.mult == 4
        and cfg.hidden == 5120
        and norm.weight.dtype == torch.bfloat16
        and not norm.cast_x_before_out_mul
        and norm.variance_size_override is None
    ):
        # One fused form for every row count. Each row's reduction order is
        # fixed regardless of the grid split, so this holds under
        # batch-invariant mode too.
        if quantize and x.shape[0] <= 128:
            from sglang.kernels.ops.layernorm.hc_combine_norm import (
                hc_combine_norm_mxfp8,
            )

            y, y_q, y_sf = hc_combine_norm_mxfp8(
                x_flat, apply_pre, norm.weight, norm.variance_epsilon
            )
            quantized.append(Mxfp8SwizzledInput(y_q, y_sf))
            return y
        from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm

        return hc_combine_norm(x_flat, apply_pre, norm.weight, norm.variance_epsilon)
    return norm(mhc_combine(x_flat, apply_pre, cfg.mult, x.dtype))


def _sm90_norm_folds(norm: RMSNorm, rows: int, min_rows: Optional[int]) -> bool:
    """Whether a fused collapse may apply ``norm`` itself: the kernels repeat the
    FlashInfer RMSNorm that ``RMSNorm.forward_cuda`` runs for these weights."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    return (
        min_rows is not None
        and rows >= min_rows
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.shape == (5120,)
        and not norm.cast_x_before_out_mul
        and norm.variance_size_override is None
        and not is_batch_invariant_mode_enabled()
    )


def _combine_sm90(
    cfg: HcConfig, norm: RMSNorm, x: torch.Tensor, pre: torch.Tensor
) -> torch.Tensor:
    """``norm(mhc_combine(x, pre))``, in one launch from ``combine_norm_min`` rows."""
    from sglang.kernels.ops.layernorm.mhc import mhc_combine
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm import (
        can_use_mhc_combine_norm,
        mhc_combine_norm,
    )

    if _sm90_norm_folds(
        norm, x.shape[0], cfg.sm90.combine_norm_min
    ) and can_use_mhc_combine_norm(x, pre, norm.weight):
        return mhc_combine_norm(x, pre, norm.weight, norm.variance_epsilon)
    return norm(mhc_combine(x.flatten(1), pre, cfg.mult, x.dtype))


# ---------------------------------------------------------------------------
# Step 4 -- rebuild the streams, optionally collapsing the next input too
# ---------------------------------------------------------------------------


def combine_premix(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Collapse ``[T, mult, H]`` with a pre-mix, accumulating in FP32."""
    return (pre.unsqueeze(-1) * x.float()).sum(dim=1).to(x.dtype)


def _fits_sm90_split_h(
    cfg: HcConfig,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> bool:
    """The rows above the upstream 64 that split-h takes on SM90; `mhc_post` also
    accepts the strided operands `mhc_post_split_h` asserts away."""
    return (
        cfg.sm90 is not None
        and x.shape[0] <= cfg.sm90.post_split_h_max
        and x.shape[1] == 5120
        and residual.shape == (x.shape[0], 4, 5120)
        and x.dtype == residual.dtype == torch.bfloat16
        and post_mix.dtype == comb.dtype == torch.float32
        and post_mix.numel() == x.shape[0] * 4
        and comb.shape == (x.shape[0], 4, 4)
        and all(t.is_contiguous() for t in (x, residual, post_mix, comb))
    )


def post(
    cfg: HcConfig,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """``R'[i] = post[i] * x + sum_j comb[j][i] * R[j]``, by whichever kernel fits."""
    if x.shape[0] == 0:
        return torch.empty((0, cfg.mult, x.shape[-1]), dtype=x.dtype, device=x.device)

    if _is_npu:
        if cfg.pre_from_prev and is_npu_arch35():
            # V4.1 (A5) CANN mhc_post(x, hRes, hOut, hPost): the residual is
            # the base stream, comb its res-mixing matrix, x the sublayer
            # output and post its post-mix.
            return torch.ops.cann_ops_transformer.mhc_post(residual, comb, x, post_mix)
        from sgl_kernel_npu.operators.hyper_conn import mhc_post_dpskv4

        return mhc_post_dpskv4(x, residual, post_mix, comb)

    if _is_xpu:
        from sglang.srt.models.deepseek_v4 import get_mhc_ops

        return get_mhc_ops().mhc_post(x, residual, post_mix, comb)

    if (
        get_platform().is_blackwell
        and cfg.pre_from_prev
        and cfg.mult == 4
        and cfg.hidden == 5120
        # This 384 is the kernel's own tile limit, unrelated to the collective's
        # push slots; it covers every narrow batch, not one particular regime.
        and x.shape[0] <= 384
    ):
        return mhc_post_split_h(x, residual, post_mix, comb)

    if _is_hip:
        from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as _hip

        y = _hip.hc_post(cfg, x, residual, post_mix, comb)
        if y is not None:
            return y

    if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
        from flashinfer.mhc import mhc_post

        return mhc_post(x, residual, post_mix, comb)

    if envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get():
        if (
            cfg.pre_from_prev
            and get_platform().is_sm90
            and cfg.mult == 4
            and cfg.hidden == 5120
            and (
                1 <= x.shape[0] <= 64
                or _fits_sm90_split_h(cfg, x, residual, post_mix, comb)
            )
        ):
            return mhc_post_split_h(x, residual, post_mix, comb)

        from sglang.kernels.ops.layernorm.mhc import mhc_post

        return mhc_post(x, residual, post_mix, comb)

    if _is_hip:
        from aiter.ops.mhc import mhc_post

        result = torch.empty_like(residual)
        mhc_post(result, x, residual, post_mix, comb)
        return result

    assert residual.shape == (x.shape[0], cfg.mult, x.shape[-1])
    assert post_mix.shape == (x.shape[0], cfg.mult)
    assert comb.shape == (x.shape[0], cfg.mult, cfg.mult)

    @compile_in_capture_mode
    def post_torch_impl(x, residual, post_mix, comb):
        return (
            post_mix.unsqueeze(-1) * x.unsqueeze(1)
            + (comb.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)
        ).type_as(x)

    return post_torch_impl(x, residual, post_mix, comb)


# ---------------------------------------------------------------------------
# Planning the post
# ---------------------------------------------------------------------------


def can_fuse_post(cfg: HcConfig) -> bool:
    """Whether a fused post is expressible at all for this model, device and
    parallel layout.

    The capability half of the decision; which token ranges should take it, and what
    batch-invariant mode should do about it, are the caller's policy.
    """
    return (
        get_platform().is_blackwell
        and cfg.pre_from_prev
        and cfg.mult == 4
        and cfg.hidden == 5120
        and get_parallel().attn_dp_size == 1
        and not cfg.cp_prefill
    )


# ---------------------------------------------------------------------------
# Running the post
# ---------------------------------------------------------------------------


def _compute_triplet(
    hc: HcSubLayer,
    residual: torch.Tensor,
    stats_stream: Optional[torch.cuda.Stream],
    precomputed: Optional[HcTriplet] = None,
) -> HcTriplet:
    """Issue the triplet (on the side stream, beside the sublayer) and join before
    the post reads it."""
    run_deferred_attn_stats_fork()
    if precomputed is not None:
        return precomputed
    coefficients = mix_stats(hc, residual, stats_stream)
    if stats_stream is not None:
        torch.cuda.current_stream().wait_stream(stats_stream)
    return coefficients


def _can_use_mega_mhc(cfg: HcConfig) -> bool:
    """Opt-in single-pass Mega-mHC prefill.

    SM100 keeps DeepGEMM. gfx950 DeepSeek-V4.1 (hc_mult 4, hidden 5120) uses
    aiter ``flydsl_mega_mhc`` and must not also take the fused HIP boundary.
    Context-parallel prefill is unsupported on both.
    """
    if not envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get() or cfg.cp_prefill:
        return False
    if _is_hip:
        return _is_gfx95_supported and cfg.mult == 4 and cfg.hidden == 5120
    return get_platform().is_sm100


def _hip_flydsl_mega_mhc(
    y: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    nxt: HcSubLayer,
) -> HcState:
    """ROCm Mega-mHC on gfx950. bf16 norm; the next GEMM still quantizes."""
    from aiter.ops.flydsl import flydsl_mega_mhc

    post_in = post_mix.unsqueeze(-1) if post_mix.ndim == 2 else post_mix
    residual_out = torch.empty_like(residual)
    updated, next_post, next_comb, normalized, next_pre = flydsl_mega_mhc(
        residual,
        nxt.fn,
        nxt.scale,
        nxt.base,
        nxt.cfg.rms_eps,
        nxt.cfg.eps,
        nxt.cfg.eps,
        2.0,
        nxt.cfg.sinkhorn_iters,
        pre,
        sublayer_out=y,
        post_layer_mix=post_in,
        comb_res_mix=comb,
        norm_weight=nxt.norm.weight,
        norm_eps=nxt.norm.variance_epsilon,
        residual_out=residual_out,
        out_dtype="bf16",
    )
    if next_post.ndim == 3:
        next_post = next_post.squeeze(-1)
    if next_pre.ndim == 3:
        next_pre = next_pre.squeeze(-1)
    return HcState(updated, pre, HcNormed(normalized), (next_pre, next_post, next_comb))


def _can_use_decode_post_combine(cfg: HcConfig, rows: int) -> bool:
    return (
        0 < rows <= DECODE_POST_COMBINE_MAX_ROWS
        # SM80 runs the kernel with one CTA per row (no clusters).
        and (get_platform().is_blackwell or get_platform().device_sm == 80)
        and cfg.pre_from_prev
        and cfg.mult == 4
        and cfg.hidden == 5120
        and not cfg.cp_prefill
        and not is_batch_invariant_mode_enabled()
    )


def _post_fusion(
    hc: HcSubLayer,
    y: torch.Tensor,
    residual: torch.Tensor,
    coefficients: HcTriplet,
    next: Optional[HcNextBoundary],
) -> HcState:
    """Step 4 without a collective: the wide-tile kernel folds the next combine +
    norm in where it serves this seam, otherwise the pure post runs and the next
    combine computes itself."""
    cfg = hc.cfg
    pre, post_mix, comb = coefficients
    if cfg.sm90 is not None and next is not None and y.shape[0] > 0:
        fused = _post_fusion_sm90(
            cfg,
            y,
            residual,
            coefficients,
            next.norm,
            # Decode and verify only: a padded extend attends its real rows alone
            # and would quantize them again.
            block32_quant=next.accepts_block32_ue8m0 and not next.extend,
        )
        if fused is not None:
            return fused
    if (
        next is not None
        and next.norm_fusable
        and next.hc is not None
        and next.extend
        and _can_use_mega_mhc(cfg)
        and y.shape[0] > 0
    ):
        if _is_hip:
            return _hip_flydsl_mega_mhc(y, residual, pre, post_mix, comb, next.hc)
        next_hc = next.hc
        y_fp8 = y_sf = moe_input = None
        if next.accepts_mxfp8_deepgemm and fused_mxfp8_rows(y.shape[0]):
            y_fp8, y_sf = empty_deepgemm_mxfp8_pair(
                *y.shape,
                y.device,
                flashinfer=deepgemm_pair_takes_flashinfer(),
            )
        elif next.mega_moe_input is not None:
            moe_input = next.mega_moe_input(y)
        updated, normalized, stats = mhc_mega_boundary(
            y,
            residual,
            pre,
            post_mix,
            comb,
            next_hc.fn,
            next_hc.scale,
            next_hc.base,
            next_hc.norm.weight,
            next_hc.cfg.rms_eps,
            next_hc.cfg.eps,
            next_hc.norm.variance_epsilon,
            next_hc.cfg.sinkhorn_iters,
            y_fp8=y_fp8,
            y_gemm_sf=y_sf,
            moe_input=None if moe_input is None else moe_input.views(),
        )
        if y_fp8 is not None:
            pair = deepgemm_mxfp8_linear_input(y_fp8, y_sf)
            return HcState(updated, pre, HcQuantized(normalized, pair), stats)
        if moe_input is not None:
            moe_input.mark(normalized)
        return HcState(updated, pre, HcNormed(normalized), stats)
    if (
        next is not None
        and next.norm_fusable
        and _can_use_decode_post_combine(cfg, y.shape[0])
    ):
        quant = next.accepts_mxfp8
        moe_input = None
        if not quant and next.mega_moe_input is not None:
            moe_input = next.mega_moe_input(y)
        updated, normalized, q, sf = mhc_post_combine_norm_decode(
            y,
            residual,
            post_mix,
            comb,
            pre,
            next.norm.weight,
            next.norm.variance_epsilon,
            quant=quant,
            moe_input=None if moe_input is None else moe_input.views(),
        )
        if quant:
            return HcState(
                updated, pre, HcQuantized(normalized, Mxfp8SwizzledInput(q, sf))
            )
        if moe_input is not None:
            moe_input.mark(normalized)
        return HcState(updated, pre, HcNormed(normalized))
    if (
        next is not None
        and next.norm_fusable
        and cfg.pre_from_prev
        and get_platform().is_blackwell
        and 4096 <= y.shape[0] <= 65536
        and cfg.hidden == 5120
        and cfg.mult == 4
        and get_parallel().attn_dp_size == 1
        and not cfg.cp_prefill
    ):
        from sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill import (
            mhc_post_combine_norm_prefill,
        )

        updated, normalized = mhc_post_combine_norm_prefill(
            y,
            residual,
            post_mix,
            comb,
            pre,
            next.norm.weight,
            next.norm.variance_epsilon,
        )
        return HcState(updated, pre, HcNormed(normalized))
    return HcState(post(cfg, y, residual, post_mix, comb), pre)


def _sm90_decode_post_folds(
    cfg: HcConfig,
    y: torch.Tensor,
    residual: torch.Tensor,
    coefficients: HcTriplet,
    norm: Optional[RMSNorm],
) -> bool:
    """Whether the SM90 post of ``y`` is `mhc_post_combine_norm_decode`, folding
    ``norm`` in; needs ``cfg.sm90``."""
    pre, post_mix, comb = coefficients
    return (
        norm is not None
        and 0 < y.shape[0] <= cfg.sm90.post_split_h_max
        and cfg.pre_from_prev
        and cfg.mult == 4
        and cfg.hidden == 5120
        and not cfg.cp_prefill
        and dsv41_sm90_on("mhc")
        and _sm90_norm_folds(norm, y.shape[0], 1)
        and y.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and pre.dtype == torch.float32
        and post_mix.dtype == torch.float32
        and comb.dtype == torch.float32
        and y.is_contiguous()
        and residual.is_contiguous()
        and pre.is_contiguous()
        and post_mix.is_contiguous()
        and comb.is_contiguous()
        and norm.weight.is_contiguous()
        and pre.shape == (y.shape[0], 4)
        and post_mix.shape == (y.shape[0], 4)
        and comb.shape == (y.shape[0], 4, 4)
        and y.data_ptr() % 16 == 0
        and residual.data_ptr() % 16 == 0
        and norm.weight.data_ptr() % 16 == 0
        and os.environ.get("SGLANG_OPT_DSV41_SM90_DECODE_POST_COMBINE_NORM", "1") != "0"
    )


def _post_scattered_slots(
    hc: HcSubLayer,
    out: MoeScatteredSlots,
    residual: torch.Tensor,
    coefficients: HcTriplet,
    next: Optional[HcNextBoundary],
) -> Optional[HcState]:
    """The post of a scattered MoE output in the launch that sums its slots, where
    `_post_fusion` on the sum would run the kernel that launch repeats; else None."""
    from sglang.kernels.ops.communication.moe_scatter_mhc_decode import (
        mhc_post_combine_norm_decode_slots,
        mhc_post_slots8,
    )
    from sglang.kernels.ops.layernorm.mhc_post_combine import (
        can_use_mhc_post_combine,
    )
    from sglang.srt.layers.communication.cp_prefill_symm import CpMoeScatteredSlots

    out.check_current()
    cfg = hc.cfg
    pre, post_mix, comb = coefficients
    if isinstance(out, CpMoeScatteredSlots):
        from sglang.kernels.ops.layernorm.mhc_post_combine import mhc_post_cp8_slots
        from sglang.kernels.ops.layernorm.mhc_post_combine_norm import (
            can_use_mhc_post_combine_norm,
            mhc_post_combine_norm_cp8_slots,
        )

        y = out.slots[0, : out.live_rows]
        if (
            cfg.sm90 is None
            or not cfg.pre_from_prev
            or cfg.mult != 4
            or cfg.hidden != 5120
            or not can_use_mhc_post_combine(y, residual, post_mix, comb, pre)
        ):
            return None
        norm = next.norm if next is not None else None
        if (
            norm is not None
            and _sm90_norm_folds(norm, y.shape[0], cfg.sm90.post_combine_norm_min)
            and can_use_mhc_post_combine_norm(
                y, residual, post_mix, comb, pre, norm.weight
            )
        ):
            updated, normed = mhc_post_combine_norm_cp8_slots(
                out.slots,
                residual,
                post_mix,
                comb,
                pre,
                norm.weight,
                norm.variance_epsilon,
            )
            return HcState(updated, pre, HcNormed(normed))
        updated, combined = mhc_post_cp8_slots(
            out.slots, residual, post_mix, comb, pre, combine=next is not None
        )
        return HcState(
            updated, pre, HcCombined(combined) if combined is not None else None
        )
    # Slot 0 has the shape, dtype and alignment of the summed rows the gates read.
    y = out.slots[0]
    if (
        cfg.sm90 is None
        or envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
        or not envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
        or not can_use_mhc_post_combine(y, residual, post_mix, comb, pre)
        # The slot kernels assert these instead of declining.
        or y.data_ptr() % 16 != 0
        or residual.data_ptr() % 16 != 0
        or not out.local_shared_fuses()
    ):
        return None
    if next is None:
        # `post` runs mhc_post_split_h on exactly these rows.
        if not (
            cfg.pre_from_prev
            and get_platform().is_sm90
            and cfg.mult == 4
            and cfg.hidden == 5120
            and (
                1 <= y.shape[0] <= 64
                or _fits_sm90_split_h(cfg, y, residual, post_mix, comb)
            )
        ):
            return None
        # The gates take a contiguous [M, 4, 1] post; the kernel reads [M, 4].
        updated = mhc_post_slots8(
            out.slots,
            residual,
            post_mix.view(y.shape[0], 4),
            comb,
            local_shared=out.local_shared,
        )
        return HcState(updated, pre)
    # Declines a [M, 4, 1] post: the unfused post would not run this kernel on it.
    if not _sm90_decode_post_folds(cfg, y, residual, coefficients, next.norm):
        return None
    block32_quant = next.accepts_block32_ue8m0 and not next.extend
    updated, normalized, q, scale = mhc_post_combine_norm_decode_slots(
        out.slots,
        residual,
        post_mix,
        comb,
        pre,
        next.norm.weight,
        next.norm.variance_epsilon,
        block32_quant=block32_quant,
        local_shared=out.local_shared,
    )
    if block32_quant:
        return HcState(updated, pre, HcQuantized(normalized, (q, scale)))
    return HcState(updated, pre, HcNormed(normalized))


def _post_fusion_sm90(
    cfg: HcConfig,
    y: torch.Tensor,
    residual: torch.Tensor,
    coefficients: HcTriplet,
    norm: Optional[RMSNorm],
    *,
    block32_quant: bool = False,
) -> Optional[HcState]:
    """``post`` and the next sublayer's collapse in one launch, bitwise the two
    apart; from ``post_combine_norm_min`` rows the next norm is folded in too.
    ``block32_quant``: the decode launch also leaves the next attention's block-32
    UE8M0 input, the pair its first projection would make of the normed rows."""
    from sglang.kernels.ops.layernorm.mhc_post_combine import (
        can_use_mhc_post_combine,
        mhc_post_combine,
    )
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm import (
        can_use_mhc_post_combine_norm,
        mhc_post_combine_norm,
    )

    pre, post_mix, comb = coefficients
    # The fused kernels repeat the split-h / TileLang post that `post` runs here.
    if (
        envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
        or not envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
        or not can_use_mhc_post_combine(y, residual, post_mix, comb, pre)
    ):
        return None
    if _sm90_decode_post_folds(cfg, y, residual, coefficients, norm):
        updated, normalized, q, scale = mhc_post_combine_norm_decode(
            y,
            residual,
            post_mix,
            comb,
            pre,
            norm.weight,
            norm.variance_epsilon,
            block32_quant=block32_quant,
        )
        if block32_quant:
            return HcState(updated, pre, HcQuantized(normalized, (q, scale)))
        return HcState(updated, pre, HcNormed(normalized))
    if (
        norm is not None
        and _sm90_norm_folds(norm, y.shape[0], cfg.sm90.post_combine_norm_min)
        and can_use_mhc_post_combine_norm(y, residual, post_mix, comb, pre, norm.weight)
    ):
        updated, normalized = mhc_post_combine_norm(
            y, residual, post_mix, comb, pre, norm.weight, norm.variance_epsilon
        )
        return HcState(updated, pre, HcNormed(normalized))
    updated, combined = mhc_post_combine(y, residual, post_mix, comb, pre)
    return HcState(updated, pre, HcCombined(combined))


def run_attn_post(
    hc: HcSubLayer,
    out: Union[torch.Tensor, AttnOutput],
    residual: torch.Tensor,
    *,
    stats_stream: Optional[torch.cuda.Stream],
    next: Optional[HcNextBoundary],
    world_size: int,
    precomputed: Optional[HcTriplet] = None,
) -> HcState:
    """The attention post. An `AttnOutput` rides the collective kernel (which also
    folds ``next``'s norm); the attention may decline the handover even when asked,
    so the type is the ground truth."""
    if isinstance(out, AttnOutput):
        assert next is not None
        pre, post_mix, comb = _compute_triplet(hc, residual, stats_stream, precomputed)
        _, updated, normalized = ar_fusion.all_reduce_mhc_post_combine_norm(
            world_size=world_size,
            partial=out.partial,
            residual=residual,
            post=post_mix,
            comb=comb,
            pre=pre,
            norm_weight=next.norm.weight,
            eps=next.norm.variance_epsilon,
        )
        return HcState(updated, pre, HcNormed(normalized))
    coefficients = _compute_triplet(hc, residual, stats_stream, precomputed)
    return _post_fusion(hc, out, residual, coefficients, next)


def run_moe_post(
    hc: HcSubLayer,
    out: Union[torch.Tensor, MoEOutput, MoeScatteredSlots],
    residual: torch.Tensor,
    *,
    stats_stream: Optional[torch.cuda.Stream],
    next: Optional[HcNextBoundary],
    world_size: int,
    precomputed: Optional[HcTriplet] = None,
) -> HcState:
    """The MoE post. A deferred finalize the push plane can carry rides the
    collective kernel (finalize + shared add + all-reduce, quantizing ``next``'s
    input when a boundary is given); scattered slots are summed by the post
    kernel that reads them; anything else is finalized here and takes the plain
    post."""
    from sglang.srt.layers.communication.dp_moe_scatter_mhc import MoeScatteredSlots
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        can_fuse_all_reduce,
    )

    if isinstance(out, MoeScatteredSlots):
        coefficients = _compute_triplet(hc, residual, stats_stream, precomputed)
        state = _post_scattered_slots(hc, out, residual, coefficients, next)
        if state is not None:
            return state
        return _post_fusion(hc, out.complete(), residual, coefficients, next)
    if (
        isinstance(out, MoEOutput)
        and is_deferred_finalize(out.routed)
        # expert_weights rows are the true token count; gemm2_out is the expanded
        # [T x top_k (padded)] view and overstates the plane load by ~6x.
        and can_fuse_all_reduce(out.routed.expert_weights.shape[0], hc.cfg.hidden)
    ):
        pre, post_mix, comb = _compute_triplet(hc, residual, stats_stream, precomputed)
        args = dict(
            world_size=world_size,
            gemm2_out=out.routed.gemm2_out,
            expanded_idx_to_permuted_idx=out.routed.expanded_idx_to_permuted_idx,
            expert_weights=out.routed.expert_weights,
            shared_output=out.shared,
            residual=residual,
            post=post_mix,
            comb=comb,
        )
        if (
            next is not None
            and next.accepts_mxfp8
            and next.norm_fusable
            # The quant epilogue supports at most 128 batch size
            and out.routed.expert_weights.shape[0] <= 128
        ):
            _, updated, normalized, q, sf = (
                ar_fusion.moe_finalize_all_reduce_mhc_post_combine_norm_quant(
                    **args,
                    pre=pre,
                    norm_weight=next.norm.weight,
                    eps=next.norm.variance_epsilon,
                )
            )
            return HcState(
                updated, pre, HcQuantized(normalized, Mxfp8SwizzledInput(q, sf))
            )
        _, updated = ar_fusion.moe_finalize_all_reduce_mhc_post(**args)
        return HcState(updated, pre)
    if isinstance(out, MoEOutput):
        from sglang.srt.layers.moe import post_experts_all_reduce
        from sglang.srt.layers.moe.utils import should_add_replicated_moe_output

        # The post boundary owns the sum; a replicated shared expert is added
        # after the reduction so it is counted only once across TP ranks.
        pieces = out
        out = post_experts_all_reduce(pieces.get_merged())
        if (
            pieces.shared is not None
            and pieces.shared_is_replicated
            and should_add_replicated_moe_output()
        ):
            out += pieces.shared
    coefficients = _compute_triplet(hc, residual, stats_stream, precomputed)
    return _post_fusion(hc, out, residual, coefficients, next)
