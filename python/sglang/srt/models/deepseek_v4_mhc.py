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

from functools import partial
from typing import Any, Callable, NamedTuple, Optional, Tuple, TypeAlias, Union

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
from sglang.srt.layers.communication import ar_fusion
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
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_forward, get_parallel, get_platform
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_gfx95_supported,
    is_hip,
    is_npu,
    is_xpu,
)

_is_cpu = is_cpu() and cpu_has_amx_support()
_is_gfx95_supported = is_gfx95_supported()
_is_hip = is_hip()
_is_npu = is_npu()
_model_ops = current_platform.get_dsv4_model_ops()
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


class HcConfig(NamedTuple):
    """Everything about a layer's mHC that is fixed for the model's lifetime."""

    mult: int
    sinkhorn_iters: int
    eps: float
    rms_eps: float
    hidden: int
    pre_from_prev: bool
    cp_prefill: bool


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
    sm103_packed: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# How far the previous hyper-connection got toward the next sublayer's input
# ---------------------------------------------------------------------------


class HcNormed(NamedTuple):
    """Summed and normed; the sublayer can take these rows as they are."""

    rows: torch.Tensor


class HcQuantized(NamedTuple):
    """Normed, and already quantized for the sublayer's first projection."""

    rows: torch.Tensor
    # An Mxfp8SwizzledInput (FlashInfer 128x4) or a DeepGEMM-packed (fp8, scale) pair.
    pair: Tuple[torch.Tensor, torch.Tensor]


HcPreOutput: TypeAlias = Union[HcNormed, HcQuantized]
"""The next sublayer's input, built by the previous post; a receiver skips step 2
(and ``pre``) entirely. Always normed -- combine and norm travel together."""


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
        A normed ``input`` and the ``stats`` are per row, so they are narrowed with
        the residual; a quantized input is dropped (its MXFP8 scales are swizzled
        per 128-row tile) and the next combine rebuilds it."""
        pre = None if self.pre is None else rows(self.pre)
        assert self.streams is not None
        if isinstance(self.streams, HcPending):  # HIP-only path
            return HcState(HcPending(*(rows(t) for t in self.streams)), pre)
        input = None
        if isinstance(self.input, HcNormed):
            input = HcNormed(rows(self.input.rows))
        stats = None if self.stats is None else tuple(rows(t) for t in self.stats)
        return HcState(rows(self.streams), pre, input, stats)


# ---------------------------------------------------------------------------
# The plan: how a hyper-connection intends to run its post
# ---------------------------------------------------------------------------


class HcNextBoundary(NamedTuple):
    """What the next hyper-connection can take off this one's post; resolved after
    weights load. None where the seam is closed (last layer, Engram)."""

    norm: RMSNorm
    accepts_mxfp8: bool
    norm_fusable: bool
    hc: Optional[HcSubLayer] = None
    accepts_mxfp8_deepgemm: bool = False
    mega_moe_input: Optional[Callable[[torch.Tensor], Any]] = None
    extend: bool = False
    npu_mxfp8: Optional[Callable[[torch.Tensor], Any]] = None


def is_local_extend(forward_batch: Optional[ForwardBatch]) -> bool:
    if forward_batch is None:
        return False
    mode = forward_batch.forward_mode
    return mode.is_extend() and not mode.is_target_verify()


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


def npu_attention_handoff_ready() -> bool:
    """Whether this forward's attention can consume a pre-quantized MXFP8 input.

    Only the fused DSv4.1 QKV kernel can, and it is selected for decode and target
    verify alone -- prefill runs the unfused projections and would read nothing.
    """
    fwd = get_forward()
    batch = fwd.forward_batch
    if batch is None:
        return not fwd.is_extend_in_batch
    return batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify()


def npu_mega_moe_handoff_of(
    mlp,
) -> Optional[Callable[[torch.Tensor], Any]]:
    """Hand the next MegaMoE its activation rows already MXFP8 in its own buffer.

    Every phase qualifies: the DeepGEMM provider stages both prefill and decode
    through ``_stage_tile``, and this flavour allocates nothing -- it fills the
    rows of the registration MegaMoE already reads.
    """
    from sglang.srt.hardware_backend.npu.dsv4 import mxfp8_handoff

    if not mxfp8_handoff.handoff_enabled():
        return None

    def produce(rows: torch.Tensor):
        return mxfp8_handoff.mega_moe_destination(mlp, rows.shape[0])

    return produce


def npu_attention_handoff_of(
    self_attn,
) -> Optional[Callable[[torch.Tensor], Any]]:
    """Hand the next attention layer its activation rows already MXFP8."""
    from sglang.srt.hardware_backend.npu.dsv4 import mxfp8_handoff
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if not mxfp8_handoff.handoff_enabled():
        return None
    has_qkv_lora = bool(getattr(self_attn, "use_v41f_qkv_lora", False))
    native_fn = getattr(self_attn, "_npu_wqkv_native_mxfp8_mode", None)
    has_native_wqkv = callable(native_fn) and native_fn() is not None
    if not has_qkv_lora and not has_native_wqkv:
        return None
    layer_id = self_attn.layer_id

    def produce(rows: torch.Tensor):
        fwd = get_forward()
        batch = fwd.forward_batch
        if batch is not None and is_cp_active(batch):
            return None
        backend = get_attn_backend()
        if (
            has_qkv_lora
            and npu_attention_handoff_ready()
            and getattr(backend, "use_dsv41_flashmla", False)
        ):
            return mxfp8_handoff.attention_destination(
                rows.shape[0], rows.shape[-1], rows.device, enabled_checked=True
            )
        if not has_native_wqkv:
            return None
        late_start = getattr(backend, "_dsv41_late_layer_start", None)
        if (
            late_start is not None
            and layer_id == late_start
            and batch is not None
            and batch.forward_mode.is_extend_without_speculative()
            and (
                getattr(backend, "tail_forward_metadata", None) is not None
                or is_in_prefill_graph_scope()
            )
        ):
            # ``late_layer_start`` slices ``state`` down to tail rows before
            # running attention, so a full-chunk MXFP8 pair here would go unread.
            return None
        return mxfp8_handoff.native_attention_destination(
            rows.shape[0], rows.shape[-1], rows.device, enabled_checked=True
        )

    return produce


def make_boundary(
    norm: RMSNorm,
    *,
    accepts_mxfp8: bool,
    hc: Optional[HcSubLayer] = None,
    accepts_mxfp8_deepgemm: bool = False,
    mega_moe_input: Optional[Callable[[torch.Tensor], Any]] = None,
    extend: bool = False,
    npu_mxfp8: Optional[Callable[[torch.Tensor], Any]] = None,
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
        npu_mxfp8=npu_mxfp8,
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
    # Only small Hopper batches leave enough idle SMs to overlap the stats.
    return decode_like and (not get_platform().is_sm90 or 0 < x.shape[0] <= 128)


def mix_stats(
    hc: HcSubLayer, x: torch.Tensor, stats_stream: Optional[torch.cuda.Stream] = None
) -> HcTriplet:
    """Predict the triplet on the caller's stream or the stats stream."""
    if stats_stream is None:
        return _mix_stats_impl(hc, x)
    main_stream = torch.cuda.current_stream()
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
    """Reuse this sublayer's coefficients if combine already predicted them."""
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

    from sglang.srt.batch_invariant_ops import (
        is_batch_invariant_mode_enabled,
    )

    parts = bf16_parts = None
    hopper_medium = get_platform().is_sm90 and 32 <= x_flat.shape[0] < 4096
    min_bf16_rows = (
        16
        if get_platform().device_sm == 103 and envs.SGLANG_ENABLE_SM103_MHC_MIX.get()
        else 32
    )
    if (
        x.is_cuda
        and x_flat.shape[0] >= min_bf16_rows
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
    if _is_cpu:
        return hc_mix_stats_sinkhorn(
            x_flat,
            hc.fn,
            hc.scale,
            hc.base,
            cfg.mult,
            cfg.sinkhorn_iters,
            cfg.rms_eps,
            cfg.eps,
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
                sm103_packed=hc.sm103_packed,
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
    return _combine(hc, state, quantized)


def _combine(
    hc: HcSubLayer,
    state: HcState,
    quantized: Optional[list],
) -> torch.Tensor:
    """The combine computed from the residual's rows."""
    cfg, norm = hc.cfg, hc.norm
    x, apply_pre = state.residual, state.pre
    if _model_ops is not None and cfg.pre_from_prev:
        mixed, state.stats = _model_ops.mhc.pre_with_stats(hc, x, apply_pre)
        return norm(mixed)
    from sglang.kernels.ops.layernorm.mhc import mhc_combine

    quantize = quantized is not None
    x_flat = x.flatten(1)

    if apply_pre is None:
        return norm(x[:, 0, :])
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


# ---------------------------------------------------------------------------
# Step 4 -- rebuild the streams, optionally collapsing the next input too
# ---------------------------------------------------------------------------


def combine_premix(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Collapse ``[T, mult, H]`` with a pre-mix, accumulating in FP32."""
    if _model_ops is not None:
        mixed = _model_ops.mhc.try_draft_premix(x, pre)
        if mixed is not None:
            return mixed
    from sglang.kernels.ops.layernorm.mhc import mhc_combine

    return mhc_combine(x.flatten(1), pre, x.shape[1], x.dtype)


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

    if _model_ops is not None:
        return _model_ops.mhc.post(
            x, residual, post_mix, comb, pre_from_prev=cfg.pre_from_prev
        )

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

    if _is_cpu or (not is_cpu() and envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()):
        if (
            cfg.pre_from_prev
            and get_platform().is_sm90
            and cfg.mult == 4
            and cfg.hidden == 5120
            and 1 <= x.shape[0] <= 64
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
    """Single-pass Mega-mHC boundary.

    SM100 keeps DeepGEMM behind its opt-in prefill flag. gfx950 DeepSeek-V4.1
    (hc_mult 4, hidden 5120) uses aiter ``flydsl_mega_mhc``. Ascend runs the
    DeepGEMM-Ascend kernel for both prefill and decode. Context-parallel
    prefill is unsupported everywhere.
    """
    if cfg.cp_prefill:
        return False
    if _is_npu:
        if cfg.mult != 4 or cfg.hidden != 5120:
            return False
        if is_batch_invariant_mode_enabled():
            return False
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not is_npu_arch35():
            return False
        try:
            import deep_gemm

            # DeepGEMM-Ascend requires 32 AI cores for nonempty Mega-mHC calls.
            return callable(deep_gemm.mega_mhc) and deep_gemm.get_num_sms() == 32
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False
    if not envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get():
        return False
    if _is_hip:
        return _is_gfx95_supported and cfg.mult == 4 and cfg.hidden == 5120
    return get_platform().is_sm100


def _run_flydsl_mega_mhc(
    hc: HcSubLayer,
    residual: torch.Tensor,
    pre: Optional[torch.Tensor],
    **post: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """One aiter ``flydsl_mega_mhc`` launch for ``hc``; ``post`` holds the previous
    post's operands, empty at a closed seam. Returns (residual, normalized, triplet)."""
    from aiter.ops.flydsl import flydsl_mega_mhc

    updated, post_mix, comb, normalized, next_pre = flydsl_mega_mhc(
        residual,
        hc.fn,
        hc.scale,
        hc.base,
        hc.cfg.rms_eps,
        hc.cfg.eps,
        hc.cfg.eps,
        2.0,
        hc.cfg.sinkhorn_iters,
        pre,
        norm_weight=hc.norm.weight,
        norm_eps=hc.norm.variance_epsilon,
        out_dtype="bf16",
        **post,
    )
    if post_mix.ndim == 3:
        post_mix = post_mix.squeeze(-1)
    if next_pre.ndim == 3:
        next_pre = next_pre.squeeze(-1)
    return updated, normalized, (next_pre, post_mix, comb)


def _hip_flydsl_mega_mhc(
    y: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    nxt: HcSubLayer,
) -> HcState:
    """ROCm Mega-mHC on gfx950. bf16 norm; the next GEMM still quantizes."""
    updated, normalized, stats = _run_flydsl_mega_mhc(
        hc=nxt,
        residual=residual,
        pre=pre,
        sublayer_out=y,
        post_layer_mix=post_mix.unsqueeze(-1) if post_mix.ndim == 2 else post_mix,
        comb_res_mix=comb,
        residual_out=torch.empty_like(residual),
    )
    return HcState(updated, pre, HcNormed(normalized), stats)


def can_use_mega_closed_seam(hc: HcSubLayer) -> bool:
    """Whether gfx950 Mega-mHC can run this hyper-connection at a closed seam."""
    return (
        _is_hip
        and _can_use_mega_mhc(hc.cfg)
        and make_boundary(hc.norm, accepts_mxfp8=False).norm_fusable
    )


def mega_closed_seam(hc: HcSubLayer, state: HcState, extend: bool) -> HcState:
    """At a closed seam (the first layer, an Engram layer) of a prefill step, one no-post
    Mega-mHC launch runs the combine, norm and triplet. Consumes ``state``, as `combine`
    would."""
    if (
        not extend
        or not isinstance(state.streams, torch.Tensor)
        or state.input is not None
        or state.stats is not None
        or state.residual.shape[0] == 0
    ):
        return state
    # The first layer has no pre: identity pre takes stream 0, as `_combine` does.
    _, normalized, stats = _run_flydsl_mega_mhc(
        hc=hc, residual=state.residual, pre=state.pre
    )
    opened = HcState(state.residual, state.pre, HcNormed(normalized), stats)
    state.release()
    return opened


def _can_use_decode_post_combine(cfg: HcConfig, rows: int) -> bool:
    return (
        0 < rows <= DECODE_POST_COMBINE_MAX_ROWS
        # SM80 runs the kernel with one CTA per row (no clusters).
        and (get_platform().is_blackwell or get_platform().device_sm in (80, 90))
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
    if (
        next is not None
        and next.norm_fusable
        and next.hc is not None
        and (next.extend or _is_npu)
        and _can_use_mega_mhc(cfg)
        and y.shape[0] > 0
    ):
        if _is_hip:
            return _hip_flydsl_mega_mhc(y, residual, pre, post_mix, comb, next.hc)
        next_hc = next.hc
        y_fp8 = gemm_sf = routed_sf = moe_input = None
        handoff = None
        # Ascend MegaMoE shares the routed SF with its fused shared expert and
        # rejects a separate shared SF, so the CUDA MegaMoE producer stays out;
        # the Ascend producer fills one destination only, chosen by the consumer:
        # the EP buffer rows (routed) or a scratch pair the fused QKV kernel
        # reads (column-major).
        if _is_npu:
            handoff = None if next.npu_mxfp8 is None else next.npu_mxfp8(y)
            if handoff is not None:
                y_fp8 = handoff.x_fp8
                if handoff.routed:
                    routed_sf = handoff.sf
                else:
                    gemm_sf = handoff.sf
        elif next.accepts_mxfp8_deepgemm and fused_mxfp8_rows(y.shape[0]):
            y_fp8, gemm_sf = empty_deepgemm_mxfp8_pair(
                y.shape[0],
                y.shape[1],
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
            y_gemm_sf=gemm_sf,
            y_routed_sf=routed_sf,
            moe_input=None if moe_input is None else moe_input.views(),
        )
        if handoff is not None:
            # The pair is delivered on the rows tensor, not through HcQuantized:
            # this is a DeepGEMM layout, and an NPU linear that never asked for
            # it would try to read the tuple as activations.
            from sglang.srt.hardware_backend.npu.dsv4.mxfp8_handoff import stage

            stage(normalized, handoff)
            return HcState(updated, pre, HcNormed(normalized), stats)
        if y_fp8 is not None:
            pair = deepgemm_mxfp8_linear_input(y_fp8, gemm_sf)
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
            residual_ready_before_pdl=True,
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
    out: Union[torch.Tensor, MoEOutput],
    residual: torch.Tensor,
    *,
    stats_stream: Optional[torch.cuda.Stream],
    next: Optional[HcNextBoundary],
    world_size: int,
    precomputed: Optional[HcTriplet] = None,
) -> HcState:
    """The MoE post. A deferred finalize the push plane can carry rides the
    collective kernel (finalize + shared add + all-reduce, quantizing ``next``'s
    input when a boundary is given); anything else is finalized here and takes
    the plain post."""
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        can_fuse_all_reduce,
    )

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
