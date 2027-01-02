"""Inkling2's NVFP4 and MXFP8 experts on AITER's fused MoE (ROCm gfx950).

AITER's SiTUv2 activation, beta * tanh(g / beta) * sigmoid(g) * lbeta * tanh(u / lbeta), is Inkling2's capped
SwiGLU with beta = mlp_gate_softcap and lbeta = mlp_up_softcap. At load, each NVFP4 expert is decoded, its outer
scale (amax / denominator) folded in, w13's interleaved (gate, up) rows regrouped into AITER's [gate; up] blocks,
and the result requantized to MXFP4 (e2m1 codes, one e8m0 exponent per 32 values) in place, followed by AITER's
FlyDSL weight and scale shuffles; MXFP8 experts keep their values and are regrouped and shuffled for the a8w8
kernels. Activations are MX-quantized per row (MXFP4 for the NVFP4 layers, A4W4; MXFP8 otherwise), by AITER or, for
decode batches, by the fused front (inkling2_aiter_front), so the numerics differ from the fake-quantized path in
inkling2_moe_hip. Every EP rank runs all tokens on its own experts (expert_mask, or ids shifted to them on AITER's
EMSORT stack kernel) and the outputs are all-reduced over EP in the dtypes of that path, FP32 up to
BF16_COMBINE_MIN_TOKENS tokens and bf16 above; AITER's stage 2 already writes bf16, so the FP32 sum only avoids
rounding between ranks' partial sums. Where AITER's custom all-reduce sums bf16 rows into FP32 itself
(custom_all_reduce(..., out_dtype=torch.float32)), the FP32 path skips the cast; decode batches of SCONV_AR_ROWS rows
leave the all-reduce to the layer's routed epilogue, which runs it and the short convolution in one launch where
AITER has that op (sconv_all_reduce); the layer loads that op's module at load (_load_fused_op).

The experts take this path wherever it applies (applies()); the checkpoint then loads in its natural layout (no MFMA
reorder), since the requantization reads it. A reload stages every expert tensor in checkpoint layout and
requantizes the layer into the same storage once all of them arrived, converting in full before it writes
(reprepare). A reload that fails part way leaves every layer either as it was or fully reloaded, never in checkpoint
layout; the scale parameters keep their checkpoint dtype (e8m0 has the same width), so a reload's tensors match them.
"""

import functools
import inspect
import logging
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.dequantization import dequantize_nvfp4
from sglang.srt.models.inkling_common.inkling2_moe import (
    BF16_COMBINE_MIN_TOKENS,
    RoutedOutput,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.device import is_gfx95_supported
from sglang.srt.utils.log_utils import print_warning_once

logger = logging.getLogger(__name__)

# e2m1 code -> value (bit 3 is the sign)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# The measured expert layout: Inkling-2-Small at EP8 (48 local experts). Other EP sizes keep SGLang's own kernels.
_MEASURED_EP_SIZE = 8


# The keywords each AITER entry point is called with; a pin whose entry point lacks one keeps the layer off that call.
_FUSED_MOE_KEYWORDS = (
    "hidden_states", "w1", "w2", "topk_weight", "topk_ids", "expert_mask", "activation", "quant_type", "w1_scale",
    "w2_scale", "beta", "linear_beta", "gate_mode", "quant_dtype_a",
)  # fmt: skip
_FRONT_STAGES_KEYWORDS = (
    "hidden_states", "w1", "w2", "topk", "sorted_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids",
    "moe_out", "isG1U1", "block_size_M", "activation", "quant_type", "q_dtype_a", "q_dtype_w", "w1_scale", "w2_scale",
    "topk_ids", "topk_weights", "beta", "linear_beta", "expert_mask", "routing_num_experts", "gate_mode",
    "prequantized_a1", "prequantized_a1_scale",
)  # fmt: skip


def _takes(fn, keywords) -> bool:
    accepted = inspect.signature(fn).parameters
    return all(keyword in accepted for keyword in keywords)


@functools.cache
def _aiter_moe_available() -> bool:
    """AITER with everything the unfused path calls: SiTUv2 fused_moe taking our keywords, the MX dtypes, the
    FlyDSL weight and scale shuffles."""
    try:
        import aiter.fused_moe as fused_moe
        from aiter import ActivationType, QuantType, dtypes
        from aiter.ops.shuffle import (  # noqa: F401
            shuffle_scale_a16w4,
            shuffle_weight,
            shuffle_weight_a16w4,
        )
        from aiter.utility.fp4_utils import e8m0_shuffle  # noqa: F401
    except ImportError:
        return False
    return (
        hasattr(ActivationType, "Situv2")
        and hasattr(QuantType, "per_1x32")
        and all(hasattr(dtypes, name) for name in ("fp4x2", "fp8", "fp8_e8m0"))
        and _takes(fused_moe.fused_moe, _FUSED_MOE_KEYWORDS)
    )


@functools.cache
def takes_quantized_input() -> bool:
    """AITER whose fused_moe takes an input MX-quantized by the caller (a1_scale, an explicit output dtype), and
    the row quantizer that produces it (prefill sequence parallelism quantizes each rank's rows before gathering
    them)."""
    if not _aiter_moe_available():
        return False
    try:
        import aiter.fused_moe as fused_moe
        from aiter.ops.quant import per_1x32_mx_quant_hip  # noqa: F401
    except ImportError:
        return False
    return _takes(fused_moe.fused_moe, ("a1_scale", "dtype"))


@functools.cache
def _front_available() -> bool:
    """AITER with everything the fused front relies on: fused_moe_2stages reading a pre-sorted, pre-quantized
    input, and the config resolver it consults."""
    try:
        from aiter.fused_moe import (  # noqa: F401
            GateMode,
            _normalize_mxfp4_activation_params,
            fused_moe_2stages,
            get_2stage_cfgs,
            get_inter_dim,
            get_padded_M,
        )
    except ImportError:
        return False
    return _takes(fused_moe_2stages, _FRONT_STAGES_KEYWORDS)


def applies(
    fmt: str | None,
    hidden: int,
    intermediate: int,
    moe_tp_size: int,
    ep_size: int,
    num_local: int,
    gate_cap: float,
    up_cap: float,
) -> bool:
    """fmt "nvfp4" / "mxfp8" experts on gfx950 with AITER, pure EP (expert_mask covers whole experts), 256-aligned
    widths, positive softcaps (SGLang's kernels read 0 as no cap, AITER's SiTUv2 rejects it); not under deterministic
    inference, since AITER's stage 2 accumulates atomically. Only the measured layout, EP8 with at most
    MAX_LOCAL_EXPERTS local experts (Inkling-2-Small: 48), with the fused front's AITER;
    SGLANG_OPT_USE_INKLING2_AITER_MOE=0 keeps every layout on SGLang's own kernels."""
    from sglang.kernels.ops.moe.inkling2_aiter_front import MAX_LOCAL_EXPERTS

    return (
        fmt in ("nvfp4", "mxfp8")
        and ep_size == _MEASURED_EP_SIZE
        and num_local <= MAX_LOCAL_EXPERTS
        and use_aiter()
        and is_gfx95_supported()
        and envs.SGLANG_OPT_USE_INKLING2_AITER_MOE.get()
        and moe_tp_size == 1
        and hidden % 256 == 0
        and intermediate % 256 == 0
        and gate_cap > 0
        and up_cap > 0
        and not get_exec().deterministic.enable_deterministic_inference
        and _aiter_moe_available()
        and _front_available()
    )


def _e2m1_codes(x):
    """Round-to-nearest-even e2m1 code (sign in bit 3), saturating at 6; values rounding to zero give +0."""
    a = x.abs()
    mag = torch.where(
        a <= 0.25, 0, torch.where(a < 0.75, 1, torch.where(a <= 1.25, 2,
        torch.where(a < 1.75, 3, torch.where(a <= 2.5, 4, torch.where(a < 3.5, 5,
        torch.where(a <= 5.0, 6, 7)))))))  # fmt: skip
    neg = (x < 0) & (mag > 0)
    return (mag + 8 * neg).to(torch.uint8)


def _quantize_mxfp4(values):
    """(n, k) FP32 -> (e2m1 codes, (n, k // 32) exponents); per block, ceil(log2(max / 6)) or one below,
    whichever has the lower L1 error (the lower one saturates the largest values but resolves the rest finer)."""
    n, k = values.shape
    blocks = values.view(n, k // 32, 32)
    bmax = blocks.abs().amax(-1)
    mant, ex = torch.frexp(bmax / 6.0)
    e_hi = torch.where(mant == 0.5, ex - 1, ex)  # ceil(log2(t)) for t > 0
    e_hi = torch.where(bmax > 0, e_hi, torch.full_like(e_hi, -126)).clamp(-126, 127)
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=values.device)
    lut = torch.cat([lut, -lut])
    best_codes = best_exp = best_err = None
    for e in (e_hi, e_hi - 1):
        scale = torch.ldexp(torch.ones_like(bmax), e)[..., None]
        codes = _e2m1_codes(blocks / scale)
        err = (lut[codes.long()] * scale - blocks).abs().sum(-1)
        if best_err is None:
            best_codes, best_exp, best_err = codes, e, err
        else:
            take = err < best_err
            best_codes = torch.where(take[..., None], codes, best_codes)
            best_exp = torch.where(take, e, best_exp)
            best_err = torch.where(take, err, best_err)
    return best_codes.view(n, k), best_exp


def _pack_codes(codes):
    """(n, k) e2m1 codes -> (n, k // 2) bytes, element 2i in the low nibble."""
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


@torch.no_grad()
def requantize(weight, scale, amax, denominator, interleaved_gate_up):
    """NVFP4 (E, n, k // 2) + e4m3 (E, n, k // 16) -> MXFP4 codes and biased e8m0 (E, n, k // 32), outer scale
    folded in; interleaved_gate_up regroups rows (g0, u0, g1, u1, ...) into [gate; up]."""
    experts, n, half_k = weight.shape
    codes_out = torch.empty_like(weight)
    exps_out = torch.empty(
        experts, n, half_k // 16, dtype=torch.uint8, device=weight.device
    )
    for e in range(experts):  # one expert at a time bounds the FP32 temporary
        values = dequantize_nvfp4(weight[e], scale[e], None, torch.float32) * (
            amax[e] / denominator[0]
        )
        if interleaved_gate_up:
            values = torch.cat((values[0::2], values[1::2]))
        codes, exp = _quantize_mxfp4(values)
        codes_out[e] = _pack_codes(codes)
        exps_out[e] = (exp + 127).clamp(0, 254).to(torch.uint8)
    return codes_out, exps_out


def _expert_mask(experts):
    num_local = experts.w13_weight.shape[0]
    start = experts.ep_rank * num_local
    # One extra slot: AITER's sort sends padded routes to expert id E.
    mask = torch.zeros(
        experts.num_global_experts + 1,
        dtype=torch.int32,
        device=experts.w13_weight.device,
    )
    mask[start : start + num_local] = 1
    return mask


@torch.no_grad()
def _nvfp4_to_aiter(weight, scale, amax, denominator, interleaved):
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    codes, exps = requantize(
        weight=weight, scale=scale, amax=amax, denominator=denominator, interleaved_gate_up=interleaved
    )  # fmt: skip
    num, n, half_k = codes.shape
    shuffled = shuffle_weight(codes.view(dtypes.fp4x2), layout=(16, 16))
    scales = fp4_utils.e8m0_shuffle(
        exps.view(num * n, half_k // 16).view(dtypes.fp8_e8m0)
    )
    return shuffled.view(torch.uint8), scales


@torch.no_grad()
def _mxfp8_to_aiter(weight, scale, gate_up):
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    w, s = weight, scale
    if gate_up:
        w = torch.cat((w[:, 0::2], w[:, 1::2]), 1)
        s = torch.cat((s[:, 0::2], s[:, 1::2]), 1)
    num, n, k = w.shape
    shuffled = shuffle_weight_a16w4(w.contiguous(), 16, gate_up)
    scales = shuffle_scale_a16w4(
        s.contiguous().view(num * n, k // 32).view(dtypes.fp8_e8m0), num, gate_up
    )
    return shuffled, scales


def _converted(experts, tensors):
    """AITER's (weight, e8m0 scales) of w13 and w2 from checkpoint-layout ``tensors`` (name -> tensor, as the
    experts' parameters are named); computed in full before anything is written."""
    fp8 = experts.w13_weight.dtype == torch.float8_e4m3fn
    out = {}
    for name in ("w13", "w2"):
        weight, scale = tensors[name + "_weight"], tensors[name + "_scale"]
        if fp8:
            out[name] = _mxfp8_to_aiter(weight, scale, gate_up=name == "w13")
        else:
            out[name] = _nvfp4_to_aiter(
                weight, scale, tensors[name + "_amax"], tensors[name + "_outer_scale_denominator"], name == "w13"
            )  # fmt: skip
    return out


def _weight_view(experts, name):
    from aiter import dtypes

    weight = getattr(experts, name + "_weight").data
    fp8 = weight.dtype == torch.float8_e4m3fn
    view = weight.view(torch.float8_e4m3fn if fp8 else dtypes.fp4x2)
    view.is_shuffled = True
    return view


def _scale_view(experts, name):
    from aiter import dtypes

    return getattr(experts, name + "_scale").data.view(dtypes.fp8_e8m0)


def prepare(experts):
    """Rewrite the freshly loaded experts in place into AITER's layout; returns forward()'s state. The scale
    parameters keep their checkpoint dtype (same width as e8m0), so a reload's tensors still match them. Everything
    that can fail runs before the first write, so a failed first load can be retried."""
    fp8 = experts.w13_weight.dtype == torch.float8_e4m3fn
    keys = [n + suffix for n in ("w13", "w2") for suffix in ("_weight", "_scale")]
    if not fp8:
        keys += [
            n + suffix
            for n in ("w13", "w2")
            for suffix in ("_amax", "_outer_scale_denominator")
        ]
    converted = _converted(experts, {key: getattr(experts, key).data for key in keys})
    layout = SimpleNamespace(
        w13=_weight_view(experts, "w13"), w2=_weight_view(experts, "w2"),
        gate_mode="interleave" if fp8 else "separated", quant_dtype=_quant_dtype(fp8),
    )  # fmt: skip
    front = _front_state(experts, layout)
    stk = _stk_state(experts, layout)
    _load_fused_op(experts)
    for name, (weight, scales) in converted.items():
        getattr(experts, name + "_weight").data.copy_(weight)
        scale = getattr(experts, name + "_scale")
        scale.data = scales.contiguous().view(scale.dtype)
    del converted
    torch.cuda.empty_cache()
    state = SimpleNamespace(
        w13=layout.w13, w2=layout.w2,
        w13_scale=_scale_view(experts, "w13"), w2_scale=_scale_view(experts, "w2"),
        expert_mask=_expert_mask(experts), gate_mode=layout.gate_mode,
        quant_dtype=layout.quant_dtype, front=front, stk=stk,
    )  # fmt: skip
    state.flydsl_decode = _flydsl_decode(experts, state)
    return state


def reprepare(experts, staged):
    """An in-place reload staged in checkpoint layout (every weight, scale and NVFP4 outer-scale tensor):
    converted in full first, then written into the storage the AITER state and captured graphs hold, so a failed
    conversion leaves the layer as it was."""
    converted = _converted(experts, staged)
    for key, value in staged.items():
        if key.endswith(("_amax", "_outer_scale_denominator")):
            getattr(experts, key).data.copy_(value)
    for name, (weight, scales) in converted.items():
        getattr(experts, name + "_weight").data.copy_(weight)
        scale = getattr(experts, name + "_scale").data
        scale.copy_(scales.contiguous().view(scale.dtype))


def _quant_dtype(fp8):
    from aiter import dtypes

    return dtypes.fp8 if fp8 else dtypes.fp4x2


def decode_configs(state, gate_cap, up_cap):
    """The config AITER's fused_moe_2stages resolves for each padded decode bucket of this layer: the get_2stage_cfgs
    call it makes per forward (the tuned row for this GPU and key, its discard rules, AITER_BYPASS_TUNE_CONFIG)."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import (
        GateMode,
        _normalize_mxfp4_activation_params,
        get_2stage_cfgs,
        get_inter_dim,
        get_padded_M,
    )

    from sglang.kernels.ops.moe.inkling2_aiter_front import BLOCK_M, MAX_TOKENS

    num, model_dim, inter_dim = get_inter_dim(state.w13.shape, state.w2.shape)
    beta, linear_beta, _ = _normalize_mxfp4_activation_params(
        ActivationType.Situv2, gate_cap, up_cap, None
    )
    keywords = dict(
        is_ep=True, has_stage1_bias=False, has_stage2_bias=False, situ_beta=beta, situ_linear_beta=linear_beta,
        swiglu_limit=None, opus_weights_shuffled=True, gate_up_interleave=None, config_file=None,
        input_dtype=torch.bfloat16, _has_input_activation_scales=False, block_size_M=BLOCK_M,
    )  # fmt: skip
    # AITER pins differ in the resolver's keywords; fused_moe_2stages passes only those its resolver takes (the
    # forward's block_size_M too, where the resolver takes it and discards rows of another block_m).
    accepted = inspect.signature(get_2stage_cfgs).parameters
    keywords = {key: value for key, value in keywords.items() if key in accepted}
    buckets = sorted({get_padded_M(tokens) for tokens in range(1, MAX_TOKENS + 1)})
    return {
        bucket: get_2stage_cfgs(
            bucket, model_dim, inter_dim, num, 8, torch.bfloat16, state.quant_dtype, state.quant_dtype,
            QuantType.per_1x32, True, ActivationType.Situv2, False, 0, 0, True, GateMode(state.gate_mode),
            **keywords,
        )
        for bucket in buckets
    }  # fmt: skip


def _front_fits(config, block_m) -> bool:
    """A resolved fused-MoE config that reads the front's input: its sorted layout (block_m), and two stages whose
    stage 1 takes the pre-quantized MX input (fused_moe_2stages uses it whatever the config), so not one stage,
    split-K (stage 1 then reads BF16), an auxiliary output, a whole-MoE implementation or a BF16-input stage 1."""
    return (
        config.block_m == block_m
        and not config.run_1stage
        and config.ksplit <= 1
        and not config.output_aux
        and config.full_impl is None
        and config.prequant
    )


def _front_state(experts, state):
    """The fused front's per-layer sync words, allocated here rather than during graph capture, where the front
    covers the layer: an AITER with the front's entry points, at most MAX_LOCAL_EXPERTS local experts, a hidden
    size of whole quantizing chunks, and AITER resolving a config that reads the front's input (the front's sorted layout) for every decode bucket; else None (the unfused path)."""
    from sglang.kernels.ops.moe.inkling2_aiter_front import (
        BLOCK_M,
        MAX_LOCAL_EXPERTS,
        QUANT_CHUNK,
        FrontState,
    )

    num_local = experts.w13_weight.shape[0]
    if (
        not _front_available()
        or num_local > MAX_LOCAL_EXPERTS
        or experts.w2_weight.shape[1] % QUANT_CHUNK
    ):
        return None
    configs = decode_configs(
        state=state, gate_cap=experts.gate_cap, up_cap=experts.up_cap
    )
    if not all(_front_fits(config, BLOCK_M) for config in configs.values()):
        return None
    return FrontState(experts.w13_weight.device, num_local)


@functools.cache
def _flydsl_decode_available() -> bool:
    """FlyDSL and the AITER FlyDSL helpers that the FlyDSL decode MoE's kernels build on."""
    try:
        from sglang.kernels.ops.moe import inkling2_flydsl_decode  # noqa: F401
    except ImportError as err:
        logger.warning(
            "SGLANG_INKLING2_FLYDSL_DECODE is set, but inkling2_flydsl_decode does not import (%r)",
            err,
        )  # fmt: skip
        return False
    return True


def _flydsl_decode(experts, state) -> bool:
    """SGLANG_INKLING2_FLYDSL_DECODE: whether decode batches of the layer run the FlyDSL decode MoE
    (inkling2_flydsl_decode: routing, sort, MXFP4 quantization and both expert GEMMs in one or two launches) in place
    of the fused front and AITER's two stages, on the same prepared tensors. Only where the fused front runs, and
    only the shape the kernel covers: an EP8 rank of Inkling-2-Small's MXFP4 layers on gfx950 (48 of 384 experts,
    hidden 4608, intermediate 2304, caps 4 / 25; top-8 as every fused-front batch). Its kernels compile and its
    persistent state is allocated here, at load, never inside a graph capture. That state is per GPU and token
    bucket, shared by every layer: one call per bucket may be in flight at a time."""
    if not envs.SGLANG_INKLING2_FLYDSL_DECODE.get():
        return False
    covered = (
        state.front is not None
        and state.gate_mode == "separated"
        and tuple(state.w13.shape) == (48, 2 * 2304, 4608 // 2)
        and tuple(state.w2.shape) == (48, 4608, 2304 // 2)
        and experts.num_global_experts == 384
        and (experts.gate_cap, experts.up_cap) == (4.0, 25.0)
        and torch.cuda.get_device_properties(state.w13.device).gcnArchName.split(":")[0] == "gfx950"
        and _flydsl_decode_available()
    )  # fmt: skip
    if covered:
        _warm_flydsl_decode(experts, state)
    logger.info_once(
        "SGLANG_INKLING2_FLYDSL_DECODE: decode batches of the %s expert layers with w13 %s %s",
        "MXFP4" if state.gate_mode == "separated" else "MXFP8", tuple(state.w13.shape),
        "run the FlyDSL decode MoE" if covered else "keep AITER's path",
    )  # fmt: skip
    return covered


def _warm_flydsl_decode(experts, state):
    """One call per token bucket (1, 2, 4, 8 and 16) on placeholder inputs: each bucket's first call compiles its
    kernels and allocates the persistent state that its later calls and graph replays share. The router partials
    are one per 1024 of hidden, as Inkling2Gate.partials hands decode batches over; another count compiles on its
    first call."""
    from sglang.kernels.ops.moe.inkling2_flydsl_decode import moe_decode

    device, hidden = state.w13.device, state.w2.shape[1]
    num_experts, groups = experts.num_global_experts, -(-hidden // 1024)
    weights = (state.w13, state.w13_scale, state.w2, state.w2_scale)
    bias = torch.zeros(num_experts, dtype=torch.float32, device=device)
    scale = torch.ones((), dtype=torch.float32, device=device)
    for tokens in (1, 2, 4, 8, 16):
        x = torch.zeros(tokens, hidden, dtype=torch.bfloat16, device=device)
        partials = torch.zeros(
            groups, tokens, num_experts, dtype=torch.float32, device=device
        )
        moe_decode(
            weights, x, partials, bias, scale, 1.0, 0, num_experts, torch.empty_like(x)
        )
    torch.cuda.synchronize(device)


def uses_fused_front(experts, gate, x) -> bool:
    """Decode-size batches take the fused front (inkling2_aiter_front) in place of route_topk + AITER's sort and
    activation quantization, where the layer has one and the gate is its kind (top-8 with a bias)."""
    from sglang.kernels.ops.moe.inkling2_aiter_front import MAX_TOKENS

    return (
        experts.aiter_moe.front is not None
        and gate.topk == 8
        and gate.bias is not None
        and x.shape[0] <= MAX_TOKENS
    )


# SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE covers BF16_COMBINE_MIN_ROWS to BF16_COMBINE_MIN_TOKENS rows: batches of up to
# 32 rows (decode) keep the FP32 all-reduce, and above BF16_COMBINE_MIN_TOKENS the combine is bf16 already.
BF16_COMBINE_MIN_ROWS = 33


def _bf16_combine(group, out):
    """The EP combine of out (bf16) on the group's custom all-reduce, which group.all_reduce(out) runs for it where it
    takes the rows: AITER's kernels sum the ranks' bf16 rows in FP32 in rank order and round once to bf16, the FP32
    all-reduce's sums rounded to bf16, at half the bytes and without the casts. None where the group would run
    something else on out (another backend first, no custom all-reduce, or one that declines these rows); the caller
    then keeps the FP32 all-reduce, and the flag says so once."""
    if torch.compiler.is_compiling():
        return None
    ca = group.ca_comm
    if (
        group.pymscclpp_comm is not None
        or getattr(group, "_fi_workspace_hint", None) is not None
    ):
        why = "the group's all-reduce runs on another backend"
    elif ca is None or ca.disabled:
        why = "the group has no custom all-reduce"
    else:
        reduced = ca.custom_all_reduce(out)
        if reduced is not None:
            return reduced
        why = f"its custom all-reduce ({type(ca).__name__}) declines the rows"
    print_warning_once(
        f"SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE is on, but {why}; the EP combine keeps the FP32 all-reduce"
    )
    return None


@functools.cache
def _sums_into_fp32(ca_type) -> bool:
    """Whether the custom all-reduce class sums bf16 inputs into FP32 (custom_all_reduce's out_dtype)."""
    return _takes(ca_type.custom_all_reduce, ("out_dtype",))


def _fp32_comm(group, rows):
    """The custom all-reduce that group.all_reduce(rows.float()) reaches, where it takes the bf16 rows into FP32
    itself; else None. The group's own choice of backend decides, on FP32 rows of the same shape. Its FP32 sums add
    the ranks' rows in rank order, as its kernels do for the cast rows, so the result has the same bits. Under
    torch.compile, today's path stays; it is checked before the cached call, which Dynamo would trace."""
    if rows.dtype != torch.bfloat16 or torch.compiler.is_compiling():
        return None
    ca = group.ca_comm
    if ca is None or not _sums_into_fp32(type(ca)):
        return None
    sums = torch.empty(rows.shape, dtype=torch.float32, device="meta")
    if (
        group._can_use_flashinfer_allreduce(sums)
        or group._resolve_outplace_all_reduce_method(sums) != "ca"
    ):
        return None
    return ca


def _all_reduce_fp32(group, rows):
    """group.all_reduce(rows.float()), in one launch where the custom all-reduce takes bf16 rows into FP32."""
    ca = _fp32_comm(group, rows)
    sums = None if ca is None else ca.custom_all_reduce(rows, out_dtype=torch.float32)
    return sums if sums is not None else group.all_reduce(rows.float())


# Decode batches of these row counts leave the EP all-reduce to the layer's routed epilogue
# (inkling2_sconv.ShortConvolution.routed_decode_epilogue), which runs it and the short convolution in one launch
# where AITER has that op (sconv_all_reduce): the row counts that op was timed at, at EP 8.
SCONV_AR_ROWS = (33, 64)


@functools.cache
def _fused_ar_short_conv():
    """AITER's fused all-reduce and short-convolution decode step, or None."""
    try:
        from aiter.ops.custom_all_reduce import launch_fused_allreduce_short_conv
    except ImportError:
        return None
    return launch_fused_allreduce_short_conv


def _fused_comm(group, rows):
    """The custom all-reduce of _fp32_comm where AITER's fused op also takes rows: [rows, dim] bf16 in whole packs of
    4 elements, an equal number of packs per rank, 2, 4 or 8 ranks; else None. The op leaves the size window to its
    caller: _fp32_comm checks it."""
    ca = _fp32_comm(group, rows)
    if ca is None or _fused_ar_short_conv() is None:
        return None
    if (
        rows.dim() != 2
        or not rows.is_contiguous()
        or rows.shape[1] % 4
        or ca.world_size not in (2, 4, 8)
        or (rows.numel() // 4) % ca.world_size
    ):
        return None
    return ca


def _load_fused_op(experts):
    """Where AITER's fused op applies to the layer's decode batches (_fused_comm at a row count of SCONV_AR_ROWS),
    builds or imports its module now: sconv_all_reduce does not launch in the warm-up before a CUDA graph capture, so
    its first call would load the module inside the capture. A call with no rows loads the module and checks the
    operands, then returns before any launch or exchange with the other ranks."""
    if experts.ep_size == 1:
        return
    group = get_parallel().moe_ep_group
    hidden, device = experts.w2_weight.shape[1], experts.w2_weight.device
    for tokens in range(SCONV_AR_ROWS[0], SCONV_AR_ROWS[1] + 1):
        rows = torch.empty(tokens, hidden, dtype=torch.bfloat16, device="meta")
        ca = _fused_comm(group, rows)
        if ca is not None:
            break
    else:
        return

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device=device)

    _fused_ar_short_conv()(
        ca._ptr, empty(0, hidden), empty(0, hidden), empty(hidden, 4), empty(1, 3, hidden),
        empty(0, dtype=torch.int64), empty(0, dtype=torch.bool), 1.0,
    )  # fmt: skip


class PendingRows(RoutedOutput):
    """Combined bf16 rows (top_k 0) whose EP all-reduce _reduce left to the routed decode epilogue."""

    __slots__ = ()
    pending_reduce = True


def _reduce(experts, out, tokens, combine, dtype):
    if experts.ep_size > 1:
        group = get_parallel().moe_ep_group
        if tokens <= BF16_COMBINE_MIN_TOKENS:
            if (
                combine
                and out.dtype == dtype == torch.bfloat16
                and tokens >= BF16_COMBINE_MIN_ROWS
                and envs.SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE.get()
                and is_gfx95_supported()
            ):
                reduced = _bf16_combine(group, out)
                if reduced is not None:
                    return reduced
            if (
                not combine
                and SCONV_AR_ROWS[0] <= tokens <= SCONV_AR_ROWS[1]
                and _fused_comm(group, out) is not None
            ):
                return PendingRows(out, None, 0)
            out = _all_reduce_fp32(group, out)
        else:
            out = group.all_reduce(out)
    if not combine:
        return RoutedOutput(out, None, 0)
    return out.to(dtype)


def reduce_pending(rows):
    """The EP all-reduce _reduce left to the epilogue for PendingRows rows: the combined FP32 rows it would have
    returned."""
    return RoutedOutput(
        _all_reduce_fp32(get_parallel().moe_ep_group, rows.rows), None, 0
    )


def _fused_operands(
    x, weight, cache, metadata, attention, partial, track_mask, track_indices
) -> bool:
    """Whether AITER's fused op takes these operands (it raises on others): attention and partial [rows, dim] of one
    dtype, bf16 or FP32, contiguous and 16 B aligned; the taps [dim, 4], contiguous, and the cache [slots, 3, dim],
    bf16 or FP32, 16 B aligned, the cache with unit column stride and its other strides multiples of 4; an int64 slot
    and a bool flag per row, and the same for tracked rows."""
    rows, dim = x.shape
    io = attention.dtype
    floats = (torch.bfloat16, torch.float32)

    def block(t):
        return (
            t.dtype == io
            and t.shape == x.shape
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
        )

    def per_row(t, dtype):
        return t.dtype == dtype and t.is_contiguous() and t.numel() >= rows

    return (
        io in floats
        and block(attention)
        and (partial is None or block(partial))
        and weight.dtype in floats
        and weight.shape == (dim, 4)
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and cache.dtype in floats
        and cache.shape[1:] == (3, dim)
        and cache.stride(2) == 1
        and cache.stride(0) % 4 == 0
        and cache.stride(1) % 4 == 0
        and cache.data_ptr() % 16 == 0
        and per_row(metadata["safe_idx"], torch.int64)
        and per_row(metadata["cache_mask"], torch.bool)
        and (track_mask is None) == (track_indices is None)
        and (
            track_mask is None
            or (per_row(track_mask, torch.bool) and per_row(track_indices, torch.int64))
        )
    )


@functools.cache
def _note(msg):
    logger.info(msg)


def sconv_all_reduce(
    rows, weight, cache, metadata, attention, partial, track_mask, track_indices
):
    """routed_sconv_epilogue on reduce_pending(rows) in one launch of AITER's fused all-reduce and short-convolution
    decode step: the same output and conv-cache update, bit for bit. None where it does not apply, and in the warm-up
    before a CUDA graph capture, where AITER's 1- and 2-stage all-reduce does not launch either; the caller then runs
    the FP32 sums and the epilogue apart."""
    x = rows.rows
    ca = _fused_comm(get_parallel().moe_ep_group, x)
    if ca is None:
        return None
    if not _fused_operands(
        x, weight, cache, metadata, attention, partial, track_mask, track_indices
    ):
        _note(
            "Inkling2 MoE: the fused all-reduce and short convolution declined the operands; they run apart"
        )
        return None
    if ca._IS_CAPTURING:
        if not torch.cuda.is_current_stream_capturing():
            return None
        registered = ca._capture_registered(x)
    else:
        registered = False
    pool = ca._pool["input"]
    _note(
        "Inkling2 MoE: the EP all-reduce of decode batches runs the short convolution in the same launch"
    )
    return _fused_ar_short_conv()(
        ca._ptr, x, attention, weight, cache, metadata["safe_idx"], metadata["cache_mask"],
        (weight.shape[1] + 1) ** -0.5, partial=partial, track_mask=track_mask, track_indices=track_indices,
        reg_ptr=0 if registered else pool.data_ptr, reg_bytes=0 if registered else pool.max_size,
    )  # fmt: skip


def _forward_flydsl_decode(experts, gate, x, combine):
    """forward_fused_front on the FlyDSL decode MoE (_flydsl_decode): the same routing inputs, prepared tensors and
    EP reduction. The kernel writes every row of its output, zeros for tokens without a local expert."""
    from sglang.kernels.ops.moe.inkling2_flydsl_decode import moe_decode

    state = experts.aiter_moe
    out = moe_decode(
        (state.w13, state.w13_scale, state.w2, state.w2_scale), x, gate.partials(x), gate.bias, gate._one,
        gate.route_scale, experts.ep_rank * state.w13.shape[0], experts.num_global_experts, torch.empty_like(x),
    )  # fmt: skip
    return _reduce(experts, out, x.shape[0], combine, x.dtype)


def forward_fused_front(experts, gate, x, combine):
    """forward() with the router's top-k, AITER's sort and the input quantization from the fused front; same
    experts and stage-1 / stage-2 kernels (block_m 32), same EP reduction. Layers that _flydsl_decode covers run the
    FlyDSL decode MoE instead."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe_2stages

    from sglang.kernels.ops.moe.inkling2_aiter_front import BLOCK_M, fused_front

    state = experts.aiter_moe
    x = x.contiguous()
    if state.flydsl_decode:
        return _forward_flydsl_decode(experts, gate, x, combine)
    qdtype = state.quant_dtype
    weights, ids, sorted_ids, sorted_w, sorted_e, nvalid, q, scales, moe_buf = fused_front(
        state=state.front, partials=gate.partials(x), bias=gate.bias, global_scale=gate._one,
        route_scale=gate.route_scale, x=x, start=experts.ep_rank * state.w13.shape[0],
        num_experts=experts.num_global_experts, fp8=state.gate_mode == "interleave",
    )  # fmt: skip
    out = fused_moe_2stages(
        hidden_states=x, w1=state.w13, w2=state.w2, topk=8, sorted_ids=sorted_ids, sorted_weights=sorted_w,
        sorted_expert_ids=sorted_e, num_valid_ids=nvalid, moe_out=moe_buf, isG1U1=True, block_size_M=BLOCK_M,
        activation=ActivationType.Situv2, quant_type=QuantType.per_1x32,
        q_dtype_a=qdtype, q_dtype_w=qdtype, w1_scale=state.w13_scale, w2_scale=state.w2_scale,
        topk_ids=ids, topk_weights=weights, beta=experts.gate_cap, linear_beta=experts.up_cap,
        expert_mask=state.expert_mask, routing_num_experts=experts.num_global_experts, gate_mode=state.gate_mode,
        prequantized_a1=q.view(qdtype), prequantized_a1_scale=scales.view(dtypes.fp8_e8m0),
    )  # fmt: skip
    return _reduce(experts, out, x.shape[0], combine, x.dtype)


def quantize_input(experts, rows):
    """bf16 MoE input rows MX-quantized per row (32-wide e8m0 blocks; MXFP4 for the A4W4 layers, MXFP8 for the
    a8w8 ones) as forward's quantized input: rows are independent, so a rank may quantize only its own rows."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    return per_1x32_mx_quant_hip(
        rows.contiguous(), scale=None, quant_dtype=experts.aiter_moe.quant_dtype,
        scale_type=dtypes.fp8_e8m0, shuffle=False,
    )  # fmt: skip


# AITER's one-stage EMSORT stack kernel for MXFP4 experts (ROCm/aiter#9625): it takes the bf16 rows, routes them and
# MXFP4-quantizes the rows and the SiTUv2 output inside, on the weights and scales prepare() writes. It reads the ids
# as indices of the experts it is given and skips any id outside [0, local experts), negative ones included; fused_moe
# refuses an expert mask with bf16 rows on MXFP4 weights. So the ids go in shifted by this rank's first expert (other
# ranks' experts land outside the range), without a mask. Its SiTUv2 caps are fixed: AITER refuses a one-stage SiTUv2
# row for other betas.
STK_KERNEL = "emsort_vs_situv2_16x256_stk"
STK_TOKENS = (17, 64)
STK_CAPS = (4.0, 25.0)
STK_DTYPE = torch.bfloat16  # the kernel's rows (fmoe_bf16_...), unquantized


def _stk_state(experts, layout):
    """The EMSORT stack kernel's key for this layer, or None (today's path: A4W4 for MXFP4 layers, A8W8 for MXFP8
    layers). An MXFP4 layer with the kernel's caps gets one where AITER resolves the kernel for the layer's top-k and
    STK_DTYPE rows at every padded token count in STK_TOKENS. The key holds that top-k and dtype, and this rank's first
    expert; forward() runs only calls with that top-k and dtype on the kernel, so each call resolves as the lookup."""
    if (
        layout.gate_mode != "separated"
        or (experts.gate_cap, experts.up_cap) != STK_CAPS
    ):
        return None
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import (
        GateMode,
        _normalize_mxfp4_activation_params,
        get_2stage_cfgs,
        get_inter_dim,
        get_padded_M,
    )

    num, model_dim, inter_dim = get_inter_dim(layout.w13.shape, layout.w2.shape)
    beta, linear_beta, _ = _normalize_mxfp4_activation_params(
        ActivationType.Situv2, experts.gate_cap, experts.up_cap, None
    )
    # fused_moe's own lookup for bf16 rows without a mask; AITER pins differ in which keywords the resolver takes
    keywords = dict(
        is_ep=False, has_stage1_bias=False, has_stage2_bias=False, situ_beta=beta, situ_linear_beta=linear_beta,
        swiglu_limit=None, opus_weights_shuffled=True, gate_up_interleave=None, config_file=None,
        input_dtype=STK_DTYPE, _has_input_activation_scales=False,
    )  # fmt: skip
    accepted = inspect.signature(get_2stage_cfgs).parameters
    keywords = {key: value for key, value in keywords.items() if key in accepted}
    buckets = sorted({get_padded_M(t) for t in range(STK_TOKENS[0], STK_TOKENS[1] + 1)})
    names = {}
    for bucket in buckets:
        config = get_2stage_cfgs(
            bucket, model_dim, inter_dim, num, experts.top_k, STK_DTYPE, STK_DTYPE, layout.quant_dtype,
            QuantType.per_1x32, True, ActivationType.Situv2, False, 0, 0, True, GateMode(layout.gate_mode),
            **keywords,
        )  # fmt: skip
        stage1 = getattr(config.stage1, "keywords", {}) if config.run_1stage else {}
        names[bucket] = stage1.get("kernelName", "") or "a two-stage config"
    if not all(STK_KERNEL in name for name in names.values()):
        resolved = ", ".join(f"{name} at {bucket}" for bucket, name in names.items())
        logger.info_once(
            "Inkling2 MoE: MXFP4 expert layers keep AITER's A4W4 path at %d-%d tokens (AITER resolves %s)",
            *STK_TOKENS, resolved,
        )  # fmt: skip
        return None
    logger.info_once(
        "Inkling2 MoE: MXFP4 expert layers at %d-%d tokens run AITER's %s", *STK_TOKENS, STK_KERNEL
    )  # fmt: skip
    return SimpleNamespace(
        start=experts.ep_rank * num, topk=experts.top_k, dtype=STK_DTYPE
    )


def forward(experts, x, weights, ids, combine, *, quantized=None, reduce=True):
    """All tokens' expert output, reduced over EP; combine=False wraps it as combined rows (top_k 0), or as
    PendingRows, whose EP all-reduce the routed decode epilogue runs (_reduce).
    quantized=(q, scale) from quantize_input replaces x (then None): q (T, H / 2) fp4x2 or (T, H) fp8, scale
    (T, H / 32) e8m0, rows unsorted; AITER then only sorts the scales. reduce=False returns this rank's bf16
    partial sums unreduced, for a caller that reduce-scatters them. Rows of STK_TOKENS tokens run AITER's EMSORT
    stack kernel where the layer has it and the call's top-k and dtype are its lookup's (_stk_state)."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe

    state = experts.aiter_moe
    stk = state.stk
    if stk is not None and not (
        quantized is None
        and STK_TOKENS[0] <= x.shape[0] <= STK_TOKENS[1]
        and (ids.shape[1], x.dtype) == (stk.topk, stk.dtype)
    ):
        stk = None
    if quantized is None:
        hidden, extra = x.contiguous(), {}
    else:
        q, scale = quantized
        hidden = q.view(state.quant_dtype).contiguous()
        # A pre-quantized input carries no output dtype of its own.
        extra = dict(
            a1_scale=scale.view(dtypes.fp8_e8m0).contiguous(), dtype=torch.bfloat16
        )
    out = fused_moe(
        hidden_states=hidden,
        w1=state.w13,
        w2=state.w2,
        topk_weight=weights.float().contiguous(),
        topk_ids=ids.int().contiguous() if stk is None else ids.int() - stk.start,
        expert_mask=state.expert_mask if stk is None else None,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        w1_scale=state.w13_scale,
        w2_scale=state.w2_scale,
        beta=experts.gate_cap,
        linear_beta=experts.up_cap,
        gate_mode=state.gate_mode,
        quant_dtype_a=state.quant_dtype if stk is None else stk.dtype,
        **extra,
    )
    if not reduce:
        return out
    dtype = torch.bfloat16 if x is None else x.dtype
    return _reduce(experts, out, hidden.shape[0], combine, dtype)
