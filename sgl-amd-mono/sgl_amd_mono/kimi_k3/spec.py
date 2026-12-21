# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 on gfx950: the monokernel spec and its forward (RFC #43949).

SGLang's runtime switches the model's forward at attach: a routed decode or
DSpark verify step runs ``_Built.forward`` here, which takes and returns what
``KimiK3ForConditionalGeneration.forward`` does.

One launch a layer. It starts at the attention's TP-local core output, which
is o_proj's input, and ends at the layer's MoE output. It runs, in order:

1. o_proj and the attention-TP all-reduce;
2. the MLP attention-residual seam;
3. the router and its top-16;
4. the latent down and the shared gate_up projections;
5. the MXFP4 experts;
6. the shared down and the latent up projections;
7. the MoE all-reduce.

Both reduces go over a peer buffer. Neither leaves the kernel.

The attention itself stays on SGLang's path. That is where this contract
differs from DeepSeek-V4.1's: the model runs the attention up to
``forward_pre_o_proj``, and the launch owns everything after it. The KDA and
the full-attention layers reach that point the same way. At TP8 both stop at a
``CORE``-wide output. So the launch covers every MoE layer, not one attention
kind.

The kernels read SGLang's weights in place. The dense weights are read as bf16
in their checkpoint layout. o_proj may instead be a Quark per-channel FP8
weight, read as SGLang stored it for its FP8 GEMM (``_o_proj_operands``). The
experts are read in whichever MXFP4 layout AITER's MoE was given: gate / up
interleaved (A8W4, the A16W4 default) or separated (``AITER_SITUV2_A4W4``),
whose preshuffle is byte for byte the one the launch was written for. There is
no prepared-weight copy, so the KV cache budget pays nothing.

Two further differences from DeepSeek-V4.1 are deliberate. Each is argued in
the module that holds it. The mailbox epoch is bumped by the host, not advanced
on the device (``gfx950/tag.py``). And the build compiles by running each
launch once on real weights, not through FlyDSL's compile-only mode
(``_warmup``).
"""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Any

import msgspec
import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.kimi_k3 import (
    CORE,
    HF_CONFIG,
    LINEAR_ATTN_CONFIG,
    MAX_BLOCKS,
    MAX_ROWS,
)

logger = logging.getLogger(__name__)

TP_SIZE = 8
# K2's OPT_* bits (gfx950/layer.py), each bit for bit the launch without it. The
# value replaces layer.K2_OPT, the default: 891 is the launch before OPT_FAST,
# 2622331 the one before OPT_EXPERTS, 3867643 before OPT_O_DEAD and
# OPT_SLICE_SPLIT, 20653051 before OPT_DOWN_STREAM.
K2_OPT = os.environ.get("SGLANG_AMD_MONO_K3_K2_OPT")
# The MLA (DSA) layers' projection front as one launch (gfx950/attention/mla_pre.py):
# AttnRes, fused_qkv_a, the q / kv norms, q_b, g_proj and the indexer's wk,
# weights_proj and wq_b, handed to SGLang's MLA forward and indexer.
MLA_PRE = os.environ.get("SGLANG_AMD_MONO_K3_MLA_PRE", "1") == "1"
# SGLANG_AMD_MONO_K3_K1=0 builds no K1: every KDA layer keeps SGLang's attention.
K1 = os.environ.get("SGLANG_AMD_MONO_K3_K1", "1") == "1"
# SGLANG_AMD_MONO_K3_TILED=0/1, default on at DCP1 only: the narrow launches read their bf16
# weights from copies laid out in MFMA operand tiles, so a wave load is one 1 KB piece (same bits):
# K1's in_proj (~90 MB a KDA layer) and the MLA front's stage 1-2 weights (~74 MB a DSA layer), about
# 8 GB per GPU. DCP>1 serves high concurrency, where the KV and Mamba pools need that memory.
_TILED_ENV = os.environ.get("SGLANG_AMD_MONO_K3_TILED")


def tiled_enabled() -> bool:
    from sglang.srt.runtime_context import get_parallel

    if _TILED_ENV is not None:
        return _TILED_ENV == "1"
    return get_parallel().attn_dcp_size == 1


# SGLANG_AMD_MONO_K3_WIDE=0 keeps only the <=8-row narrow launches.
WIDE = os.environ.get("SGLANG_AMD_MONO_K3_WIDE", "1") == "1"
DCP_SIZES = (1, 8)

# The SGLang names this glue reads, by file under the sglang package (``f(p)``:
# a parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "MONOKERNEL_API_VERSION",
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "MonoSpec.widths(isa)",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
    # the MXFP4 expert layout the launch reads, as AITER's MoE was given it
    "srt/layers/quantization/mxfp4.py": ("_aiter_situ_uses_gu_interleaved_weights",),
    # the K3 AITER switch the expert layout depends on (its renamed Envs field is
    # optional: SGLANG_AITER_K3_OPT is read where it does not exist yet) and the
    # host-only Mamba checkpoint switch (required)
    "srt/environ.py": ("envs", "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT"),
    # the SiTU parameters K2 hard-codes
    "srt/configs/kimi_linear.py": (
        "activation_situ_beta",
        "activation_situ_linear_beta",
    ),
    # a Quark per-channel FP8 projection, and whether SGLang preshuffled it; scheme is
    # set on every Quark linear, and a non-Quark linear has none (a guarded read)
    "srt/layers/quantization/quark/quark.py": ("scheme",),
    "srt/layers/quantization/quark/schemes/quark_w8a8_fp8.py": (
        "QuarkW8A8Fp8",
        "weight_qscheme",
        "is_static_input_scheme",
        "weight_scale",
    ),
    "srt/layers/quantization/fp8_utils.py": (
        "use_aiter_bpreshuffle_gemm",
        "use_aiter_bpreshuffle_gemm(output_size)",
    ),
    # o_proj's bias, which the launch has no term for
    "srt/layers/linear.py": ("bias",),
    # the experts' activation, which the launch computes as SiTU
    "srt/layers/moe/fused_moe_triton/layer.py": ("moe_runner_config",),
    "srt/layers/moe/moe_runner/base.py": ("activation",),
    "srt/utils/common.py": (
        "BumpAllocator",
        "get_bool_env_var",
    ),
    # mlp-sync padding and decode CUDA graph batch-size alignment
    "srt/layers/dp_attention.py": (
        "require_mlp_sync",
        "get_cuda_graph_batch_size_alignment",
    ),
    # the model's own forward, which _Built reproduces for a routed step
    "srt/managers/mm_utils.py": ("general_mm_embed_routine",),
    "srt/managers/schedule_batch.py": ("Modality",),
    "srt/layers/layer_boundary/__init__.py": (
        "AttentionInputs",
        "get_attn_tp_context",
    ),
    "srt/layers/layer_boundary/residual/batch.py": (
        "final_norm",
        "fold",
        "set_written",
        "start",
        "written_residual",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        "get_exec",
        "get_spec",
        "get_schedule",
        "get_memory",
    ),
    "srt/arg_groups/fields/memory.py": ("enable_unified_memory",),
    "srt/arg_groups/fields/exec_.py": (
        "cuda_graph_config",
        "cuda_graph_max_bs_decode",
        "enable_linear_replayssm_spec",
        "enable_two_batch_overlap",
        "moe_a2a_backend",
    ),
    "srt/model_executor/cuda_graph_config.py": (
        "decode",
        '"decode"',
        "bs",
        "backend",
        '"disabled"',
    ),
    "srt/arg_groups/cuda_graph_hook.py": (
        "_cuda_graph_config_locked",
        '"bs"',
    ),
    "srt/arg_groups/fields/schedule.py": ("max_running_requests",),
    "srt/arg_groups/fields/spec.py": (
        "speculative_algorithm",
        "speculative_num_draft_tokens",
    ),
    "srt/arg_groups/fields/parallel.py": (
        "dcp_size",
        "dcp_comm_backend",
        "attn_cp_size",
        "enable_prefill_cp",
        "disable_attn_tp_gather",
        "moe_dense_tp_size",
        "tp_size",
    ),
    # the KV offload paths Feature.KV_OFFLOAD admits besides HiCache
    "srt/arg_groups/fields/*.py": (
        "enable_lmcache",
        "enable_flexkv",
        "disaggregation_decode_enable_offload_kvcache",
    ),
    # the attention stops here and the launch runs o_proj; both attention
    # classes expose it. The rest are what the forward and the checks read.
    "srt/models/kimi_k3.py": (
        "AuxHiddenStateList",
        "_cdiv",
        "forward_pre_o_proj",
        "layer_idx",
        "use_latent_moe",
        "routed_expert_norm",
        "routed_expert_up_proj",
        "use_attn_residuals",
        "_sp_moe",
        "all_reduce_fusion",
        "experts",
        "o_proj",
        "layers",
        "language_model",
    ),
}


def _text_config(hf_config):
    """Kimi-K3's shapes live on the text config; a text-only checkpoint has
    none and is its own text config."""
    return getattr(hf_config, "text_config", None) or hf_config


def _linear_attn_config(hf_config) -> dict:
    return getattr(_text_config(hf_config), "linear_attn_config", None) or {}


def _backbone(model):
    """The K3 language backbone, under the VLM wrapper or on its own."""
    return getattr(model, "language_model", model).model


def _covered_layers(hf_config) -> list[int]:
    """The layers the launch can run: every MoE layer. Which attention a layer
    runs does not matter -- the launch starts after it."""
    t = _text_config(hf_config)
    dense = int(getattr(t, "first_k_dense_replace", 0) or 0)
    freq = int(getattr(t, "moe_layer_freq", 1) or 1)
    return [i for i in range(dense, int(t.num_hidden_layers)) if i % freq == 0]


# SGLang's Kimi-K3 AITER switch, which keeps the experts at their native
# 384-wide intermediate; an SGLang without the Envs field reads the old name.
def _k3_aiter_opt() -> bool:
    from sglang.srt.environ import envs

    field = getattr(envs, "SGLANG_OPT_HIP_K3_AITER", None)
    if field is not None:
        return bool(field.get())
    from sglang.srt.utils.common import get_bool_env_var

    return get_bool_env_var("SGLANG_AITER_K3_OPT")


def _decode_graph_settings(cuda_graph_config) -> tuple[list[int] | None, bool]:
    if cuda_graph_config is None:
        return None, True
    decode = cuda_graph_config.decode
    # SGLang's Backend.DISABLED is the string "disabled" (cuda_graph_config.py).
    return decode.bs, decode.backend == "disabled"


def _cfg_needs_attn_tp_gather(cfg) -> bool:
    return not cfg.disable_attn_tp_gather and (
        cfg.moe_a2a_backend not in (None, "none") or cfg.moe_dense_tp_size is not None
    )


def _cfg_graph_mul_base(cfg) -> int:
    mul = 2 if cfg.enable_two_batch_overlap else 1
    if _cfg_needs_attn_tp_gather(cfg):
        mul *= int(cfg.tp_size or 1)
    return max(1, mul)


def _runtime_graph_mul_base() -> int:
    try:
        from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
    except ImportError:  # SGLang before sgl-project/sglang#48781
        try:
            from sglang.srt.utils.common import get_cuda_graph_batch_size_alignment
        except ImportError:
            return 1
    try:
        return max(1, int(get_cuda_graph_batch_size_alignment()))
    except (ValueError, RuntimeError):
        return 1


def _effective_req_cap(
    max_running_reqs: int, *, graphs_disabled: bool, mul_base: int
) -> int:
    """Request cap for width selection: raw cap for eager, or ceil-aligned to
    SGLang's decode CUDA graph batch-size alignment for graph-enabled runs."""
    if max_running_reqs <= 0 or graphs_disabled or mul_base <= 1:
        return max_running_reqs
    return ((max_running_reqs + mul_base - 1) // mul_base) * mul_base


def _unsupported_draft_tokens_reason(tokens: int) -> str:
    return (
        f"--speculative-num-draft-tokens {tokens} exceeds the narrow limit "
        f"{MAX_ROWS} and has no wide launch"
    )


def _graph_config_disable_reasons(cfg) -> list[str]:
    reasons: list[str] = []
    sizes, graphs_disabled = _decode_graph_settings(cfg.cuda_graph_config)
    sizes_locked = ("decode", "bs") in cfg._cuda_graph_config_locked
    req_cap = _effective_req_cap(
        int(cfg.max_running_requests or 0),
        graphs_disabled=graphs_disabled,
        mul_base=_cfg_graph_mul_base(cfg),
    )
    try:
        tokens, wide_runs = _wide_step_shape(
            cfg.speculative_algorithm,
            cfg.speculative_num_draft_tokens,
            cfg.cuda_graph_max_bs_decode,
            req_cap,
            cuda_graph_config=cfg.cuda_graph_config,
            sizes_locked=sizes_locked,
        )
    except ValueError as err:
        reasons.append(str(err))
        tokens = (
            int(cfg.speculative_num_draft_tokens or 1)
            if cfg.speculative_algorithm is not None
            else 1
        )
        wide_runs = False
    if tokens > MAX_ROWS and not wide_runs:
        reasons.append(_unsupported_draft_tokens_reason(tokens))
    if sizes and not graphs_disabled and sizes_locked:
        bad_types = [
            bs for bs in sizes if not isinstance(bs, int) or isinstance(bs, bool)
        ]
        if bad_types:
            reasons.append(
                f"locked decode CUDA graph batch sizes {list(sizes)} contain "
                f"non-integer entries {bad_types}"
            )
        else:
            nonpos = [bs for bs in sizes if bs <= 0]
            if nonpos:
                reasons.append(
                    f"locked decode CUDA graph batch sizes {list(sizes)} contain "
                    f"nonpositive entries {nonpos}"
                )
            elif not wide_runs and tokens <= MAX_ROWS:
                effective = [bs for bs in sizes if req_cap == 0 or bs <= req_cap]
                if not any(bs * tokens <= MAX_ROWS for bs in effective):
                    max_bs = MAX_ROWS // tokens
                    if req_cap > 0:
                        max_bs = min(max_bs, req_cap)
                    reasons.append(
                        f"locked decode CUDA graph batch sizes {list(sizes)} have no "
                        f"routable width <= {MAX_ROWS} within max_running_requests={req_cap or 'unbounded'} "
                        f"at {tokens} token(s)/request (add a batch size <= {max_bs})"
                    )
    if WIDE and wide_runs and cfg.enable_linear_replayssm_spec:
        if _host_only_mamba():
            reasons.append(HOST_ONLY_RING_REASON)
        if getattr(cfg, "enable_unified_memory", False):
            reasons.append(UNIFIED_RING_REASON)
    return reasons


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``SPEC.requires`` cannot state: the shapes, which live on the text
    config and so are out of ``requires.hf_config``'s reach; SGLang's K3 AITER
    switch; the server's KV offload, context parallel (DCP size and exchange) and
    wide-step settings; and FlyDSL."""
    t = _text_config(hf_config)
    linear = _linear_attn_config(hf_config)
    reasons = [
        f"text config {k} {getattr(t, k, None)!r} is not {v!r}"
        for k, v in HF_CONFIG.items()
        if getattr(t, k, None) != v
    ]
    reasons += [
        f"linear_attn_config {k} {linear.get(k)!r} is not {v!r}"
        for k, v in LINEAR_ATTN_CONFIG.items()
        if linear.get(k) != v
    ]
    # The bank rows a layer's MLP seam reads grow with the layer index; the
    # launch is built for MAX_BLOCKS of them.
    block = getattr(t, "attn_res_block_size", None)
    if not block:
        reasons.append("needs the attention-residual stream (attn_res_block_size)")
    else:
        last = max(_covered_layers(hf_config), default=0)
        blocks = -(-last // block) + int(last % block == 0)
        if blocks > MAX_BLOCKS:
            reasons.append(
                f"attn_res_block_size {block} gives layer {last} {blocks} "
                f"attention-residual blocks, the launch is built for {MAX_BLOCKS}"
            )
    if not _k3_aiter_opt():
        reasons.append(
            "needs SGLANG_OPT_HIP_K3_AITER=1 (SGLANG_AITER_K3_OPT=1 before the "
            "rename): without it the experts are padded past their native "
            "384-wide intermediate"
        )
    # K2 computes SiTU with fixed (beta, linear_beta); SGLang reads them from the config
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import BETA, LBETA

    situ = (t.activation_situ_beta, t.activation_situ_linear_beta)
    if situ != (BETA, LBETA):
        reasons.append(
            f"SiTU (beta, linear_beta) is {situ}; the launch computes ({BETA}, {LBETA})"
        )
    if cfg is not None:
        reasons += _offload_disable_reasons(cfg)
        dcp = cfg.dcp_size or 1
        if dcp not in DCP_SIZES:
            reasons.append(f"--dcp-size {dcp} is not one of {list(DCP_SIZES)}")
        elif dcp > 1 and cfg.dcp_comm_backend != "a2a":
            # DCP was validated on the a2a exchange, SGLang's default on ROCm at DCP8
            reasons.append(
                f"--dcp-comm-backend {cfg.dcp_comm_backend} is not served; DCP runs on a2a"
            )
        if (cfg.attn_cp_size or 1) > 1 or cfg.enable_prefill_cp:
            reasons.append(
                "attention context parallel is on; only --dcp-size is accepted"
            )
        if _cfg_needs_attn_tp_gather(cfg):
            reasons.append("mlp-sync padding is on")
    if cfg is not None:
        reasons += _graph_config_disable_reasons(cfg)
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons


# A Quark per-channel FP8 linear -> (in AITER's (16, 16) preshuffle, the [out, in]
# storage, its fp32 row scale); raises ValueError naming the misfit.
def _quark_fp8_storage(linear, name: str):
    from sglang.srt.layers.quantization.fp8_utils import use_aiter_bpreshuffle_gemm
    from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8

    scheme = getattr(linear, "scheme", None)
    if not (
        isinstance(scheme, QuarkW8A8Fp8) and scheme.weight_qscheme == "per_channel"
    ):
        raise ValueError(f"an FP8 {name} is read only as Quark per-channel FP8")
    if getattr(linear, "bias", None) is not None:
        raise ValueError(f"the FP8 {name} has a bias, which the launch does not add")
    # The launch multiplies the bf16 activation and applies only the weight scale;
    # a static input scale would be clipped and rounded by SGLang and not by it.
    if scheme.is_static_input_scheme:
        raise ValueError(f"the FP8 {name} quantizes its input statically")
    if linear.weight.dim() != 2:
        raise ValueError(f"the FP8 {name} weight is not 2-D")
    # SGLang stores the weight transposed for its FP8 GEMM
    storage = linear.weight.t()
    if storage.dtype != torch.float8_e4m3fn:
        raise ValueError(f"the FP8 {name} is {storage.dtype}, not E4M3 (float8_e4m3fn)")
    if not storage.is_contiguous():
        raise ValueError(f"the FP8 {name} is not SGLang's transposed contiguous weight")
    rows = storage.shape[0]
    scale = linear.weight_scale
    if not (
        isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.numel() == rows
        and scale.is_contiguous()
    ):
        raise ValueError(
            f"the FP8 {name} has no fp32 scale for each of its {rows} rows"
        )
    # preshuffled exactly when SGLang's own GEMM chose that at load
    return use_aiter_bpreshuffle_gemm(rows), storage, scale.view(rows)


# o_proj as the launch reads it: (``O_*`` format, the [7168, 1536] storage,
# its fp32 scale a row or None). Raises ValueError naming what does not fit.
def _o_proj_operands(o_proj):
    from sgl_amd_mono.kimi_k3.gfx950.stages import oproj

    hidden = HF_CONFIG["hidden_size"]
    # GPTQ / AWQ-style linears keep qweight and have no weight
    weight = getattr(o_proj, "weight", None)
    if weight is None:
        raise ValueError("o_proj has no weight")
    if o_proj.bias is not None:
        raise ValueError("o_proj has a bias")
    if weight.dtype == torch.bfloat16:
        if tuple(weight.shape) != (hidden, CORE) or not weight.is_contiguous():
            raise ValueError(f"o_proj is not a contiguous bf16 [{hidden}, {CORE}]")
        return oproj.O_BF16, weight, None
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"o_proj is {weight.dtype}, not bf16 or Quark FP8 E4M3")
    shuffled, storage, scale = _quark_fp8_storage(linear=o_proj, name="o_proj")
    if tuple(storage.shape) != (hidden, CORE):
        raise ValueError(
            f"the FP8 o_proj is {tuple(storage.shape)}, not [{hidden}, {CORE}]"
        )
    return (oproj.O_FP8_SHUFFLED if shuffled else oproj.O_FP8), storage, scale


def _offload_disable_reasons(cfg) -> list[str]:
    # Feature.KV_OFFLOAD also admits these; only HiCache has run under the wide launches.
    flags = {
        "--enable-lmcache": cfg.enable_lmcache,
        "--enable-flexkv": cfg.enable_flexkv,
        "--disaggregation-decode-enable-offload-kvcache": (
            cfg.disaggregation_decode_enable_offload_kvcache
        ),
    }
    return [
        f"{flag}: only HiCache's KV offload is supported"
        for flag, on in flags.items()
        if on
    ]


HOST_ONLY_RING_REASON = (
    "wide launch does not support request-scoped ReplaySSM rings "
    "(SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 with --enable-linear-replayssm-spec)"
)
UNIFIED_RING_REASON = (
    "wide launch does not support request-scoped ReplaySSM rings "
    "(--enable-unified-memory with --enable-linear-replayssm-spec)"
)


def _host_only_mamba() -> bool:
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.get())


def _unified_memory_enabled() -> bool:
    from sglang.srt.runtime_context import get_memory

    try:
        return bool(getattr(get_memory(), "enable_unified_memory", False))
    except ValueError:
        return False


def _wide_widths_for_step(tokens: int, *, max_running_reqs: int) -> tuple[int, ...]:
    from sgl_amd_mono.kimi_k31 import wide

    if not WIDE or tokens not in wide.SUPPORTED_L:
        return ()
    mine = wide.widths_at(tokens)
    if max_running_reqs > 0:
        cap = max_running_reqs * tokens
        return tuple(w for w in mine if w <= cap)
    return mine


def _wide_step_shape(
    spec_algo,
    draft_tokens,
    graph_max_bs,
    max_running_reqs,
    *,
    cuda_graph_config=None,
    sizes_locked: bool = True,
) -> tuple[int, bool]:
    tokens = int(draft_tokens or 1) if spec_algo is not None else 1
    sizes, graphs_disabled = _decode_graph_settings(cuda_graph_config)
    req_cap = int(max_running_reqs or 0)
    mine = _wide_widths_for_step(tokens, max_running_reqs=req_cap)
    if not mine:
        return tokens, False
    if graphs_disabled:
        return tokens, True
    if sizes:
        if not sizes_locked:
            # handle_monokernel aligns unlocked sizes up to max(sizes) via covered_capture_sizes.
            pos = [int(bs) for bs in sizes if int(bs) > 0]
            if not pos:
                return tokens, False
            ceil_bs = max(pos)
            if req_cap > 0:
                ceil_bs = min(ceil_bs, req_cap)
            return tokens, mine[0] <= ceil_bs * tokens
        served = set(mine)
        return tokens, any(
            bs * tokens in served
            for bs in sizes
            if isinstance(bs, int)
            and not isinstance(bs, bool)
            and bs > 0
            and (req_cap == 0 or bs <= req_cap)
        )
    max_bs = max(int(graph_max_bs or 0), req_cap)
    if max_bs == 0:
        return tokens, True
    return tokens, mine[0] <= max_bs * tokens


def _wide_will_run() -> bool:
    """Whether the current server's steps reach a width the wide launch serves
    (``_wide_step_shape``)."""
    from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

    try:
        spec = get_spec()
        graph = get_exec().graph
        _, graphs_disabled = _decode_graph_settings(graph.cuda_graph_config)
        req_cap = _effective_req_cap(
            int(get_schedule().max_running_requests or 0),
            graphs_disabled=graphs_disabled,
            mul_base=1 if graphs_disabled else _runtime_graph_mul_base(),
        )
        _, wide_runs = _wide_step_shape(
            spec.speculative_algorithm,
            spec.speculative_num_draft_tokens,
            graph.cuda_graph_max_bs_decode,
            req_cap,
            cuda_graph_config=graph.cuda_graph_config,
        )
    except ValueError:
        return False
    return wide_runs


def _wide_model_disable_reasons(layers, covered: list[int]) -> list[str]:
    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
    from sgl_amd_mono.kimi_k31 import wide

    reasons: list[str] = []
    try:
        replayssm = k1_mod._ring_mode()
    except ValueError:
        replayssm = False
    if replayssm and _host_only_mamba():
        reasons.append(HOST_ONLY_RING_REASON)
    if replayssm and _unified_memory_enabled():
        reasons.append(UNIFIED_RING_REASON)
    _, state_reasons = k1_mod._state_config()
    reasons += state_reasons
    for i in covered:
        missing = wide._missing_moe_hip_attrs(layers[i].mlp)
        if missing:
            reasons.append(f"layer {i}: KimiK3MoE lacks gfx950 HIP paths {missing}")
            break
    kda_layers = [i for i in covered if k1_mod._is_kda_layer(layers[i])]
    for i in kda_layers:
        attn = layers[i].self_attn
        try:
            k1_mod._validate_in_proj_operands(attn)
        except ValueError as e:
            reasons.append(f"layer {i}: {e}")
            break
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    """Every per-layer check the config cannot answer. The kernels read each
    weight as a raw address, so a wrong dtype, shape or layout is read as if it
    were the expected one."""
    try:
        from sglang.srt.layers.dp_attention import require_mlp_sync
    except ImportError:  # SGLang before sgl-project/sglang#48781
        from sglang.srt.utils.common import require_mlp_sync

    from sgl_amd_mono.kimi_k3.gfx950.stages.moe import LAT, RI, E

    hidden = HF_CONFIG["hidden_size"]
    covered = _covered_layers(hf_config)
    layers = _backbone(model).layers
    reasons = []
    if require_mlp_sync():
        # mlp-sync pads extend batches to a multiple of attn_tp_size; the
        # launch has no padded-row handling.
        reasons.append("mlp-sync padding is on")
    for i in covered:
        layer = layers[i]
        attn, moe = layer.self_attn, layer.mlp
        experts = getattr(moe, "experts", None)
        up = getattr(moe, "routed_expert_up_proj", None)
        try:
            _o_proj_operands(attn.o_proj)
            o_proj_reason = None
        except ValueError as e:
            o_proj_reason = str(e)
        checks = (
            (moe.use_latent_moe, "not a latent MoE layer"),
            (moe.routed_expert_norm is not None, "no latent RMSNorm"),
            (
                up is not None
                and up.weight.shape[0] == hidden
                and up.weight.is_contiguous(),
                f"the latent up projection is not a contiguous [{hidden}, latent]",
            ),
            (
                experts is not None
                and getattr(experts.w13_weight, "is_shuffled", False)
                and getattr(experts.w2_weight, "is_shuffled", False),
                "the experts are not in aiter's preshuffled MXFP4 layout",
            ),
            # The launch indexes an expert at its native 384-wide intermediate;
            # a padded one (512) would be read at the wrong strides.
            (
                experts is None
                or (
                    tuple(experts.w13_weight.shape) == (E, 2 * RI, LAT // 2)
                    and tuple(experts.w2_weight.shape) == (E, LAT, RI // 2)
                ),
                f"the experts are not [{E}, {2 * RI}, {LAT // 2}] / "
                f"[{E}, {LAT}, {RI // 2}] packed MXFP4 (a padded intermediate)",
            ),
            # K2 computes SiTU for routed and shared experts alike; another
            # activation would also read as AITER's separated A4W4 layout.
            (
                experts is not None and experts.moe_runner_config.activation == "situ",
                "the experts' activation is not SiTU, which the launch computes",
            ),
            (layer.use_attn_residuals, "no attention-residual stream"),
            # SP-MoE reduce-scatters o_proj's output and the fused all-reduce
            # completes it out of a symmetric buffer; the launch does neither.
            (not layer._sp_moe, "SP-MoE is on"),
            (not layer.all_reduce_fusion, "the fused attention all-reduce is on"),
            (
                hasattr(attn, "forward_pre_o_proj"),
                "the attention cannot stop before o_proj",
            ),
            # The MLA cores reach o_proj from several places, so stopping
            # before it rides on the gated o_proj wrapper, which only exists
            # with the output gate. The KDA layers have no such attribute and
            # stop before o_proj on their own.
            (
                getattr(attn, "use_output_gate", True),
                "the MLA output gate is off, and the split before o_proj "
                "rides on its wrapper (mla_use_output_gate)",
            ),
            (o_proj_reason is None, o_proj_reason),
        )
        reasons += [f"layer {i}: {why}" for ok, why in checks if not ok]
        if reasons and i > covered[0]:
            break  # one layer's reasons say it for all
    if WIDE and _wide_will_run():
        reasons += _wide_model_disable_reasons(layers, covered)
    return reasons


def _build_narrow(model, hf_config, ctx, narrow_widths):
    """Pack every covered layer and compile the narrow (<= MAX_ROWS) widths."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
    from sgl_amd_mono.kimi_k3.gfx950.runner import K3MonoRunner

    backbone = _backbone(model)
    p = get_parallel()
    device = backbone.layers[0].input_layernorm.weight.device
    # the peer handshake is collective: every rank reaches it here
    runner = K3MonoRunner(p.tp_size, p.tp_rank, p.tp_group.cpu_group, device)
    runner.set_deadline(ctx.deadline_s)
    layers, batches = {}, {}
    for rows in narrow_widths:
        for i in _covered_layers(hf_config):
            packed = _weights(backbone.layers[i], i, rows, runner)
            layers.setdefault(rows, {})[i] = packed
        # FlyDSL compiles a launcher on its first call, and the first real call
        # is inside a CUDA graph capture, where compiling aborts the process.
        # A compile-only call cannot stand in: with zero arguments the buffer
        # loads fold to a pattern LLVM cannot select. So run each launch once,
        # on this layer's real weights and throwaway activations. Every rank
        # runs the same launches in the same order, so the peer waits pair up
        # exactly as they do on a served step.
        #
        # K1's conv rows come from its batch, so that is built first.
        batches[rows] = k1_mod.build_batch(layers[rows], device)
        _warmup(runner, layers[rows], rows)
    if tiled_enabled():
        logger.info(
            "monokernel: SGLANG_AMD_MONO_K3_TILED is on: narrow launches read tiled "
            "weight copies, %.2f GiB more device memory on rank %d",
            (
                k1_mod.tiled_copy_bytes(backbone.layers)
                + _mla_tiled_copy_bytes(backbone.layers)
            )
            / 2**30,
            p.tp_rank,
        )
    return _Built(model, runner, layers, batches)


def _build(model, hf_config, ctx, *, use_wide: bool | None = None):
    """Pack every covered layer and compile the narrow and (when reached) wide widths."""
    from sglang.srt.runtime_context import get_parallel

    narrow_widths = tuple(w for w in ctx.widths if w <= MAX_ROWS)
    narrow = _build_narrow(model, hf_config, ctx, narrow_widths)
    wide_on = WIDE if use_wide is None else use_wide
    if not (wide_on and any(w > MAX_ROWS for w in ctx.widths)):
        return narrow
    from sgl_amd_mono.kimi_k31 import wide

    L = wide.tokens()
    served = _wide_build_rows(ctx.widths, L)
    if not served:
        if L not in wide.SUPPORTED_L:
            logger.info(
                "monokernel: wide launch off for %d token(s)/request (supported: %s); "
                "steps > %d rows use SGLang's backbone",
                L,
                list(wide.SUPPORTED_L),
                MAX_ROWS,
            )
        # No wide launch to build (unsupported L or every routed width past MAX_ROWS
        # belongs to another L); those steps run SGLang's own backbone.
        return _WideBuilt(narrow, None)

    def mem():
        return (
            torch.cuda.mem_get_info()[0],
            torch.cuda.memory_allocated(),
            torch.cuda.memory_reserved(),
        )

    def used(a, b):
        return "device {:.2f} / torch allocated {:.2f} / reserved {:.2f} GiB".format(
            *((x - y) / 2**30 for x, y in ((a[0], b[0]), (b[1], a[1]), (b[2], a[2])))
        )

    p = get_parallel()
    device = _backbone(model).layers[0].input_layernorm.weight.device
    m0 = mem()
    w = wide.Wide(
        model,
        p.tp_rank,
        p.tp_group.cpu_group,
        device,
        L=L,
        max_rows=max(served),
    )
    m1 = mem()
    w.warmup()
    m2 = mem()
    torch.cuda.empty_cache()
    wide._say(
        f"memory: wide layers {used(m0, m1)}; warmup {used(m1, m2)}; "
        f"after empty_cache {used(m0, mem())}"
    )
    return _WideBuilt(narrow, w)


def _wide_build_rows(widths, L: int) -> list:
    """The routed widths the wide launch serves at L draft tokens (the binding also routes
    another L's widths that are multiples of L; those run SGLang's own backbone)."""
    from sgl_amd_mono.kimi_k31 import wide

    mine = set(wide.widths_at(L))
    return [w for w in widths if w in mine]


def _warmup(runner, packed_layers: dict, rows: int) -> None:
    """Launch every layer once at this width, before any graph capture."""
    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    device = runner.device
    core = torch.zeros(rows, CORE, dtype=torch.bfloat16, device=device)
    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=device)
    banks: dict[int, torch.Tensor] = {}

    def bank(nb: int):
        # One row past the nb blocks the launch reads: a block-write layer's
        # launch (K1 or mla_pre, key.write_idx == nb) stores its updated prefix
        # in block nb, as a served step does into the bank's spare capacity.
        # An nb-row bank put the last token's write one HIDDEN row past the end
        # and zeroed whatever the allocator had placed there (seen: a later
        # layer's indexer k_norm at 8 draft tokens, which silently broke that
        # layer's DSA top-k).
        if nb not in banks:
            banks[nb] = torch.zeros(
                rows, nb + 1, HIDDEN, dtype=torch.bfloat16, device=device
            )
        return banks[nb]

    for packed in packed_layers.values():
        # K1 first: on a served step it runs before this layer's K2, so the
        # waits pair up in the same order here as there.
        if packed.k1 is not None:
            k1_mod.warmup(
                runner, packed.k1, runner.prefix[:rows], bank(packed.k1.key.nblocks)
            )
        if packed.mla is not None:
            from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp

            key, w = packed.mla
            mp.mla_pre_launch(
                key, prefix=runner.prefix[:rows], blocks=bank(key.nblocks), w=w,
                out=_mla_outputs(rows, device), scratch=runner.scratch,
                layer=packed.i, epoch=runner.epoch,
            )  # fmt: skip
        _k2_launch(
            runner, packed, core, runner.prefix[:rows], bank(packed.key.nblocks), out
        )
    torch.cuda.synchronize()


# Bounds against SGLang's standard path on the same GPU. They come from what
# test/kernels/kimi_k3 measures at TP8, with a little room. Each number below
# is the worse of the two prefix modes, and for the MoE the worst of widths
# 1, 4 and 8:
#
#   k2.prefix  cos 1.000000            k2.x  cos 1.000000
#   k2.out     cos 0.999994 rel 0.0036
#   moe.out    cos 0.999847 rel 0.0175
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        # The updated attention-residual prefix: o_proj, the TP reduce and
        # the add. The reduce sums the same bf16 partials in the same rank
        # order as the standard path, so the result is exact. A bound below
        # 1.0 would let a reordered reduce through.
        "k2.prefix.cosine": 1.0 - 1e-7,
        # The seam: slice, gate, mix, then the FFN input norm. Also exact.
        "k2.x.cosine": 1.0 - 1e-7,
        # The same two on a Quark FP8 o_proj (check_k2 --o-proj fp8*). Not exact:
        # the launch widens the weight to bf16 and sums in MFMA order, SGLang's
        # FP8 GEMM quantizes the activation, and no reference sums in the
        # launch's order, so a sum near a bf16 rounding boundary can land one ulp
        # apart. Measured on 8x MI355X against check_k2's torch reference (the
        # E4M3 weight in fp32 times the unquantized activation, row-scaled): prefix
        # 1 - 1.19e-7 accumulating (one fp32 ulp of the cosine), exactly 1 resetting.
        "k2_fp8.prefix.cosine": 1.0 - 1e-6,
        "k2_fp8.x.cosine": 1.0 - 1e-6,
        # The layer output: the MoE on top of the seam. The expert sums land in
        # another order, so this is bf16 rounding, not exact.
        "k2.out.cosine": 0.99999,
        "k2.out.rel": 0.005,
        # The MoE launch, which runs in no forward: the kernel checks use it as
        # the reference for the MoE half of the layer launch. Looser than
        # k2.out because the check feeds it a fresh input at every width, and
        # one row has the least averaging.
        "moe.out.cosine": 0.9998,
        "moe.out.rel": 0.02,
        # SGLANG_AMD_MONO_CHECK, which scores K1 against SGLang's own
        # attention on the real weights at TP8, over 28 steps of one request:
        #
        #   k1.core    cos 0.99999678  rel 0.0026
        #   k1.bank    rel 0 (bit for bit); cos 0.99999982
        #   k1.ssm     cos 0.99999976  rel 0.00033
        #   k1.window  cos 0.99999988  rel 0.00032
        #
        # The gated core output: the in-projection, f_b, the conv and the
        # recurrence. Its reference sums in another order, so this is bf16
        # rounding.
        "k1.core.cosine": 0.99999,
        "k1.core.rel": 0.004,
        # The bank row the launch writes in place of AttnResidual.write. The
        # same values in the same order, so it is exact: rel is what holds it
        # to that, and DSpark's capture reads the bank, so a row that drifts
        # changes the draft's input. The cosine bound is the looser of the two
        # on purpose. Cosine of two 4608-wide bf16 rows carries its own
        # rounding, measured down to 0.99999982 on rows that are bit for bit.
        "k1.bank.cosine": 1.0 - 1e-6,
        "k1.bank.rel": 0.0,
        # The recurrent state staged for the step's verify rows.
        "k1.ssm.cosine": 1.0 - 1e-6,
        "k1.ssm.rel": 0.001,
        # The conv window handed back to SGLang's speculative state, which the
        # accept-time commit reads. Nothing in the serving path reports a wrong
        # one: it shows up as a lower acceptance length and a GSM8K score a few
        # points down. Measured exact, so the bound is tight on purpose.
        "k1.window.cosine": 1.0 - 1e-6,
        "k1.window.rel": 0.001,
        # K1 on a Quark FP8 in-projection (k1_fp8), against the same check. SGLang
        # quantizes the projection's input to FP8 a token and K1 multiplies it
        # in bf16, so every output moves by that quantization, about 1%; the
        # bank row is still exact. Worst of 10385 layer steps of three requests
        # at TP8 with ReplaySSM and a bf16 state, with room:
        #
        #   core    cos 0.99788   rel 0.065    window  cos 0.99994  rel 0.0115
        #   ring_k  cos 0.99990   rel 0.0139   ring_v  cos 0.99970  rel 0.0245
        #   ring_g  cos 0.99988   rel 0.0167   ring_b  cos 0.99995  rel 0.0100
        #
        # ring_* are the ReplaySSM ring rows the commit replays (raw k / v, the
        # log-decay gate, beta), in place of the ssm state.
        "k1_fp8.core.cosine": 0.997,
        "k1_fp8.core.rel": 0.08,
        "k1_fp8.bank.cosine": 1.0 - 1e-6,
        "k1_fp8.bank.rel": 0.0,
        "k1_fp8.window.cosine": 0.9999,
        "k1_fp8.window.rel": 0.015,
        # The cosine is what test_kimi_k3_wide_fp8.py measures on wide snapshots
        # (ring=False, bf16/fp32 state); the rel metric stays unbounded until measured.
        "k1_fp8.ssm.cosine": 0.9995,
        "k1_fp8.ring_k.cosine": 0.9998,
        "k1_fp8.ring_k.rel": 0.02,
        "k1_fp8.ring_v.cosine": 0.9995,
        "k1_fp8.ring_v.rel": 0.03,
        "k1_fp8.ring_g.cosine": 0.9997,
        "k1_fp8.ring_g.rel": 0.025,
        "k1_fp8.ring_b.cosine": 0.9999,
        "k1_fp8.ring_b.rel": 0.015,
    },
)


def _k3_widths() -> tuple[int, ...]:
    base = tuple(range(1, MAX_ROWS + 1))
    if not WIDE:
        return base
    from sgl_amd_mono.kimi_k31 import wide

    # Build static DeviceLimits from REQ_BUCKETS; live overrides are validated in
    # _config_disable_reasons and recomputed in _K3MonoSpec.widths().
    return base + wide.wide_widths(use_env=False)


def _active_step_policy() -> tuple[int, bool, int] | None:
    from sgl_amd_mono import resolving_config

    cfg = resolving_config()
    if cfg is not None:
        tokens = (
            int(cfg.speculative_num_draft_tokens or 1)
            if cfg.speculative_algorithm is not None
            else 1
        )
        _, graphs_disabled = _decode_graph_settings(cfg.cuda_graph_config)
        req_cap = _effective_req_cap(
            int(cfg.max_running_requests or 0),
            graphs_disabled=graphs_disabled,
            mul_base=_cfg_graph_mul_base(cfg),
        )
        return tokens, graphs_disabled, req_cap

    from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

    try:
        spec = get_spec()
    except ValueError:
        return None
    tokens = (
        int(spec.speculative_num_draft_tokens or 1)
        if spec.speculative_algorithm is not None
        else 1
    )
    graphs_disabled = False
    max_running_reqs = 0
    try:
        _, graphs_disabled = _decode_graph_settings(get_exec().graph.cuda_graph_config)
    except ValueError:
        pass
    try:
        max_running_reqs = int(get_schedule().max_running_requests or 0)
    except ValueError:
        pass
    req_cap = _effective_req_cap(
        max_running_reqs,
        graphs_disabled=graphs_disabled,
        mul_base=1 if graphs_disabled else _runtime_graph_mul_base(),
    )
    return tokens, graphs_disabled, req_cap


class _K3MonoSpec(MonoSpec, frozen=True):
    """Filter advertised widths to the active draft length so unsupported L
    (e.g. plain decode) keeps narrow-only capture sizes and graph routing."""

    def widths(self, isa: str) -> tuple[int, ...]:
        all_widths = super().widths(isa)
        if not all_widths:
            return ()
        policy = _active_step_policy()
        if policy is None:
            return all_widths
        tokens, _, max_running_reqs = policy
        narrow = tuple(w for w in all_widths if w <= MAX_ROWS)
        served = _wide_widths_for_step(tokens, max_running_reqs=max_running_reqs)
        widths = narrow + served
        if max_running_reqs > 0:
            cap = max_running_reqs * tokens
            widths = tuple(w for w in widths if w <= cap)
        return widths


SPEC = _K3MonoSpec(
    name="kimi_k3_hip",
    devices={
        "gfx950": DeviceLimits(
            widths=_k3_widths(),
            tp_sizes=(TP_SIZE,),
            resident_blocks=BLOCKS,
        )
    },
    # Narrow launches cover decode and DSpark verify steps <= 8 rows; wide launches
    # cover multi-request DSpark verify steps (including DCP8 and HiCache KV offload).
    features=frozenset(
        {Feature.SPECULATIVE_DECODING, Feature.CONTEXT_PARALLEL, Feature.KV_OFFLOAD}
    ),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"aiter"}),
        server_args={
            # the launch holds the experts TP sharded, not expert-parallel
            "moe_a2a_backend": frozenset({None, "none"}),
            # DSpark's target steps are uniform verify steps; other drafts differ
            "speculative_algorithm": frozenset({None, "DSPARK"}),
        },
        # The shapes are on the text config, which this cannot reach; they are
        # checked in _config_disable_reasons.
        hf_config={"model_type": "kimi_k3"},
        env={"SGLANG_USE_AITER": True},
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # sglang.srt.monokernels.spec.MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
)


class _Layer(msgspec.Struct):
    """One layer's launches: their build keys and the weights they read in
    place. ``k1`` is None on the full-attention layers, which keep SGLang's
    attention and enter at ``forward_pre_o_proj``."""

    i: int
    key: Any
    module: Any  # the KimiK3DecoderLayer, for the tensors read per step
    k1: Any = None  # the KDA front launch (gfx950/k1.py), where it applies
    mla: Any = None  # (MlaPreBuild, weights): an MLA layer's projection front
    # o_proj's storage and its FP8 scale (None for bf16): _o_proj_operands
    w_o: Any = None
    w_os: Any = None


def _k2_blocks(layer) -> int:
    """Bank rows readable at this layer's MLP seam. A block-write layer
    snapshots its own pre-attention prefix on the attention side, so by the
    seam it has one row more than it inherited."""
    return layer.prev_valid_blocks + int(layer.is_block_write_layer)


def _weights(layer, i: int, rows: int, runner) -> _Layer:
    """This layer's build key at one launch width. The weights themselves are
    read in place at launch, so nothing is packed or copied here."""
    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
    from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
    from sgl_amd_mono.kimi_k3.gfx950.layer import K2Build

    moe = layer.mlp
    ofmt, w_o, w_os = _o_proj_operands(layer.self_attn.o_proj)
    return _Layer(
        k1=k1_mod.build(layer, i, rows) if K1 else None,
        mla=_mla_build(layer, rows) if MLA_PRE else None,
        i=i,
        key=K2Build(
            tokens=rows,
            nblocks=_k2_blocks(layer),
            eps=layer.mlp_res_norm.variance_epsilon,
            out_eps=layer.post_attention_layernorm.variance_epsilon,
            ln_eps=moe.routed_expert_norm.variance_epsilon,
            reset=layer.is_block_write_layer,
            opt=k2.K2_OPT if K2_OPT is None else int(K2_OPT),
            guint=_gu_interleaved(moe),
            ofmt=ofmt,
            fault_site=runner.fault_site,
            fault_after=runner.fault_after,
        ),
        module=layer,
        w_o=w_o,
        w_os=w_os,
    )


def _mla_build(layer, rows: int):
    """An MLA layer's projection-front key and the weights it reads in place, or
    None (a KDA layer, or weights the launch does not take: SGLang's path)."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    attn = layer.self_attn
    idx = getattr(attn, "indexer", None)
    fused = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
    if hasattr(attn, "qkv_conv1d") or idx is None or fused is None:
        return None
    if get_parallel().attn_dcp_size > 1:
        # under DCP SGLang's MLA forward computes every head's q itself (the
        # replicated q_b); the front hands over this rank's 12
        return None
    w = {
        "ares_nw": layer.self_attention_res_norm.weight,
        "ares_qk": layer.self_attention_res_proj.weight.view(HIDDEN),
        "in_nw": layer.input_layernorm.weight,
        "w_qkv": getattr(fused, "weight", None),
        "w_g": getattr(getattr(attn, "g_proj", None), "weight", None),
        "w_k": getattr(getattr(idx, "wk", None), "weight", None),
        "w_p": getattr(getattr(idx, "weights_proj", None), "weight", None),
        "w_qb": getattr(getattr(attn, "q_b_proj", None), "weight", None),
        "w_iq": getattr(getattr(idx, "wq_b", None), "weight", None),
        "q_nw": attn.q_a_layernorm.weight,
        "kv_nw": attn.kv_a_layernorm.weight,
    }
    want = {
        "w_qkv": (mp.LATW, HIDDEN), "w_g": (mp.GATE, HIDDEN), "w_k": (mp.IK, HIDDEN),
        "w_p": (mp.IW, HIDDEN), "w_qb": (mp.QB, mp.QL), "w_iq": (mp.IQ, mp.QL),
    }  # fmt: skip
    for n, shp in want.items():
        t = w[n]
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.bfloat16
            or tuple(t.shape) != shp
            or not t.is_contiguous()
        ):
            logger.info("monokernel: no MLA front for layer %d: %s is %s", getattr(layer, "layer_idx", -1), n, None if t is None else (t.dtype, tuple(t.shape)))  # fmt: skip
            return None
    # the absorb's weight as SGLang's bf16 bmm multiplies it: w_kc itself, unscaled
    wkc, wsc = getattr(attn, "w_kc", None), getattr(attn, "w_scale", None)
    qn = (
        isinstance(wkc, torch.Tensor)
        and wkc.dtype == torch.bfloat16
        and tuple(wkc.shape) == (mp.NHQ, mp.QN, mp.KV)
        and isinstance(wsc, (int, float))
        and wsc == 1.0
    )
    if qn:
        w["w_kc"] = wkc.transpose(1, 2).contiguous().view(mp.NHQ * mp.KV, mp.QN)
    use_tiled = tiled_enabled()
    if use_tiled:
        from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

        # one tiled copy a layer, whatever the widths built
        tiled = getattr(attn, "_sgl_amd_mono_mla_tiled", None)
        if tiled is None:
            tiled = {n: wfmt.tile_bf16(w[n]) for n in want}
            attn._sgl_amd_mono_mla_tiled = tiled
        w.update(tiled)
    key = mp.MlaPreBuild(
        tokens=rows,
        qn=qn,
        nblocks=layer.prev_valid_blocks,
        eps=layer.self_attention_res_norm.variance_epsilon,
        out_eps=layer.input_layernorm.variance_epsilon,
        q_eps=attn.q_a_layernorm.variance_epsilon,
        kv_eps=attn.kv_a_layernorm.variance_epsilon,
        write_idx=(layer.prev_valid_blocks if layer.is_block_write_layer else -1),
        tiled=use_tiled,
    )
    return (key, w)


def _mla_tiled_copy_bytes(layers) -> int:
    """Device memory the MLA front's tiled weight copies of ``layers`` hold on this rank."""
    copies = (
        getattr(getattr(layer, "self_attn", None), "_sgl_amd_mono_mla_tiled", None)
        for layer in layers
    )
    return sum(
        w.numel() * w.element_size()
        for c in copies
        if c is not None
        for w in c.values()
    )


def _mla_outputs(rows: int, device) -> dict:
    from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp

    def z(n):
        return torch.zeros(rows, n, dtype=torch.bfloat16, device=device)

    return {
        "q": z(mp.QB), "latent": z(mp.KV + mp.ROPE), "k_nope": z(mp.KV),
        "q_lora": z(mp.QL), "gate": z(mp.GATE), "idx_q": z(mp.IQ),
        "idx_k": z(mp.IK), "idx_w": z(mp.IW),
        "qn": torch.zeros(rows, mp.NHQ, mp.KV, dtype=torch.bfloat16, device=device),
    }  # fmt: skip


def _gu_interleaved(moe) -> bool:
    """Whether the experts carry the gate / up interleaved MXFP4 layout.

    ``is_shuffled`` alone cannot answer this: Mxfp4MoEMethod and Quark's MXFP4
    MoE set it on both of their branches, and only the SiTU branch AITER runs
    as A8W4 or A16W4 interleaves; ``AITER_SITUV2_A4W4`` alone keeps gate and up
    separated. Reading those bytes with the wrong layout does not fail, it
    returns wrong numbers, so ask the same question both methods asked.
    """
    from sglang.srt.layers.quantization.mxfp4 import (
        _aiter_situ_uses_gu_interleaved_weights,
    )

    if getattr(moe.experts.moe_runner_config, "activation", None) != "situ":
        return False
    return _aiter_situ_uses_gu_interleaved_weights()


def _up_shard(moe, rank: int):
    """This rank's rows of the replicated latent up projection. Slicing the
    first dimension of a contiguous weight keeps it contiguous: a view."""
    from sgl_amd_mono.kimi_k3.gfx950.stages.moe import UP_N

    return moe.routed_expert_up_proj.weight.narrow(0, rank * UP_N, UP_N)


def _k2_launch(
    runner, packed: _Layer, core, prefix, blocks, out, prefix_in=None
) -> None:
    """The launch itself: this layer's weights read in place, the activations
    the caller owns."""
    from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    module = packed.module
    moe, experts = module.mlp, module.mlp.experts
    k2.k2_launch(
        packed.key,
        core=core,
        w_o=packed.w_o,
        w_os=packed.w_os,
        prefix=prefix,
        blocks=blocks,
        ares_nw=module.mlp_res_norm.weight,
        ares_qk=module.mlp_res_proj.weight.view(HIDDEN),
        in_nw=module.post_attention_layernorm.weight,
        w_gate=moe.gate.weight,
        bias=moe.gate.e_score_correction_bias,
        w_ld=moe.routed_expert_down_proj.weight,
        w_sgu=moe.shared_experts.gate_up_proj.weight,
        w_sd=moe.shared_experts.down_proj.weight,
        w13=experts.w13_weight,
        w13s=experts.w13_weight_scale,
        w2=experts.w2_weight,
        w2s=experts.w2_weight_scale,
        ln_w=moe.routed_expert_norm.weight,
        w_up=_up_shard(moe, runner.rank),
        out=out,
        prefix_in=prefix_in,
        **runner.launch_args(),
        # One tag a layer: a layer takes at most one launch in a step.
        layer=128 + packed.i,
    )


def _launch(runner, packed: _Layer, attn_res, core, forward_batch):
    """One layer, from the attention's TP-local core to the layer's output."""
    from sglang.srt.layers.layer_boundary.residual.batch import written_residual

    module = packed.module
    rows = core.shape[0]
    core = core.contiguous()
    # A block-write layer restarts the prefix, so it takes none.
    prefix_sum = (
        None if module.is_block_write_layer else written_residual(forward_batch)
    )
    _check(packed, core, prefix_sum, attn_res, rows)
    prefix = runner.prefix[:rows]
    out = torch.empty_like(prefix)
    # The kernel reads the stream from prefix_sum (lent out read-only), updates its
    # own prefix and writes out + prefix itself.
    _k2_launch(runner, packed, core, prefix, attn_res.block_residual, out, prefix_sum)
    return out


def _check(packed: _Layer, core, prefix_sum, attn_res, rows: int) -> None:
    """What the routing decision could not know, fail-loud.

    Every tensor reaches the kernel as a raw address, so a wrong dtype or
    stride is read as if it were the expected one. The step was routed for
    every rank at once, so falling back here is not an option.
    """
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    module = packed.module
    assert core.shape == (rows, CORE) and core.dtype == torch.bfloat16, (
        tuple(core.shape),
        core.dtype,
    )
    assert attn_res is not None, "the attention-residual stream is not open"
    # The kernel's two prefix modes are chosen at build time, so the caller's
    # mode has to be the one this layer was built for.
    assert (prefix_sum is None) == module.is_block_write_layer
    if prefix_sum is not None:
        assert (
            prefix_sum.shape == (rows, HIDDEN)
            and prefix_sum.dtype == torch.bfloat16
            and prefix_sum.is_contiguous()
        ), (tuple(prefix_sum.shape), prefix_sum.dtype)
    assert attn_res.num_valid_blocks == packed.key.nblocks, (
        attn_res.num_valid_blocks,
        packed.key.nblocks,
    )
    bank = attn_res.block_residual
    assert (
        bank.dtype == torch.bfloat16
        and bank.size(0) >= rows
        and bank.size(2) == HIDDEN
        and bank.stride(2) == 1
    ), (bank.dtype, tuple(bank.shape), bank.stride())


def _mla_covered(packed, hidden, bank) -> bool:
    """The MLA front takes a layer whose stream is a written tensor (not an owed
    contribution), with its bank open at the row count it was built for."""
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    key, _ = packed.mla
    return (
        bank is not None
        and isinstance(hidden, torch.Tensor)
        and hidden.dtype == torch.bfloat16
        and hidden.is_contiguous()
        and hidden.dim() == 2
        and hidden.shape[1] == HIDDEN
        and bank.num_valid_blocks == key.nblocks
        and bank.block_residual.dtype == torch.bfloat16
    )


class _LanguageModelShim:
    """``general_mm_embed_routine``'s language model for a routed step.

    The routine reads the real model (``get_input_embeddings``, ``pp_group``)
    and then calls it; this hands the reads through and takes the call.
    """

    def __init__(self, built: _Built) -> None:
        self._built, self._lm = built, built.lm

    def __getattr__(self, name):
        return getattr(self._lm, name)

    def __call__(self, input_ids=None, forward_batch=None, input_embeds=None, **kw):
        return self._built.language_forward(
            input_ids, forward_batch, input_embeds, **kw
        )


class _Built:
    """One rank's monokernels: the runner, each layer's weights, and the forward."""

    def __init__(self, model, runner, by_width: dict, k1_by_width: dict) -> None:
        self.model = model
        self.lm = getattr(model, "language_model", model)
        self.backbone = self.lm.model
        # {launch width: {layer id: its packed launch}}; a layer's build
        # key carries the width, so each width has its own compiled kernel
        self.runner, self._by_width = runner, by_width
        # {launch width: that width's K1 layers as one batch}, None where K1
        # took no layer
        self._k1_by_width = k1_by_width
        # This step's shared K1 state and the layers that took it, set by
        # _backbone before the first layer and read by _core and finish().
        self._k1_state, self._k1_engaged = None, []
        # Read once: _core asks this for every layer of every step, and a
        # served step must not pay for a check that is off.
        self._check = os.environ.get("SGLANG_AMD_MONO_CHECK") == "1"
        # The conv windows waiting for finish(), under that flag only.
        self._check_handoff = []
        self._shim = _LanguageModelShim(self)
        # The MLA front's outputs, one set a width (the layers run in sequence)
        dev = runner.device
        self._mla_out = {
            rows: _mla_outputs(rows, dev)
            for rows, packed in by_width.items()
            if any(p.mla is not None for p in packed.values())
        }

    def forward(self, plan, input_ids, positions, forward_batch, *args, **kwargs):
        """``KimiK3ForConditionalGeneration.forward`` for a routed step: SGLang's
        multimodal routine around the backbone, which it calls through the shim."""
        from sglang.srt.managers.mm_utils import general_mm_embed_routine
        from sglang.srt.managers.schedule_batch import Modality

        self._plan, self._positions = plan, positions
        return general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self._shim,
            data_embedding_funcs={Modality.IMAGE: self.model.get_image_feature},
            positions=positions,
            pp_proxy_tensors=kwargs.get("pp_proxy_tensors"),
        )

    def language_forward(self, input_ids, forward_batch, input_embeds, **kw):
        """``KimiK3LinearForCausalLM.forward``: the backbone, then the head."""
        lm = self.lm
        hidden = self._backbone(input_ids, forward_batch, input_embeds)
        aux = None
        if lm.capture_aux_hidden_states:
            hidden, aux = hidden
        return lm.logits_processor(input_ids, hidden, lm.lm_head, forward_batch, aux)

    def _backbone(self, input_ids, forward_batch, input_embeds):
        """``KimiK3LinearModel.forward``: the embedding, every layer, the final
        norm. Pipeline and DP attention are refused, so this rank is the first
        and the last, and the bank is always open."""
        from sglang.srt.layers.layer_boundary.residual.batch import final_norm, start
        from sglang.srt.models.kimi_k3 import AuxHiddenStateList, _cdiv
        from sglang.srt.utils.common import BumpAllocator

        from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod

        m = self.backbone
        self.runner.step_begin()
        # Once a step, before the first layer: every K1 layer's conv window
        # staged in one write. _k1_engaged collects the layers that take it,
        # which is what finish() hands back for.
        k1_batch = self._k1_by_width[self._plan.key.rows]
        self._k1_state = k1_mod.prepare(k1_batch, forward_batch)
        self._k1_engaged = []
        self._check_handoff = []
        hidden = m.embed_tokens(input_ids) if input_embeds is None else input_embeds
        start(forward_batch)
        zero_allocator = BumpAllocator(
            buffer_size=2 * (m.end_layer - m.start_layer),
            dtype=torch.float32,
            device=hidden.device,
        )
        m.attn_bank.open(hidden, _cdiv(m.end_layer, m.config.attn_res_block_size), None)
        # The bank's stream is captured after a layer, not at the next layer's
        # input (``captures_at_input`` is False whenever the bank is open).
        aux = AuxHiddenStateList()
        captures = m.dspark_layers_to_capture or ()
        for i in range(m.start_layer, m.end_layer):
            hidden = self._layer(i, hidden, forward_batch, zero_allocator)
            if i in captures:
                aux.append(m._dspark_capture_stream(i, hidden, forward_batch))
        # Once a step, after the last layer: the conv inputs handed back to
        # SGLang's speculative window, which only reads them at accept.
        k1_mod.finish(k1_batch, self._k1_state, self._k1_engaged)
        if self._check:
            from sgl_amd_mono.kimi_k3 import check as check_mod

            # The conv window is handed back once a step, so it is scored here
            # and not in the layer that produced it.
            check_mod.compare_handoff(self)
        hidden = final_norm(
            hidden, forward_batch, m._final_read, capture=None, skip_empty=True
        )
        m.attn_bank.close()
        if m.dspark_layers_to_capture is not None:
            return hidden, aux
        return hidden

    def _layer(self, i, hidden, forward_batch, zero_allocator):
        """One layer: the launch where it is covered, else the model's own."""
        from sglang.srt.layers.layer_boundary.residual.batch import fold, set_written

        layer = self.backbone.layers[i]
        by_layer = self._by_width[self._plan.key.rows]
        packed = by_layer.get(i)
        if packed is None:  # the dense prefix keeps the model's forward
            out = layer(
                positions=self._positions,
                hidden_states=hidden,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                capture_gathered=None,
            )
            # Only a launch replacing attn_boundary.prepare needs the prefix
            # folded here. Stock attention consumes the owed output itself.
            if not isinstance(out, torch.Tensor):
                front = by_layer.get(i + 1)
                if front is not None and (
                    front.mla is not None
                    or (front.k1 is not None and self._k1_state is not None)
                ):
                    out = fold(out, forward_batch)
            return out
        bank = self.backbone.attn_bank.current
        core = self._core(layer, packed, hidden, bank, forward_batch, zero_allocator)
        out = _launch(self.runner, packed, bank, core, forward_batch)
        # The launch folded the residual in, so the stream is written rather
        # than finished through ffn_boundary.
        return set_written(out, forward_batch)

    def _core(self, layer, packed, hidden, bank, forward_batch, zero_allocator):
        """This layer's TP-local attention output, which the layer launch takes.

        A KDA layer takes the K1 launch where it is covered: K1 runs the
        attention-side seam, ``input_layernorm`` and the whole KDA attention in
        one launch, so it replaces both the boundary's prepare and the model's
        attention. K1 reads the residual stream and does not add to it -- the
        attention's contribution is added at the MLP seam, which is K2's -- so
        the stream is handed on unchanged, which is what the boundary's prepare
        would have left for K2's ``written_residual``.

        Everything else -- the full-attention layers, and a KDA layer K1
        declines -- keeps SGLang's path. K1 writes nothing before it declines,
        so that fallback is clean.
        """
        from sglang.srt.layers.layer_boundary.residual.batch import set_written

        from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod

        state = self._k1_state
        if packed.mla is not None and _mla_covered(packed, hidden, bank):
            return self._mla_core(
                layer, packed, hidden, bank, forward_batch, zero_allocator
            )
        if packed.k1 is not None and k1_mod.covered(packed.k1, hidden, bank, state):
            ref = None
            if self._check:
                from sgl_amd_mono.kimi_k3 import check as check_mod

                # Before K1, on the same input and the caches as they were.
                ref = check_mod.reference(
                    self, layer, packed, hidden, bank, forward_batch, zero_allocator
                )
            set_written(hidden, forward_batch)
            self._k1_engaged.append(packed.i)
            core = k1_mod.launch(self.runner, packed.k1, hidden, bank, state)
            if self._check:
                from sgl_amd_mono.kimi_k3 import check as check_mod

                check_mod.compare(self, packed.i, core, ref, bank)
            return core
        x = layer.attn_boundary.prepare(hidden, forward_batch, capture_gathered=None)
        return self._pre_o_proj(layer, x, forward_batch, zero_allocator)

    def _mla_core(self, layer, packed, hidden, bank, forward_batch, zero_allocator):
        """An MLA layer: the projection front as one launch, then SGLang's MLA
        forward (RoPE, the KV write, the indexer's norms / quantization / logits /
        top-k, the sparse attention) on its outputs, up to o_proj's input."""
        from sglang.srt.layers.layer_boundary.residual.batch import set_written

        from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
        from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

        key, w = packed.mla
        rows = hidden.shape[0]
        out = self._mla_out[rows]
        # The launch reads the stream and does not add to it, as K1 does.
        set_written(hidden, forward_batch)
        mp.mla_pre_launch(
            key, prefix=hidden, blocks=bank.block_residual, w=w, out=out,
            scratch=self.runner.scratch, layer=packed.i, epoch=self.runner.epoch,
        )  # fmt: skip
        if key.write_idx >= 0:
            bank._count_write(None)  # the launch wrote the bank row
        off, nbytes = mp.scratch_layout(key)["x"]
        x = (
            self.runner.scratch[off : off + nbytes]
            .view(torch.bfloat16)
            .view(rows, HIDDEN)
        )
        attn = layer.self_attn
        attn.__dict__["_mono_pre"] = {
            "q": out["q"], "latent": out["latent"], "k_nope": out["k_nope"],
            "q_lora": out["q_lora"], "gate": out["gate"],
            "q_nope_out": out["qn"] if key.qn else None,
        }  # fmt: skip
        attn.indexer.__dict__["_mono_pre"] = {
            "q": out["idx_q"], "k": out["idx_k"], "w": out["idx_w"],
        }  # fmt: skip
        try:
            return self._pre_o_proj(layer, x, forward_batch, zero_allocator)
        finally:
            attn.__dict__.pop("_mono_pre", None)
            attn.indexer.__dict__.pop("_mono_pre", None)

    def _pre_o_proj(self, layer, x, forward_batch, zero_allocator):
        """``KimiK3DecoderLayer._run_self_attn`` stopped before o_proj: the
        attention's TP-local output, which is where the launch starts."""
        from sglang.srt.layers.layer_boundary import (
            AttentionInputs,
            get_attn_tp_context,
        )

        attn = layer.self_attn
        latent = getattr(attn, "prepare_qkv_latent", None)
        if latent is not None:
            # MLA layers with q_lora_rank read their latent inputs from here.
            get_attn_tp_context().set_attn_inputs(
                AttentionInputs(x, forward_batch, latent)
            )
        try:
            return attn.forward_pre_o_proj(
                hidden_states=x,
                positions=self._positions,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
            )
        finally:
            if latent is not None:
                get_attn_tp_context().clear_attn_inputs()


class _WideBuilt(_Built):
    """Narrow launches for <= MAX_ROWS rows, and the wide KDA layer launch above (None
    when this draft length serves none of the routed wide widths)."""

    def __init__(self, narrow, wide_runner) -> None:
        self.__dict__.update(narrow.__dict__)
        self._wide = wide_runner
        self._shim = _LanguageModelShim(self)

    def _backbone(self, input_ids, forward_batch, input_embeds):
        rows = self._plan.key.rows
        if rows <= MAX_ROWS:
            return super()._backbone(input_ids, forward_batch, input_embeds)
        if self._wide is None or not self._wide.serves(rows):
            # a multiple of this L in the spec's widths only for another draft length:
            # SGLang's own backbone, as for a step past the widths
            return self.backbone(
                input_ids, self._positions, forward_batch, input_embeds
            )
        try:
            return self._wide.backbone(self, input_ids, forward_batch, input_embeds)
        except Exception as e:
            import traceback

            from sgl_amd_mono.kimi_k31 import wide

            wide._say(
                f"wide backbone raised {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()[-2000:]}"
            )
            raise
