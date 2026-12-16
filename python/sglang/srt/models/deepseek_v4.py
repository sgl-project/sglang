from __future__ import annotations

import concurrent.futures
import functools
import logging
import os
import socket
import time
from array import array
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

import sglang.srt.models.deepseek_v2 as deepseek_v2
from sglang.kernels.ops.attention.dsv4 import (
    fused_norm_rope_inplace,
    fused_q_norm_rope,
    fused_rope_inplace,
)
from sglang.kernels.ops.attention.dsv4.wo_a import MAX_M as _FUSED_WO_A_MAX_TOKENS
from sglang.kernels.ops.attention.dsv4.wo_a import (
    can_use_fused_wo_a,
    fused_rope_wo_a_bf16,
)
from sglang.kernels.ops.attention.flash_mla_sm120 import SM120_DECODE_MAX_TOKENS
from sglang.kernels.ops.embeddings.vision_span import pack_vision_span
from sglang.kernels.ops.gemm.dsv4_wo_a import (
    wo_a_bf16_gemv,
    wo_a_bf16_small_batch,
    wo_a_bf16_small_batch_mxfp8,
)
from sglang.kernels.ops.quantization.fp8_group_major_quant_ue8m0 import (
    sglang_per_token_group_quant_fp8_dsv4_wo_a,
    sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import (
    Dsv4NpuRoPE,
    prime_rope_cos_sin,
    rope_cos_sin,
)
from sglang.srt.hardware_backend.npu.utils import (
    use_npu_arch35_mxfp8_wo_a,
)
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DSV4Metadata,
)
from sglang.srt.layers.attention.dsa.utils import (
    dsa_use_prefill_cp,
    is_dsa_enable_prefill_cp,
)
from sglang.srt.layers.attention.dsv4.compressor import Compressor
from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
    DeepseekV41Compressor,
    DeepseekV41Indexer,
)
from sglang.srt.layers.attention.dsv4.indexer import C4Indexer
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import index_q_and_weights
from sglang.srt.layers.attention.graph_utils import (
    pad_with_zero_rows,
    real_rows_scope,
)
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)
from sglang.srt.layers.cp import utils as _cp_utils
from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx
from sglang.srt.layers.cp.interleave import (
    attn_cp_interleave_gather,
    interleave_rows_per_request,
)
from sglang.srt.layers.cp.utils import (
    cp_gather_after_forward,
    cp_gather_full_sequence_states,
    cp_materialize_global_token_order,
    cp_shard_hidden_states,
    is_cp_active,
)

_DEFAULT_CP_GATHER_AFTER_FORWARD = cp_gather_after_forward
from sglang.srt.layers.deep_gemm_wrapper.configurer import DEEPGEMM_SCALE_UE8M0
from sglang.srt.layers.dp_attention import (
    attn_tp_all_reduce,
    dp_attn_tp_shard,
    dp_gather_replicate,
    dp_shard_sizes,
    dp_slot_in,
    get_global_dp_buffer_len,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from sglang.srt.layers.dsv41_sm90 import (
    dsv41_sm90_lossy,
    dsv41_sm90_on,
    dsv41_sm90_role,
)
from sglang.srt.layers.engram import Engram, EngramHasher, EngramLayout
from sglang.srt.layers.layer_boundary import append_stages, get_attn_tp_context
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.utils import (
    current_moe_backends,
    get_num_fused_shared_experts,
    should_skip_post_experts_all_reduce,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization.batch_invariant_quant import (
    use_flashinfer_bi_quantizers,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_lm_head import (
    attach_fp8_lm_head,
    resolve_fp8_lm_head_use,
)
from sglang.srt.layers.quantization.fp8_utils import (
    Mxfp8DenseGemmBackend,
    view_aiter_fused_rms_transposed_fp8_scale,
)
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    deepgemm_mxfp8_linear_input,
    deepgemm_pair_takes_flashinfer,
    zero_deepgemm_mxfp8_scale_rows,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    embed_mm_inputs,
    pad_mm_tokens,
)
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE, MultimodalInputs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_interfaces import (
    CPBoundedTailLogits,
    CPLogitsInputs,
    LanguageModelInputPreparation,
)
from sglang.srt.model_executor.runner import (
    compile_in_capture_mode,
    get_is_capture_mode,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.deepseek_v4_names import (
    remap_weight_name_to_dpsk_hf_format,
)
from sglang.srt.model_loader.utils import maybe_executor_submit, should_async_load
from sglang.srt.model_loader.weight_utils import (
    RUNAI_STREAMER_TENSOR_ATTR,
    default_weight_loader,
)
from sglang.srt.models import deepseek_v4_attn_proj as dsv41_attn_proj
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models import deepseek_v4_head_a2a as head_a2a
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models import deepseek_v4_prefill_graph as prefill_graph
from sglang.srt.models import deepseek_v4_tp_sp as tp_sp
from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
    is_cross_layer_mhc_fusion_enabled,
)
from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
    enter_late_layer_dp,
    exit_late_layer_dp,
    late_layer_dp_counts,
)
from sglang.srt.models.deepseek_common.moe_transport import (
    OverlappedMoeTransport,
    _tbo_run_moe,
)
from sglang.srt.models.deepseek_common.utils import (
    _is_cuda,
    _is_hip,
    _is_npu,
    _is_xpu,
    is_wint4afp8_or_wint4a16_config,
)
from sglang.srt.models.deepseek_v4_cp_prefill import (
    CpMoeSymmTransport,
    bind_cp_moe_symm_transport,
    cp_local_router_supported,
    cp_moe_symm_supported,
    cp_shard_input_embeds,
    resolve_cp_c2_local_min_rows,
    start_cp_compressor_gather,
    start_cp_kv_gather,
)
from sglang.srt.models.deepseek_v4_mhc import MHC_POST_MULT_VALUE
from sglang.srt.models.deepseek_v4_platform_stage import (
    NonCudaDecoderMixin,
    forward_layer_fused_boundary,
    fused_boundary_attn_input,
)
from sglang.srt.models.deepseek_v4_replay_tail import (
    DecoderReplayTail,
    bcg_tail_kv_store,
    in_replay_tail_graph,
)
from sglang.srt.models.deepseek_v41_vit import Aligner, ViT
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    image_token_types,
    materialize_image_gpu,
)
from sglang.srt.multimodal.deepseek_v41_mm_inputs import (
    VISION_WEIGHT_PREFIXES,
    encoder_image_meta,
    image_preprocess_pool,
    iter_vision_weights,
    prepare_encoder_images,
    resolve_image_backend,
    vision_weight_allow_patterns,
)
from sglang.srt.multimodal.deepseek_v41_vision_parallel import (
    encode_images_parallel,
    local_vision_group,
    select_cached_image_encoder,
)
from sglang.srt.multimodal.encoder_preprocessing import EncoderMediaProcessorConfig
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_forward,
    get_mm,
    get_model,
    get_parallel,
    get_platform,
)
from sglang.srt.utils import (
    LazyValue,
    ceil_align,
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    log_info_on_rank0,
)
from sglang.srt.utils.aiter import use_aiter, use_aiter_bpreshuffle_gfx95
from sglang.srt.utils.custom_op import register_custom_op

_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
if _is_npu:
    from sgl_kernel_npu.operators import matmul as npu_matmul_ops
    from sgl_kernel_npu.operators import norm as npu_norm_ops
    from sgl_kernel_npu.operators import quant as npu_quant_ops


class MhcOps(NamedTuple):
    hc_split_sinkhorn: Callable[..., Any]
    mhc_fused_post_pre: Optional[Callable[..., Any]]
    npu_hc_pre: Optional[Callable[..., Any]]
    mhc_pre: Optional[Callable[..., Any]]
    mhc_post: Optional[Callable[..., Any]]
    fused_hc_head: Optional[Callable[..., Any]]


@functools.cache
def get_mhc_ops() -> MhcOps:
    """Load MHC kernels only when a DeepSeek-V4 layer needs them.

    Model modules are imported eagerly by the registry.  Importing
    ``sglang.kernels.ops.layernorm.mhc`` owns TileLang-backed MHC kernels.
    Import it only when a DeepSeek-V4 layer executes so registry discovery
    cannot initialize an optional CUDA runtime before unrelated models set up
    their communication workspaces.  DeepSeek-V4 is the sole consumer here.
    """
    if _is_xpu:
        from sgl_kernel import (
            fused_hc_head,
            hc_post,
            hc_split_sinkhorn,
            mhc_fused_post_pre,
            mhc_pre,
        )

        return MhcOps(
            hc_split_sinkhorn=hc_split_sinkhorn,
            mhc_fused_post_pre=mhc_fused_post_pre,
            npu_hc_pre=None,
            mhc_pre=mhc_pre,
            mhc_post=hc_post,
            fused_hc_head=fused_hc_head,
        )

    from sglang.kernels.ops.layernorm.mhc import (
        hc_split_sinkhorn,
        mhc_fused_post_pre,
        npu_hc_pre,
    )

    return MhcOps(
        hc_split_sinkhorn=hc_split_sinkhorn,
        mhc_fused_post_pre=mhc_fused_post_pre,
        npu_hc_pre=npu_hc_pre,
        mhc_pre=None,
        mhc_post=None,
        fused_hc_head=None,
    )


logger = logging.getLogger(__name__)

_FP8_WO_A_GEMM = envs.SGLANG_OPT_FP8_WO_A_GEMM.get()
_FP8_WO_A_UE8M0 = _FP8_WO_A_GEMM and DEEPGEMM_SCALE_UE8M0


def wo_a_fp8_gemm_enabled(quant_config: Optional[QuantizationConfig]) -> bool:
    """The fp8 wo_a absorb GEMM (DeepGEMM fp8_einsum, aiter mxscale) takes 128x128
    block scales, and on ROCm V4.1's 32x32 where _hip allows it; any other layout
    dequantizes wo_a to bf16 at load."""
    if not (_FP8_WO_A_GEMM and isinstance(quant_config, Fp8Config)):
        return False
    block = quant_config.weight_block_size
    return block == [128, 128] or (
        block == [32, 32] and _is_hip and _hip.wo_a_fp8_block32_enabled()
    )


_NPU_BF16_WO_A_GEMM = _is_npu and envs.SGLANG_OPT_NPU_BF16_WO_A_GEMM.get()
_HC_PRENORM_DEEPGEMM_MIN_TOKENS = 1024

DEEPSEEK_V4_STACKED_PARAMS_MAPPING: List[Tuple[str, str, int]] = [
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
]


def _is_fused_mhc_post_pre_enabled_xpu() -> bool:
    if _is_xpu:
        return envs.SGLANG_OPT_FUSE_MHC_POST_PRE.get()

    return False


# FlashInfer's mhc_pre_big_fuse only accepts these split-K counts.
_FLASHINFER_MHC_PRE_SPLITS = (1, 2, 4, 8, 16)


@functools.cache
def _cuda_sm_count() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def _flashinfer_mhc_pre_num_splits(num_tokens: int, hc_hidden_size: int) -> int:
    block_m = block_k = 64
    grid_m = (num_tokens + block_m - 1) // block_m
    num_block_k = (hc_hidden_size + block_k - 1) // block_k
    raw = max(1, min(_cuda_sm_count() // max(grid_m, 1), num_block_k // 4))
    best = 1
    for split in _FLASHINFER_MHC_PRE_SPLITS:
        if split <= raw:
            best = split
    return best


def _flashinfer_hc_pre(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flashinfer.mhc import mhc_pre_big_fuse

    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm

    num_tokens, hc_mult, hidden_size = x.shape
    hc_hidden_size = hc_mult * hidden_size
    mix_dim = hc_fn.shape[0]  # hc_mult * (2 + hc_mult) == 24
    n_splits = _flashinfer_mhc_pre_num_splits(num_tokens, hc_hidden_size)

    dot_mix = torch.empty(
        (n_splits, num_tokens, mix_dim), dtype=torch.float32, device=x.device
    )
    sqrsum = torch.empty((n_splits, num_tokens), dtype=torch.float32, device=x.device)
    tf32_hc_prenorm_gemm(
        x.reshape(num_tokens, hc_hidden_size), hc_fn, dot_mix, sqrsum, n_splits
    )
    if n_splits == 1:
        dot_mix = dot_mix.squeeze(0)
        sqrsum = sqrsum.squeeze(0)

    post, comb, layer_input = mhc_pre_big_fuse(
        dot_mix,
        sqrsum,
        x,
        hc_scale,
        hc_base,
        hc_hidden_size,
        rms_eps=rms_eps,
        mhc_pre_eps=hc_eps,
        mhc_sinkhorn_eps=hc_eps,
        mhc_post_mult_value=MHC_POST_MULT_VALUE,
        sinkhorn_repeat=sinkhorn_iters,
        num_splits=n_splits,
    )
    return layer_input, post.squeeze(-1), comb


_use_aiter = use_aiter()
_is_gfx95_supported = is_gfx95_supported()
_is_gfx942_supported = is_gfx942_supported()
_is_gfx1250_supported = is_gfx1250_supported()


if _use_aiter:
    if _is_gfx95_supported or _is_gfx1250_supported:
        from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant


def _wo_a_aiter_gemm_eligible(use_aiter: bool, is_hip: bool, is_gfx95: bool) -> bool:
    """Static eligibility for the aiter ``wo_a`` reroute.

    Folds the global ``SGLANG_USE_AITER`` switch and the HIP/gfx95 platform
    gates into one predicate. Evaluated once at import (see
    ``_wo_a_aiter_batched_gemm_enabled``) so none of it runs on the per-token
    decode critical path.
    """
    return bool(use_aiter and is_hip and is_gfx95)


# Resolve eligibility and import the aiter kernel ONCE at module import: the
# decode ``wo_a`` matmul runs per layer/token on the critical path, so it must
# not pay a function-local import on every call. If the path is eligible but
# the kernel import fails, disable it here and fall back to the einsum for the
# process (logged once) instead of retrying every step.
_wo_a_aiter_batched_gemm_enabled = _wo_a_aiter_gemm_eligible(
    _use_aiter,
    _is_hip,
    _is_gfx95_supported,
)
_wo_a_batched_gemm_bf16 = None
if _wo_a_aiter_batched_gemm_enabled:
    try:
        from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import (
            batched_gemm_bf16 as _wo_a_batched_gemm_bf16,
        )
    except Exception as err:  # pragma: no cover - env-dependent
        _wo_a_aiter_batched_gemm_enabled = False
        logger.warning(
            "aiter wo_a batched_gemm_bf16 import failed; using einsum for wo_a "
            "for the rest of this process: %s",
            err,
        )

# Flipped once if the (already-imported) aiter kernel raises at runtime, so a
# per-call kernel failure falls back to the einsum for the rest of the process
# instead of re-raising (and re-logging) on every layer/token.
_wo_a_aiter_batched_gemm_disabled = False

# ROCm fp8 wo_a. The CUDA fp8 path below is built on DeepGEMM's fp8_einsum, so
# gfx950 runs the equivalent aiter e8m0 block-scale batched GEMM instead. Both
# the kernel availability and the weight-scale converter resolve once at import;
# ``None`` here means the platform keeps the bf16 absorb GEMM.
_wo_a_fp8_mxscale = None
_wo_a_fp8_mxscale_fused_invrope = None
_wo_a_fp8_mxscale_prequant = None
_wo_a_weight_scale_to_e8m0 = None
_hip = None
if _is_hip:
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as _hip
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
        apply_wo_a_fp8_mxscale,
        apply_wo_a_fp8_mxscale_fused_invrope,
        apply_wo_a_fp8_mxscale_prequant,
        is_wo_a_fp8_fused_invrope_supported,
        is_wo_a_fp8_mxscale_supported,
        wo_a_weight_scale_to_e8m0,
    )

    if is_wo_a_fp8_mxscale_supported():
        _wo_a_fp8_mxscale = apply_wo_a_fp8_mxscale
        _wo_a_weight_scale_to_e8m0 = wo_a_weight_scale_to_e8m0
        # Fused inverse-RoPE + quant front end, bound when both the flatmm and
        # the fused aiter op are available.
        if is_wo_a_fp8_fused_invrope_supported():
            _wo_a_fp8_mxscale_fused_invrope = apply_wo_a_fp8_mxscale_fused_invrope
        _wo_a_fp8_mxscale_prequant = apply_wo_a_fp8_mxscale_prequant


@functools.lru_cache(maxsize=1)
def _fused_wo_a_arch_supported() -> bool:
    return _is_cuda and torch.cuda.get_device_capability()[0] == 10


def _wo_a_bf16_bmm_token_major(o: torch.Tensor, wo_a: torch.Tensor) -> torch.Tensor:
    result = torch.empty(
        (o.shape[0], wo_a.shape[0], wo_a.shape[1]), dtype=o.dtype, device=o.device
    )
    # The strided destination keeps the einsum reduction while producing the
    # layout wo_b consumes; draft warmup/capture can enter with grad enabled.
    with torch.no_grad():
        torch.bmm(o.transpose(0, 1), wo_a.transpose(1, 2), out=result.transpose(0, 1))
    return result


def _apply_wo_a_bf16_matmul(
    o: torch.Tensor,
    wo_a: torch.Tensor,
    is_decode: bool,
    is_target_verify: bool = False,
    fuse_mxfp8_quant: bool = False,
    is_prefill: bool = False,
    fast_path: bool = False,
    fp8_grid: bool = False,
    emit_fp8: bool = False,
) -> torch.Tensor | Mxfp8SwizzledInput | Fp8GridActivation | Mxfp8Activation:
    # o [T, G, D] @ wo_a [G, R, D] -> [T, G, R]; the fast paths below are gated
    # on the exact validated TP4 shapes and write token-major output directly.
    global _wo_a_aiter_batched_gemm_disabled
    # the gfx950 routes, like the CUDA ones, are V4.1's (fast_path); DSv4 keeps the
    # aiter batched GEMM / einsum below
    hip_fast_path = fast_path and _is_hip and _is_gfx95_supported
    hip_decode_verify = (
        hip_fast_path
        and (
            (is_decode and o.shape[0] == 1 and o.is_contiguous())
            or (is_target_verify and 2 <= o.shape[0] <= 384)
        )
        and _hip.wo_a_split_k_allowed()
    )
    if (
        (
            fast_path
            and _is_cuda
            and (
                (
                    is_decode
                    and o.shape[0] == 1
                    and (get_platform().is_blackwell or get_platform().is_sm90)
                )
                or (
                    is_target_verify
                    and 0 < o.shape[0] <= 384
                    and get_platform().is_blackwell
                )
                or (
                    is_prefill
                    and 4096 <= o.shape[0] <= 65536
                    and get_platform().is_blackwell
                )
            )
        )
        or hip_decode_verify
        or (hip_fast_path and is_prefill and 4096 <= o.shape[0] <= 65536)
    ) and (
        o.shape[1:] == (2, 4096)
        and wo_a.shape == (2, 1024, 4096)
        and o.dtype == wo_a.dtype == torch.bfloat16
        and o.stride(2) == 1
        and o.stride(1) == 4096
        and o.stride(0) >= 8192
        and wo_a.is_contiguous()
    ):
        if is_decode and o.shape[0] == 1:
            return wo_a_bf16_gemv(o, wo_a)
        if 2 <= o.shape[0] <= 8:
            if fuse_mxfp8_quant:
                return Mxfp8SwizzledInput(*wo_a_bf16_small_batch_mxfp8(o, wo_a))
            return wo_a_bf16_small_batch(o, wo_a)
        return _wo_a_bf16_bmm_token_major(o, wo_a)
    # The DSpark draft runs its block as target verify past 384 rows and with any
    # group count (8 without attention TP); the strided bmm still matches einsum.
    if (
        fast_path
        and _is_cuda
        and is_target_verify
        and o.shape[0] > 0
        and (
            get_platform().is_blackwell
            or (
                get_platform().is_sm90
                and os.environ.get(
                    "SGLANG_OPT_DSV41_DRAFT_WO_A_BMM",
                    "1" if dsv41_sm90_on("attn_proj") else "0",
                )
                == "1"
                and os.environ.get("SGLANG_OPT_DSV41_DRAFT_SM90_FAST", "1") != "0"
            )
        )
        and o.dtype == wo_a.dtype == torch.bfloat16
        and o.stride(2) == 1
        and wo_a.is_contiguous()
    ):
        return _wo_a_bf16_bmm_token_major(o, wo_a)
    # the 16-row decode kernels also serve V4.1's target-verify rows
    if (is_decode or is_target_verify) and hip_fast_path:
        y = _hip.wo_a_fp8_grid_matmul(o, wo_a, fp8_grid, emit_fp8=emit_fp8)
        if y is not None:
            return y
    if (
        is_decode
        and _wo_a_aiter_batched_gemm_enabled
        and not _wo_a_aiter_batched_gemm_disabled
    ):
        try:
            # aiter batched_gemm_bf16: XQ[B,M,K] @ WQ[B,N,K]^T -> [B,M,N].
            # Here batch = group G: XQ = o.transpose(0,1) [G,T,D], WQ = wo_a
            # [G,R,D] -> [G,T,R] -> transpose back to [T,G,R].
            xq = o.transpose(0, 1).contiguous()
            y = _wo_a_batched_gemm_bf16(xq, wo_a, dtype=torch.bfloat16)
            return y.transpose(0, 1).contiguous()
        except Exception as err:
            _wo_a_aiter_batched_gemm_disabled = True
            logger.warning(
                "aiter wo_a batched_gemm_bf16 failed; disabling the reroute and "
                "falling back to einsum for the rest of this process: %s",
                err,
            )
    return torch.einsum("tgd,grd->tgr", o, wo_a)


def _fused_rmsnorm_fp8_quant(hidden_states, weight, eps, e8m0: bool = False):
    if e8m0:
        # Consumers run the e8m0 mxscale GEMM (SGLANG_DSV4_DENSE_MXSCALE).
        from sglang.kernels.ops.layernorm.rmsnorm_fp8_e8m0 import (
            rmsnorm_fp8_e8m0_quant,
        )

        return rmsnorm_fp8_e8m0_quant(hidden_states, weight, eps)
    x_quant, x_bf16, _, _ = fused_rms_fp8_group_quant(
        hidden_states,
        weight,
        eps,
        inp2=None,
        inp2_weight=None,
        inp2_epsilon=None,
        group_size=128,
        dtype_quant=torch.float8_e4m3fn,
        res1=None,
        output_unquantized_inp1=True,
        transpose_scale=_use_aiter_bpreshuffle_gfx95,
    )
    if _use_aiter_bpreshuffle_gfx95:
        x_quant = (
            x_quant[0],
            view_aiter_fused_rms_transposed_fp8_scale(x_quant[1]),
        )
    return x_quant, x_bf16


def make_hc_mixing_params(
    hc_mult: int, hidden_size: int
) -> Tuple[
    nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter
]:
    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * hidden_size
    return (
        nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, dtype=torch.float32)),
        nn.Parameter(torch.empty(3, dtype=torch.float32)),
        nn.Parameter(torch.empty(3, dtype=torch.float32)),
    )


def make_hc_head_params(
    hc_mult: int, hidden_size: int
) -> Tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
    hc_dim = hc_mult * hidden_size
    return (
        nn.Parameter(torch.empty(hc_mult, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(hc_mult, dtype=torch.float32)),
        nn.Parameter(torch.empty(1, dtype=torch.float32)),
    )


def hc_head_torch(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    shape, dtype = x.size(), x.dtype
    x = x.flatten(-2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x, hc_fn) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=-2)
    return y.to(dtype)


_FREQS_CIS_TO_COS_SIN: dict[
    Tuple[int, torch.dtype, torch.device], Tuple[torch.Tensor, torch.Tensor]
] = {}


def _freqs_cis_to_cos_sin(
    freqs_cis: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derive (cos, sin) bf16 contiguous tables from a complex64 `freqs_cis`,
    cached by `(id(freqs_cis), dtype, device)` so that all layers sharing the
    same `freqs_cis` (via `precompute_freqs_cis`'s lru_cache) reuse one pair."""
    key = (id(freqs_cis), dtype, device)
    cached = _FREQS_CIS_TO_COS_SIN.get(key)
    if cached is not None:
        return cached
    fr = torch.view_as_real(freqs_cis)
    cos = fr[..., 0].to(device=device, dtype=dtype).contiguous()
    sin = fr[..., 1].to(device=device, dtype=dtype).contiguous()
    _FREQS_CIS_TO_COS_SIN[key] = (cos, sin)
    return cos, sin


def _fp8_wo_a_einsum(
    o_fp8: torch.Tensor,
    o_s: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    recipe: Tuple[int, int, int],
    out: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """``out`` is a bf16 tensor or an (fp8, DeepGEMM-packed scale) pair."""
    import deep_gemm

    if out is None:
        groups, rank = weight.shape[:2]
        out = torch.empty(
            o_fp8.shape[0], groups, rank, device=o_fp8.device, dtype=torch.bfloat16
        )
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd", (o_fp8, o_s), (weight, weight_scale), out, recipe=recipe
    )
    return out


def _apply_gguf_grouped_wo_a(
    o: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    o_lora_rank: int,
    matmul_fn: Optional[Callable] = None,
) -> torch.Tensor:
    if matmul_fn is None:
        from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

        matmul_fn = fused_mul_mat_gguf

    group_outputs = []
    for group_id in range(o.shape[1]):
        start = group_id * o_lora_rank
        group_outputs.append(
            matmul_fn(
                o[:, group_id, :].contiguous(),
                qweight[start : start + o_lora_rank],
                qweight_type,
            )
        )
    return torch.stack(group_outputs, dim=1)


def _materialize_cp_unified_fp8_kv(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    forward_batch: ForwardBatch,
    stream: Optional[Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather a two-pool unified-KV pair in global logical-token order.

    E8M0 scales live inline in the noPE bytes, so both halves travel as one raw
    byte row and the CP permutation cannot separate scales, noPE and RoPE.
    """
    nope_bytes = k_nope.view(torch.uint8)
    rope_bytes = k_rope.view(torch.uint8)
    packed = torch.cat((nope_bytes, rope_bytes), dim=-1)
    packed = cp_materialize_global_token_order(packed, forward_batch, stream)
    nope, rope = packed.split((nope_bytes.shape[-1], rope_bytes.shape[-1]), dim=-1)
    return nope.contiguous().view(k_nope.dtype), rope.contiguous().view(k_rope.dtype)


if TYPE_CHECKING:
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
        Fp8GridActivation,
        Mxfp8Activation,
    )
    from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
    from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
        DeepseekV4HipRadixBackend,
    )
    from sglang.srt.layers.quantization import QuantizationConfig
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@register_custom_op(mutates_args=["output"])
@register_split_op()
def deepseek_v4_attention_with_output(
    query: torch.Tensor,
    key_value: torch.Tensor,
    output: torch.Tensor,
    layer_id: int,
    compress_ratio: int,
    attn_sink: torch.Tensor,
    save_kv_cache: bool,
) -> None:
    context = get_tc_piecewise_forward_context()
    forward_batch = context.forward_batch
    attention_layers = context.attention_layers
    attention_layer = attention_layers[layer_id]
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu

    if real_num_tokens == 0:
        output.zero_()
        return

    query = query[:real_num_tokens]
    key_value = key_value[:real_num_tokens]

    original_out_cache_loc = forward_batch.out_cache_loc
    forward_batch.out_cache_loc = original_out_cache_loc[:real_num_tokens]

    attn_backend = get_attn_backend()
    try:
        ret = attn_backend.forward(
            q=query,
            k=key_value,
            v=key_value,
            layer=attention_layer,
            forward_batch=forward_batch,
            compress_ratio=compress_ratio,
            attn_sink=attn_sink,
            save_kv_cache=save_kv_cache,
        )
    finally:
        forward_batch.out_cache_loc = original_out_cache_loc

    assert (
        output[:real_num_tokens].numel() == ret.numel()
    ), f"Output tensor element mismatch: {output[:real_num_tokens].numel()} != {ret.numel()}"

    output[:real_num_tokens].view(ret.shape).copy_(ret)
    output[real_num_tokens:].zero_()
    return


bcg_deepseek_v4_attention_with_output = eager_on_graph(True)(
    deepseek_v4_attention_with_output
)


def deepseek_v4_mega_attention_with_output(layer, query, output, attn_sink) -> None:
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens:
        layer._mega_core(
            query[:real_num_tokens],
            attn_sink,
            forward_batch,
            get_attn_backend(),
            out=output[:real_num_tokens],
        )
    output[real_num_tokens:].zero_()


bcg_deepseek_v4_mega_attention_with_output = eager_on_graph(True)(
    deepseek_v4_mega_attention_with_output
)


def deepseek_v4_mega_attention_with_mxfp8_output(
    layer, query, data, scale, attn_sink
) -> None:
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens:
        # DeepGEMM writes packed scales at the TMA-aligned stride of the live rows,
        # while the captured wo_b reads them at the stride of the padded rows.
        # FlashInfer-layout scales of the live rows are a prefix of the padded ones.
        swizzled = scale.dim() == 4
        restride = not swizzled and scale.stride(-1) != ceil_align(real_num_tokens, 4)
        if swizzled:
            live_scale = scale[: -(-real_num_tokens // 128)]
        elif restride:
            live_scale = mhc.empty_deepgemm_mxfp8_scales(
                real_num_tokens, data.shape[1], data.device
            )
        else:
            live_scale = scale[:real_num_tokens]
        layer._mega_core(
            query[:real_num_tokens],
            attn_sink,
            forward_batch,
            get_attn_backend(),
            out=(data[:real_num_tokens], live_scale),
        )
        if restride:
            scale[:real_num_tokens].copy_(live_scale)
    data[real_num_tokens:].zero_()
    zero_deepgemm_mxfp8_scale_rows(scale, real_num_tokens)


bcg_deepseek_v4_mega_attention_with_mxfp8_output = eager_on_graph(True)(
    deepseek_v4_mega_attention_with_mxfp8_output
)


def deepseek_v4_low_ratio_sources(layer, x, q_lora, positions) -> None:
    # The compressor and prefill indexer sync with the host, like the attention.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens == 0:
        return
    get_attn_backend().forward_low_ratio_sources(
        layer=layer,
        x=x[:real_num_tokens],
        q_lora=(
            _hip.live_rows(q_lora, real_num_tokens)
            if _is_hip
            else q_lora[:real_num_tokens]
        ),
        positions=positions[:real_num_tokens],
        forward_batch=forward_batch,
    )


bcg_deepseek_v4_low_ratio_sources = eager_on_graph(deepseek_v4_low_ratio_sources)


def _low_ratio_sources_break(attn_backend, forward_batch) -> bool:
    """Whether the ratio-1/2 sources run as an eager break: inside a breakable graph
    without the in-graph low-ratio path, or in a decoder tail graph."""
    return (
        forward_batch.forward_mode.is_extend()
        and is_in_breakable_cuda_graph()
        and (
            is_cp_active(forward_batch)
            or not getattr(attn_backend, "low_ratio_prefill_graph", False)
            or in_replay_tail_graph()
        )
    )


def deepseek_v4_write_tail_source_kv(layer, x, positions) -> None:
    # Like the sources above: the compressor syncs with the host.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    get_attn_backend().write_tail_source_kv(
        layer=layer,
        x=x[:real_num_tokens],
        positions=positions[:real_num_tokens],
        forward_batch=forward_batch,
    )


def _write_tail_source_kv_on_capture(layer, x, positions) -> None:
    get_attn_backend().tail_source_kv_layer_id = layer.layer_id


def maybe_prefetch_next_layer_kv(
    forward_batch: ForwardBatch, next_layer_id: int
) -> None:
    """One-layer-ahead KV owner-broadcast under cache layer-split."""
    maybe = getattr(get_token_to_kv_pool(), "maybe_prefetch_next_layer", None)
    if maybe is not None:
        maybe(next_layer_id, forward_batch)


# The captured tail reads this layer id to skip the source layer's compressor,
# so the id is also set while the graph captures.
bcg_deepseek_v4_write_tail_source_kv = eager_on_graph(
    deepseek_v4_write_tail_source_kv,
    on_capture=_write_tail_source_kv_on_capture,
)


def deepseek_v4_engram_hash_ids(
    hasher, input_ids: torch.Tensor, out: torch.Tensor
) -> None:
    # The hasher reads per-request rows, so it cannot run inside the CUDA graph.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    out.copy_(hasher(input_ids, forward_batch))


bcg_deepseek_v4_engram_hash_ids = eager_on_graph(True)(deepseek_v4_engram_hash_ids)


def _engram_image_token_id(config) -> Optional[int]:
    """The image token Engram hashes as blocked and leaves ungated (V4.1 vision)."""
    if config.model_type == "deepseek_v41" and config.vision_n_layers > 0:
        return config.image_token_id
    return None


def deepseek_v4_enter_late_layer_tail() -> None:
    # Decoder SWA bounded replay under the prefill CUDA graph: swap the attention
    # backend onto the tail metadata of the *live* batch.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    get_attn_backend().prefill_graph_enter_late_layer_tail(forward_batch)


def deepseek_v4_exit_late_layer_tail() -> None:
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    get_attn_backend().prefill_graph_exit_late_layer_tail(forward_batch)


# The captured tail segments read the metadata these swap in, so they also run
# while the graph captures.
bcg_deepseek_v4_enter_late_layer_tail = eager_on_graph(
    deepseek_v4_enter_late_layer_tail,
    on_capture=deepseek_v4_enter_late_layer_tail,
)
bcg_deepseek_v4_exit_late_layer_tail = eager_on_graph(
    deepseek_v4_exit_late_layer_tail,
    on_capture=deepseek_v4_exit_late_layer_tail,
)


def _cp_prefill_merged_wqb_indexer_enabled() -> bool:
    return os.environ.get("SGLANG_OPT_DSV41_CP_PREFILL_MERGED_WQB_INDEXER", "0") == "1"


def _linear_accepts_block32_ue8m0(
    linear_mod: nn.Module,
    *,
    expected_k: Optional[int] = None,
    check_small_m: bool = True,
) -> bool:
    """Whether ``linear_mod`` runs a block-32 UE8M0 MN-major ``(q, scale)`` pair
    through the same GEMM kernel its BF16 input would take."""
    method = getattr(linear_mod, "quant_method", None)
    linear = (
        method.w8a8_block_fp8_linear
        if isinstance(method, Fp8LinearMethod)
        else None
    )
    routes = (
        linear.keywords.get("block32_routes")
        if isinstance(linear, functools.partial)
        else None
    )
    if routes is None:
        return False
    weight = getattr(linear_mod, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.dtype != torch.float8_e4m3fn
        or not method.block_quant
        or linear.keywords.get("act_scale_ue8m0") is not True
        or method.use_marlin
        or method.use_mxfp8
        or method.block_fp8_as_mxfp8
    ):
        return False
    n, k = weight.shape
    if n % 8 != 0 or k % 32 != 0:
        return False
    if expected_k is not None and k != expected_k:
        return False
    if check_small_m:
        from sglang.srt.layers.quantization.fp8_block32_sm90 import _prefers_triton

        if any(
            _prefers_triton(routes=routes, m=m, n=n, k=k)
            for m in range(1, routes.triton_max_m + 1)
        ):
            return False
    return True


class MqaAttentionBase(nn.Module):
    # Class-level defaults for subclasses that read them without running __init__.
    wo_a_fp8: bool = False
    wo_a_fp8_block128: bool = False
    use_mega_attention: bool = False
    # ROCm q_norm state, read by _normalize_q_lora through _hip.q_norm_for_wq_b.
    # __init__ resolves it from the quant config on HIP.
    fused_rmsnorm_fake_quant: bool = False
    wo_a_fp8_block32: bool = False
    attn_proj: Optional[dsv41_attn_proj.AttnProjPlan] = None

    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        *,
        compress_ratio: Optional[int] = None,
        fuse_wqa_wkv: Optional[bool] = None,
        wo_a_fp8: Optional[bool] = None,
        wo_a_keeps_quant_config: Optional[bool] = None,
        wo_b_reduce_results: Optional[bool] = None,
        rope_original_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.is_dsv41 = getattr(config, "model_type", None) == "deepseek_v41"
        self.attn_tp_rank: int = get_parallel().attn_tp_rank
        self.attn_tp_size: int = get_parallel().attn_tp_size

        self.layer_id = layer_id
        self.dim = config.hidden_size
        self.hidden_size = config.hidden_size
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_nope_head_dim = config.head_dim - config.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim + self.qk_nope_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.n_heads = config.num_attention_heads
        self.n_local_heads = self.n_heads // self.attn_tp_size
        self.n_groups = config.o_groups
        self.n_local_groups = self.n_groups // self.attn_tp_size
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.eps = config.rms_norm_eps
        self.softmax_scale = self.head_dim**-0.5
        self.q_head_norm = config.q_head_norm

        self.compress_ratio: int = (
            compress_ratio
            if compress_ratio is not None
            else config.compress_ratios[layer_id]
        )
        assert self.compress_ratio in (
            0,
            1,
            2,
            4,
            128,
        ), f"compress_ratio: expected one of (0, 1, 2, 4, 128), got {self.compress_ratio}"

        assert self.head_dim == config.head_dim
        assert config.num_key_value_heads == 1

        fuse: bool = (
            envs.SGLANG_OPT_FUSE_WQA_WKV.get() if fuse_wqa_wkv is None else fuse_wqa_wkv
        )
        # Separate ModelSlim projections carry their own INT8 quantization
        # parameters, which the native weight/FP8-scale fusion cannot merge.
        if (
            fuse
            and quant_config is not None
            and quant_config.get_name() == "modelslim"
            and add_prefix("wqkv_a.weight", prefix)
            not in quant_config.quant_description
        ):
            fuse = False
        fp8: bool = (
            wo_a_fp8_gemm_enabled(quant_config) if wo_a_fp8 is None else wo_a_fp8
        )
        # None keeps the upstream wo_a and RoPE kernels; an explicit wo_a_fp8
        # (DSpark passes False) pins wo_a to bf16 there too.
        self.attn_proj = dsv41_attn_proj.resolve_attn_proj(
            quant_config=quant_config, fp8_wo_a_allowed=wo_a_fp8 is None
        )
        fp8_block32 = self.attn_proj is not None and self.attn_proj.wo_a_fp8_block32
        reduce_results: bool = (
            (self.attn_tp_size == get_parallel().tp_size and self.attn_tp_size > 1)
            if wo_b_reduce_results is None
            else wo_b_reduce_results
        )
        # NPU Ascend 950 runs wo_a as a batched MXFP8 GEMM instead of deep_gemm's FP8 one,
        # but it needs the same quantized weights.
        self.use_npu_arch35_mxfp8_wo_a = use_npu_arch35_mxfp8_wo_a(
            quant_config, wo_a_keeps_quant_config
        )
        quantize_wo_a = fp8 or fp8_block32 or self.use_npu_arch35_mxfp8_wo_a
        if wo_a_keeps_quant_config is None:
            keep_source_quant = (
                quant_config is not None and quant_config.get_name() == "expert_pack"
            )
            wo_a_quant_config: Optional[QuantizationConfig] = (
                quant_config if quantize_wo_a or keep_source_quant else None
            )
        elif wo_a_keeps_quant_config:
            wo_a_quant_config = quant_config
        else:
            wo_a_quant_config = None

        self.fuse_wqa_wkv = fuse
        self.wo_a_fp8 = fp8
        self.wo_a_fp8_block32 = fp8_block32

        self.attn_sink = nn.Parameter(torch.empty(self.n_heads, dtype=torch.float32))
        self._attn_sink_local: Optional[torch.Tensor] = None
        if fuse:
            self.wqkv_a = ReplicatedLinear(
                self.hidden_size,
                self.q_lora_rank + self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wqkv_a", prefix),
            )
        else:
            self.wq_a = ReplicatedLinear(
                self.hidden_size,
                self.q_lora_rank,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wq_a", prefix),
            )
            self.wkv = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wkv", prefix),
            )
        self.q_norm = RMSNorm(self.q_lora_rank, eps=self.eps)
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
            parallel_group="attn_tp",
        )
        self.kv_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.wo_a = ColumnParallelLinear(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=wo_a_quant_config,
            prefix=add_prefix("wo_a", prefix),
            parallel_group="attn_tp",
            **({} if quantize_wo_a else {"params_dtype": torch.bfloat16}),
        )
        if quantize_wo_a:
            assert hasattr(
                self.wo_a, "weight_scale_inv"
            ), "FP8 quant_config must create weight_scale_inv"
        if self.use_npu_arch35_mxfp8_wo_a:
            # Read by the NPU Ascend 950 MXFP8 weight processor to batch the
            # weight/scale per attention group for npu_transpose_quant_batchmatmul.
            self.wo_a._dsv4_npu_arch35_mxfp8_wo_a = True
            self.wo_a._dsv4_num_groups = self.n_local_groups
            self.wo_a._dsv4_o_lora_rank = self.o_lora_rank
        elif fp8:
            self.wo_a.weight_scale_inv.format_ue8m0 = _FP8_WO_A_UE8M0
            # wo_a is quantized but never *applied* through its quant method:
            # the absorb GEMM in forward() reads .weight / .weight_scale_inv and
            # runs its own batched kernel (DeepGEMM fp8_einsum on CUDA, aiter
            # mxscale BMM on ROCm), both of which start from the plain row-major
            # [G, R, D] weight. Opt out of any backend-private weight layout the
            # linear method would otherwise install for its own GEMM -- on ROCm
            # that is aiter's B-preshuffle, which silently permutes the weight
            # in place (same shape, dtype and strides) and makes this GEMM
            # return noise.
            self.wo_a.keep_plain_weight_layout = True
        elif fp8_block32:
            # The grouped FP8 GEMM reads .weight / .weight_scale_inv directly.
            self.wo_a.keep_plain_weight_layout = True
        self.wo_b = RowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("wo_b", prefix),
            parallel_group="attn_tp",
        )

        from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis

        rope_theta, rope_scaling = get_rope_config(config)
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None
        scaling = self.rope_scaling or {}

        # RoPE is selected at layer granularity in the reference model. Pure
        # SWA layers use the main unscaled RoPE, while C4/C128 layers use the
        # compressed YaRN RoPE for Q, their SWA branch, and compressed KV.
        self.rope_base = (
            config.compress_rope_theta if self.compress_ratio else rope_theta
        )
        original_seq_len: int = (
            rope_original_seq_len
            if rope_original_seq_len is not None
            else (
                scaling["original_max_position_embeddings"]
                if self.compress_ratio
                else 0
            )
        )
        self.rope_kwargs = dict(
            dim=self.qk_rope_head_dim,
            seqlen=config.max_position_embeddings,
            original_seq_len=original_seq_len,
            base=self.rope_base,
            factor=scaling.get("factor", 1.0),
            beta_fast=scaling.get("beta_fast", 32),
            beta_slow=scaling.get("beta_slow", 1),
        )
        freqs_cis = precompute_freqs_cis(**self.rope_kwargs)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.freqs_cis: torch.Tensor

        # _normalize_q_lora is this base's and on HIP reads the state init_mqa_layer
        # resolves, so every subclass needs it, DSparkAttention included. It runs last
        # because init_mqa_layer derives wo_a_fp8_block128 from self.wo_a_fp8 and
        # self.wo_a.weight: called before those exist it would silently read the class
        # default False and drop the fused WO-A output of unified-KV decode on gfx950.
        if _is_hip:
            _hip.init_mqa_layer(self, quant_config)

    # Cached per instance, as `accepts_mxfp8_swizzled_input` caches: the mode
    # and its opt-out are read at the first forward and frozen after.
    @functools.cached_property
    def use_flashinfer_mxfp8_wo_b(self) -> bool:
        """Whether wo_b consumes FlashInfer-swizzled MXFP8, so wo_a can fuse the
        quantization into its epilogue. Not known until wo_b's weights load."""
        # Test harnesses stand non-module objects in for wo_b, so the fetch must
        # tolerate a missing quant_method (isinstance(None, ...) is False).
        quant_method = getattr(self.wo_b, "quant_method", None)
        # Fp8LinearMethod sets `block_fp8_mxfp8_ready` on the layer while its
        # weights load, only under the method's `block_fp8_as_mxfp8` gate.
        ok = (
            isinstance(quant_method, Fp8LinearMethod)
            and quant_method.mxfp8_dense_backend
            == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
            and (
                quant_method.use_mxfp8
                or (quant_method.block_fp8_as_mxfp8 and self.wo_b.block_fp8_mxfp8_ready)
            )
        )
        # The deterministic mode quantizes in wo_b (FlashInfer's batch-invariant
        # kernel), not in wo_a's epilogue. Only a FlashInfer MXFP8 wo_b has
        # `weight`; other quant methods (GGUF) are decided above.
        return ok and not use_flashinfer_bi_quantizers(self.wo_b.weight.device)

    def _kernel_num_heads(self, num_tokens: int) -> int:
        if self.attn_tp_size == 1:
            return self.n_local_heads

        if _is_npu and self.is_dsv41:
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            # A3 BF16 SMLA accepts the per-rank width (e.g. TP16/DP8: 32).
            # The A5 mixed-quant kernel retains its existing 64-head padding.
            if not is_npu_arch35():
                return self.n_local_heads

        if get_platform().is_sm120:
            # Prefill already accepts the native per-rank query width.
            if num_tokens > SM120_DECODE_MAX_TOKENS:
                return self.n_local_heads

            if envs.SGLANG_SM120_FLASHMLA_BACKEND.get() == "flashinfer":
                from sglang.kernels.ops.attention.flash_mla_sm120 import (
                    flashinfer_dsv4_decode_supports_num_heads,
                )

                if flashinfer_dsv4_decode_supports_num_heads(
                    self.n_local_heads, num_tokens
                ):
                    return self.n_local_heads

        # Other FlashMLA implementations retain their existing padded shape.
        return 64 if self.n_local_heads <= 64 else self.n_heads

    def _zero_padded_q(self, x, kernel_num_heads, attn_backend) -> torch.Tensor:
        # One zeroed buffer per metadata, grown to the most rows it has served; each
        # call takes a row slice. A graph that keeps the metadata keeps the buffer,
        # so the buffer must not grow once a graph has captured it.
        meta = getattr(attn_backend, "forward_metadata", None)
        buf = getattr(meta, "q_pad_buffer", None)
        if (
            buf is None
            or buf.shape[0] < x.shape[0]
            or buf.shape[1:] != (kernel_num_heads, self.head_dim)
            or buf.dtype != x.dtype
        ):
            assert not getattr(
                meta, "q_pad_captured", False
            ), "the padded query buffer grew after a CUDA graph captured it"
            buf = x.new_zeros(x.shape[0], kernel_num_heads, self.head_dim)
            if meta is not None:
                try:
                    meta.q_pad_buffer = buf
                except (AttributeError, TypeError):
                    pass
        if meta is not None and torch.cuda.is_current_stream_capturing():
            try:
                meta.q_pad_captured = True
            except (AttributeError, TypeError):
                pass
        return buf[: x.shape[0]]

    def _wo_a_quant_freqs(
        self, forward_batch: ForwardBatch, q_rope: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Rope table when the fp8 unified_kv decode (aiter FlyDSL) should also
        do the inverse RoPE and the wo_a mxfp8 quant; else None."""
        mode = forward_batch.forward_mode
        if q_rope is None or not (mode.is_decode() or mode.is_target_verify()):
            return None
        if not hasattr(self, "_wo_a_freqs"):
            from sglang.kernels.ops.attention.dsv4.unified_kv_kernels import runtime

            fused = (
                _wo_a_fp8_mxscale_prequant is not None
                and self.wo_a_fp8_block128
                and runtime.flydsl_decode_supported(q_rope.shape[1])
            )
            self._wo_a_freqs = (
                torch.view_as_real(self.freqs_cis).flatten(1) if fused else None
            )
        return self._wo_a_freqs

    def _local_attn_sink(self, kernel_num_heads: Optional[int] = None) -> torch.Tensor:
        if self.attn_tp_size == 1:
            return self.attn_sink

        rank = self.attn_tp_rank
        num_heads = self.n_local_heads
        padded_num_heads = 64 if num_heads <= 64 else self.n_heads
        if kernel_num_heads is None:
            # Preserve the legacy contract for subclasses such as DSpark that
            # always pad their attention query independently of this helper.
            kernel_num_heads = padded_num_heads
        assert kernel_num_heads >= num_heads

        # Keep one fallback-width allocation and return a view matching Q.
        # Prefill and decode can alternate, and CUDA graphs can retain the
        # view, so replacing this tensor when the path changes would
        # both reallocate every transition and risk invalidating a captured
        # pointer.
        sink_num_heads = max(kernel_num_heads, padded_num_heads)
        if self._attn_sink_local is None:
            sink = self.attn_sink.new_zeros(sink_num_heads)
            self._attn_sink_local_slice = slice(
                rank * num_heads, (rank + 1) * num_heads
            )
            sink[:num_heads] = self.attn_sink[self._attn_sink_local_slice]
            self._attn_sink_local = sink
        return self._attn_sink_local[:kernel_num_heads]

    def refresh_attn_sink_cache(self) -> None:
        if self._attn_sink_local is None:
            return
        src = self.attn_sink.data[self._attn_sink_local_slice]
        self._attn_sink_local[: src.numel()].copy_(src)

    def _q_lora_quant_e8m0(self, with_indexer: bool) -> bool:
        """Whether the fused q_norm quant feeds wq_b (and the indexer's wq_b, which
        reuses it) with ue8m0 scales: only when each consumer runs the e8m0 mxscale
        GEMM. Resolved on first use, after the weights are processed."""
        key = "_q_lora_e8m0_idx" if with_indexer else "_q_lora_e8m0"
        cached = self.__dict__.get(key)
        if cached is None:
            from sglang.srt.layers.quantization.fp8_utils import dense_mxscale_ready

            indexer = getattr(self, "indexer", None) if with_indexer else None
            cached = dense_mxscale_ready(
                self.wq_b, getattr(indexer, "wq_b", None) if indexer else None
            )
            self.__dict__[key] = cached
        return cached

    def _normalize_q_lora(
        self, q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor | Mxfp8SwizzledInput]:
        # The indexer needs the BF16 normalized row; wq_b needs the quantized one.
        if _is_hip:
            return _hip.q_norm_for_wq_b(self, q)
        method = self.wq_b.quant_method
        if (
            _is_cuda
            and self.is_dsv41
            and get_platform().is_blackwell
            and q.dtype == self.q_norm.weight.dtype == torch.bfloat16
            and q.ndim == 2
            and q.shape[0] > 0
            and q.shape[1] == 1280
            and q.stride(1) == 1
            and getattr(method, "mxfp8_dense_backend", None)
            == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
            and (
                getattr(method, "use_mxfp8", False)
                or getattr(self.wq_b, "block_fp8_mxfp8_ready", False)
            )
        ):
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from sglang.srt.runtime_context import get_exec

            if not (
                is_batch_invariant_mode_enabled()
                or get_exec().deterministic.enable_deterministic_inference
            ):
                from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8

                y, quant, scale = rmsnorm_mxfp8(
                    q, self.q_norm.weight, self.q_norm.variance_epsilon
                )
                return y, Mxfp8SwizzledInput(quant, scale)
        q = self.q_norm(q)
        return q, q

    @contextmanager
    def maybe_use_decode_attn_tp(self, forward_batch: ForwardBatch):
        ctx = get_cp_decode_attn_tp_ctx()
        if not ctx.is_enabled:
            yield
            return
        attn = self.attn_mqa if isinstance(self, MQALayer) else self.attn
        with ctx.maybe_use_decode_attn_tp(
            forward_batch,
            [self.wq_b, self.wo_a, self.wo_b],
            radix_attn=attn,
        ):
            if ctx.use_decode_attn_tp:
                orig = (
                    self.n_local_heads,
                    self.n_local_groups,
                    self.attn_tp_rank,
                    self.attn_tp_size,
                )
                decode_tp_size = ctx.decode_tp_size
                self.n_local_heads = self.n_heads // decode_tp_size
                self.n_local_groups = self.n_groups // decode_tp_size
                self.attn_tp_rank = ctx.decode_tp_rank
                self.attn_tp_size = decode_tp_size
                try:
                    yield
                finally:
                    (
                        self.n_local_heads,
                        self.n_local_groups,
                        self.attn_tp_rank,
                        self.attn_tp_size,
                    ) = orig
            else:
                yield


class MQALayer(MqaAttentionBase):
    is_dsv41: bool = False
    cp_prefill_symm: bool = False
    head_a2a: bool = False
    early_low_ratio_sources: bool = False

    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        compress_ratio_override: Optional[int] = None,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            compress_ratio=compress_ratio_override,
        )

        active_rope_scaling = None
        if self.compress_ratio:
            active_rope_scaling = dict(self.rope_scaling or {})
            active_rope_scaling["rope_type"] = "deepseek_yarn"
        self.rotary_emb = get_rope_wrapper(
            head_size=self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position=config.max_position_embeddings,
            base=self.rope_base,
            rope_scaling=active_rope_scaling,
            is_neox_style=False,
            device=get_device().device,
        )

        if _is_npu:
            rope = Dsv4NpuRoPE.for_freqs(
                self.freqs_cis, getattr(self, "rotary_emb", None)
            )
            # fp32 tables feed the compressor gather; bf16 tables make the
            # activation-dtype gathers cast-free. Bit-identical values:
            # rounding the table once equals rounding each gathered element.
            rope.ensure_tables(torch.float32)
            rope.ensure_tables(torch.bfloat16)
            # npu_rms_norm has no weight-free overload; the per-head q norm
            # reads this cached ones vector instead of paying a per-call
            # alloc + fill.
            self.register_buffer(
                "q_rms_norm_ones",
                torch.ones(self.head_dim, dtype=torch.bfloat16),
                persistent=False,
            )

        if _is_hip:
            cos_cache = (
                self.freqs_cis.real.to(torch.bfloat16).unsqueeze(-2).unsqueeze(-2)
            )
            sin_cache = (
                self.freqs_cis.imag.to(torch.bfloat16).unsqueeze(-2).unsqueeze(-2)
            )
            self.register_buffer("cos_cache", cos_cache, persistent=False)
            self.register_buffer("sin_cache", sin_cache, persistent=False)

        if alt_streams is not None and (
            (
                # the gfx950 overlap is validated on V4.1 only; DSv4 on ROCm keeps one stream
                (_is_cuda or (_is_gfx95_supported and self.is_dsv41))
                and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            )
            or (_is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
        ):
            self.alt_streams = alt_streams[:3]
            self.alt_streams_indexer = alt_streams[-2:]
        else:
            self.alt_streams = None
            self.alt_streams_indexer = None

        self._multi_stream_bs_limit = 128 if get_platform().is_blackwell else 64

        self.compressor = None
        self.indexer = None
        if self.compress_ratio in (4, 128):
            expert_pack_quant_config = (
                quant_config
                if quant_config is not None and quant_config.get_name() == "expert_pack"
                else None
            )
            self.compressor = Compressor(
                config,
                layer_id=self.layer_id,
                is_in_indexer=False,
                freqs_cis=self.freqs_cis,
                compress_ratio=self.compress_ratio,
                head_dim=self.head_dim,
                rotate=False,
                prefix=add_prefix("compressor", prefix),
                quant_config=expert_pack_quant_config,
                rotary_emb=self.rotary_emb,
            )
            if self.compress_ratio == 4:
                self.indexer = C4Indexer(
                    config,
                    freqs_cis=self.freqs_cis,
                    layer_id=layer_id,
                    quant_config=quant_config,
                    prefix=add_prefix("indexer", prefix),
                    alt_streams=self.alt_streams_indexer,
                    rotary_emb=self.rotary_emb,
                    fp4_cos=(self.cos_cache[:, 0, 0, :] if _is_hip else None),
                    fp4_sin=(self.sin_cache[:, 0, 0, :] if _is_hip else None),
                )
        elif self.compress_ratio in (1, 2):
            # The layers in between read both through the attention backend.
            if self.layer_id in config.kv_source_layer_ids:
                self.compressor = DeepseekV41Compressor(
                    hidden_size=config.hidden_size,
                    head_dim=self.head_dim,
                    compress_ratio=self.compress_ratio,
                    eps=config.rms_norm_eps,
                )
            if self.layer_id in config.index_source_layer_ids:
                self.indexer = DeepseekV41Indexer(
                    config,
                    layer_id=self.layer_id,
                    head_dim=self.head_dim,
                    quant_config=quant_config,
                    prefix=add_prefix("indexer", prefix),
                )
        self.early_low_ratio_sources = self._starts_low_ratio_sources_early()

        self.attn_mqa = RadixAttention(
            self.n_local_heads,
            self.head_dim,
            self.softmax_scale,
            num_kv_heads=1,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn_mqa", prefix),
        )
        # The SWA KV and compressor gathers of CP prefill over symmetric memory.
        self.cp_prefill_symm = (
            self.is_dsv41
            and _is_cuda
            and is_dsa_enable_prefill_cp()
            and dsv41_sm90_on("cp")
        )

        self.use_mega_attention = (
            self.is_dsv41
            and _is_cuda
            and get_exec().kernel.dsv4_attn_backend == "flashmla_mega"
        )
        self.mega_cos_sin_cache = None
        if self.use_mega_attention:
            from sglang.kernels.ops.attention.dsv4.rope import (
                precompute_cos_sin_table,
            )

            self.mega_cos_sin_cache = precompute_cos_sin_table(**self.rope_kwargs)
        self.mega_wo_a = None
        self.mega_wq_b_permuted = False
        if self.use_mega_attention:
            self.wo_b.deepgemm_mxfp8_input = (
                self.n_local_groups * self.o_lora_rank == self.wo_b.weight.shape[-1]
            )
            if self.fuse_wqa_wkv:
                self.wqkv_a.deepgemm_mxfp8_input = True

        self.use_fused_qk_norm_rope = _is_hip and _hip.use_fused_qk_norm_rope(self)
        # Static eligibility; token count and wo_b's output format are checked
        # in forward, after weights have loaded.
        self.use_fused_wo_a = (
            self.is_dsv41
            and _fused_wo_a_arch_supported()
            and not self.wo_a_fp8
            and not self.use_npu_arch35_mxfp8_wo_a
            and self.wo_a.weight.dtype == torch.bfloat16
            and self.wo_a.weight.shape == (self.n_local_groups * self.o_lora_rank, 4096)
            and can_use_fused_wo_a(self.n_local_groups, self.o_lora_rank)
        )
        self.use_fused_rope_quant = (
            envs.SGLANG_OPT_FP8_WO_A_FUSED_INVROPE.get()
            and self.wo_a_fp8
            and _FP8_WO_A_UE8M0
            and not _is_npu
            and not _is_hip
            and self.qk_rope_head_dim == 64
            and self.head_dim == 512
        )
        # Decode attention TP exchanges q / o head <-> row (deepseek_v4_head_a2a).
        self.head_a2a = (
            _is_cuda
            and get_platform().is_sm90
            and self.is_dsv41
            and dsv41_sm90_on("mix_decode")
            and dsv41_sm90_role() == "mix"
            and not get_exec().deterministic.enable_deterministic_inference
        )
        # KV cache write is always fused into the K kernel
        # (`_compute_kv_to_cache`), so the legacy "overlap store cache" flag
        # has no effect here -- the fused path is on by default.

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if isinstance(self.indexer, C4Indexer) and hasattr(
            self.indexer.compressor, "fp4_cos"
        ):
            self.indexer.compressor.fp4_cos = self.cos_cache[:, 0, 0, :]
            self.indexer.compressor.fp4_sin = self.sin_cache[:, 0, 0, :]
        return result

    def setup_mega_attention(self) -> None:
        if not self.use_mega_attention:
            return
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_output_columns,
            interleave_query_rows,
            quantize_wo_a,
        )

        self.mega_wq_b_permuted = (
            self.n_local_heads in (64, 128) and self._wq_b_uses_flashinfer_mxfp8()
        )
        if self.mega_wq_b_permuted:
            method = self.wq_b.quant_method
            if method.use_mxfp8:
                for param in (self.wq_b.weight, self.wq_b.weight_scale_inv):
                    param.data.copy_(
                        interleave_query_rows(param.data, self.n_local_heads)
                    )
                method._process_mxfp8_linear_weight_scale(self.wq_b)
            else:
                block_n, block_k = method.weight_block_size
                sf = self.wq_b.weight_scale_inv.data.repeat_interleave(
                    block_n // 16, dim=0
                )
                sf = (
                    sf.view(self.n_local_heads, 32, -1)
                    .transpose(0, 1)
                    .reshape(sf.shape)
                )
                self.wq_b.weight.data.copy_(
                    interleave_query_rows(self.wq_b.weight.data, self.n_local_heads)
                )
                self.wq_b.weight_scale_inv.data = sf.contiguous()
                method.weight_block_size = [16, block_k]
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        self.mega_wo_a = quantize_wo_a(interleave_output_columns(wo_a))

    def accepts_deepgemm_mxfp8_input(self) -> bool:
        return self.fuse_wqa_wkv and self.wqkv_a.deepgemm_mxfp8_input

    def _wq_b_uses_flashinfer_mxfp8(self) -> bool:
        method = self.wq_b.quant_method
        backend = getattr(method, "mxfp8_dense_backend", None)
        return bool(
            (
                getattr(method, "use_mxfp8", False)
                or getattr(method, "block_fp8_as_mxfp8", False)
            )
            and backend is not None
            and (backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl())
        )

    def _forward_mega(
        self,
        q: torch.Tensor,
        kernel_num_heads: int,
        attn_sink: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import pack_query

        if forward_batch.forward_mode.is_idle():
            return q.new_zeros(q.shape[0], self.n_local_groups, self.o_lora_rank)
        if not self.mega_wq_b_permuted:
            out = attn_backend.packed_query_buffer(
                rows=q.shape[0], padded_heads=kernel_num_heads, dtype=q.dtype
            )
            q = pack_query(q, kernel_num_heads, out=out)
        if forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph():
            rows = q.shape[0]
            if self._mega_mxfp8_output(rows):
                y, y_sf = mhc.empty_deepgemm_mxfp8_pair(
                    rows,
                    self.n_local_groups * self.o_lora_rank,
                    q.device,
                    flashinfer=deepgemm_pair_takes_flashinfer(),
                )
                bcg_deepseek_v4_mega_attention_with_mxfp8_output(
                    self, q, y, y_sf, attn_sink
                )
                return deepgemm_mxfp8_linear_input(y, y_sf)
            o = q.new_empty((rows, self.n_local_groups, self.o_lora_rank))
            bcg_deepseek_v4_mega_attention_with_output(self, q, o, attn_sink)
            return o
        return self._mega_core(
            q, attn_sink, forward_batch, attn_backend, allow_mxfp8_output=True
        )

    def _mega_mxfp8_output(self, rows: int) -> bool:
        return self.wo_b.deepgemm_mxfp8_input and mhc.fused_mxfp8_rows(rows)

    def _mega_core(
        self,
        q: torch.Tensor,
        attn_sink: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        allow_mxfp8_output: bool = False,
        out: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """``out`` is a bf16 tensor or an (fp8, DeepGEMM-packed scale) pair."""
        mhc.run_deferred_attn_stats_fork()
        data, scale = attn_backend.forward(
            q=q,
            k=q,
            v=q,
            layer=self.attn_mqa,
            forward_batch=forward_batch,
            compress_ratio=self.compress_ratio,
            attn_sink=attn_sink,
            save_kv_cache=False,
            cos_sin_cache=self.mega_cos_sin_cache,
        )
        groups = self.n_local_groups
        rows = data.shape[0]
        o_fp8, o_s = data[:, :groups], scale[:, :groups]
        if out is None and allow_mxfp8_output and self._mega_mxfp8_output(rows):
            out = mhc.empty_deepgemm_mxfp8_pair(
                rows,
                groups * self.o_lora_rank,
                data.device,
                flashinfer=deepgemm_pair_takes_flashinfer(),
            )
        if isinstance(out, tuple):
            y, y_sf = out
            _fp8_wo_a_einsum(
                o_fp8,
                o_s,
                *self.mega_wo_a,
                recipe=(1, 1, 32),
                out=(y.view(rows, groups, -1), y_sf),
            )
            return deepgemm_mxfp8_linear_input(y, y_sf)
        return _fp8_wo_a_einsum(o_fp8, o_s, *self.mega_wo_a, recipe=(1, 1, 32), out=out)

    def _get_npu_rope_position_cache(
        self,
        forward_batch: ForwardBatch,
        positions: torch.Tensor,
        dtype: torch.dtype,
        inverse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # ``rotary_emb`` is shared by layers with the same RoPE configuration and
        # can also be shared by the target and NextN models.  Only the immutable
        # full table is cached on it; position-gathered tensors are memoized per
        # forward (prime_rope_cos_sin / rope_cos_sin), never across forwards --
        # reusing them based on shape alone gives MTP decode the previous step's
        # RoPE values when positions change but batch size does not.
        return rope_cos_sin(
            self.freqs_cis,
            getattr(self, "rotary_emb", None),
            forward_batch,
            positions,
            dtype,
            inverse=inverse,
        )

    def accepts_mxfp8_swizzled_input(self) -> bool:
        """Whether the first projection consumes a 128x4 MXFP8 activation tuple."""
        cached = getattr(self, "_accepts_mxfp8_swizzled_input", None)
        if cached is not None:
            return cached
        if self.fuse_wqa_wkv:
            linears = [getattr(self, "wqkv_a", None)]
        else:
            # Both projections read the same activation on this path.
            linears = [getattr(self, "wq_a", None), getattr(self, "wkv", None)]

        def _takes_swizzled(linear) -> bool:
            method = getattr(linear, "quant_method", None)
            return bool(
                linear is not None
                and getattr(method, "mxfp8_dense_backend", None)
                in (
                    Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
                    Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
                )
                and (
                    getattr(method, "use_mxfp8", False)
                    or getattr(linear, "block_fp8_mxfp8_ready", False)
                )
            )

        ok = all(_takes_swizzled(linear) for linear in linears)
        if ok and use_flashinfer_bi_quantizers(linears[0].weight.device):
            # The deterministic mode quantizes in the projections (FlashInfer's
            # batch-invariant kernel), not in the fused norm / combine kernels.
            ok = False
        self._accepts_mxfp8_swizzled_input = ok
        return ok

    def accepts_block32_ue8m0_input(self) -> bool:
        """Whether wqkv_a runs the pair ``block32_act_quant_ue8m0_mn_major`` makes of
        its bf16 input through the GEMM that input would take. Resolved on first
        use, after the weights are processed."""
        cached = self.__dict__.get("_accepts_block32_ue8m0_input")
        if cached is not None:
            return cached
        ok = False
        # The head<->row exchange projects q from bf16 row slices (wqkv_a_row_q), and
        # decode attention TP all-gathers the rows after the read that carries the pair.
        if (
            self.fuse_wqa_wkv
            and not self.head_a2a
            and get_parallel().attn_tp_size == 1
            and not get_cp_decode_attn_tp_ctx().is_enabled
        ):
            method = self.wqkv_a.quant_method
            linear = (
                method.w8a8_block_fp8_linear
                if isinstance(method, Fp8LinearMethod)
                else None
            )
            routes = (
                linear.keywords.get("block32_routes")
                if isinstance(linear, functools.partial)
                else None
            )
            if routes is not None:
                from sglang.kernels.ops.gemm.fp8_block32_swapab import lookup_swapab

                weight = self.wqkv_a.weight
                n, k = weight.shape
                ok = (
                    method.block_quant
                    and linear.keywords.get("act_scale_ue8m0") is True
                    and not method.use_marlin
                    and not method.use_mxfp8
                    and not method.block_fp8_as_mxfp8
                    and weight.dtype == torch.float8_e4m3fn
                    and k == 5120
                    and n % 8 == 0
                    # block32_routed_linear sends a bf16 input to its Triton GEMM where
                    # the swap-AB table has no row; a pair never takes that one.
                    and all(
                        lookup_swapab(routes.swapab, n, k, m) is not None
                        for m in range(1, routes.triton_max_m + 1)
                    )
                )
        self.__dict__["_accepts_block32_ue8m0_input"] = ok
        return ok

    def _wo_b_accepts_block32_ue8m0(self) -> bool:
        cached = self.__dict__.get("_wo_b_accepts_block32_ue8m0_cached")
        if cached is not None:
            return cached
        ok = bool(
            getattr(self.wo_b, "input_is_parallel", False)
            and _linear_accepts_block32_ue8m0(self.wo_b, check_small_m=False)
        )
        self.__dict__["_wo_b_accepts_block32_ue8m0_cached"] = ok
        return ok

    def _can_emit_wo_a_block32_ue8m0(self) -> bool:
        if not (
            _is_cuda
            and self.wo_a_fp8_block32
            and dsv41_sm90_on("attn_proj")
            and dsv41_sm90_on("fp8_gemm")
            and os.environ.get(
                "SGLANG_OPT_DSV41_WO_A_FUSED_QUANT",
                "1" if dsv41_sm90_on("attn_proj") else "0",
            )
            == "1"
            and not get_forward().sp_active
            and not torch._dynamo.is_compiling()
            and self._wo_b_accepts_block32_ue8m0()
        ):
            return False
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.runtime_context import get_exec

        return not (
            is_batch_invariant_mode_enabled()
            or get_exec().deterministic.enable_deterministic_inference
        )

    def _maybe_build_merged_wqb_indexer(
        self, forward_batch: ForwardBatch | None = None
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Post-load zero-VRAM merge of ``[wq_b; indexer.wq_b]`` into one
        ``[36864, 1280]`` FP8 block-[32, 32] weight + scale pair when ``attn_tp == 1``.
        Re-aliases ``wq_b`` and ``indexer.wq_b`` onto slices of the merged buffers so
        the separate allocations are freed and fallback callers remain valid."""
        if not dsv41_attn_proj.merged_wqb_indexer_enabled():
            return None
        checked = self.__dict__.get("_merged_wqb_checked", False)
        ctx = get_cp_decode_attn_tp_ctx()
        cp_enabled = ctx.is_enabled or get_parallel().attn_cp_size > 1
        if cp_enabled:
            # A decode shard temporarily replaces the full weight and scale.
            # Only post-load may create the CP pair, before the first shard/capture.
            if (
                ctx.is_enabled and ctx.use_decode_attn_tp
            ) or not _cp_prefill_merged_wqb_indexer_enabled():
                return None
            if forward_batch is not None and (
                (ctx.is_enabled and not checked)
                or forward_batch.forward_mode != ForwardMode.EXTEND
                or not dsa_use_prefill_cp(forward_batch)
            ):
                return None
        if checked:
            pair = self.__dict__.get("_merged_wqb_pair")
            if pair is not None:
                wq_b_cur = getattr(self, "wq_b", None)
                indexer_cur = getattr(self, "indexer", None)
                idx_wq_b_cur = (
                    getattr(indexer_cur, "wq_b", None)
                    if indexer_cur is not None
                    else None
                )
                q_main_dim = self.n_local_heads * self.head_dim
                s_main = getattr(wq_b_cur, "weight_scale_inv", None)
                s_idx = getattr(idx_wq_b_cur, "weight_scale_inv", None)
                split = self._merged_wqb_scale_split
                if (
                    wq_b_cur is None
                    or idx_wq_b_cur is None
                    or wq_b_cur.weight.dtype != pair[0].dtype
                    or idx_wq_b_cur.weight.dtype != pair[0].dtype
                    or not wq_b_cur.weight.is_set_to(pair[0][:q_main_dim])
                    or not idx_wq_b_cur.weight.is_set_to(pair[0][q_main_dim:])
                    or s_main is None
                    or s_idx is None
                    or s_main.dtype != pair[1].dtype
                    or s_idx.dtype != pair[1].dtype
                    or not s_main.is_set_to(pair[1][:split])
                    or not s_idx.is_set_to(pair[1][split:])
                ):
                    self.__dict__["_merged_wqb_pair"] = None
                    return None
            return pair
        if _is_cuda and torch.cuda.is_current_stream_capturing():
            self.__dict__["_merged_wqb_pair"] = None
            self.__dict__["_merged_wqb_checked"] = True
            return None

        from sglang.srt.runtime_context import get_context, get_lora

        server_args = getattr(get_context(), "server_args", None)
        indexer = getattr(self, "indexer", None)
        wq_b = getattr(self, "wq_b", None)
        idx_wq_b = getattr(indexer, "wq_b", None) if indexer is not None else None
        qm = getattr(wq_b, "quant_method", None)
        iqm = getattr(idx_wq_b, "quant_method", None)
        pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if (
            self.is_dsv41
            and self.compress_ratio in (1, 2)
            and isinstance(indexer, DeepseekV41Indexer)
            and self.attn_tp_size == 1
            and not self.use_mega_attention
            and not bool(getattr(get_lora(), "enable_lora", False))
            and not bool(getattr(server_args, "enable_memory_saver", False))
            and not _is_hip
            and not _is_npu
            and not _is_xpu
            and (not _is_cuda or get_platform().is_sm90)
            and isinstance(qm, Fp8LinearMethod)
            and isinstance(iqm, Fp8LinearMethod)
            and qm.block_quant
            and iqm.block_quant
            and qm.weight_block_size == [32, 32]
            and iqm.weight_block_size == [32, 32]
            and not qm.use_marlin
            and not iqm.use_marlin
            and not qm.use_mxfp8
            and not iqm.use_mxfp8
            and not qm.block_fp8_as_mxfp8
            and not iqm.block_fp8_as_mxfp8
            and qm.w8a8_block_fp8_linear is not None
            and getattr(wq_b, "bias", None) is None
            and getattr(idx_wq_b, "bias", None) is None
            and getattr(wq_b, "_block_fp8_bf16_weight", None) is None
            and getattr(idx_wq_b, "_block_fp8_bf16_weight", None) is None
            and getattr(wq_b, "weight_scale_inv", None) is not None
            and getattr(idx_wq_b, "weight_scale_inv", None) is not None
        ):
            q_main_dim = self.n_local_heads * self.head_dim
            q_idx_dim = indexer.n_local_heads * indexer.index_head_dim
            w_main = wq_b.weight.data
            w_idx = idx_wq_b.weight.data
            s_main = wq_b.weight_scale_inv.data
            s_idx = idx_wq_b.weight_scale_inv.data
            if (
                (
                    not _is_cuda
                    or (
                        w_main.is_cuda
                        and w_idx.is_cuda
                        and s_main.is_cuda
                        and s_idx.is_cuda
                        and w_main.device
                        == w_idx.device
                        == s_main.device
                        == s_idx.device
                    )
                )
                and w_main.dtype == w_idx.dtype == torch.float8_e4m3fn
                and w_main.shape == (q_main_dim, self.q_lora_rank)
                and w_idx.shape == (q_idx_dim, self.q_lora_rank)
                # Both indexer consumers distinguish a projected tensor by width.
                # At equal widths they must receive the latent and project it once.
                and q_idx_dim != self.q_lora_rank
                and q_main_dim % 128 == 0
                and q_idx_dim % 128 == 0
                and self.q_lora_rank % 32 == 0
                and _linear_accepts_block32_ue8m0(wq_b, check_small_m=False)
                and _linear_accepts_block32_ue8m0(idx_wq_b, check_small_m=False)
                and s_main.dtype == s_idx.dtype
                and s_main.ndim == s_idx.ndim == 2
                and s_main.shape[1] == s_idx.shape[1]
                and s_main.shape[0] * q_idx_dim == s_idx.shape[0] * q_main_dim
            ):
                # A split-1 swap-AB GEMM and DeepGEMM give identical bits. A
                # Triton/split-K row can differ, including when only the separate
                # index projection is shortened by DP padding or a late-layer tail.
                from sglang.srt.layers.quantization.fp8_block32_sm90 import (
                    non_deepgemm_rows,
                )

                main_routes = qm.w8a8_block_fp8_linear.keywords["block32_routes"]
                idx_routes = iqm.w8a8_block_fp8_linear.keywords["block32_routes"]
                proj_unsafe = (
                    non_deepgemm_rows(
                        routes=main_routes, n=q_main_dim, k=self.q_lora_rank
                    )
                    | non_deepgemm_rows(
                        routes=main_routes,
                        n=q_main_dim + q_idx_dim,
                        k=self.q_lora_rank,
                    )
                    | {0}
                )
                idx_unsafe = (
                    non_deepgemm_rows(
                        routes=idx_routes, n=q_idx_dim, k=self.q_lora_rank
                    )
                    | {0}
                )
                if cp_enabled:
                    # CP prefill also excludes empty/tiny local queries, even on
                    # devices whose route table has no entry for the split-4 GEMM.
                    proj_unsafe.update(range(7))
                    idx_unsafe.update(range(7))
                self._merged_wqb_unsafe_rows = (proj_unsafe, idx_unsafe)
                merged_w = torch.cat([w_main, w_idx], dim=0)
                s_split = s_main.shape[0]
                self._merged_wqb_scale_split = s_split
                merged_s = torch.cat([s_main, s_idx], dim=0)
                wq_b.weight.data = merged_w[:q_main_dim]
                idx_wq_b.weight.data = merged_w[q_main_dim:]
                wq_b.weight_scale_inv.data = merged_s[:s_split]
                idx_wq_b.weight_scale_inv.data = merged_s[s_split:]
                pair = (merged_w, merged_s)
        self.__dict__["_merged_wqb_pair"] = pair
        self.__dict__["_merged_wqb_checked"] = True
        return pair

    def _can_merge_wqb_indexer_rows(
        self, rows, hoisted_pos, metadata, forward_batch, row_plan
    ) -> bool:
        unsafe = getattr(self, "_merged_wqb_unsafe_rows", None)
        if unsafe is None or rows in unsafe[0]:
            return False
        idx_unsafe = unsafe[1]
        if not idx_unsafe:
            return True

        # Decode/verify score the (possibly hoisted and head-A2A sliced) rows.
        # Ordinary prefill consumers can further trim padding to the real queries.
        idx_rows = min(rows, hoisted_pos.shape[0]) if hoisted_pos is not None else rows
        mode = forward_batch.forward_mode
        # A prefill graph's eager break projects the live rows at replay time.
        # Its capture lengths cannot prove the reduction for future replays.
        if mode.is_extend() and (
            is_in_breakable_cuda_graph()
            or prefill_graph.is_capturing()
            or get_tc_piecewise_forward_context() is not None
        ):
            return False
        if mode.is_decode() or mode.is_target_verify():
            if row_plan is not None:
                start, end, _ = row_plan.row_slice
                idx_rows = min(end, idx_rows) - min(start, idx_rows)
            return idx_rows not in idx_unsafe

        tail = getattr(metadata, "late_layer_tail", None)
        lengths = (
            tail.extend_seq_lens_cpu
            if tail is not None
            else forward_batch.extend_seq_lens_cpu
        )
        if isinstance(lengths, torch.Tensor):
            if lengths.device.type != "cpu":
                return False
            lengths = lengths.tolist()
        if lengths is None:
            return False
        if dsa_use_prefill_cp(forward_batch):
            if tail is not None:
                lengths = tail.local_lens_cpu
            else:
                parallel = get_parallel()
                lengths = interleave_rows_per_request(
                    lengths, parallel.attn_cp_rank, parallel.attn_cp_size
                )
            # CP explicitly slices every indexer input to this rank's real rows.
            return lengths is not None and min(rows, sum(lengths)) not in idx_unsafe
        return (
            idx_rows not in idx_unsafe and min(idx_rows, sum(lengths)) not in idx_unsafe
        )

    def _normalize_q_lora(
        self,
        q: torch.Tensor,
        *,
        allow_tuple_wqb: bool = True,
        allow_tuple_indexer: bool = False,
        skip_bf16_q_lora: bool = False,
    ) -> Tuple[
        torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
        torch.Tensor | Mxfp8SwizzledInput | Tuple[torch.Tensor, torch.Tensor],
    ]:
        # The indexer needs the BF16 normalized row unless its decode/verify wq_b
        # directly consumes the same (fp8, scale) pair, or the merged wq_b GEMM
        # already produces indexer queries directly; wq_b takes the quantized one.
        if _is_hip:
            return _hip.q_norm_for_wq_b(self, q)
        method = self.wq_b.quant_method
        if (
            allow_tuple_wqb
            and _is_cuda
            and self.is_dsv41
            and get_platform().is_blackwell
            and q.dtype == self.q_norm.weight.dtype == torch.bfloat16
            and q.ndim == 2
            and q.shape[0] > 0
            and q.shape[1] == 1280
            and q.stride(1) == 1
            and getattr(method, "mxfp8_dense_backend", None)
            == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
            and (
                getattr(method, "use_mxfp8", False)
                or getattr(self.wq_b, "block_fp8_mxfp8_ready", False)
            )
        ):
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from sglang.srt.runtime_context import get_exec
            if not (
                is_batch_invariant_mode_enabled()
                or get_exec().deterministic.enable_deterministic_inference
            ):
                from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8

                y, quant, scale = rmsnorm_mxfp8(
                    q, self.q_norm.weight, self.q_norm.variance_epsilon
                )
                return y, Mxfp8SwizzledInput(quant, scale)

        def _method_has_block32_routes(qm) -> bool:
            linear = getattr(qm, "w8a8_block_fp8_linear", None)
            return getattr(qm, "block32_routes", None) is not None or (
                isinstance(linear, functools.partial)
                and linear.keywords.get("block32_routes") is not None
            )

        indexer = getattr(self, "indexer", None)
        indexer_qm = (
            getattr(getattr(indexer, "wq_b", None), "quant_method", None)
            if indexer is not None
            else None
        )
        indexer_ok = (
            skip_bf16_q_lora
            or (
                isinstance(indexer, DeepseekV41Indexer)
                and _method_has_block32_routes(indexer_qm)
                and not getattr(indexer_qm, "use_mxfp8", False)
                and not getattr(indexer_qm, "block_fp8_as_mxfp8", False)
            )
            or (
                indexer is None
                and os.environ.get(
                    "SGLANG_OPT_DSV41_QUANT_CLEANUP",
                    "1" if dsv41_sm90_on("fp8_gemm") else "0",
                )
                == "1"
                and os.environ.get("SGLANG_OPT_DSV41_QUANT_AND_INDEXER_CLEANUP", "1")
                != "0"
            )
        )
        rows_ok = q.shape[0] > 0 if skip_bf16_q_lora else (0 < q.shape[0] <= 512)
        if (
            allow_tuple_wqb
            and (allow_tuple_indexer or skip_bf16_q_lora)
            and _is_cuda
            and self.is_dsv41
            and dsv41_sm90_on("fp8_gemm")
            and os.environ.get("SGLANG_OPT_DSV41_FUSED_QNORM_QUANT", "1") != "0"
            and not torch._dynamo.is_compiling()
            and q.is_cuda
            and q.dtype == self.q_norm.weight.dtype == torch.bfloat16
            and q.ndim == 2
            and rows_ok
            and q.shape[1] == 1280
            and q.stride(1) == 1
            and self.q_norm.weight.is_contiguous()
            and not self.q_norm.cast_x_before_out_mul
            and self.q_norm.variance_size_override is None
            and _method_has_block32_routes(method)
            and not getattr(method, "use_mxfp8", False)
            and not getattr(method, "block_fp8_as_mxfp8", False)
            and indexer_ok
        ):
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from sglang.srt.runtime_context import get_exec

            if not (
                is_batch_invariant_mode_enabled()
                or get_exec().deterministic.enable_deterministic_inference
            ):
                from sglang.kernels.ops.quantization.fp8_block32_act_quant import (
                    rmsnorm_block32_act_quant_ue8m0_mn_major,
                )

                pair = rmsnorm_block32_act_quant_ue8m0_mn_major(
                    q,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                    emit_normed=False,
                )
                return pair, pair
        q = self.q_norm(q)
        return q, q

    def _compute_q_a(
        self,
        x: torch.Tensor,
        qkv_a: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor | Mxfp8SwizzledInput]:
        if qkv_a is not None:
            q = qkv_a[..., : self.q_lora_rank]
        else:
            q, _ = self.wq_a(x)
        return self._normalize_q_lora(
            q, allow_tuple_indexer=getattr(self, "indexer", None) is None
        )

    def _compute_q_b_with_idx(
        self,
        q: torch.Tensor | Tuple[torch.Tensor, torch.Tensor] | Mxfp8SwizzledInput,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
        defer_rope: bool = False,
        *,
        row_plan: Optional[head_a2a.HeadA2APlan] = None,
        merged_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        born_fp8: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Project ``q_lora`` through ``wq_b`` (or merged ``[wq_b; indexer.wq_b]``),
        returning ``(q_main [T, H, D], q_idx [T, H_idx * D_idx] | None)``."""
        q_idx: Optional[torch.Tensor] = None
        if row_plan is not None and row_plan.row_q:
            q, positions = head_a2a.project_row_q(
                layer=self, q_lora=q, positions=positions, plan=row_plan
            )
        elif merged_pair is not None:
            merged_w, merged_s = merged_pair
            method = self.wq_b.quant_method
            if isinstance(q, tuple):
                q_merged = method.w8a8_block_fp8_linear(
                    input=q[0],
                    weight=merged_w,
                    block_size=method.weight_block_size,
                    weight_scale=merged_s,
                    input_scale=q[1],
                    bias=None,
                )
            else:
                q_merged = method.w8a8_block_fp8_linear(
                    input=q,
                    weight=merged_w,
                    block_size=method.weight_block_size,
                    weight_scale=merged_s,
                    input_scale=None,
                    bias=None,
                )
            q_main_dim = self.n_local_heads * self.head_dim
            q_idx = q_merged[:, q_main_dim:]
            q = q_merged[:, :q_main_dim]
            q = q.view(q.shape[0], self.n_local_heads, self.head_dim)
        else:
            q, _ = self.wq_b(q)
            q = q.view(q.shape[0], self.n_local_heads, self.head_dim)
        if self.use_mega_attention:
            return q, q_idx
        if not self.q_head_norm:
            if q_out is not None and q_out.dtype == torch.float8_e4m3fn:
                if born_fp8 and dsv41_attn_proj.q_rope_rows_fp8(
                    q=q,
                    freqs_cis=self.freqs_cis,
                    positions=positions,
                    out=q_out,
                ):
                    return q_out, q_idx
                if q_out.shape[1] > q.shape[1]:
                    q_out[:, q.shape[1] :, :].zero_()
                    fused_q_norm_rope(
                        q, q_out[:, : q.shape[1], :], None, self.freqs_cis, positions
                    )
                else:
                    fused_q_norm_rope(q, q_out, None, self.freqs_cis, positions)
                return q_out, q_idx
            # TODO: enable zero-copy path to skip the extra no-rope copy overhead
            if (_is_cuda or _is_gfx95_supported) and q_out is not None:
                fused_q_norm_rope(
                    q,
                    q_out,
                    None,  # eps = None means no norm
                    self.freqs_cis,
                    positions,
                )
                return q_out, q_idx
            if defer_rope:
                # The K norm/RoPE store launch rotates q (attn_proj kv_store_q_rope).
                return q, q_idx
            if not (
                self.attn_proj is not None
                and dsv41_attn_proj.q_rope_rows(
                    self.attn_proj, q=q, freqs_cis=self.freqs_cis, positions=positions
                )
            ):
                fused_rope_inplace(
                    q[..., -self.qk_rope_head_dim :],
                    None,
                    self.freqs_cis,
                    positions=positions,
                )
            if q_out is None:
                return q, q_idx
            q_out.copy_(q)
            return q_out, q_idx
        if q_out is None:
            q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        # Fused warp-per-(token, head) rmsnorm-self + RoPE + write to q_out.
        fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
        return q_out, q_idx

    def _compute_q_b(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
        defer_rope: bool = False,
        *,
        row_plan: Optional[head_a2a.HeadA2APlan] = None,
    ) -> torch.Tensor:
        """With ``row_plan.row_q`` the result is this rank's row slice with all heads."""
        q_res, _ = self._compute_q_b_with_idx(
            q,
            positions,
            q_out,
            defer_rope=defer_rope,
            row_plan=row_plan,
        )
        return q_res

    def _compute_kv_to_cache(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        qkv_a: Optional[torch.Tensor] = None,
        q_rope: Optional[torch.Tensor] = None,
    ) -> None:
        """Fused: rmsnorm + RoPE + write directly to FlashMLA paged cache.

        Replaces the bf16-kv-intermediate path. Used everywhere except the DSA
        prefill-CP case (which needs bf16 kv for the cross-rank all-gather).
        q_rope ([T, H, head_dim]) has its query heads roped by the same launch.
        """
        if envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get():
            assert q_rope is None
            # Quantize the nope payload from bf16-rounded values (the fused
            # kernel quantizes from fp32 registers; the bf16 rounding moves
            # values across fp8 bins relative to bf16-sourced consumers).
            kv = self._compute_kv_bf16(x, positions, qkv_a=qkv_a)
            attn_backend.store_cache(
                layer_id=self.layer_id, swa_k=kv, forward_batch=forward_batch
            )
            return
        if qkv_a is not None:
            kv = qkv_a[..., self.q_lora_rank :]
        else:
            kv, _ = self.wkv(x)
        token_to_kv_pool = get_token_to_kv_pool()
        if TYPE_CHECKING:
            assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
        token_to_kv_pool.set_swa_key_buffer_radix_fused_norm_rope(
            layer_id=self.layer_id,
            swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            eps=self.eps,
            freqs_cis=self.freqs_cis,
            positions=positions,
            # the query RoPE fused into this store: HIP, or SM90 attn_proj
            **({} if q_rope is None else {"q": q_rope}),
        )

    def _cp_local_kv(
        self, x_linear: torch.Tensor, qkv_a: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if qkv_a is not None:
            return qkv_a[..., self.q_lora_rank :]
        kv, _ = self.wkv(x_linear)
        return kv

    def _start_cp_prefill_gathers(
        self, *, x, x_linear, qkv_a, forward_batch, attn_backend
    ) -> Tuple[Optional[Callable], Optional[Callable]]:
        """Start the CP gathers of this rank's SWA KV and low-ratio compressor
        projections; each returned call finishes one, None keeps its NCCL path."""
        finish_kv = start_cp_kv_gather(
            kv=self._cp_local_kv(x_linear, qkv_a), forward_batch=forward_batch
        )
        finish_projected = None
        if (
            self.compress_ratio in (1, 2)
            and attn_backend.cp_low_ratio_compressor_runs(self, forward_batch)
            and not _low_ratio_sources_break(attn_backend, forward_batch)
        ):
            finish_projected = start_cp_compressor_gather(
                compressor=self.compressor, x=x, forward_batch=forward_batch
            )
        return finish_kv, finish_projected

    def _compute_kv_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        qkv_a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bf16-kv path used by the DSA prefill-CP case (needs all-gather)."""
        if qkv_a is not None:
            kv = qkv_a[..., self.q_lora_rank :]
        else:
            kv, _ = self.wkv(x)
        kv = kv.contiguous()
        fused_norm_rope_inplace(
            kv,
            self.kv_norm.weight.data,
            self.eps,
            self.freqs_cis,
            positions,
        )
        return kv

    def _forward_prepare_multi_stream(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        assert self.alt_streams is not None
        assert len(self.alt_streams) >= 3

        current_stream = torch.cuda.current_stream()
        stream_kv = self.alt_streams[0]
        stream_compressor = self.alt_streams[1]
        stream_indexer = self.alt_streams[2]

        stream_kv.wait_stream(current_stream)
        stream_compressor.wait_stream(current_stream)
        stream_indexer.wait_stream(current_stream)

        x_linear = x_quant if x_quant is not None else x
        qkv_a: Optional[torch.Tensor] = None
        qkv_a_ready: Optional[torch.cuda.Event] = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            qkv_a_ready = current_stream.record_event()

        q_lora, q_for_wqb = self._compute_q_a(x_linear, qkv_a=qkv_a)
        q_lora_ready = current_stream.record_event()

        if self.indexer is not None:
            with torch.cuda.stream(stream_indexer):
                self.indexer(
                    x=x,
                    q_lora=q_lora,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                    enable_multi_stream=True,
                    q_lora_ready=q_lora_ready,
                )

        with torch.cuda.stream(stream_kv):
            if qkv_a_ready is not None:
                stream_kv.wait_event(qkv_a_ready)
            # Fused norm + rope + cache write -- no bf16 KV intermediate.
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        if self.compressor is not None:
            with torch.cuda.stream(stream_compressor):
                attn_backend.forward_core_compressor(
                    x, forward_batch, self.layer_id, self.compressor
                )

        q = self._compute_q_b(q_for_wqb, positions, q_out)
        current_stream.wait_stream(stream_kv)
        current_stream.wait_stream(stream_compressor)
        current_stream.wait_stream(stream_indexer)
        del qkv_a

        return q

    def _forward_prepare_low_ratio_multi_stream(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        # Both side streams are joined before returning, and nothing they read is
        # released before the join.
        assert self.alt_streams is not None
        current_stream = torch.cuda.current_stream()
        stream_kv = self.alt_streams[0]
        stream_sources = self.alt_streams[-1]
        x_linear = x_quant if x_quant is not None else x

        # NOTE: wait for x ready
        if self.compressor is not None:
            stream_sources.wait_stream(current_stream)
        # A decode indexer projects its queries beside the compressor and the Q
        # chain, so only its scoring waits on both; no collective runs there.
        index_positions = (
            attn_backend.low_ratio_decode_index_positions(
                layer=self, positions=positions, forward_batch=forward_batch
            )
            if self.indexer is not None
            else None
        )
        stream_index_q = self.alt_streams[1]
        if index_positions is not None:
            stream_index_q.wait_stream(current_stream)
            with torch.cuda.stream(stream_index_q):
                index_weights_raw = self.indexer.head_weights_raw(x)
        qkv_a: Optional[torch.Tensor] = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)

        if self.compressor is not None:
            with torch.cuda.stream(stream_sources):
                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=None,
                    positions=positions,
                    forward_batch=forward_batch,
                    run_indexer=False,
                )

        stream_kv.wait_stream(current_stream)
        q_lora, q_for_wqb = self._compute_q_a(x_linear, qkv_a=qkv_a)
        # NOTE: wait for the q_lora ready
        if self.indexer is not None:
            stream_sources.wait_stream(current_stream)
        index_q = None
        if index_positions is not None:
            stream_index_q.wait_stream(current_stream)
            with torch.cuda.stream(stream_index_q):
                index_q = index_q_and_weights(
                    indexer=self.indexer,
                    x=x,
                    q_lora=q_lora,
                    freqs_cis=self.freqs_cis,
                    positions=index_positions,
                    head_weights_raw=index_weights_raw,
                )
            stream_sources.wait_stream(stream_index_q)

        q = self._compute_q_b(q_for_wqb, positions, q_out)
        if self.indexer is not None:
            # Forked above, right after q_lora; recorded here, after the Q chain.
            # TP-row-sharded index scoring all-gathers on stream_sources. Until
            # its join below, neither the main nor KV stream may issue an
            # attention-TP collective: all ranks must keep the same communicator
            # ordering, even though the indexer overlaps local Q/KV work.
            with torch.cuda.stream(stream_sources):
                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=q_lora,
                    positions=positions,
                    forward_batch=forward_batch,
                    run_compressor=False,
                    index_q=index_q,
                )

        with torch.cuda.stream(stream_kv):
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        current_stream.wait_stream(stream_kv)
        if self.compressor is not None or self.indexer is not None:
            current_stream.wait_stream(stream_sources)
        return q

    def _forward_prepare_multi_stream_npu(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        # NPU multi-stream: KV on stream_kv, Q on stream_q, overlapped with
        # indexer/compressor on current. rope is split; the kv-only call passes
        # kv.unsqueeze(1) as q_rope so the op sees [T,1,1,head_dim] like the
        # fused path.
        assert self.alt_streams is not None
        current_stream = torch.npu.current_stream()
        stream_kv = self.alt_streams[0]
        stream_q = self.alt_streams[1]
        stream_kv.wait_stream(current_stream)
        stream_q.wait_stream(current_stream)

        x_linear = x_quant if x_quant is not None else x
        qkv_a: Optional[torch.Tensor] = None
        qkv_a_ready = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            qkv_a_ready = current_stream.record_event()
        if qkv_a is not None:
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
        q_lora = self.q_norm(q_lora)
        q_lora_ready = current_stream.record_event()

        # KV block on stream_kv.
        with torch.npu.stream(stream_kv):
            if qkv_a_ready is not None:
                stream_kv.wait_event(qkv_a_ready)
            if qkv_a is not None:
                kv = qkv_a[..., self.q_lora_rank :]
            else:
                kv, _ = self.wkv(x)
            kv = self.kv_norm(kv)
            cos4_k, sin4_k = self._get_npu_rope_position_cache(
                forward_batch, positions, kv.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                kv.unsqueeze(1),
                None,
                cos4_k,
                sin4_k,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            attn_backend.store_cache(
                layer_id=self.layer_id,
                swa_k=kv,
                forward_batch=forward_batch,
            )

        # Q block on stream_q (needs only q_lora).
        with torch.npu.stream(stream_q):
            stream_q.wait_event(q_lora_ready)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
            q = npu_norm_ops.rms_norm(q, self.q_rms_norm_ones, self.eps)[0]
            cos4_q, sin4_q = self._get_npu_rope_position_cache(
                forward_batch, positions, q.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                None,
                cos4_q,
                sin4_q,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            if q_out is not None:
                q_out.copy_(q)
            q.record_stream(stream_q)

        # Indexer + compressor: serial on current.
        if self.indexer is not None:
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
            )
        if self.compressor is not None:
            attn_backend.forward_core_compressor(
                x,
                forward_batch,
                self.layer_id,
                self.compressor,
            )

        # Join stream_kv + stream_q before downstream attention.
        current_stream.wait_stream(stream_kv)
        current_stream.wait_stream(stream_q)
        del qkv_a
        return q

    def _forward_prepare_multi_stream_hip(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        """ATOM-style ROCm path: overlap compressors, keep Q/KV on main stream."""
        assert self.alt_streams is not None
        assert len(self.alt_streams) >= 1

        current_stream = torch.cuda.current_stream()
        stream_compressor = self.alt_streams[0]
        stream_indexer_compressor = (
            self.alt_streams[1] if len(self.alt_streams) > 1 else None
        )

        if self.compressor is not None:
            stream_compressor.wait_stream(current_stream)
            with torch.cuda.stream(stream_compressor):
                attn_backend.forward_core_compressor(
                    x, forward_batch, self.layer_id, self.compressor
                )

        if self.indexer is not None and stream_indexer_compressor is not None:
            stream_indexer_compressor.wait_stream(current_stream)
            with torch.cuda.stream(stream_indexer_compressor):
                attn_backend.forward_indexer_compressor(
                    x=x,
                    forward_batch=forward_batch,
                    layer_id=self.indexer.layer_id,
                    compressor=self.indexer.compressor,
                )

        x_linear = x_quant if x_quant is not None else x
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
            qkv_a = None

        if self.use_fused_qk_norm_rope:
            q_lora_e8m0 = (
                _is_gfx95_supported or _is_gfx1250_supported
            ) and self._q_lora_quant_e8m0(with_indexer=False)
            if (_is_gfx95_supported or _is_gfx1250_supported) and (
                _use_aiter or q_lora_e8m0
            ):
                q_for_wqb, q_lora = _fused_rmsnorm_fp8_quant(
                    q_lora,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                    e8m0=q_lora_e8m0,
                )
                q, _ = self.wq_b(q_for_wqb)
            else:
                q_lora = self.q_norm(q_lora)
                q, _ = self.wq_b(q_lora)

            kv = (
                qkv_a[..., self.q_lora_rank :]
                if qkv_a is not None
                else self.wkv(x_linear)[0]
            )

            from sglang.kernels.ops.attention.fused_qk_norm_rope_store import (
                fused_qk_norm_rope_swa_store,
            )

            token_to_kv_pool = get_token_to_kv_pool()
            swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch)
            swa_cache = token_to_kv_pool.get_swa_raw_buffer(self.layer_id)
            swa_page_size = token_to_kv_pool.swa_page_size

            q = fused_qk_norm_rope_swa_store(
                q=q,
                kv=kv,
                q_norm_weight=None,
                kv_norm_weight=self.kv_norm.weight,
                q_rms_eps=self.eps,
                kv_rms_eps=self.eps,
                rope_head_dim=self.qk_rope_head_dim,
                cos_cache=self.cos_cache,
                sin_cache=self.sin_cache,
                positions=positions,
                swa_cache=swa_cache,
                swa_loc=swa_loc,
                swa_page_size=swa_page_size,
                q_out=q_out,
                dtype=x.dtype,
            )
        else:
            q_lora, q_for_wqb = self._normalize_q_lora(q_lora)
            q = self._compute_q_b(q_for_wqb, positions, q_out)
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        del qkv_a

        if self.indexer is not None:
            current_stream.wait_stream(stream_compressor)
            if stream_indexer_compressor is not None:
                current_stream.wait_stream(stream_indexer_compressor)
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                skip_compressor=True,
            )
        elif self.compressor is not None:
            current_stream.wait_stream(stream_compressor)

        return q

    def _starts_low_ratio_sources_early(self) -> bool:
        return (
            dsv41_sm90_on("decode")
            and self.compress_ratio in (1, 2)
            and self.alt_streams is not None
            and (self.compressor is not None or self.indexer is not None)
        )

    def _low_ratio_sources_stream(
        self, attn_backend, forward_batch: ForwardBatch
    ) -> Optional[torch.cuda.Stream]:
        """The side stream this forward's ratio 1/2 sources start on, ahead of Q/KV;
        None leaves them after Q/KV on the caller's stream."""
        mode = forward_batch.forward_mode
        if (
            self.early_low_ratio_sources
            and (mode.is_decode() or mode.is_target_verify())
            and not _low_ratio_sources_break(attn_backend, forward_batch)
        ):
            return self.alt_streams[-1]
        return None

    def _start_low_ratio_sources(
        self,
        stream: torch.cuda.Stream,
        *,
        attn_backend,
        x: torch.Tensor,
        q_lora: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        row_plan: Optional[head_a2a.HeadA2APlan],
    ) -> None:
        """Fork ``stream`` here and launch the compressor on it, or the indexer when
        given ``q_lora``. The caller joins it before returning and x and q_lora outlive
        that join, so neither is record_stream'ed, which would pin them in the graph pool.
        """
        run_compressor = q_lora is None
        if (self.compressor if run_compressor else self.indexer) is None:
            return
        producer = torch.cuda.current_stream()
        stream.wait_stream(producer)
        with torch.cuda.stream(stream):
            attn_backend.forward_low_ratio_sources(
                layer=self,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                run_compressor=run_compressor,
                run_indexer=not run_compressor,
                row_slice=None if row_plan is None else row_plan.row_slice,
            )

    def _forward_prepare(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
        q_rope_out: Optional[torch.Tensor] = None,
        k_nope_out: Optional[torch.Tensor] = None,
        k_rope_out: Optional[torch.Tensor] = None,
        defer_cp_attention: bool = False,
        row_plan: Optional[head_a2a.HeadA2APlan] = None,
        born_fp8: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``row_plan``: attention runs head<->row exchanged (deepseek_v4_head_a2a);
        q_out then holds what ``head_a2a.new_q_buffer`` allocated."""
        x_linear = x_quant if x_quant is not None else x
        sources_stream = self._low_ratio_sources_stream(attn_backend, forward_batch)
        start_sources = (
            None
            if sources_stream is None
            else functools.partial(
                self._start_low_ratio_sources,
                sources_stream,
                attn_backend=attn_backend,
                x=x,
                positions=positions,
                forward_batch=forward_batch,
                row_plan=row_plan,
            )
        )
        if start_sources is not None:
            # Depends on x alone, and writes the keys the indexer reads after it.
            start_sources(q_lora=None)
        if self.fuse_wqa_wkv:
            qkv_a = (
                head_a2a.wqkv_a_row_q(layer=self, x=x, plan=row_plan)
                if row_plan is not None and x_quant is None
                else None
            )
            if qkv_a is None:
                qkv_a, _ = self.wqkv_a(x_linear)
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
            qkv_a = None

        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_fp8,
            is_unified_kv_triton,
        )

        unified = is_unified_kv_triton()
        fp8_2buff = is_unified_kv_fp8()

        allow_tuple_wqb = not (
            row_plan is not None and bool(getattr(row_plan, "row_q", False))
        )
        merged_wqb_pair = (
            self._maybe_build_merged_wqb_indexer(forward_batch)
            if allow_tuple_wqb
            and not unified
            and q_lora.dtype == torch.bfloat16
            and not torch._dynamo.is_compiling()
            and not self.use_fused_qk_norm_rope
            and not _is_npu
            and not _is_hip
            else None
        )
        metadata = getattr(attn_backend, "forward_metadata", None)
        hoisted_pos = getattr(metadata, "low_ratio_pos_i64", None)
        if merged_wqb_pair is not None and not self._can_merge_wqb_indexer_rows(
            q_lora.shape[0], hoisted_pos, metadata, forward_batch, row_plan
        ):
            merged_wqb_pair = None
        allow_tuple_indexer = (
            self.compress_ratio in (1, 2)
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and row_plan is None
            and not _low_ratio_sources_break(attn_backend, forward_batch)
            and (hoisted_pos is None or hoisted_pos.shape[0] >= positions.shape[0])
        )
        q_for_wqb = None
        if start_sources is not None and merged_wqb_pair is None:
            if (
                allow_tuple_wqb
                and allow_tuple_indexer
                and isinstance(getattr(self, "indexer", None), DeepseekV41Indexer)
            ):
                q_lora, q_for_wqb = self._normalize_q_lora(
                    q_lora,
                    allow_tuple_wqb=True,
                    allow_tuple_indexer=True,
                )
            else:
                q_lora, q_for_wqb = self._normalize_q_lora(q_lora)
            start_sources(q_lora=q_lora)

        use_cp = is_cp_active(forward_batch)
        kv: Optional[torch.Tensor]
        finish_cp_kv = finish_cp_projected = None

        is_decode = forward_batch.forward_mode.is_decode_or_idle()
        # The kernel is token-indexed (q, kv and positions are all length M), so
        # a verify batch carrying several draft tokens per request is a shape it
        # already handles. Only the cache store differs between decode and
        # verify, and under fp8 that store takes the packed pair instead of bf16.
        fuse_verify = (
            envs.SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY.get()
            and forward_batch.forward_mode.is_target_verify()
        )
        # fp8 verify stores like decode: the kernel writes each token's ring row
        # (swa_loc) before attention, so no packed pair, kv copy or backend
        # scatter. Keyed off the caller's buffers the same way fuse_prefill is.
        fuse_verify_fp8 = (
            fuse_verify
            and unified
            and fp8_2buff
            and k_nope_out is not None
            and k_rope_out is not None
        )
        # Prefill under fp8 goes through the same fused store: the 2-source
        # kernel reads this chunk as its extend region in the pool's packed form,
        # and the ring write after attention reuses those same rows, so they are
        # materialised once here rather than quantized on both sides. Keyed off
        # the caller's buffers the way q_rope_out keys the packed Q, so the two
        # cannot disagree about the layout; both halves are required because the
        # nope one leaves on the kv slot and a missing one would read as "the
        # fused store did not run". Verify packs the same way but is its own arm
        # above: it stores before attention, not after.
        fuse_prefill = (
            unified
            and fp8_2buff
            and k_nope_out is not None
            and k_rope_out is not None
            and not is_decode
            and not forward_batch.forward_mode.is_target_verify()
        )
        do_fused_qk_norm_rope = (
            unified and (is_decode or fuse_verify or fuse_prefill)
        ) or (not unified and self.use_fused_qk_norm_rope)

        # The indexer's wq_b reuses the fp8 quant of the normed q_lora made here.
        q_lora_quant = None
        if do_fused_qk_norm_rope:
            q_lora_e8m0 = (
                _is_gfx95_supported or _is_gfx1250_supported
            ) and self._q_lora_quant_e8m0(with_indexer=True)
            if (_is_gfx95_supported or _is_gfx1250_supported) and (
                _use_aiter or q_lora_e8m0
            ):
                q_for_wqb, q_lora = _fused_rmsnorm_fp8_quant(
                    q_lora,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                    e8m0=q_lora_e8m0,
                )
                q, _ = self.wq_b(q_for_wqb)
                q_lora_quant = q_for_wqb
            else:
                if q_for_wqb is None:
                    _indexer = getattr(self, "indexer", None)
                    if allow_tuple_wqb and (
                        _indexer is None
                        or (
                            allow_tuple_indexer
                            and isinstance(_indexer, DeepseekV41Indexer)
                        )
                    ):
                        q_lora, q_for_wqb = self._normalize_q_lora(
                            q_lora,
                            allow_tuple_wqb=True,
                            allow_tuple_indexer=True,
                        )
                    else:
                        q_lora, q_for_wqb = self._normalize_q_lora(
                            q_lora,
                            allow_tuple_wqb=allow_tuple_wqb,
                        )
                q, _ = self.wq_b(q_for_wqb)

            kv = (
                qkv_a[..., self.q_lora_rank :]
                if qkv_a is not None
                else self.wkv(x_linear)[0]
            )

            token_to_kv_pool = get_token_to_kv_pool()
            swa_rope_cache = None
            if unified and fuse_verify and not fuse_verify_fp8:
                # Target-verify runs through the unified_kv decode path. The
                # backend writes the current chunk's KV into the ring *before*
                # attention (save_kv_cache=True -> store_swa_into_unified ahead
                # of runtime.decode), and per-token causal index streams -- built
                # once per step in the backend metadata -- keep each draft query
                # attending only to positions up to itself. Causal masking among
                # the draft tokens comes from those index streams, not from store
                # timing. So this path skips only the fused kernel's *own* store
                # and returns kv, letting that existing causally-indexed backend
                # store run unchanged; we fuse just the norm+RoPE. swa_loc is not
                # computed -- it only addresses the kernel store this path drops.
                #
                # kv is a strided slice of qkv_a and the ring store requires a
                # contiguous buffer, so materialise it before the kernel norms
                # it in place. The unfused path pays the same copy inside
                # _compute_kv_bf16.
                #
                # Under fp8, verify takes the decode arm below instead: the ring
                # rows are per token (swa_loc is built for verify too) and are
                # written before attention either way, so the kernel stores them
                # itself, off the strided kv.
                kv = kv.contiguous()
                swa_cache, swa_loc = None, None
                swa_page_size, bf16_store = 1, True
            elif unified and fuse_prefill:
                # No pools, so the kernel norms + RoPEs + packs and writes no
                # ring row. It must not: those rows are this fwd's extend region
                # and the prefix pool has to stay as attention expects to find
                # it. The backend stores them after attention from the pair.
                swa_cache, swa_loc = None, None
                swa_page_size, bf16_store = 1, False
                # kv stays the strided slice of qkv_a. Under fp8 the kernel only
                # reads it -- the packed pair goes to k_nope_out/k_rope_out, it
                # does not norm in place -- and it takes the row stride as an
                # argument, so materialising it was a copy on every fp8 layer.
            elif unified:
                swa_cache = token_to_kv_pool.get_unified_kv(self.layer_id)
                # swa_loc is layer-independent; computed once per forward by the
                # backend and cached on the metadata (read here by every layer).
                swa_loc = attn_backend.get_unified_swa_loc(forward_batch)
                swa_page_size, bf16_store = 1, not fp8_2buff
                if fp8_2buff:
                    swa_rope_cache = token_to_kv_pool.get_unified_kv_rope(self.layer_id)
                    # kv stays the strided slice of qkv_a -- the group-quant
                    # kernel takes the row stride as an argument.
            else:
                swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch)
                swa_cache = token_to_kv_pool.get_swa_raw_buffer(self.layer_id)
                swa_page_size, bf16_store = (
                    token_to_kv_pool.swa_page_size,
                    False,
                )
                if use_cp:
                    # Store globally ordered KV after the CP gather.
                    swa_cache, swa_loc = None, None

            from sglang.kernels.ops.attention.fused_qk_norm_rope_store import (
                fused_qk_norm_rope_swa_store,
            )

            q = fused_qk_norm_rope_swa_store(
                q=q,
                kv=kv,
                q_norm_weight=None,
                kv_norm_weight=self.kv_norm.weight,
                q_rms_eps=self.eps,
                kv_rms_eps=self.eps,
                rope_head_dim=self.qk_rope_head_dim,
                cos_cache=self.cos_cache,
                sin_cache=self.sin_cache,
                positions=positions,
                swa_cache=swa_cache,
                swa_loc=swa_loc,
                swa_page_size=swa_page_size,
                q_out=q_out,
                dtype=x.dtype,
                bf16_store=bf16_store,
                fp8_2buff=fp8_2buff,
                swa_rope_cache=swa_rope_cache,
                k_nope_out=k_nope_out if fuse_prefill else None,
                k_rope_out=k_rope_out if fuse_prefill else None,
                q_rope_out=q_rope_out,
            )
            # On the verify path the kernel normed + RoPE'd kv in place and wrote
            # nothing, so hand it back: the caller feeds it to attention as the
            # current chunk (attn_k = kv) and save_kv_cache = kv is not None lets
            # the backend do its normal causally-indexed store into the ring
            # before the decode kernel runs -- exactly as the unfused path did.
            if unified and fuse_prefill:
                # The packed nope half rides out on the kv slot -- attention
                # takes it as attn_k and save_kv_cache stays on so the backend
                # does the ring write. Its rope half went to the caller's buffer,
                # which has no second return slot here. Prefill's write lands
                # after attention, verify's before it; both read this pair.
                kv = k_nope_out
            elif not unified and use_cp:
                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                attn_backend.store_cache(
                    layer_id=self.layer_id,
                    swa_k=kv,
                    forward_batch=forward_batch,
                )
            elif not (unified and fuse_verify and not fuse_verify_fp8):
                kv = None
        elif _is_npu:
            q_lora = self.q_norm(q_lora)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
            # V4 normalizes each query head before RoPE; V4.1 (q_head_norm
            # False) does not -- its only q norm is the q_lora one above.
            if self.q_head_norm:
                q = npu_norm_ops.rms_norm(q, self.q_rms_norm_ones, self.eps)[0]

            if qkv_a is not None:
                kv = qkv_a[..., self.q_lora_rank :]
            else:
                kv, _ = self.wkv(x)
            kv = self.kv_norm(kv)

            cos4, sin4 = self._get_npu_rope_position_cache(
                forward_batch, positions, q.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                kv.unsqueeze(1),
                cos4,
                sin4,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            kv_for_cache = kv
            if use_cp:
                kv_for_cache = cp_gather_full_sequence_states(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
            attn_backend.store_cache(
                layer_id=self.layer_id,
                swa_k=kv_for_cache,
                forward_batch=forward_batch,
            )
            kv = None
            if q_out is not None:
                q_out.copy_(q)
        else:
            if use_cp and self.cp_prefill_symm and not defer_cp_attention:
                # Started before q_b, which hides the transfers; finished below.
                finish_cp_kv, finish_cp_projected = self._start_cp_prefill_gathers(
                    x=x,
                    x_linear=x_linear,
                    qkv_a=qkv_a,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                )
            if q_for_wqb is None:
                _indexer = getattr(self, "indexer", None)
                if merged_wqb_pair is not None:
                    _, q_for_wqb = self._normalize_q_lora(
                        q_lora,
                        allow_tuple_wqb=True,
                        allow_tuple_indexer=True,
                        skip_bf16_q_lora=True,
                    )
                elif (
                    allow_tuple_wqb
                    and not defer_cp_attention
                    and (
                        _indexer is None
                        or (
                            allow_tuple_indexer
                            and isinstance(_indexer, DeepseekV41Indexer)
                        )
                    )
                ):
                    q_lora, q_for_wqb = self._normalize_q_lora(
                        q_lora,
                        allow_tuple_wqb=True,
                        allow_tuple_indexer=True,
                    )
                else:
                    q_lora, q_for_wqb = self._normalize_q_lora(
                        q_lora,
                        allow_tuple_wqb=allow_tuple_wqb,
                    )
            if _is_hip:
                q, q_lora, fuse_q_rope, self._hip_q_rope_freqs = _hip.compute_q_b(
                    self,
                    q_lora,
                    q_for_wqb,
                    positions,
                    q_out,
                    unified,
                    use_cp,
                    forward_batch,
                )
            else:
                fuse_q_rope = (
                    self.attn_proj is not None
                    and self.attn_proj.kv_store_q_rope
                    and q_out is None
                    and not self.q_head_norm
                    and not self.use_mega_attention
                    and not unified
                    and not use_cp
                    and not in_replay_tail_graph()
                )
                q, q_idx = self._compute_q_b_with_idx(
                    q_for_wqb,
                    positions,
                    q_out,
                    defer_rope=fuse_q_rope,
                    row_plan=row_plan,
                    merged_pair=merged_wqb_pair,
                    born_fp8=born_fp8,
                )
                if q_idx is not None:
                    q_lora = q_idx
                    if start_sources is not None:
                        start_sources(q_lora=q_lora)
            if unified:
                # unified_kv prefill: keep bf16 kv; the backend writes
                # the ring AFTER attention (2-source path).
                kv = self._compute_kv_bf16(x_linear, positions, qkv_a=qkv_a)
                if use_cp:
                    # 2-source attention reads the whole logical chunk.
                    kv = cp_materialize_global_token_order(
                        kv.contiguous(),
                        forward_batch,
                        torch.cuda.current_stream(),
                    )
            elif use_cp and not self.is_dsv41:
                kv = self._compute_kv_bf16(x_linear, positions, qkv_a=qkv_a)
                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                attn_backend.store_cache(
                    layer_id=self.layer_id,
                    swa_k=kv,
                    forward_batch=forward_batch,
                )
            elif use_cp:
                if defer_cp_attention:
                    # Prefill graph capture: from the gather on, the span through
                    # the attention core is one eager break (cp_attention).
                    return q, prefill_graph.CpAttentionInputs(
                        x,
                        q_lora,
                        self._cp_local_kv(x_linear, qkv_a).contiguous(),
                        positions,
                    )
                # every rank writes the whole chunk's window KV with the fused fp32 store
                kv = (
                    finish_cp_kv()
                    if finish_cp_kv is not None
                    else cp_materialize_global_token_order(
                        self._cp_local_kv(x_linear, qkv_a).contiguous(),
                        forward_batch,
                        torch.cuda.current_stream(),
                    )
                )
                tail = attn_backend.forward_metadata.late_layer_tail
                global_positions = (
                    tail.pos_global
                    if tail is not None
                    else forward_batch.positions[: kv.shape[0]]
                )
                get_token_to_kv_pool().set_swa_key_buffer_radix_fused_norm_rope(
                    layer_id=self.layer_id,
                    swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
                    kv=kv,
                    kv_weight=self.kv_norm.weight.data,
                    eps=self.eps,
                    freqs_cis=self.freqs_cis,
                    positions=global_positions,
                )
                kv = None
            elif in_replay_tail_graph() and not _is_hip:
                # HIP's store target in the tail layers is the backend's pinned tail
                # buffer (prepare_decoder_tail_store), so its fused store stays captured.
                assert not fuse_q_rope
                bcg_tail_kv_store(self, x_linear, positions, qkv_a)
                kv = None
            else:
                self._compute_kv_to_cache(
                    x_linear,
                    positions,
                    forward_batch,
                    attn_backend,
                    qkv_a=qkv_a,
                    q_rope=q if fuse_q_rope else None,
                )
                kv = None

        if sources_stream is not None:
            # Attention is the first reader of anything the sources wrote.
            torch.cuda.current_stream().wait_stream(sources_stream)
            return q, kv

        del qkv_a

        if self.compress_ratio in (1, 2) and (
            self.compressor is not None or self.indexer is not None
        ):
            if _low_ratio_sources_break(attn_backend, forward_batch):
                bcg_deepseek_v4_low_ratio_sources(self, x, q_lora, positions)
            else:
                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=q_lora,
                    positions=positions,
                    forward_batch=forward_batch,
                    cp_projected=(
                        finish_cp_projected()
                        if finish_cp_projected is not None
                        else None
                    ),
                    row_slice=None if row_plan is None else row_plan.row_slice,
                )
        else:
            use_npu_cp_full_metadata = use_cp and _is_npu
            if self.indexer is not None:
                if use_npu_cp_full_metadata:
                    with attn_backend.use_dsv4_cp_full_metadata(forward_batch):
                        attn_backend.forward_indexer_compressor(
                            x,
                            forward_batch,
                            self.indexer.layer_id,
                            self.indexer.compressor,
                        )
                    self.indexer(
                        x=x,
                        q_lora=q_lora,
                        forward_batch=forward_batch,
                        attn_backend=attn_backend,
                        skip_compressor=True,
                    )
                else:
                    self.indexer(
                        x=x,
                        q_lora=q_lora,
                        forward_batch=forward_batch,
                        attn_backend=attn_backend,
                        q_lora_quant=q_lora_quant,
                    )
            if self.compressor is not None:
                if use_npu_cp_full_metadata:
                    with attn_backend.use_dsv4_cp_full_metadata(forward_batch):
                        attn_backend.forward_core_compressor(
                            x,
                            forward_batch,
                            self.layer_id,
                            self.compressor,
                        )
                else:
                    attn_backend.forward_core_compressor(
                        x,
                        forward_batch,
                        self.layer_id,
                        self.compressor,
                    )

        return q, kv

    def _forward_real_rows(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        real_num_tokens: int,
        defer_all_reduce: bool,
    ) -> Union[torch.Tensor, mhc.AttnOutput]:
        # x_quant is laid out for every row (MXFP8 scales are swizzled), so the
        # real rows are quantized again inside attention.
        with real_rows_scope(forward_batch, real_num_tokens):
            out = self.forward(
                x[:real_num_tokens],
                positions[:real_num_tokens],
                forward_batch,
                defer_all_reduce=defer_all_reduce,
            )
        if isinstance(out, mhc.AttnOutput):
            return mhc.AttnOutput(pad_with_zero_rows(out.partial, x.shape[0]))
        return pad_with_zero_rows(out, x.shape[0])

    def _maybe_q8kv8_born_fp8_q_buffer(
        self,
        *,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        unified: bool,
        enable_multi_stream: bool,
        low_ratio_multi_stream: bool,
        cp_capture: bool,
    ) -> Optional[Tuple[int, torch.Tensor, slice]]:
        """When ``SGLANG_OPT_DSV41_Q8KV8_BORN_FP8_Q`` is enabled and this forward
        will consume FP8 Q exclusively via SM90 Q8KV8 sparse prefill, return
        ``(padded_heads, q_fp8_buf, tp_slice)`` backed by ``_q8kv8_qpad_buf``.

        Returns ``None`` on every path that may read BF16 Q (SWA tail replay,
        short/non-Q8KV8 chunks, decode/verify, CUDA graph capture, etc.).
        """
        if not (
            envs.SGLANG_OPT_DSV41_Q8KV8_BORN_FP8_Q.get()
            and _is_cuda
            and self.is_dsv41
            and not self.q_head_norm
            and not self.use_mega_attention
            and not self.use_fused_qk_norm_rope
            and not unified
            and not enable_multi_stream
            and not low_ratio_multi_stream
            and not cp_capture
            and not is_in_breakable_cuda_graph()
            and not in_replay_tail_graph()
            and self.head_dim == 512
            and self.qk_rope_head_dim == 64
            and self.n_local_heads % 8 == 0
            and 0 < self.n_local_heads <= 128
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.shape[0] > 0
            and self.freqs_cis.dtype == torch.complex64
            and self.freqs_cis.is_contiguous()
            and self.freqs_cis.shape[1] == 32
            and positions.shape == (x.shape[0],)
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and not torch.cuda.is_current_stream_capturing()
            and isinstance(attn_backend, DeepseekV4AttnBackend)
            and attn_backend.will_use_q8kv8_sparse_prefill(
                forward_batch, num_qo_tokens=x.shape[0]
            )
        ):
            return None
        from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import (
            q8kv8_padded_num_heads,
        )

        padded_heads = q8kv8_padded_num_heads(self.n_local_heads)
        kernel_num_heads = self._kernel_num_heads(x.shape[0])
        if kernel_num_heads != padded_heads or (
            self.n_local_heads != padded_heads and self.attn_tp_size == 1
        ):
            return None
        q_fp8 = attn_backend._get_q8kv8_qpad_buf(
            x.shape[0], padded_heads, self.head_dim, x.device
        )
        tp_slice = (
            slice(None)
            if self.n_local_heads == padded_heads
            else slice(0, self.n_local_heads)
        )
        return padded_heads, q_fp8, tp_slice

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        x_quant: Optional[torch.Tensor] = None,
        defer_all_reduce: bool = False,
    ) -> Union[torch.Tensor, mhc.AttnOutput]:
        if not get_attn_tp_context().input_scattered and x.shape[0] == 0:
            return x
        if forward_batch.forward_mode.is_idle():
            return torch.zeros_like(x)

        attn_backend = get_attn_backend()
        if TYPE_CHECKING:
            assert isinstance(
                attn_backend,
                (DeepseekV4AttnBackend, DeepseekV4HipRadixBackend),
            )
        metadata = attn_backend.forward_metadata
        if (
            isinstance(metadata, DSV4Metadata)
            and metadata.real_num_tokens is not None
            and x.shape[0] > metadata.real_num_tokens
        ):
            return self._forward_real_rows(
                x,
                positions,
                forward_batch,
                real_num_tokens=metadata.real_num_tokens,
                defer_all_reduce=defer_all_reduce,
            )
        cp_capture = prefill_graph.is_capturing()

        enable_multi_stream = (
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and self.alt_streams is not None
            and get_is_capture_mode()
            and (
                is_in_breakable_cuda_graph()
                or x.shape[0] <= self._multi_stream_bs_limit
            )
            and not is_cp_active(forward_batch)
            and not (_is_hip and self.compressor is None)
            and self.compress_ratio not in (1, 2)
        ) or (
            _is_npu
            and envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            and self.alt_streams is not None
            and x.shape[0] <= self._multi_stream_bs_limit
            and not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
            # V4.1 runs the compressor + indexer as one ordered call, which the
            # NPU multi-stream split does not model.
            and not self.is_dsv41
        )

        low_ratio_multi_stream = (
            ((_is_cuda and get_platform().is_blackwell) or _is_gfx95_supported)
            and self.compress_ratio in (1, 2)
            and self.alt_streams is not None
            and (
                forward_batch.forward_mode.is_decode()
                or (
                    forward_batch.forward_mode.is_target_verify()
                    # Other MXFP8 backends may share mutable GEMM workspace.
                    and (
                        _is_gfx95_supported
                        or getattr(self.wq_b.quant_method, "mxfp8_dense_backend", None)
                        == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
                    )
                )
            )
        )
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_fp8,
            is_unified_kv_triton,
        )

        unified = is_unified_kv_triton()
        unified_fp8_verify = (
            unified
            and is_unified_kv_fp8()
            and forward_batch.forward_mode.is_target_verify()
        )
        # The v4 nm asm reader takes Q in the pool's own packed form, so fp8
        # decode wants a contiguous fp8 buffer of exactly the local heads --
        # q_padded below is a FlashMLA layout and buys nothing here. Verify runs
        # that same reader over the ring, so it takes the same Q.
        unified_fp8_decode = (
            unified
            and is_unified_kv_fp8()
            and (forward_batch.forward_mode.is_decode_or_idle() or unified_fp8_verify)
        )
        # The 2-source prefill kernel wants the same packed Q plus this chunk's
        # K in the pool's layout. Verify is not prefill here even though it takes
        # the same branch below -- it reads rows the ring already holds, so it
        # goes with decode above. Multi-stream picks a different prepare that has
        # no unified arm at all, so it keeps the bf16 buffers it always had.
        unified_fp8_prefill = (
            unified
            and is_unified_kv_fp8()
            and not enable_multi_stream
            and not forward_batch.forward_mode.is_decode_or_idle()
            and not forward_batch.forward_mode.is_target_verify()
        )
        if unified_fp8_verify and not envs.SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY.get():
            # The packed pair is produced by the fused norm+RoPE store; with that
            # off the unfused arm hands the backend bf16 kv and the ring scatter
            # dies on a dtype assert that says nothing about MTP.
            raise NotImplementedError(
                "fp8 two-pool unified_kv needs the fused verify store for "
                "speculative decoding: set "
                "SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY=1, or run with "
                "SGLANG_DSV4_UNIFIED_KV_FP8=0."
            )

        if cp_capture and (
            unified
            or enable_multi_stream
            or low_ratio_multi_stream
            or self.use_mega_attention
        ):
            raise RuntimeError("prefill graph: unsupported CP attention path")
        tp_slice, q_padded, q_out, q_rope = slice(None), None, None, None
        k_nope, k_rope = None, None
        row_plan = None
        born_fp8 = False
        if self.use_mega_attention:
            kernel_num_heads = 64 if self.n_local_heads <= 64 else 128
        elif (
            self.is_dsv41
            and not self.q_head_norm
            and get_token_to_kv_pool().uniform_fp8
            and self.n_local_heads in (8, 16, 32, 64, 128)
        ):
            kernel_num_heads = self.n_local_heads
            q_out = torch.empty(
                (x.shape[0], self.n_local_heads, self.head_dim),
                dtype=torch.float8_e4m3fn,
                device=x.device,
            )
        elif unified_fp8_decode or unified_fp8_prefill:
            # width and dtype come off the pools themselves; the kernel reads Q
            # with the kv row stride, so the two must not drift
            kv_pool = get_token_to_kv_pool()
            nope_pool = kv_pool.get_unified_kv(self.layer_id)
            rope_pool = kv_pool.get_unified_kv_rope(self.layer_id)
            q_out = nope_pool.new_empty(
                (x.shape[0], self.n_local_heads, nope_pool.shape[-1])
            )
            q_rope = rope_pool.new_empty(
                (x.shape[0], self.n_local_heads, rope_pool.shape[-1])
            )
            if unified_fp8_prefill or unified_fp8_verify:
                k_nope = nope_pool.new_empty((x.shape[0], nope_pool.shape[-1]))
                k_rope = rope_pool.new_empty((x.shape[0], rope_pool.shape[-1]))
            kernel_num_heads = self.n_local_heads
        elif (
            self.head_a2a
            and not unified
            and not enable_multi_stream
            and not is_in_breakable_cuda_graph()
            and (
                row_plan := head_a2a.plan_head_a2a(
                    layer=self, num_rows=x.shape[0], forward_batch=forward_batch
                )
            )
            is not None
        ):
            # Attention takes every head of a row slice (attend_rows), not this
            # rank's heads padded to the kernel's.
            kernel_num_heads = self.n_local_heads
            q_a2a = head_a2a.new_q_buffer(layer=self, x=x, plan=row_plan)
            q_out = q_a2a if row_plan.row_q else q_a2a[: x.shape[0]]
        elif (
            born_fp8_q := self._maybe_q8kv8_born_fp8_q_buffer(
                x=x,
                positions=positions,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                unified=unified,
                enable_multi_stream=enable_multi_stream,
                low_ratio_multi_stream=low_ratio_multi_stream,
                cp_capture=cp_capture,
            )
        ) is not None:
            kernel_num_heads, q_padded, tp_slice = born_fp8_q
            q_out = q_padded
            born_fp8 = True
        else:
            kernel_num_heads = (
                self.n_local_heads
                if _is_hip and not unified and _hip.skip_head_pad(self)
                else self._kernel_num_heads(x.shape[0])
            )
            if kernel_num_heads != self.n_local_heads:
                # Backends without an exact-head specialization retain the existing
                # padded shape. attn_sink is sliced to this rank and padded to match.
                if self.is_dsv41:
                    # V4.1 kernels read all padded heads, so the padding must be zero.
                    q_padded = self._zero_padded_q(x, kernel_num_heads, attn_backend)
                elif _is_gfx942_supported:
                    # Uninitialized padded TP heads inject NaN into attention on gfx942
                    # (fnuz), so zero-init there; other archs tolerate new_empty and skip
                    # the per-forward memset.
                    q_padded = x.new_zeros(x.shape[0], kernel_num_heads, self.head_dim)
                else:
                    q_padded = x.new_empty(x.shape[0], kernel_num_heads, self.head_dim)
                tp_slice = slice(0, self.n_local_heads)
                q_out = q_padded[:, tp_slice, :]
        attn_sink = self._local_attn_sink(kernel_num_heads)

        q_rope_freqs = None
        if enable_multi_stream:
            # Multi-stream path always fuses cache write into the K kernel,
            # so the bf16 KV intermediate is gone.
            if _is_hip:
                q = self._forward_prepare_multi_stream_hip(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            elif _is_npu:
                q = self._forward_prepare_multi_stream_npu(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            else:
                q = self._forward_prepare_multi_stream(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            kv = None
        elif low_ratio_multi_stream:
            q = self._forward_prepare_low_ratio_multi_stream(
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out,
                x_quant=x_quant,
            )
            kv = None
        else:
            self._hip_q_rope_freqs = None
            q, kv = self._forward_prepare(
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out,
                x_quant=x_quant,
                q_rope_out=q_rope,
                k_nope_out=k_nope,
                k_rope_out=k_rope,
                defer_cp_attention=cp_capture,
                row_plan=row_plan,
                **({"born_fp8": True} if born_fp8 else {}),
            )
            # set by _forward_prepare when q comes back unroped for the attention to rope
            q_rope_freqs, self._hip_q_rope_freqs = self._hip_q_rope_freqs, None

        if unified_fp8_prefill and is_cp_active(forward_batch):
            # kv is the packed noPE half the fused prefill store left on the kv slot.
            kv, k_rope = _materialize_cp_unified_fp8_kv(
                kv, k_rope, forward_batch, torch.cuda.current_stream()
            )

        if self.use_mega_attention:
            o = self._forward_mega(
                q, kernel_num_heads, attn_sink, forward_batch, attn_backend
            )
            return self._project_wo_b(o, defer_all_reduce)

        # save_kv_cache = kv is not None selects who writes the ring. When kv is
        # None the store was already fused into _forward_prepare* (decode) or
        # done inline, so the backend skips its own store_cache; pass `q` as a
        # sentinel for the `k is v` assert (attention won't read it once
        # save_kv_cache=False). When kv is not None (target-verify, or DSA-CP),
        # _forward_prepare* deliberately left the store off and the backend does
        # its normal causally-indexed store from attn_k = kv.
        attn_k = kv if kv is not None else q

        # HIP: the attention kernel may apply the inverse RoPE itself; the else-branch below keeps it
        inv_rope = (
            _hip.attention_inv_rope(
                self,
                positions,
                forward_batch,
                unified,
                wo_a_applies_inv_rope=self.wo_a_fp8
                and _wo_a_fp8_mxscale_fused_invrope is not None,
            )
            if _is_hip
            else None
        )
        wo_a_quant_freqs = None
        if unified:
            # only the HIP radix backend takes these; passing them always would
            # leave non-ROCm depending on the **_ in its forward() to drop them, and
            # no test on that side would notice if the **_ went away
            rope_kwargs = {}
            if q_rope is not None:
                rope_kwargs["q_rope"] = q_rope
            if k_rope is not None:
                rope_kwargs["k_rope"] = k_rope
            if inv_rope is not None:
                rope_kwargs["inv_rope"] = inv_rope
            wo_a_quant_freqs = self._wo_a_quant_freqs(forward_batch, q_rope)
            if wo_a_quant_freqs is not None:
                rope_kwargs["wo_a_quant_freqs"] = wo_a_quant_freqs
            o = attn_backend.forward(
                q=q_out if q_out is not None else q,
                k=attn_k,
                v=attn_k,
                layer=self.attn_mqa,
                forward_batch=forward_batch,
                compress_ratio=self.compress_ratio,
                attn_sink=attn_sink[: self.n_local_heads],
                save_kv_cache=kv is not None,
                **rope_kwargs,
            )
        else:
            attn_q = q_padded if q_padded is not None else q
            save_kv_cache = False
            if cp_capture:
                if not isinstance(kv, prefill_graph.CpAttentionInputs):
                    raise RuntimeError("prefill graph: unsupported CP attention path")
                o = attn_q.new_empty(
                    (*attn_q.shape[:-1], self.attn_mqa.v_head_dim), dtype=x.dtype
                )
                prefill_graph.cp_attention(self, *kv, attn_q, attn_sink, o)
            elif (
                forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph()
            ):
                assert q_rope_freqs is None, "the breakable-graph op takes a roped q"
                o = attn_q.new_empty(
                    (*attn_q.shape[:-1], self.attn_mqa.v_head_dim),
                    # TRT-LLM returns BF16 even with FP8 queries.
                    dtype=x.dtype,
                )
                # NPU backends refresh capacity-sized metadata before each
                # replay, so the attention can stay inside the captured
                # segment.  Every other platform keeps ending the segment.
                attention_with_output = (
                    deepseek_v4_attention_with_output
                    if _is_npu
                    and attn_backend.use_captured_forward_metadata_for_breakable_cuda_graph
                    else bcg_deepseek_v4_attention_with_output
                )
                attention_with_output(
                    attn_q,
                    attn_k,
                    o,
                    self.attn_mqa.layer_id,
                    self.compress_ratio,
                    attn_sink,
                    save_kv_cache,
                )
            elif row_plan is not None:
                o = head_a2a.attend_rows(
                    layer=self,
                    q=q_a2a,
                    plan=row_plan,
                    attn_backend=attn_backend,
                    forward_batch=forward_batch,
                )
            else:
                o = attn_backend.forward(
                    q=attn_q,
                    k=attn_k,
                    v=attn_k,
                    layer=self.attn_mqa,
                    forward_batch=forward_batch,
                    compress_ratio=self.compress_ratio,
                    attn_sink=attn_sink,
                    save_kv_cache=save_kv_cache,
                    # HIP only, for the same reason as rope_kwargs above
                    **({} if inv_rope is None else {"inv_rope": inv_rope}),
                    **({} if q_rope_freqs is None else {"q_rope_freqs": q_rope_freqs}),
                )
            o = o[:, tp_slice, :]
        o = self._project_wo_a(
            o,
            positions=positions,
            forward_batch=forward_batch,
            inv_rope=inv_rope,
            wo_a_quant_freqs=wo_a_quant_freqs,
        )
        return self._project_wo_b(o, defer_all_reduce)

    def _project_wo_a(self, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs):
        if wo_a_quant_freqs is not None:
            # the decode already returned the wo_a mxfp8 (codes, scales)
            G = self.n_local_groups
            o = _wo_a_fp8_mxscale_prequant(
                *o,
                self.wo_a.weight.view(G, self.o_lora_rank, -1),
                self.wo_a.weight_scale_inv.data,
            )
        elif (
            self.wo_a_fp8
            and _wo_a_fp8_mxscale_fused_invrope is not None
            and not _is_npu
        ):
            # ROCm gfx950 fused path: inverse-RoPE + per-token-group mxfp8 quant
            # in one aiter kernel on the pre-view [T,H,Dh] output, then the a8w8
            # mxscale absorb GEMM. Replaces the standalone inverse RoPE, the
            # [T,G,D] view, and the quant inside the two-kernel fp8 path below.
            G = self.n_local_groups
            cos_c, sin_c = _freqs_cis_to_cos_sin(self.freqs_cis, o.dtype, o.device)
            o = _wo_a_fp8_mxscale_fused_invrope(
                o,
                positions,
                cos_c,
                sin_c,
                G,
                self.wo_a.weight.view(G, self.o_lora_rank, -1),
                self.wo_a.weight_scale_inv.data,
            )
        elif self.wo_a_fp8_block32:
            from sglang.srt.layers.attention.dsv4.wo_a_fp8_block32 import (
                wo_a_emit_block32_ue8m0,
            )

            with wo_a_emit_block32_ue8m0(self._can_emit_wo_a_block32_ue8m0()):
                o = dsv41_attn_proj.wo_a_fp8_block32(
                    self.attn_proj,
                    o=o,
                    freqs_cis=self.freqs_cis,
                    positions=positions,
                    forward_mode=forward_batch.forward_mode,
                    weight=self.wo_a.weight,
                    weight_scale=self.wo_a.weight_scale_inv,
                    num_groups=self.n_local_groups,
                )
        else:
            fuse_mxfp8_quant = (
                self.use_flashinfer_mxfp8_wo_b and not get_forward().sp_active
            )
            fuse_rope_wo_a = (
                self.use_fused_wo_a and 0 < o.shape[0] <= _FUSED_WO_A_MAX_TOKENS
            )

            fuse_rope_quant = (
                self.use_fused_rope_quant
                and not is_in_breakable_cuda_graph()
                and inv_rope is None
                and o.shape[-1] == 512
                and o.dtype == torch.bfloat16
            )

            if _is_npu:
                cos4, sin4 = self._get_npu_rope_position_cache(
                    forward_batch, positions, o.dtype, inverse=True
                )
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    o,
                    None,
                    cos4,
                    sin4,
                    qk_nope_dim=self.qk_nope_head_dim,
                )
            elif self.attn_proj is not None:
                # V4.1 reference rounding of the bf16 wo_a input.
                o = dsv41_attn_proj.wo_a_bf16_input(
                    o=o,
                    freqs_cis=self.freqs_cis,
                    positions=positions,
                    forward_mode=forward_batch.forward_mode,
                    num_groups=self.n_local_groups,
                )
            elif inv_rope is None and not fuse_rope_wo_a and not fuse_rope_quant:
                # The fused path folds this in; it must not run twice.
                fused_rope_inplace(
                    o[..., -self.qk_rope_head_dim :],
                    None,
                    self.freqs_cis,
                    positions=positions,
                    inverse=True,
                )

            o = o.view(o.shape[0], self.n_local_groups, -1)

            if fuse_rope_wo_a:
                wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
                out = fused_rope_wo_a_bf16(
                    o,
                    wo_a,
                    torch.view_as_real(self.freqs_cis).flatten(1),
                    positions,
                    out_mxfp8=fuse_mxfp8_quant,
                )
                o = Mxfp8SwizzledInput(*out) if fuse_mxfp8_quant else out[0]
            elif self.use_npu_arch35_mxfp8_wo_a:
                o, o_scale = npu_quant_ops.dynamic_mx_quant(
                    o, dst_type=torch.float8_e4m3fn
                )
                o = npu_matmul_ops.transpose_quant_batchmatmul(
                    o,
                    self.wo_a.weight,
                    dtype=torch.bfloat16,
                    bias=None,
                    group_sizes=(0, 0, 32),
                    x1_scale=o_scale.view(torch.float8_e8m0fnu),
                    x2_scale=self.wo_a.weight_scale_inv.view(torch.float8_e8m0fnu),
                    perm_x1=(1, 0, 2),
                    perm_x2=(0, 1, 2),
                    perm_y=(1, 0, 2),
                )
            elif self.wo_a_fp8 and _wo_a_fp8_mxscale is not None:
                # ROCm gfx950/gfx1250: same fp8 absorb GEMM as the DeepGEMM path below,
                # but through aiter's e8m0 block-scale batched GEMM. The
                # activation is quantized per token-group inside the helper.
                T, G, D = o.shape
                o = _wo_a_fp8_mxscale(
                    o,
                    self.wo_a.weight.view(G, self.o_lora_rank, D),
                    self.wo_a.weight_scale_inv.data,
                )
            elif self.wo_a_fp8:
                T, G, D = o.shape
                R = self.o_lora_rank
                if _FP8_WO_A_UE8M0:
                    # Blackwell (including SM120): UE8M0 scales via the dedicated
                    # JIT kernel.
                    if fuse_rope_quant:
                        o_fp8, o_s = (
                            sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
                                o, self.freqs_cis, positions
                            )
                        )
                    else:
                        o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
                    recipe = (1, 1, 128)
                else:
                    # sm90 (Hopper): fp32 scales.
                    o_fp8, o_s = sglang_per_token_group_quant_fp8(
                        o.reshape(T * G, D).contiguous(),
                        group_size=128,
                        scale_ue8m0=False,
                    )
                    o_fp8 = o_fp8.view(T, G, D)
                    o_s = o_s.view(T, G, -1)
                    recipe = (1, 128, 128)
                o = _fp8_wo_a_einsum(
                    o_fp8,
                    o_s,
                    self.wo_a.weight.view(G, R, D),
                    self.wo_a.weight_scale_inv.data,
                    recipe=recipe,
                )
            else:
                wo_a_weight = getattr(self.wo_a, "weight", None)
                if wo_a_weight is not None:
                    if (
                        _NPU_BF16_WO_A_GEMM
                        and forward_batch.forward_mode.is_decode()
                        and self.n_local_groups == 1
                        and o.dtype == wo_a_weight.dtype == torch.bfloat16
                        and wo_a_weight.is_contiguous()
                    ):
                        # One local group needs no grouped contraction; linear
                        # avoids materializing a transpose of the BF16 weight.
                        o = F.linear(o, wo_a_weight)
                    else:
                        wo_a = wo_a_weight.view(
                            self.n_local_groups, self.o_lora_rank, -1
                        )
                        o = _apply_wo_a_bf16_matmul(
                            o,
                            wo_a,
                            is_decode=forward_batch.forward_mode.is_decode(),
                            is_target_verify=forward_batch.forward_mode.is_target_verify(),
                            is_prefill=forward_batch.forward_mode.is_extend_without_speculative(),
                            fast_path=self.is_dsv41,
                            fuse_mxfp8_quant=fuse_mxfp8_quant,
                            fp8_grid=_is_hip and _hip.wo_a_emits_fp8_grid(self),
                            emit_fp8=_is_hip
                            and _hip.wo_b_emits_mxfp8(self, o.shape[0]),
                        )
                else:
                    o = _apply_gguf_grouped_wo_a(
                        o,
                        self.wo_a.qweight,
                        self.wo_a.qweight_type.weight_type,
                        self.o_lora_rank,
                    )

        return o

    def _project_wo_b(self, o, defer_all_reduce: bool = False):
        from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

        defer_all_reduce = defer_all_reduce and (
            self.attn_tp_size > 1
            and (
                _is_cuda
                or (
                    self.attn_tp_size == get_parallel().tp_size
                    and self.wo_b.reduce_results
                    and not self.wo_b.use_decode_attn_tp
                )
            )
            and not should_skip_mlp_all_reduce()
        )
        if _is_gfx95_supported and not defer_all_reduce:
            fused_o = _hip.fused_wo_b(self, o)
            if fused_o is not None:
                return fused_o
        o, _ = self.wo_b(
            o.flatten(1) if isinstance(o, torch.Tensor) else o,
            skip_all_reduce=defer_all_reduce,
        )
        if defer_all_reduce:
            return mhc.AttnOutput(o)
        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:
            o = attn_tp_all_reduce(o)
        return o

    # ---- TBO op decomposition (prefill two-batch-overlap) ----
    def op_attn(self, state):
        """Run the attention forward as a single TBO op.

        Consumes the post-input-norm hidden states produced by
        ``DeepseekV4DecoderLayer.op_mhc_prepare_attn`` and stores the attention
        output for ``op_mhc_post_attn_pre_mlp``.
        """
        state.hidden_states_after_attn = self.forward(
            x=state.pop("hidden_states_after_input_norm"),
            positions=state.positions,
            forward_batch=state.forward_batch,
            x_quant=state.pop("attn_x_quant"),
            defer_all_reduce=_is_cuda,
        )


class DeepseekV4DecoderLayerBase(nn.Module):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        moe_quant_config_override: Optional[QuantizationConfig] = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        compress_ratio_override: Optional[int] = None,
        engram_layout: Optional[EngramLayout] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
        moe_routed_quant_stream: Optional[torch.cuda.Stream] = None,
        *,
        boundary_pre_from_prev: Optional[bool] = None,
        boundary_mhc_fusions: bool = True,
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.hc_stats_stream = hc_stats_stream
        self.config = config
        self.boundary_reduction = current_moe_backends().boundary_reduction
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.is_nextn = bool(is_nextn)
        self.boundary_pre_from_prev = (
            config.hc_pre_from_prev_sublayer and not is_nextn
            if boundary_pre_from_prev is None
            else boundary_pre_from_prev
        )
        self.boundary_mhc_fusions = boundary_mhc_fusions
        self.self_attn = self._build_self_attn(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )
        moe_alt_stream = (
            alt_streams[0]
            if (
                alt_streams is not None
                and (
                    _is_cuda
                    or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                )
            )
            else None
        )
        self.mlp = deepseek_v2.DeepseekV2MoE(
            config=config,
            quant_config=moe_quant_config_override or quant_config,
            prefix=add_prefix("mlp", prefix),
            layer_id=self.layer_id,
            alt_stream=moe_alt_stream,
            routed_quant_stream=moe_routed_quant_stream,
            is_nextn=is_nextn,
            is_deepseek_v4=True,
            vl_correction_bias=config.model_type == "deepseek_v41"
            and config.vision_n_layers > 0
            and not getattr(config, "language_model_only", False),
        )

        if _use_aiter:
            # V4.1 runs its FP4 routed experts on MXFP8 activations
            self.mlp.experts.fp8_activations = config.model_type == "deepseek_v41"

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        (
            self.hc_attn_fn,
            self.hc_ffn_fn,
            self.hc_attn_base,
            self.hc_ffn_base,
            self.hc_attn_scale,
            self.hc_ffn_scale,
        ) = make_hc_mixing_params(hc_mult, config.hidden_size)
        self.rms_norm_eps = config.rms_norm_eps
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        self.use_fused_mhc_post_pre = (
            is_cross_layer_mhc_fusion_enabled() or _is_fused_mhc_post_pre_enabled_xpu()
        )
        # The fused post+pre boundary bakes in the same-sublayer pre-mix.
        self.hc_pre_from_prev_sublayer = config.hc_pre_from_prev_sublayer
        if self.hc_pre_from_prev_sublayer:
            self.use_fused_mhc_post_pre = False
        if _is_hip:
            _hip.init_decoder_layer(self, quant_config)
        self.hc_cfg = mhc.HcConfig(
            mult=hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            eps=config.hc_eps,
            rms_eps=config.rms_norm_eps,
            hidden=config.hidden_size,
            pre_from_prev=self.hc_pre_from_prev_sublayer,
            cp_prefill=self.dsa_enable_prefill_cp,
            sm90=(
                mhc.sm90_hc_rows(torch.cuda.get_device_name())
                if dsv41_sm90_on("mhc") and self.hc_pre_from_prev_sublayer
                else None
            ),
        )
        self.attn_hc: Optional[mhc.HcSubLayer] = None
        self.ffn_hc: Optional[mhc.HcSubLayer] = None
        self._hc_attn_tf32_parts = self._hc_ffn_tf32_parts = None
        self._hc_attn_bf16_parts = self._hc_ffn_bf16_parts = None
        self._init_hyper_connections()
        self.engram = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = Engram(
                config,
                layer_id,
                engram_layout,
                quant_config=quant_config,
                prefix=add_prefix("engram", prefix),
                image_token_id=_engram_image_token_id(config),
            )
        self._input_layernorm_weight_bf16 = None
        self._post_attention_layernorm_weight_bf16 = None

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> MQALayer:
        return MQALayer(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )

    def _init_hyper_connections(self) -> None:
        """(Re)bind the two hyper-connections to the current mixing weights."""
        if not self.hc_pre_from_prev_sublayer:
            return
        self.attn_hc = mhc.HcSubLayer(
            self.hc_cfg,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.input_layernorm,
            self._hc_attn_tf32_parts,
            self._hc_attn_bf16_parts,
        )
        self.ffn_hc = mhc.HcSubLayer(
            self.hc_cfg,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.post_attention_layernorm,
            self._hc_ffn_tf32_parts,
            self._hc_ffn_bf16_parts,
        )

    def refresh_mhc_norm_weight_cache(self):
        # Cache bf16 norm weights so the fused path does not allocate/cast per forward.
        self._input_layernorm_weight_bf16 = (
            self.input_layernorm.weight.data.bfloat16().contiguous()
        )
        self._post_attention_layernorm_weight_bf16 = (
            self.post_attention_layernorm.weight.data.bfloat16().contiguous()
        )

        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        # The original FP32 parameters stay intact for small rows and invariant mode.
        self._hc_attn_tf32_parts = self._hc_ffn_tf32_parts = None
        self._hc_attn_bf16_parts = self._hc_ffn_bf16_parts = None
        if (
            self.hc_pre_from_prev_sublayer
            and (
                get_platform().is_sm100
                or get_platform().is_sm90
                or get_platform().is_sm120
            )
            and self.hc_attn_fn.shape == (24, 20480)
            # The SM90 switch path reads the fp32 weights only.
            and self.hc_cfg.sm90 is None
            and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
            and getattr(self.config, "model_type", None) == "deepseek_v41"
            and not is_batch_invariant_mode_enabled()
        ):
            from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

            if get_platform().is_sm90 or get_platform().is_sm120:
                # Hopper's compensated projection does not require DeepGEMM.
                # SM120 takes the same pure-Triton route: the tf32 branch below
                # is less accurate on this card, and it builds parts at every
                # row count.
                self._hc_attn_bf16_parts = split_bf16_hc_weight(self.hc_attn_fn.data)
                self._hc_ffn_bf16_parts = split_bf16_hc_weight(self.hc_ffn_fn.data)
            else:
                from sglang.kernels.ops.layernorm.mhc import split_tf32_hc_weight
                from sglang.srt.layers.deep_gemm_wrapper.configurer import (
                    ENABLE_JIT_DEEPGEMM,
                )

                if ENABLE_JIT_DEEPGEMM:
                    import deep_gemm

                    if callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
                        self._hc_attn_tf32_parts = split_tf32_hc_weight(
                            self.hc_attn_fn.data
                        )
                        self._hc_ffn_tf32_parts = split_tf32_hc_weight(
                            self.hc_ffn_fn.data
                        )
                        self._hc_attn_bf16_parts = split_bf16_hc_weight(
                            self.hc_attn_fn.data
                        )
                        self._hc_ffn_bf16_parts = split_bf16_hc_weight(
                            self.hc_ffn_fn.data
                        )
        if self.hc_pre_from_prev_sublayer:
            self._init_hyper_connections()
        # The fuse gates and boundaries snapshot load-time facts; weight updates
        # re-run this, so drop them and re-resolve on the next forward.
        self.__dict__.pop("_can_fuse_attn_mhc", None)
        self.__dict__.pop("_can_fuse_ffn_mhc", None)

    def _input_norm(
        self,
        hidden_states: torch.Tensor,
        allow_aiter_quant: bool = True,
        coefficients=None,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """input_layernorm(hidden_states) as (the bf16 norm attention reads, the pre-quantized
        operand of its dense projections or None); coefficients is a ROCm boundary's pending
        reduce + sinkhorn."""
        if _is_hip:
            return _hip.input_norm(
                self,
                hidden_states,
                allow_aiter_quant,
                coefficients,
                _fused_rmsnorm_fp8_quant,
            )
        return self.input_layernorm(hidden_states), None

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm: Optional[nn.Module] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        """If *norm* is given and the TileLang path is active, the returned
        hidden_states are already post-norm (the norm is fused into the kernel)."""

        @compile_in_capture_mode
        def hc_pre_torch_impl(x, hc_fn):
            x_flat = x.flatten(1).float()
            rsqrt = torch.rsqrt(
                x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps
            )
            mixes = (F.linear(x_flat, hc_fn) * rsqrt).unsqueeze(1)
            return x_flat, mixes

        shape, dtype = x.size(), x.dtype

        if _is_npu:
            return get_mhc_ops().npu_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                hc_mult=self.hc_mult,
                hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                rms_norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                forward_batch=forward_batch,
            )

        if x.shape[0] == 0:
            y = torch.empty((0, shape[-1]), dtype=dtype, device=x.device)
            post = torch.empty((0, self.hc_mult), dtype=torch.float32, device=x.device)
            comb = torch.empty(
                (0, self.hc_mult, self.hc_mult), dtype=torch.float32, device=x.device
            )
            return y, post, comb, False

        if _is_xpu:
            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = get_mhc_ops().mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            return y, post, comb, norm is not None

        if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
            y, post, comb = _flashinfer_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                sinkhorn_iters=self.hc_sinkhorn_iters,
            )
            return y, post, comb, False

        if envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get():
            from sglang.kernels.ops.layernorm.mhc import mhc_pre

            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            return y, post.squeeze(-1), comb, norm is not None

        if _is_hip:
            from aiter.ops.mhc import mhc_pre

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
            )
            return y, post.squeeze(-1), comb, False

        # The deepgemm tf32 gemm wins at large M (prefill) but its fixed
        # dispatch cost dominates at small M (decode): dispatch by token count.
        if (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
            and not _is_hip
            and x.shape[0] >= _HC_PRENORM_DEEPGEMM_MIN_TOKENS
        ):
            from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
                tf32_hc_prenorm_gemm,
            )

            x_flat = x.flatten(1).bfloat16()

            m, k = x_flat.shape
            mix_hc = hc_fn.size(0)
            d_out = torch.empty((m, mix_hc), dtype=torch.float, device=x.device)
            s_out = torch.empty((m,), dtype=torch.float, device=x.device)
            tf32_hc_prenorm_gemm(
                x_flat, hc_fn.float().contiguous(), d_out, s_out, num_splits=None
            )
            rsqrt = torch.rsqrt(s_out / k + self.rms_norm_eps)
            mixes = (d_out * rsqrt.unsqueeze(1)).unsqueeze(1)
        else:
            x_flat, mixes = hc_pre_torch_impl(x, hc_fn)

        pre, post, comb = get_mhc_ops().hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )
        from sglang.kernels.ops.layernorm.mhc import mhc_combine

        # y is the post-norm activation fed into the MoE. Allocate it in the
        # symmetric memory pool so the downstream all-reduce uses the low-latency
        # NCCL symmetric path: the Triton inplace MoE runner writes the expert
        # output back into this buffer, so a symmetric input yields a symmetric
        # all-reduce input. Gated by is_allocation_symmetric() (mirrors the
        # TileLang path in _mhc_pre_impl / mhc_fused_post_pre).
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            y = mhc_combine(x_flat, pre.squeeze(1), self.hc_mult, dtype)
        return y, post.squeeze(1), comb.squeeze(1), False

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        return mhc.post(self.hc_cfg, x, residual, post, comb)

    @functools.cached_property
    def _can_fuse_ffn_mhc(self) -> bool:
        """The MoE counterpart of `_can_fuse_attn_mhc`."""
        return (
            mhc.fused_mhc_tp_ok(self.mlp.tp_size)
            and self.moe_a2a_backend.is_none()
            and not self.mlp._shared_expert_tp1
            and not should_skip_post_experts_all_reduce(is_tp_path=True)
            and mhc.can_fuse_post(self.hc_cfg)
        )


def _gather_late_layer_ids(
    input_ids: torch.Tensor, counts: List[int], forward_batch: ForwardBatch
) -> torch.Tensor:
    # Re-gather the compact tail IDs in the late-layer MoE layout.
    gathered = input_ids.new_empty((sum(counts), 1))
    dp_gather_replicate(gathered, input_ids[:, None].clone(), forward_batch)
    return gathered.squeeze(-1)


def _needs_cp_tail_scatter(
    tail: Optional[LateLayerTail], forward_batch: ForwardBatch
) -> bool:
    """CUDA prefill CP with a replay tail: the CP gather reads this rank's full
    layout, so the tail rows go back even when DSpark captures."""
    return _is_cuda and tail is not None and is_cp_active(forward_batch)


def _scatter_tail_rows(
    tail: LateLayerTail, rows: torch.Tensor, num_tokens: int, zero: bool = False
) -> torch.Tensor:
    # Rows outside the tail are never read (see _check_late_layer_tail_readers).
    if tail.scatter_indices is not None:
        # Prefill CUDA graph: fixed-capacity tail block; padding rows land on the
        # dummy row past the extend and are dropped by the slice.
        full = rows.new_zeros((num_tokens + 1, rows.shape[1]))
        full.index_copy_(0, tail.scatter_indices, rows)
        return full[:num_tokens]
    # CP gathers this rank's whole layout. The rows outside the tail are never
    # read (see _check_late_layer_tail_readers); zeroing is defensive so the
    # all-gather buffer stays finite.
    full = (
        rows.new_zeros((num_tokens, rows.shape[1]))
        if zero
        else rows.new_empty((num_tokens, rows.shape[1]))
    )
    if tail.contiguous_start is not None:
        full[tail.contiguous_start : tail.contiguous_start + rows.shape[0]].copy_(rows)
    else:
        full[tail.token_indices] = rows[: tail.token_indices.shape[0]]
    return full


def _finalize_dspark_aux(
    aux: AuxHiddenStatePacker,
    tail: Optional[LateLayerTail],
    num_tokens: int,
    cuda_cp_tail: bool,
) -> torch.Tensor:
    """Finalize the packed DSpark captures, then move them with the tail rows.

    The packer is not iterable: every capture lands in one
    ``[tokens, K * hidden]`` buffer, so the CP scatter has to run on the
    finalized payload instead of a per-capture list.
    """
    packed = aux.finalize()
    if not cuda_cp_tail:
        return packed
    return _scatter_tail_rows(tail=tail, rows=packed, num_tokens=num_tokens, zero=True)


def _tail_logprob_start_lens(
    forward_batch: ForwardBatch, tail: LateLayerTail
) -> List[int]:
    """extend_logprob_start_lens_cpu on the tail layout. A prompt-logprob reader's
    tail is its whole extend, so its start stands; every other start is the tail's end.
    """
    if not getattr(forward_batch, "return_logprob", False):
        return list(tail.extend_seq_lens_cpu)
    return [
        min(start, t)
        for start, t in zip(
            forward_batch.extend_logprob_start_lens_cpu,
            tail.extend_seq_lens_cpu,
            strict=True,
        )
    ]


def _late_layer_tail_logits_metadata(
    forward_batch: ForwardBatch, tail: LateLayerTail
) -> LogitsMetadata:
    logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
    logits_metadata.extend_seq_lens = tail.extend_seq_lens
    logits_metadata.extend_seq_lens_cpu = tail.extend_seq_lens_cpu
    logits_metadata.extend_logprob_start_lens_cpu = _tail_logprob_start_lens(
        forward_batch, tail
    )
    return logits_metadata


class DeepseekV4CudaDecoderLayer(DeepseekV4DecoderLayerBase):
    """CUDA execution with declared residual reads and writes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.self_attn.wo_b.reduce_results = False
        self.mlp.reduce_results = False
        # Symmetric-memory prefill MoE (CpMoeSymmTransport) for CP or single-node DP,
        # and whether each rank routes its own rows locally.
        parallel = get_parallel()
        self.cp_moe_symm = (
            self.dsa_enable_prefill_cp
            and dsv41_sm90_on("cp")
            and cp_moe_symm_supported(self.mlp)
        )
        self.dp_prefill_moe_symm = (
            not self.dsa_enable_prefill_cp
            and not self.is_nextn
            and dsv41_sm90_role() in ("prefill", "mix")
            and parallel.attn_dp_size > 1
            and parallel.attn_dp_size == parallel.tp_size
            and parallel.attn_tp_size == 1
            and self.moe_a2a_backend.is_none()
            and dsv41_sm90_on("cp")
            and cp_moe_symm_supported(self.mlp)
        )
        self.prefill_moe_symm = self.cp_moe_symm or self.dp_prefill_moe_symm
        self.cp_local_router = (
            self.prefill_moe_symm
            and cp_local_router_supported(self.mlp)
            and not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
        )
        # Each DP rank routes its own rows while the hidden all-gather runs.
        self.dp_local_router = (
            dsv41_sm90_lossy("dp_local_router")
            and dsv41_sm90_role() in ("decode", "mix")
            and not self.dsa_enable_prefill_cp
            and parallel.attn_dp_size > 1
            and parallel.attn_tp_size == 1
            and self.moe_a2a_backend.is_none()
            and cp_local_router_supported(
                self.mlp,
                allow_draft=(
                    self.is_nextn
                    and envs.SGLANG_OPT_DSV41_DRAFT_DP_LOCAL_ROUTER.get()
                ),
            )
        )
        declarations = hc_boundary.stages(self.config, self.layer_id, layer=self)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (declarations[0], self.input_layernorm),
            (declarations[1], self.post_attention_layernorm),
        )

    def _run_boundary_attention(
        self, hidden_states, positions, forward_batch, quantized
    ):
        return self.self_attn(
            x=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
            x_quant=quantized,
            defer_all_reduce=True,
        )

    def _bind_attention_transport(
        self, hidden_states, batch, call, rows, overlapped_rows
    ):
        return hc_boundary.AttentionTransport(self, hidden_states, batch, call, rows)

    def _bind_moe_transport(self, hidden_states, batch, call, rows, overlapped_rows):
        if call.tbo:
            if overlapped_rows is None:
                raise NotImplementedError(
                    "this operand transport has no overlapped path"
                )
            return OverlappedMoeTransport(
                self.mlp, hidden_states, batch, call.tbo_subbatch_index, overlapped_rows
            )
        if self.prefill_moe_symm:
            transport = bind_cp_moe_symm_transport(
                self, hidden_states, batch, call, rows
            )
            if transport is not None:
                return transport
        return hc_boundary.MoeTransport(self, hidden_states, batch, call, rows)

    def forward(
        self,
        positions,
        hidden_states,
        input_ids,
        forward_batch,
        input_ids_global,
        *,
        allow_cross_layer_fusion=True,
    ):
        call = hc_boundary.LayerCall(
            input_ids, input_ids_global, allow_cross_layer_fusion
        )
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        quantized = residual_batch.written_residual(forward_batch).quantized
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            hidden_states = self._run_boundary_attention(
                hidden_states, positions, forward_batch, quantized
            )
            hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        transport = self.ffn_boundary.transport_context(forward_batch)
        with self.ffn_boundary.exit(forward_batch) as output:
            if isinstance(transport, CpMoeSymmTransport):
                hidden_states = transport.run_experts(self.mlp)
            else:
                mask_dp_slots = (
                    isinstance(transport, hc_boundary.MoeTransport)
                    and transport._use_tp_moe_gather
                    and hc_boundary.uses_dp_moe_slot_mask(forward_batch)
                )
                with get_forward().scoped(
                    dp_moe_request_counts=forward_batch.dp_moe_request_counts
                    if mask_dp_slots
                    else None,
                    dp_moe_live_rows=forward_batch.dp_moe_live_rows
                    if mask_dp_slots
                    else None,
                ):
                    hidden_states = self.mlp(
                        hidden_states,
                        forward_batch,
                        input_ids=transport.input_ids,
                        input_ids_global=transport.input_ids_global,
                        skip_shared_experts=transport.do_shared_local,
                        return_moe_output=transport.return_moe_output,
                        leave_output_sum=True,
                        topk_output=transport.topk_output,
                    )
            return output.finish(hidden_states)

    @functools.cached_property
    def _can_fuse_attn_mhc(self) -> bool:
        """The static half of the attention fuse gate (dsv4.1 only); load-time
        facts, dropped by `refresh_mhc_norm_weight_cache`. Row capacity is the
        dynamic half, checked per forward via `can_fuse_all_reduce`."""
        boundary = mhc.make_boundary(
            self.post_attention_layernorm, accepts_mxfp8=False, hc=self.ffn_hc
        )
        return (
            get_parallel().tp_size == self.self_attn.attn_tp_size
            and mhc.fused_mhc_tp_ok(self.self_attn.attn_tp_size)
            and boundary.norm_fusable
            and mhc.can_fuse_post(self.hc_cfg)
        )

    def op_mhc_prepare_attn(
        self,
        state,
        positions,
        hidden_states,
        forward_batch,
        residual=None,
        tbo_subbatch_index=None,
        **kwargs,
    ):
        residual_batch.start(forward_batch)
        call = hc_boundary.LayerCall(
            forward_batch.input_ids,
            getattr(forward_batch, "_tbo_global_input_ids", forward_batch.input_ids),
            allow_cross_layer_fusion=False,
            tbo=True,
            tbo_subbatch_index=tbo_subbatch_index,
        )
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        state.hidden_states_after_input_norm = hidden_states
        state.attn_x_quant = residual_batch.written_residual(forward_batch).quantized
        if self.moe_a2a_backend.is_mori():
            state.num_tokens = hidden_states.shape[0]
        state.update(
            dict(
                forward_batch=forward_batch,
                positions=positions,
                tbo_subbatch_index=tbo_subbatch_index,
            )
        )

    def op_mhc_post_attn_pre_mlp(self, state):
        batch = state.forward_batch
        hidden_states = self.attn_boundary.finish(
            state.pop("hidden_states_after_attn"), batch
        )
        call = hc_boundary.LayerCall(
            batch.input_ids,
            getattr(batch, "_tbo_global_input_ids", batch.input_ids),
            allow_cross_layer_fusion=False,
            tbo=True,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )
        state.hidden_states_mlp_input = self.ffn_boundary.prepare(
            hidden_states, batch, read_context=call
        )

    def op_mhc_postprocess(self, state):
        batch = state.forward_batch
        hidden_states = self.ffn_boundary.finish(
            state.pop("hidden_states_mlp_output"), batch
        )
        hidden_states = residual_batch.read_output(
            hidden_states, batch, hc_boundary.FinalRead(), None
        )
        output = dict(
            positions=state.positions,
            hidden_states=hidden_states,
            residual=None,
            forward_batch=batch,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )
        state.clear(expect_keys={"positions", "forward_batch", "tbo_subbatch_index"})
        return output

    def op_gather_a(self, state):
        state.pop("hidden_states_mlp_input")
        self.ffn_boundary.transport_context(state.forward_batch).issue_gather()

    def op_gather_b(self, state):
        self.ffn_boundary.transport_context(state.forward_batch).wait_gather()

    def op_moe(self, state):
        transport = self.ffn_boundary.transport_context(state.forward_batch)
        state.global_expert_out = _tbo_run_moe(
            self,
            transport.global_hidden,
            state.forward_batch,
            transport.do_shared_local,
        )

    def op_combine_a(self, state):
        self.ffn_boundary.transport_context(state.forward_batch).issue_combine(
            state.pop("global_expert_out")
        )

    def op_combine_b(self, state):
        state.hidden_states_mlp_output = self.ffn_boundary.transport_context(
            state.forward_batch
        ).wait_combine()


class DeepseekV4PlatformDecoderLayer(NonCudaDecoderMixin, DeepseekV4DecoderLayerBase):
    """Non-CUDA execution with platform mHC state and fusion."""


DeepseekV4DecoderLayer = (
    DeepseekV4CudaDecoderLayer if _is_cuda else DeepseekV4PlatformDecoderLayer
)


class DeepseekV4Model(nn.Module):
    fall_back_to_pt_during_load = False
    # Class-level defaults for instances built without running __init__.
    decoder_replay_tail: Optional[DecoderReplayTail] = None
    decode_tp_sp = False
    engram_kv_stream = None
    # Set when prompts carry image tokens (DeepseekV4ForCausalLM.takes_image_inputs).
    cp_image_token_id: Optional[int] = None

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.config = config
        self.pp_group = get_parallel().pp_group
        self.hidden_size = config.hidden_size
        if self.pp_group.is_first_rank:
            embedding_quant_config = (
                quant_config
                if quant_config is not None and quant_config.get_name() == "expert_pack"
                else None
            )
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                enable_tp=not is_dp_attention_enabled(),
                quant_config=embedding_quant_config,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.rms_norm_eps = config.rms_norm_eps
        use_stream_pool = (
            _is_cuda
            or (
                _is_hip
                and (
                    envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
                )
            )
            or (_is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
        )
        device_module = torch.get_device_module()
        num_alt_streams = 5 if (_is_cuda or _is_npu) else 2
        self.alt_streams = (
            [device_module.Stream() for _ in range(num_alt_streams)]
            if use_stream_pool
            else None
        )
        # Routed-MoE input pre-quant, separate from the attention/indexer and
        # shared-expert streams.
        self.moe_routed_quant_stream = (
            device_module.Stream()
            if _is_cuda
            and config.hc_pre_from_prev_sublayer
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            else None
        )
        # One shared stream for all layers; every sublayer joins it before
        # reusing its residual.
        self.hc_stats_stream = (
            device_module.Stream()
            if _is_cuda
            and (get_platform().is_blackwell or get_platform().is_sm90)
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and config.hc_pre_from_prev_sublayer
            else None
        )
        self.engram_layout = EngramLayout.from_config(config)
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: DeepseekV4DecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                alt_streams=self.alt_streams,
                engram_layout=self.engram_layout,
                hc_stats_stream=self.hc_stats_stream,
                moe_routed_quant_stream=self.moe_routed_quant_stream,
            ),
            prefix=add_prefix("layers", prefix),
            final_read=hc_boundary.FinalRead() if _is_cuda else None,
            stage_facts=(
                functools.partial(hc_boundary.stages, config) if _is_cuda else None
            ),
        )
        if (
            _is_cuda
            and config.model_type == "deepseek_v41"
            and 2 in config.compress_ratios
            and is_dsa_enable_prefill_cp()
        ):
            min_rows = resolve_cp_c2_local_min_rows(get_parallel().attn_cp_group)
            for i in range(self.start_layer, self.end_layer):
                attn = self.layers[i].self_attn
                if attn.compress_ratio == 2 and attn.compressor is not None:
                    attn.compressor.cp_c2_local_min_rows = min_rows
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.gemm_output_zero_allocator_size = 0
        self.hc_eps = config.hc_eps
        self.hc_mult = hc_mult = config.hc_mult
        self.norm_eps = config.rms_norm_eps
        self.hc_pre_from_prev_sublayer = config.hc_pre_from_prev_sublayer
        self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
        if self.pp_group.is_last_rank and not self.hc_pre_from_prev_sublayer:
            (
                self.hc_head_fn,
                self.hc_head_base,
                self.hc_head_scale,
            ) = make_hc_head_params(hc_mult, config.hidden_size)
        self.engram_hasher = None
        if self.engram_layout is not None:
            self.engram_hasher = EngramHasher.from_config(
                config,
                self.engram_layout,
                image_token_id=_engram_image_token_id(config),
            )
        # A decode step's Engram value projections, beside the first layers.
        self.engram_kv_stream = (
            device_module.Stream()
            if _is_cuda
            and self.engram_layout is not None
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            else None
        )

        if not _is_cuda:
            self.use_fused_mhc_post_pre = (
                is_cross_layer_mhc_fusion_enabled()
                or _is_fused_mhc_post_pre_enabled_xpu()
            )

        self.dspark_layers_to_capture: Optional[List[int]] = None
        # Decode / verify mHC rows split over TP (deepseek_v4_tp_sp).
        self.decode_tp_sp = (
            _is_cuda
            and dsv41_sm90_on("mix_decode")
            and dsv41_sm90_role() == "mix"
            and self.hc_pre_from_prev_sublayer
            and self.pp_group.world_size == 1
            and not get_exec().deterministic.enable_deterministic_inference
            and all(
                tp_sp.decode_tp_sp_supported(self.layers[i])
                for i in range(self.start_layer, self.end_layer)
            )
        )

        # Decoder SWA bounded replay: layers from late_layer_start on run over each
        # request's last SWA_WINDOW extend tokens only.
        self.late_layer_start: Optional[int] = None
        # The tail starts at the last kv_source layer, whose compressed KV is first
        # written for every row (DeepseekV4AttnBackend.write_tail_source_kv).
        self.tail_writes_source_kv = False
        if get_exec().features.enable_decoder_swa_bounded_replay:
            assert (
                config.kv_source_layer_ids
            ), "decoder SWA bounded replay needs kv_source_layer_ids"
            last_source = max(config.kv_source_layer_ids)
            self.tail_writes_source_kv = True
            self.late_layer_start = (
                last_source if self.tail_writes_source_kv else last_source + 1
            )
            if self.tail_writes_source_kv:
                assert (
                    self.layers[last_source].engram is None
                ), "the last kv_source layer must not carry an Engram"
                # The tail layers read the top-k and candidates the source layer
                # publishes inside the tail; no earlier layer carries them over.
                assert (
                    last_source in config.index_source_layer_ids
                    and config.candidate_source_layer_id in (-1, last_source)
                ), "the last kv_source layer must also be the index and candidate source"
            late_ratios = set(
                config.compress_ratios[last_source + 1 : config.num_hidden_layers]
            )
            assert late_ratios <= {
                0,
                1,
            }, f"late layers must not compress on their own, got ratios {late_ratios}"
            assert (
                getattr(config, "num_hash_layers", 0) <= self.late_layer_start
            ), "decoder SWA bounded replay needs hash routing before the late layers"
        # Only vision routing reads token IDs in the late layers.
        self.late_layer_vl_routing = (
            config.model_type == "deepseek_v41"
            and config.vision_n_layers > 0
            and not getattr(config, "language_model_only", False)
        )
        self.decoder_replay_tail = DecoderReplayTail.maybe_create(self)
        self.prefill_graph = prefill_graph.PrefillGraphRunner.maybe_create(self)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def hc_head(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        if x.numel() > 0:
            if _is_xpu:
                return get_mhc_ops().fused_hc_head(
                    x.contiguous(),
                    hc_fn,
                    hc_scale,
                    hc_base,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                )
            from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head

            return fused_hc_head(
                x.contiguous(),
                hc_fn,
                hc_scale,
                hc_base,
                norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
            )
        return hc_head_torch(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def _check_late_layer_tail_readers(
        self, forward_batch: ForwardBatch, tail: LateLayerTail
    ) -> None:
        # Rows outside the tail are never computed from late_layer_start on;
        # late_layer_whole_extend gives the requests that read them a whole tail.
        extend_lens = forward_batch.extend_seq_lens_cpu
        if (
            forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL
            and self.dspark_layers_to_capture is None
            and list(tail.extend_seq_lens_cpu) != list(extend_lens)
        ):
            raise ValueError(
                "decoder SWA bounded replay tail misses captured hidden-state rows"
            )
        if forward_batch.return_logprob and any(
            start < n - t
            for start, n, t in zip(
                forward_batch.extend_logprob_start_lens_cpu,
                extend_lens,
                tail.extend_seq_lens_cpu,
            )
        ):
            raise ValueError(
                "decoder SWA bounded replay tail misses prompt-logprob rows"
            )

    def _hoist_engram_kv(
        self,
        hash_ids: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
    ) -> Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]]]:
        """A decode or verify step's Engram keys and value per layer id, with the
        event that marks them ready. They read only the token hashes, so the lookups
        run before the first layer and their projections on a side stream beside the
        first layers. None leaves each Engram to its own layer."""
        mode = forward_batch.forward_mode
        if (
            self.engram_kv_stream is None
            or hash_ids is None
            or num_tokens == 0
            or not (mode.is_decode() or mode.is_target_verify())
            or get_parallel().attn_dp_size > 1
            or is_cp_active(forward_batch)
        ):
            return None
        layer_ids = [
            i
            for i in range(self.start_layer, self.end_layer)
            if self.layers[i].engram is not None
        ]
        if not layer_ids:
            return None
        current_stream = torch.cuda.current_stream()
        # Every rank looks up in layer order: the lookups' TP all-reduces stay here.
        embs = [
            self.layers[i].engram.embed_rows(
                hash_ids[:, self.layers[i].engram.layer_hash_index],
                forward_batch,
                False,
            )
            for i in layer_ids
        ]
        side_stream = self.engram_kv_stream
        side_stream.wait_stream(current_stream)
        hoisted = {}
        with torch.cuda.stream(side_stream):
            for i, emb in zip(layer_ids, embs):
                kv = self.layers[i].engram.project(emb)
                # emb is held until the layer joins this stream.
                hoisted[i] = (emb, kv, side_stream.record_event())
        return hoisted

    def _late_layer_ids_global(
        self, *, tail, tail_input_ids, input_ids_global, cp_extend: bool
    ):
        """Token ids of the late layers' MoE rows, for the routers that read them."""
        if cp_extend and self.late_layer_vl_routing and self.moe_a2a_backend.is_none():
            # The TP MoE gathers each CP rank's tail rows in rank order.
            return attn_cp_interleave_gather(tail_input_ids)
        if get_parallel().attn_dp_size > 1 and self.moe_a2a_backend.is_none():
            return input_ids_global
        return tail.rows(input_ids_global)

    def cp_vocab_ids(
        self, ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """Prefill CP hands the body the scheduler's ids, whose image tokens are
        pad hashes (prepare_language_model_inputs remaps them on the other
        paths); Engram and the visual MoE routing read image_token_id."""
        if self.cp_image_token_id is None or not is_cp_active(forward_batch):
            return ids
        return ids.masked_fill(ids >= MM_PAD_SHIFT_VALUE, self.cp_image_token_id)
    def _forward_layers_hc_pre_from_prev(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids: torch.Tensor,
        input_ids_global: torch.Tensor,
        capture_dspark: bool,
        dspark_aux_hidden_states: Optional[AuxHiddenStatePacker],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[LateLayerTail]]:
        assert self.pp_group.world_size == 1, "pre-mix hand-off across PP is not wired"
        hash_ids = None
        cp_extend = (
            is_cp_active(forward_batch) and forward_batch.forward_mode.is_extend()
        )
        if self.engram_hasher is not None:
            if cp_extend:
                # N-gram hashing needs each token's predecessors, so hash the
                # whole prompt before selecting this CP rank's interleaved rows.
                total = int(forward_batch.attn_cp_metadata.total_seq_lens)
                global_input_ids = self.cp_vocab_ids(
                    forward_batch.input_ids[:total], forward_batch
                )
                if is_in_breakable_cuda_graph():
                    hash_ids = self.engram_hasher.new_hash_ids(global_input_ids)
                    bcg_deepseek_v4_engram_hash_ids(
                        self.engram_hasher, global_input_ids, hash_ids
                    )
                else:
                    hash_ids = self.engram_hasher(global_input_ids, forward_batch)
                parallel = get_parallel()
                hash_ids = hash_ids[parallel.attn_cp_rank :: parallel.attn_cp_size]
                pad_rows = hidden_states.shape[0] - hash_ids.shape[0]
                if pad_rows > 0:
                    hash_ids = torch.cat(
                        [hash_ids, hash_ids.new_zeros(pad_rows, *hash_ids.shape[1:])]
                    )
            elif (
                forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph()
            ):
                hash_ids = self.engram_hasher.new_hash_ids(input_ids)
                bcg_deepseek_v4_engram_hash_ids(self.engram_hasher, input_ids, hash_ids)
            else:
                hash_ids = self.engram_hasher(input_ids, forward_batch)
        tail = None
        if (
            self.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            attn_backend = get_attn_backend()
            tail = attn_backend.tail_forward_metadata.late_layer_tail
            self._check_late_layer_tail_readers(forward_batch, tail)
        tail_in_graph = (
            tail is not None
            and tail.scatter_indices is not None
            and is_in_breakable_cuda_graph()
        )
        late_dp_counts = None
        saved_dp = None
        if (
            self.late_layer_start is not None
            and get_parallel().attn_dp_size > 1
            # The prefill graph's capture batch leaves is_extend_in_batch unset.
            and (forward_batch.is_extend_in_batch or tail_in_graph or _is_hip)
        ):
            late_dp_counts = late_layer_dp_counts(
                forward_batch,
                (
                    tail.token_indices.shape[0]
                    if tail is not None
                    else hidden_states.shape[0]
                ),
                in_graph=tail_in_graph,
            )
        use_tail_graph, tail_graph_dp_rows = False, None
        if self.decoder_replay_tail is not None:
            use_tail_graph, tail_graph_dp_rows = self.decoder_replay_tail.plan(
                tail,
                forward_batch=forward_batch,
                num_tokens=input_ids.shape[0],
                tail_in_graph=tail_in_graph,
            )
        saved_full = None
        hoisted_engram_kv = self._hoist_engram_kv(
            hash_ids, forward_batch, num_tokens=input_ids.shape[0]
        )
        # The HIP defer_post gate excludes residual readers. CUDA materializes
        # its producer update explicitly before these readers below.
        # mHC assumes full token rows per rank; LayerNorm SP needs its own path.
        assert not get_forward().sp_active
        state = mhc.HcState(hidden_states)
        fused_step = _is_hip and _hip.fused_boundary_this_step(forward_batch)
        if _is_cuda:
            residual_batch.start(forward_batch)
            hidden_states = residual_batch.set_written(state, forward_batch)
        use_prefill_graph = (
            cp_extend
            and self.prefill_graph is not None
            and self.prefill_graph.eligible(forward_batch)
        )
        first_layer = self.start_layer
        if use_prefill_graph:
            head_end = self.end_layer if tail is None else self.late_layer_start
            head = self.prefill_graph.run_layers(
                self,
                region=prefill_graph.FULL if tail is None else prefill_graph.HEAD,
                start=self.start_layer,
                end=head_end,
                state=state,
                positions=positions,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                hash_ids=hash_ids,
                forward_batch=forward_batch,
                tail=tail,
                capture_dspark=capture_dspark,
                packer=dspark_aux_hidden_states,
            )
            if head is not None:
                state, first_layer = head, head_end
            # A capture that failed cleared the stream with its body.
            hidden_states = residual_batch.set_written(state, forward_batch)
        for i in range(first_layer, self.end_layer):
            if _is_cuda:
                layer = self.layers[i]
                if (
                    (
                        (tail is not None or use_tail_graph)
                        and i == self.late_layer_start
                    )
                    or layer.engram is not None
                    or (capture_dspark and i in self.dspark_layers_to_capture)
                ):
                    call = hc_boundary.LayerCall(
                        input_ids,
                        input_ids_global,
                    )
                    next_boundary = (
                        hc_boundary.HcRead(layer, True)
                        .bind(forward_batch, call)
                        .next_boundary
                    )
                    hidden_states = state = hc_boundary.materialize(
                        hidden_states, forward_batch, next=next_boundary
                    )
            if tail is not None and i == self.late_layer_start:
                if self.tail_writes_source_kv:
                    source = self.layers[i]
                    if fused_step and source.hc_boundary_fused:
                        # The previous FFN hc_post has not run yet, so run it here too.
                        source_x = fused_boundary_attn_input(source, state)
                    else:
                        source_x = mhc.combine(source.attn_hc, state)
                    if _low_ratio_sources_break(attn_backend, forward_batch):
                        bcg_deepseek_v4_write_tail_source_kv(
                            source.self_attn, source_x, positions
                        )
                    else:
                        attn_backend.write_tail_source_kv(
                            layer=source.self_attn,
                            x=source_x,
                            positions=positions,
                            forward_batch=forward_batch,
                        )
                if tail.skip_layers:
                    return self._skip_late_layers(
                        state,
                        tail,
                        forward_batch=forward_batch,
                        capture_dspark=capture_dspark,
                        dspark_aux_hidden_states=dspark_aux_hidden_states,
                    )
                # Decode reaches back at most SWA_WINDOW positions.
                if tail_in_graph:
                    # Eager break: re-run at replay so the backend swaps onto the
                    # live batch's tail metadata; the gathers below are captured
                    # against the persistent index buffers.
                    bcg_deepseek_v4_enter_late_layer_tail()
                    saved_full = attn_backend.prefill_graph_late_layer_saved
                    if (
                        self.decoder_replay_tail is not None
                        and self.decoder_replay_tail.breaks_out_of_prefill_graph(
                            tail, num_tokens=input_ids.shape[0]
                        )
                    ):
                        residual, pre, aux = (
                            self.decoder_replay_tail.run_in_prefill_graph(
                                state=state,
                                positions=positions,
                                input_ids=input_ids,
                                input_ids_global=input_ids_global,
                                capture_dspark=capture_dspark,
                                block_rows=tail.token_indices.shape[0],
                                source_kv_layer_id=(
                                    self.late_layer_start
                                    if self.tail_writes_source_kv
                                    else None
                                ),
                            )
                        )
                        if capture_dspark:
                            dspark_aux_hidden_states.extend(aux)
                        residual_batch.clear(forward_batch)
                        bcg_deepseek_v4_exit_late_layer_tail()
                        return residual, pre, tail
                else:
                    if (
                        _is_cuda
                        and cp_extend
                        and envs.SGLANG_OPT_DSV41_SM90_INDEX_PLAN_REUSE.get()
                        and not torch.cuda.is_current_stream_capturing()
                    ):
                        attn_backend.compact_tail_index_ranges(positions, forward_batch)
                    saved_full = attn_backend.enter_late_layer_tail(forward_batch)
                state = state.take_rows(tail.rows)
                if _is_cuda:
                    hidden_states = residual_batch.set_written(state, forward_batch)
                input_ids = tail.rows(input_ids)
                input_ids_global = self._late_layer_ids_global(
                    tail=tail,
                    tail_input_ids=input_ids,
                    input_ids_global=input_ids_global,
                    cp_extend=cp_extend,
                )
                positions = tail.positions
                if hash_ids is not None:
                    hash_ids = tail.rows(hash_ids)
                if use_tail_graph:
                    residual, pre, aux = self.decoder_replay_tail.run(
                        state=state,
                        positions=positions,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        forward_batch=forward_batch,
                        capture_dspark=capture_dspark,
                        dp_rows=tail_graph_dp_rows,
                    )
                    if capture_dspark:
                        dspark_aux_hidden_states.extend(aux)
                    residual_batch.clear(forward_batch)
                    attn_backend.exit_late_layer_tail(saved_full, forward_batch)
                    return residual, pre, tail
                if use_prefill_graph:
                    late = self.prefill_graph.run_layers(
                        self,
                        region=prefill_graph.TAIL,
                        start=i,
                        end=self.end_layer,
                        state=state,
                        positions=positions,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        hash_ids=hash_ids,
                        forward_batch=forward_batch,
                        tail=tail,
                        capture_dspark=capture_dspark,
                        packer=dspark_aux_hidden_states,
                    )
                    if late is not None:
                        residual_batch.clear(forward_batch)
                        attn_backend.exit_late_layer_tail(saved_full, forward_batch)
                        return late.residual, late.pre, tail
                    hidden_states = residual_batch.set_written(state, forward_batch)
            if use_tail_graph and tail is None and i == self.late_layer_start:
                residual, pre, aux = self.decoder_replay_tail.run_idle(
                    state=state,
                    positions=positions,
                    input_ids=input_ids,
                    input_ids_global=input_ids_global,
                    forward_batch=forward_batch,
                    capture_dspark=capture_dspark,
                    dp_rows=tail_graph_dp_rows,
                )
                if capture_dspark:
                    dspark_aux_hidden_states.extend(aux)
                residual_batch.clear(forward_batch)
                return residual, pre, None
            if late_dp_counts is not None and i == self.late_layer_start:
                saved_dp = enter_late_layer_dp(forward_batch, late_dp_counts)
                if self.moe_a2a_backend.is_none():
                    # Full-prefill IDs are not indexed by this rank's tail rows.
                    input_ids_global = (
                        _gather_late_layer_ids(input_ids, late_dp_counts, forward_batch)
                        if self.late_layer_vl_routing
                        else None
                    )
            engram = self.layers[i].engram
            if engram is not None:
                # No local name holds the pre-Engram residual: it would stay alive
                # until the next Engram layer.
                gate_basis = (
                    getattr(self, "engram_gate_basis", None) if _is_npu else None
                )
                if hoisted_engram_kv is not None:
                    _, kv, kv_ready = hoisted_engram_kv.pop(i)
                    main = torch.cuda.current_stream()
                    main.wait_event(kv_ready)
                    hidden_states = engram.gate(
                        state.residual, kv, input_ids=input_ids, gate_basis=gate_basis
                    )
                    kv.record_stream(main)
                    del kv
                else:
                    hidden_states = engram(
                        state.residual,
                        hash_ids[:, engram.layer_hash_index],
                        forward_batch,
                        input_ids=input_ids,
                        cp_all_tokens=cp_extend,
                        gate_basis=gate_basis,
                    )
                state = state.with_residual(hidden_states)
                if _is_cuda:
                    hidden_states = residual_batch.set_written(state, forward_batch)
            if capture_dspark and i in self.dspark_layers_to_capture:
                from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

                # The draft head reads the attention input of its target layers.
                aux = state.residual
                if tail is not None and i < self.late_layer_start:
                    aux = tail.rows(aux)
                mhc_stream_mean(aux, out=dspark_aux_hidden_states.slot(aux[:, 0]))
                del aux
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                if _is_cuda:
                    hidden_states = self.layers[i](
                        positions=positions,
                        hidden_states=hidden_states,
                        input_ids=input_ids,
                        forward_batch=forward_batch,
                        input_ids_global=input_ids_global,
                    )
                else:
                    if fused_step and self.layers[i].hc_boundary_fused:
                        state = forward_layer_fused_boundary(
                            self,
                            i,
                            state,
                            positions=positions,
                            input_ids=input_ids,
                            forward_batch=forward_batch,
                            input_ids_global=input_ids_global,
                            capture_dspark=capture_dspark,
                        )
                        continue
                    state = self.layers[i].forward_hc_pre_from_prev(
                        positions=positions,
                        state=state,
                        input_ids=input_ids,
                        forward_batch=forward_batch,
                        input_ids_global=input_ids_global,
                    )
        if _is_cuda:
            state = residual_batch.read_output(
                hidden_states, forward_batch, hc_boundary.FinalRead(), None
            )
            residual_batch.clear(forward_batch)
        state = state.materialized(self.layers[self.end_layer - 1].hc_cfg)
        if saved_dp is not None:
            exit_late_layer_dp(forward_batch, saved_dp)
        if saved_full is not None:
            if tail_in_graph:
                bcg_deepseek_v4_exit_late_layer_tail()
            else:
                attn_backend.exit_late_layer_tail(saved_full, forward_batch)
            return state.residual, state.pre, tail
        return state.residual, state.pre, None

    def _skip_late_layers(
        self,
        state: mhc.HcState,
        tail: LateLayerTail,
        *,
        forward_batch: ForwardBatch,
        capture_dspark: bool,
        dspark_aux_hidden_states: Optional[AuxHiddenStatePacker],
    ) -> Tuple[torch.Tensor, torch.Tensor, LateLayerTail]:
        """End a forward whose late layers no request reads (tail.skip_layers) at
        the switch. The logits and DSpark consumers still get the tail row layout,
        filled from the last early layer and zeros; nothing reads those values."""
        get_attn_backend().skip_late_layer_tail()
        state = state.take_rows(tail.rows)
        if capture_dspark:
            like = state.residual[:, 0]
            for i in range(self.late_layer_start, self.end_layer):
                if i in self.dspark_layers_to_capture:
                    dspark_aux_hidden_states.slot(like).zero_()
        if _is_cuda:
            residual_batch.clear(forward_batch)
        return state.residual, state.pre, tail

    def _can_run_tbo(self, forward_batch: ForwardBatch) -> bool:
        """DSV4 prefill-only two-batch-overlap gate.

        TBO batch prep (tbo_split_seq_index / tbo_children) is populated
        model-agnostically when --enable-two-batch-overlap is set and the
        DP-attention preparer allows it (mori `normal` mode permits prefill
        TBO). We additionally restrict to prefill (EXTEND), single PP, and
        non-CP paths supported by the DSV4 op strategy. The non-EP strategy
        uses variable-size DP collectives and therefore requires CP1,
        multi-rank DP, and SUM_LEN padding.
        """
        from sglang.srt.layers.moe import is_tbo_enabled

        path_ok = not is_cp_active(forward_batch) and (
            not self.moe_a2a_backend.is_none()
            or (
                get_parallel().attn_cp_size == 1
                and get_parallel().attn_dp_size > 1
                and forward_batch.dp_padding_mode is not None
                and forward_batch.dp_padding_mode.is_sum_len()
            )
        )
        return (
            is_tbo_enabled()
            and forward_batch.can_run_tbo
            and forward_batch.tbo_children is not None
            and forward_batch.global_forward_mode is not None
            # MTP target-verify also reports is_extend(); only real prefill
            # should enter the prefill TBO strategy.
            and forward_batch.global_forward_mode.is_extend_without_speculative()
            and path_ok
            and self.pp_group.world_size == 1
        )

    def _forward_layers_tbo(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.batch_overlap.operations import execute_overlapped_operations
        from sglang.srt.batch_overlap.operations_strategy import (
            OperationsStrategy,
            compute_moe_deepseek_v4_layer_operations_strategy_tbo,
        )
        from sglang.srt.batch_overlap.two_batch_overlap import (
            _model_forward_filter_inputs,
            _model_forward_tbo_merge_key,
        )

        layers = [self.layers[i] for i in range(self.start_layer, self.end_layer)]
        operations_strategy = OperationsStrategy.concat(
            [
                compute_moe_deepseek_v4_layer_operations_strategy_tbo(
                    layer, forward_batch.global_forward_mode
                )
                for layer in layers
            ]
        )

        # Split the per-rank batch into the 2 ubatches (token-range slice + pad
        # to tbo_padded_len). residual is unused by the DSV4 non-fused layer ops.
        inputs_arr = [
            _model_forward_filter_inputs(
                hidden_states=hidden_states,
                residual=None,
                positions=positions,
                output_forward_batch=child,
                tbo_subbatch_index=idx,
            )
            for idx, child in enumerate(forward_batch.tbo_children)
        ]

        # Non-EP DP TP-MoE: the per-ubatch DP gather/combine (op_gather/op_combine)
        # needs each ubatch's per-rank token counts, but tbo_padded_len is computed
        # per-rank locally (not synced). All-gather both ubatches' padded lengths
        # once across DP ranks, then populate each child's global_num_tokens +
        # global_dp_buffer_len so the gatherv/reduce_scatterv buffers size correctly.
        if self.moe_a2a_backend.is_none() and get_parallel().attn_dp_size > 1:
            tp_group = get_parallel().tp_group
            world = tp_group.world_size
            attn_tp_size = get_parallel().attn_tp_size
            children = forward_batch.tbo_children
            local_lens = torch.tensor(
                [int(c.tbo_padded_len) for c in children],
                dtype=torch.int64,
                device=hidden_states.device,
            )
            gathered = torch.empty(
                (world, local_lens.shape[0]),
                dtype=torch.int64,
                device=hidden_states.device,
            )
            tp_group.all_gather_into_tensor(gathered, local_lens)
            gathered_cpu = gathered.tolist()
            dp_rank = get_parallel().attn_dp_rank
            parent_sizes = forward_batch.global_num_tokens_cpu
            parent_dp_offset = sum(parent_sizes[: dp_slot_in(parent_sizes)])
            for idx, child in enumerate(children):
                rank_sizes = [gathered_cpu[r][idx] for r in range(world)]
                dp_sizes, tp_sizes = dp_shard_sizes(rank_sizes, attn_tp_size)
                child.global_num_tokens_cpu = dp_sizes
                child.global_num_tokens_gpu = gathered[::attn_tp_size, idx].contiguous()
                child.global_dp_buffer_len = sum(dp_sizes)
                child._tbo_tp_sizes = tp_sizes
                child.tbo_parent_dp_offset = parent_dp_offset
                # Gather the ubatch's input_ids -> global ONCE here (cached on the
                # child) instead of per-layer in op_gather_a. The hash MoE reads
                # the SAME global ids every layer, so 61x2 per-layer all_gatherv of
                # VARYING size (-> RCCL registers a new internal buffer per size ->
                # HSA_STATUS_ERROR_OUT_OF_RESOURCES) collapses to 1 per ubatch.
                local_ids = child.input_ids
                rows = dp_sizes[dp_rank]
                if local_ids.shape[0] < rows:
                    padded_ids = local_ids.new_zeros((rows,))
                    padded_ids[: local_ids.shape[0]] = local_ids
                elif local_ids.shape[0] > rows:
                    padded_ids = local_ids[:rows]
                else:
                    padded_ids = local_ids
                gids = torch.empty(
                    (sum(dp_sizes),),
                    dtype=local_ids.dtype,
                    device=local_ids.device,
                )
                tp_group.all_gatherv(
                    dp_attn_tp_shard(padded_ids, tp_sizes), sizes=tp_sizes, output=gids
                )
                child._tbo_global_input_ids = gids

        try:
            outputs_arr = execute_overlapped_operations(
                inputs_arr=inputs_arr,
                operations_arr=[operations_strategy.operations] * 2,
                delta_stages=[0, operations_strategy.tbo_delta_stages],
            )

            return _model_forward_tbo_merge_key(
                outputs_arr[0], outputs_arr[1], "hidden_states", hidden_states.shape[0]
            )
        finally:
            if _is_cuda:
                for child in forward_batch.tbo_children:
                    residual_batch.clear(child)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if not _is_cuda:
            return self._forward_impl(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

        try:
            with mega_gate_forward_scope(forward_batch):
                return self._forward_impl(
                    input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
                )
        finally:
            residual_batch.clear(forward_batch)

    @torch.no_grad()
    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            from sglang.kernels.ops.layernorm.mhc import hc_broadcast

            hidden_states = hc_broadcast(hidden_states, self.hc_mult)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            # Unflatten 2D PP IPC tensor back to 3D mHC shape.
            if hidden_states.ndim == 2:
                hidden_states = hidden_states.view(
                    hidden_states.shape[0], self.hc_mult, self.hidden_size
                )

        if get_parallel().attn_dp_size > 1 and self.moe_a2a_backend.is_none():
            input_ids_global = torch.empty(
                (get_global_dp_buffer_len(), 1),
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            # Token ids are replicated within an attention-TP group. Use replicate
            # gather here to avoid summing duplicated ids when attention_tp_size > 1.
            # Clone because the MAX_LEN gather may zero its local input in place
            # when attn_tp_size > 1. Under SGLANG_OPT_DSV41_FAST_INPUT_IDS_AG with
            # attn_tp_size == 1, attn_cp_size == 1 and MAX_LEN padding, the gather
            # never mutates local_tokens, so pass a contiguous view directly (saving
            # a clone launch and exposing input_ids's persistent graph buffer).
            parallel = get_parallel()
            no_clone = (
                envs.SGLANG_OPT_DSV41_FAST_INPUT_IDS_AG.get()
                and parallel.attn_tp_size == 1
                and parallel.attn_cp_size == 1
                and forward_batch.dp_padding_mode is not None
                and forward_batch.dp_padding_mode.is_max_len()
            )
            local_ids = (
                input_ids[:, None].contiguous()
                if no_clone
                else input_ids[:, None].clone()
            )
            dp_gather_replicate(input_ids_global, local_ids, forward_batch)
            input_ids_global = input_ids_global.squeeze(-1)
        else:
            input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)
        input_ids = self.cp_vocab_ids(input_ids, forward_batch)
        input_ids_global = self.cp_vocab_ids(input_ids_global, forward_batch)

        capture_dspark = self.dspark_layers_to_capture is not None
        dspark_aux_hidden_states = (
            AuxHiddenStatePacker(len(self.dspark_layers_to_capture))
            if capture_dspark
            else None
        )

        attn_backend = get_attn_backend()
        if _is_npu and forward_batch.attn_cp_metadata is not None:
            attn_backend.prepare_dsv4_cp_metadata(forward_batch)
            local_positions = getattr(forward_batch, "dsv4_cp_local_positions", None)
            if (
                local_positions is not None
                and positions.shape[0] == local_positions.shape[0]
            ):
                forward_batch.positions = positions

        # Reset Compressor's per-step freqs_cis cache from any previous step.
        for _attr in ("freqs_cis_c4", "freqs_cis_c128"):
            if hasattr(forward_batch, _attr):
                delattr(forward_batch, _attr)

        run_tbo = self._can_run_tbo(forward_batch) and not capture_dspark

        if _is_npu and not run_tbo:
            # Rope cos/sin for the whole forward: one bf16 gather per rope
            # config on the current stream, before the layer loop forks the
            # KV/Q side streams. TBO children carry their own positions and
            # recompute per layer.
            prime_rope_cos_sin(
                (
                    self.layers[i].self_attn
                    for i in range(self.start_layer, self.end_layer)
                ),
                forward_batch,
                positions,
            )
        last_pre = None
        tail = None
        row_plan = (
            tp_sp.plan_decode_tp_sp(
                forward_batch=forward_batch, rows=hidden_states.shape[0]
            )
            if self.decode_tp_sp
            else None
        )
        if row_plan is not None:
            hidden_states, last_pre = tp_sp.forward_layers(
                self,
                row_plan,
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                dspark_aux_hidden_states=dspark_aux_hidden_states,
            )
        elif self.hc_pre_from_prev_sublayer:
            assert not run_tbo, "two-batch overlap is not wired for this hc scheme"
            # Hand the layer input over without keeping a reference here, so the
            # layer loop can free it once the first residual replaces it.
            layer_input = [hidden_states]
            del hidden_states
            hidden_states, last_pre, tail = self._forward_layers_hc_pre_from_prev(
                positions,
                layer_input.pop(),
                forward_batch,
                input_ids,
                input_ids_global,
                capture_dspark,
                dspark_aux_hidden_states,
            )
        elif run_tbo:
            # Two-batch-overlap prefill (EP / mori). Cross-layer mHC fusion is
            # disabled here (each layer self-contained), so no trailing hc_post.
            hidden_states = self._forward_layers_tbo(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        else:
            if _is_cuda:
                residual_batch.start(forward_batch)
            use_fused = not _is_cuda and self.use_fused_mhc_post_pre
            prev_residual, prev_post, prev_comb = None, None, None
            last_layer = None
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                last_layer = layer
                ctx = (
                    nullcontext()
                    if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                    else get_global_expert_distribution_recorder().with_current_layer(i)
                )
                with ctx:
                    if _is_cuda:
                        hidden_states = layer(
                            positions=positions,
                            hidden_states=hidden_states,
                            forward_batch=forward_batch,
                            input_ids=input_ids,
                            input_ids_global=input_ids_global,
                        )
                    else:
                        hidden_states, prev_residual, prev_post, prev_comb = layer(
                            positions=positions,
                            hidden_states=hidden_states,
                            forward_batch=forward_batch,
                            input_ids=input_ids,
                            input_ids_global=input_ids_global,
                            prev_residual=prev_residual,
                            prev_post=prev_post,
                            prev_comb=prev_comb,
                        )
                if capture_dspark and i in self.dspark_layers_to_capture:
                    from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

                    if _is_cuda:
                        completed = hc_boundary.materialize(
                            hidden_states, forward_batch, consume=False
                        )
                    elif use_fused:
                        completed = layer.hc_post(
                            hidden_states, prev_residual, prev_post, prev_comb
                        )
                    else:
                        completed = hidden_states
                    mhc_stream_mean(
                        completed, out=dspark_aux_hidden_states.slot(completed[:, 0])
                    )
                # Layer-split prefetch (loop-body tail, matching the hc-pre
                # loop): layer i's reads consumed kick(i), and kick(i+1) issued
                # here overlaps the next layer's head kernels. No-op unless the
                # layer-split pool is active.
                maybe_prefetch_next_layer_kv(forward_batch, i + 1)
            if _is_cuda:
                hidden_states = residual_batch.read_output(
                    hidden_states, forward_batch, hc_boundary.FinalRead(), None
                )
            elif use_fused and last_layer is not None:
                hidden_states = last_layer.hc_post(
                    hidden_states, prev_residual, prev_post, prev_comb
                )

        if not self.pp_group.is_last_rank:
            # Flatten 3D mHC tensor for PP IPC.
            return PPProxyTensors({"hidden_states": hidden_states.flatten(1)})

        pre_hc_head = hidden_states.flatten(1)

        if self.hc_pre_from_prev_sublayer:
            from sglang.kernels.ops.layernorm.mhc import mhc_combine

            # The kernel widens each element to fp32 as it loads it.
            hidden_states = mhc_combine(
                pre_hc_head, last_pre, self.hc_mult, hidden_states.dtype
            )
        else:
            hidden_states = self.hc_head(
                hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base
            )
        hidden_states = self.norm(hidden_states)
        if row_plan is not None:
            hidden_states, pre_hc_head, aux = tp_sp.gather_outputs(
                row_plan,
                hidden_states=hidden_states,
                pre_hc_head=pre_hc_head,
                dspark_aux_hidden_states=dspark_aux_hidden_states,
                forward_batch=forward_batch,
            )
            if capture_dspark:
                return (hidden_states, pre_hc_head), aux
            return hidden_states, pre_hc_head

        # DSpark's model-boundary hook gathers compact tail rows. Other CP
        # outputs are gathered with this rank's full shard layout.
        cuda_cp_tail = not capture_dspark and _needs_cp_tail_scatter(
            tail, forward_batch
        )
        num_tokens = input_ids.shape[0]
        if tail is not None and (not capture_dspark or cuda_cp_tail):
            # The logits processor indexes rows by the full extend layout.
            hidden_states = _scatter_tail_rows(
                tail=tail,
                rows=hidden_states,
                num_tokens=num_tokens,
                zero=cuda_cp_tail,
            )
            pre_hc_head = _scatter_tail_rows(
                tail=tail,
                rows=pre_hc_head,
                num_tokens=num_tokens,
                zero=cuda_cp_tail,
            )
        if capture_dspark:
            return (hidden_states, pre_hc_head), _finalize_dspark_aux(
                dspark_aux_hidden_states, tail, num_tokens, cuda_cp_tail
            )

        return hidden_states, pre_hc_head


# Quark keys its per-layer specs by checkpoint module names (layers.N.attn.wq_a,
# mtp.0.ffn.experts.N.w1, ...); this maps them onto the module prefixes built here.
_QUARK_CKPT_TO_SGLANG_MAPPER = WeightsMapper(
    orig_to_new_prefix={"layers.": "model.layers.", "mtp.": "model.mtp."},
    orig_to_new_substr={".attn.": ".self_attn.", ".ffn.": ".mlp."},
    orig_to_new_suffix={".w1": ".gate_proj", ".w2": ".down_proj", ".w3": ".up_proj"},
)


def _is_quark_checkpoint(config: DeepSeekV4Config) -> bool:
    quantization_config = getattr(config, "quantization_config", None) or {}
    return quantization_config.get("quant_method") == "quark"


def _v41_vision_a2a_supported() -> bool:
    backend = get_moe_a2a_backend()
    return backend.is_none() or (_is_cuda and backend.is_megamoe())


class DeepseekV4ForCausalLM(
    nn.Module, LanguageModelInputPreparation, CPBoundedTailLogits
):
    supports_cuda_vmm_feature_transport = True
    # EPD roles and image input, also read by subclasses that build no tower.
    encoder_only = False
    language_only = False
    takes_image_inputs = False

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> Optional[WeightsMapper]:
        # The loader hands this mapper to every quant config; other formats were
        # written against different names, so only Quark checkpoints get it.
        return _QUARK_CKPT_TO_SGLANG_MAPPER if _is_quark_checkpoint(config) else None

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # DeepseekV4 enables, by default, the CK w8a8-block GEMM (MLA proj) and the
        # batched/contiguous-load rope kernels (faster on gfx95; .
        # Module-level toggles default OFF; flipped True here for DSV4
        if _is_hip:
            from sglang.kernels.ops.attention.dsv4.rope import set_batched_rope
            from sglang.srt.layers.quantization.fp8_utils import (
                set_dense_mxscale,
                set_force_ck_w8a8,
            )

            set_force_ck_w8a8(True)
            set_batched_rope(True)
            # TODO(aiter#6004): remove once ROCm/aiter#6004 is in the aiter pin
            # TODO(aiter#6029): remove once ROCm/aiter#6029 is in the aiter pin
            # TODO(aiter#6030): remove once ROCm/aiter#6030 is in the aiter pin
            from sglang.srt.models.deepseek_common.amd.aiter_intree_tune import (
                install_aiter_intree_tune,
            )

            install_aiter_intree_tune()
            if envs.SGLANG_DSV4_DENSE_MXSCALE.get():
                set_dense_mxscale(True)
        self.config = config
        self.tp_size = get_parallel().tp_size
        self.quant_config = quant_config
        self.vision_parallel_group = None
        # ModelConfig sets the EPD roles; a bare checkpoint config has neither.
        self.encoder_only = getattr(config, "encoder_only", False)
        self.language_only = getattr(config, "language_only", False)
        if (self.encoder_only or self.language_only) and not dsv41_sm90_on("epd"):
            raise ValueError(
                "DeepSeek-V4.1 encoder disaggregation needs SGLANG_OPT_DSV41_SM90 "
                "on an SM90 GPU"
            )
        if self.encoder_only:
            self._init_encoder_only(config)
            return
        self.wo_a_fp8 = wo_a_fp8_gemm_enabled(quant_config)
        self.use_npu_arch35_mxfp8_wo_a = use_npu_arch35_mxfp8_wo_a(quant_config)
        self.wo_a_fp8_block32 = dsv41_attn_proj.wo_a_fp8_block32_enabled(quant_config)
        # The weight loader reads this after the build.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        # Image tokens reach the language model from its own tower, or as the
        # encoder's spans on a language-only (EPD) server, which builds no tower.
        self.takes_image_inputs = (
            config.model_type == "deepseek_v41"
            and config.vision_n_layers > 0
            and not getattr(config, "language_model_only", False)
        )
        self.vision = None
        if self.takes_image_inputs and not self.language_only:
            self.vision_parallel_group = local_vision_group(
                get_parallel(),
                get_moe_a2a_backend(),
                is_cuda=_is_cuda,
                distribute_images=get_mm().mm_enable_dp_encoder,
            )
            if (
                self.vision_parallel_group is not None
                and self.vision_parallel_group.world_size > 1
            ):
                self.select_image_cache_miss_encoder = functools.partial(
                    select_cached_image_encoder,
                    self.get_image_feature,
                    self.vision_parallel_group,
                )
            self._init_vision(config)
        self.model = DeepseekV4Model(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        if self.takes_image_inputs:
            self.model.cp_image_token_id = config.image_token_id
        self.pp_group = get_parallel().pp_group
        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                )
        else:
            self.lm_head = PPMissingLayer()
        self.fp8_lm_head_use = resolve_fp8_lm_head_use()
        self.logits_processor = LogitsProcessor(
            config,
            use_fp8_lm_head=self.fp8_lm_head_use.target and self.pp_group.is_last_rank,
        )
        # Owner-scattered CP input embedding (cp_shard_input_embeds).
        self.cp_embed_scatter = (
            _is_cuda and is_dsa_enable_prefill_cp() and dsv41_sm90_on("cp")
        )
        self.capture_aux_hidden_states = False
        get_attn_tp_context().init_context(config.q_lora_rank, is_dsa=True)

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
                for layer_id in range(self.model.start_layer, self.model.end_layer)
                if isinstance(
                    self.model.layers[layer_id].mlp, deepseek_v2.DeepseekV2MoE
                )
            }
        )

        # Expose start_layer/end_layer for model_runner PP support
        self.start_layer = self.model.start_layer
        self.end_layer = self.model.end_layer

        # update_weights_from_disk/_tensor/_distributed re-enter load_weights
        # mid-serving (RL refit sends many partial batches); the prewarm and
        # its barrier must only run on the first (startup) load.
        self._mhc_prewarmed_at_load = False
        self._share_mhc_prewarm = dsv41_sm90_on("startup")

    def _init_vision(self, config) -> None:
        args = SimpleNamespace(**vars(config), dim=config.hidden_size)
        self.vision = ViT(args)
        self.aligner = Aligner(args)
        self.image_start = nn.Parameter(torch.empty(config.hidden_size))
        self.image_end = nn.Parameter(torch.empty(config.hidden_size))
        self.image_newline = nn.Parameter(torch.empty(config.hidden_size))

    def _init_encoder_only(self, config) -> None:
        """EPD encode server: the vision tower alone, no language model."""
        if not (config.model_type == "deepseek_v41" and config.vision_n_layers > 0):
            raise ValueError(
                "--encoder-only needs a DeepSeek-V4.1 checkpoint with a vision tower"
            )
        self._init_vision(config)
        self.encoder_image_backend, self.encoder_cpu_patchify = resolve_image_backend()
        # The encode server runs this model's preprocessing off its event loop,
        # the images of a batch concurrently on a pool of single-threaded workers.
        self.encoder_media_processor_config = EncoderMediaProcessorConfig(
            preprocess_off_event_loop=True
        )
        self.encoder_image_pool = image_preprocess_pool(
            envs.SGLANG_ENCODER_PREPROC_WORKERS.get()
        )
        # DefaultModelLoader reads only the shards these patterns match.
        self.allow_patterns_overrides = vision_weight_allow_patterns(
            get_model().model_path
        )
        log_info_on_rank0(
            logger,
            f"DeepSeek-V4.1 encoder-only: image backend {self.encoder_image_backend}, "
            f"weight shards {self.allow_patterns_overrides or 'all'}",
        )

    @torch.inference_mode()
    def wants_prefill_autotune(self) -> bool:
        return getattr(self.config, "model_type", None) == "deepseek_v41"

    def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> int:
        """Tune resident MXFP8 linears for every M bucket up to ``num_tokens``.
        The quant method is called directly, so no TP collectives run and no
        request/KV/draft state is touched; the runner owns the autotune context."""
        if getattr(self.config, "model_type", None) != "deepseek_v41":
            return 0
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket_uncapped

        num_tokens = map_to_hybrid_bucket_uncapped(num_tokens)
        seen = set()
        # The backbone excludes vision and lm_head, whose prefill shapes differ.
        for layer in self.model.modules():
            method = getattr(layer, "quant_method", None)
            if not isinstance(method, Fp8LinearMethod):
                continue
            if not (method.use_mxfp8 or method.block_fp8_as_mxfp8):
                continue
            if method.block_fp8_as_mxfp8 and not getattr(
                layer, "block_fp8_mxfp8_ready", False
            ):
                # No swizzled MXFP8 scale buffer: these kept the block-FP8 fallback.
                continue
            backend = method.mxfp8_dense_backend
            if backend is None or not backend.is_flashinfer_cutedsl():
                continue
            if method.block_fp8_as_mxfp8:
                # Deterministic execution keeps its pinned tactic.
                method.mxfp8_prefill_autotune_min_tokens = 1
            weight = layer.weight
            if weight.numel() == 0:
                continue
            scale = layer.weight_scale_inv_swizzled
            key = (
                weight.shape,
                weight.stride(),
                weight.dtype,
                scale.shape,
                scale.stride(),
                scale.dtype,
            )
            if key in seen:
                continue
            seen.add(key)
            x = torch.zeros(
                (num_tokens, weight.shape[1]),
                dtype=dtype,
                device=weight.device,
            )
            method.apply(layer, x)
            del x
        if seen:
            logger.info(
                "FlashInfer prefill autotune: %d MXFP8 weight layouts at M=%d.",
                len(seen),
                num_tokens,
            )
        return len(seen)

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    def pad_input_ids(self, input_ids: array, mm_inputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items, *, local_only=False):
        """Return complete spans for the shared MM cache and chunk scheduler."""

        device, dtype = self.image_start.device, self.image_start.dtype
        spans = encode_images_parallel(
            items,
            self._encode_image_span,
            group=None if local_only else self.vision_parallel_group,
            downsample_ratio=self.config.vision_downsample_ratio,
            hidden_size=self.config.hidden_size,
            device=device,
            dtype=dtype,
        )
        # The encode server slices one [rows, hidden] tensor by its token counts.
        return torch.cat(spans) if self.encoder_only else spans

    def _encode_image_span(self, item):
        device, dtype = self.image_start.device, self.image_start.dtype
        h, w = int(item.n_vit_h), int(item.n_vit_w)
        pixels = torch.as_tensor(item.feature, device=device)
        plan = item.model_specific_data.get(GPU_PLAN_KEY)
        patches = (
            materialize_image_gpu(pixels, plan).to(dtype)
            if plan is not None
            else pixels.to(dtype)
        )
        features = self.aligner(self.vision(patches, h, w), h, w)
        r = self.config.vision_downsample_ratio
        n_llm_h, n_llm_w = (h + r - 1) // r, (w + r - 1) // r
        if self.vision.fused:
            return pack_vision_span(
                features.to(dtype),
                self.image_start,
                self.image_newline,
                self.image_end,
                n_llm_h,
                n_llm_w,
            )
        types = image_token_types(n_llm_h, n_llm_w).to(device)
        span = torch.empty(
            (len(types), self.config.hidden_size), device=device, dtype=dtype
        )
        span[types == 0] = self.image_start
        span[types == 1] = features.to(dtype)
        span[types == 2] = self.image_newline
        span[types == 3] = self.image_end
        return span

    def preprocess_mm_for_encoder(self, mm_data, modality, config):
        """Encode-server preprocessing into the local V4.1 processor's items."""
        if modality != Modality.IMAGE:
            raise ValueError("DeepSeek-V4.1 encoder mode supports image input only")
        return prepare_encoder_images(
            mm_data,
            hf_config=self.config,
            backend=self.encoder_image_backend,
            cpu_patchify=self.encoder_cpu_patchify,
            executor=self.encoder_image_pool,
        )

    def preprocess_mm_meta_for_encoder(self, mm_data, modality, config):
        """/preprocess_meta: preprocess_mm_for_encoder's grids and token counts
        from the image headers (raw bytes), without decoding."""
        if modality != Modality.IMAGE:
            raise ValueError("DeepSeek-V4.1 encoder mode supports image input only")
        return encoder_image_meta(
            mm_data,
            hf_config=self.config,
            apply_exif_orientation=self.encoder_media_processor_config.apply_exif_orientation,
        )

    def _prepare_mm_embeddings(self, input_ids, forward_batch):
        # Keep scheduler hash IDs intact: the shared embedder clamps its input in place.
        input_embeds, _ = embed_mm_inputs(
            mm_inputs_list=[
                item if item is not None else MultimodalInputs(mm_items=[])
                for item in forward_batch.mm_inputs
            ],
            extend_prefix_lens=forward_batch.extend_prefix_lens_cpu,
            extend_seq_lens=forward_batch.extend_seq_lens_cpu,
            input_ids=input_ids.clone(),
            input_embedding=self.get_input_embeddings(),
            multimodal_model=self,
        )
        forward_batch.mm_input_embeds = input_embeds
        return input_embeds

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def set_dspark_layers_to_capture(self, layer_ids: List[int]) -> None:
        if not self.pp_group.is_last_rank:
            return
        if layer_ids is None:
            raise ValueError(
                "DSPARK requires explicit layer_ids for aux hidden capture."
            )
        self.capture_aux_hidden_states = True
        self.model.dspark_layers_to_capture = list(layer_ids)

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        """V4 only fuses when explicitly asked to, and then the checkpoint must
        carry exactly one shared expert. Asked once per model role, before the
        model is built."""
        # Need to disable if quant precision mismatch, even if
        # --enforce-shared-experts-fusion is specified
        if quant_config is not None and not quant_config.can_fuse_shared_expert():
            return (
                "Quantization keeps shared experts at a higher precision than the "
                "routed experts, so they cannot be fused into the quantized "
                "routed-expert path."
            )
        if get_parallel().moe_ep_size > 1 and not uses_per_rank_fused_shared_slots():
            return (
                "Expert parallelism keeps only a slice of the routed experts on "
                "each rank, so the fused shared expert cannot be appended to the "
                "routed weight tensor (only DeepEP/MegaMOE per-rank shared slots "
                "support fusion under EP)."
            )
        if not get_exec().moe.enforce_shared_experts_fusion:
            return "Config does not support fused shared expert(s)."
        if hf_config.n_shared_experts != 1:
            raise ValueError(
                "DeepSeek V4 shared-experts fusion expects exactly one shared "
                f"expert, but got n_shared_experts={hf_config.n_shared_experts}."
            )
        return None

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        """Shared experts fused as routed slots when fusion is on."""
        return hf_config.n_shared_experts or 0

    def prepare_cp_logits_inputs(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> CPLogitsInputs:
        if not (
            self.capture_aux_hidden_states
            and self.model.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return CPLogitsInputs(input_ids, forward_batch)

        tail = get_attn_backend().tail_forward_metadata.late_layer_tail
        if tail is None:
            raise RuntimeError("CP bounded-tail logits require prepared tail metadata")
        logits_metadata = _late_layer_tail_logits_metadata(forward_batch, tail)
        return CPLogitsInputs(tail.rows(input_ids), logits_metadata, tail.token_indices)

    def cp_shard_input_embeds(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """This CP rank's shard of the chunk's input embedding, built without
        embedding the whole chunk; None: embed the chunk and shard it."""
        if self._embeds_prompt_images(forward_batch):
            # Place local ViT or disaggregated encoder spans into the full
            # chunk before its token rows are split across CP ranks.
            input_embeds = self._prepare_mm_embeddings(input_ids, forward_batch)
            return cp_shard_hidden_states(input_embeds, forward_batch)
        if not self.cp_embed_scatter:
            return None
        return cp_shard_input_embeds(self.model.embed_tokens, input_ids, forward_batch)

    @staticmethod
    def _model_takes_image_inputs(model) -> bool:
        if hasattr(model, "takes_image_inputs"):
            return bool(model.takes_image_inputs)
        return getattr(model, "vision", None) is not None

    def _embeds_prompt_images(self, forward_batch: ForwardBatch) -> bool:
        return (
            DeepseekV4ForCausalLM._model_takes_image_inputs(self)
            and not forward_batch.forward_mode.is_decode()
            and not forward_batch.forward_mode.is_target_verify()
            and forward_batch.mm_inputs is not None
            and any(x is not None for x in forward_batch.mm_inputs)
        )

    def prepare_language_model_inputs(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare full-sequence image embeddings and model IDs before CP splits.

        Scheduler hash IDs stay intact for multimodal cache keys; the language
        model uses image_token_id for Engram masking and visual MoE routing.
        """
        if DeepseekV4ForCausalLM._embeds_prompt_images(self, forward_batch):
            if input_embeds is not None:
                raise ValueError("Cannot combine input_embeds and image inputs")
            input_embeds = self._prepare_mm_embeddings(input_ids, forward_batch)
        if DeepseekV4ForCausalLM._model_takes_image_inputs(self) and not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            # Decode/verify IDs are already vocabulary IDs; remap prompt image
            # hashes for Engram and routing.
            input_ids = input_ids.masked_fill(
                input_ids >= MM_PAD_SHIFT_VALUE, self.config.image_token_id
            )

        return input_ids, input_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        input_ids, input_embeds = self.prepare_language_model_inputs(
            input_ids, forward_batch, input_embeds
        )
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            hidden_states = self.model.forward(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        if not self.pp_group.is_last_rank:
            return hidden_states

        return self._postprocess_output(hidden_states, input_ids, forward_batch)

    def _get_dspark_prefill_tail(self, forward_batch):
        if (
            self.capture_aux_hidden_states
            and self.model.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return get_attn_backend().tail_forward_metadata.late_layer_tail
        return None

    @staticmethod
    def _gather_cp_output_item(item, forward_batch, stream):
        gather_fn = (
            _cp_utils.cp_gather_after_forward
            if cp_gather_after_forward is _DEFAULT_CP_GATHER_AFTER_FORWARD
            else cp_gather_after_forward
        )
        if isinstance(item, list):
            return [gather_fn(x, forward_batch, stream) for x in item]
        return gather_fn(item, forward_batch, stream)

    def postprocess_cp_output(self, hidden_states, forward_batch):
        """Gather the model's output layout before logits and DSpark KV injection."""
        tail = self._get_dspark_prefill_tail(forward_batch)
        full_cp_metadata = forward_batch.attn_cp_metadata
        if tail is not None:
            if tail.cp_metadata is None or tail.global_token_indices is None:
                raise RuntimeError(
                    "CP bounded replay output is missing its tail layout"
                )
            forward_batch.attn_cp_metadata = tail.cp_metadata
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        capture_mode = getattr(forward_batch, "capture_hidden_mode", None)
        hidden_only = (
            getattr(forward_batch, "encoder_swa_replay", False)
            and capture_mode is not None
            and capture_mode.is_full()
            and aux_hidden_states is not None
        )
        try:
            stream = torch.cuda.current_stream()
            if not hidden_only:
                hidden_states = self._gather_cp_output_item(
                    hidden_states, forward_batch, stream
                )
            if aux_hidden_states is not None:
                aux_hidden_states = self._gather_cp_output_item(
                    aux_hidden_states, forward_batch, stream
                )
        finally:
            forward_batch.attn_cp_metadata = full_cp_metadata
        if hidden_only:
            return LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=pack_aux_hidden_states(aux_hidden_states),
                hidden_states_token_indices=(
                    tail.global_token_indices if tail is not None else None
                ),
            )
        if self.capture_aux_hidden_states:
            hidden_states = hidden_states, aux_hidden_states
        return self._postprocess_output(
            hidden_states, forward_batch.input_ids, forward_batch
        )

    def _postprocess_output(self, hidden_states, input_ids, forward_batch):
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        hidden_states, pre_hc_head = hidden_states

        logits_metadata = forward_batch
        tail = self._get_dspark_prefill_tail(forward_batch)
        token_indices = None
        if tail is not None:
            # CP output has been gathered into compact global request order.
            # Ordinary prefill retains the rank-local/graph tail selector.
            token_indices = tail.global_token_indices
            input_ids = (
                input_ids[token_indices]
                if token_indices is not None
                else tail.rows(input_ids)
            )
            if token_indices is None:
                token_indices = tail.token_indices
            if tail.real_rows_count is not None:
                # Fixed-capacity tail block from the prefill CUDA graph: drop padding.
                n = tail.real_rows_count
                input_ids = input_ids[:n]
                hidden_states = hidden_states[:n]
                pre_hc_head = pre_hc_head[:n]
                token_indices = token_indices[:n]
                if aux_hidden_states is not None:
                    aux_hidden_states = aux_hidden_states[:n]
            logits_metadata = _late_layer_tail_logits_metadata(forward_batch, tail)

        output = self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            logits_metadata,
            aux_hidden_states,
            hidden_states_before_norm=(
                None if aux_hidden_states is not None else pre_hc_head
            ),
        )
        if tail is not None:
            output.hidden_states_token_indices = token_indices
        return output

    def _dspark_late_layer_tail(
        self, forward_batch: ForwardBatch
    ) -> Optional[LateLayerTail]:
        """The late-layer tail when the body returns its rows instead of the extend's:
        DSpark under decoder SWA bounded replay (see DeepseekV4Model._forward_impl)."""
        return self._get_dspark_prefill_tail(forward_batch)

    def logits_from_cp_hidden_states(
        self,
        hidden_states: Tuple[torch.Tensor, torch.Tensor],
        aux_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> LogitsProcessorOutput:
        """Prefill CP: gather the body's rank-local outputs, then run the logits step."""
        tail = self._dspark_late_layer_tail(forward_batch)
        extend_cp_metadata = forward_batch.attn_cp_metadata
        token_indices = None
        if tail is not None:
            # Each rank holds its share of the tail rows, padded per tail.cp_metadata.
            forward_batch.attn_cp_metadata = tail.cp_metadata
        capture_mode = getattr(forward_batch, "capture_hidden_mode", None)
        hidden_only = (
            getattr(forward_batch, "encoder_swa_replay", False)
            and capture_mode is not None
            and capture_mode.is_full()
            and aux_hidden_states is not None
        )
        try:
            stream = torch.cuda.current_stream()
            if not hidden_only:
                hidden_states, pre_hc_head = self._gather_cp_output_item(
                    hidden_states, forward_batch, stream
                )
            if aux_hidden_states is not None:
                aux_hidden_states = self._gather_cp_output_item(
                    aux_hidden_states, forward_batch, stream
                )
            if tail is not None:
                # tail.token_indices index this rank's interleaved shard; DSpark
                # needs the extend row of every gathered tail row.
                parallel = get_parallel()
                token_indices = self._gather_cp_output_item(
                    tail.token_indices * parallel.attn_cp_size + parallel.attn_cp_rank,
                    forward_batch,
                    stream,
                )
        finally:
            forward_batch.attn_cp_metadata = extend_cp_metadata

        if hidden_only:
            # DSpark restoration consumes auxiliary states only. Gathering the
            # final normalized hidden and mHC streams would never be read.
            return LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=pack_aux_hidden_states(aux_hidden_states),
                hidden_states_token_indices=token_indices,
            )
        if tail is None:
            return self.logits_processor(
                forward_batch.input_ids,
                hidden_states,
                self.lm_head,
                forward_batch,
                aux_hidden_states,
                hidden_states_before_norm=(
                    None if aux_hidden_states is not None else pre_hc_head
                ),
            )
        output = self.logits_processor(
            forward_batch.input_ids[token_indices],
            hidden_states,
            self.lm_head,
            _late_layer_tail_logits_metadata(forward_batch, tail),
            aux_hidden_states,
        )
        output.hidden_states_token_indices = token_indices
        return output

    def _setup_fp8_wo_a_scales(self, is_nextn: bool) -> None:
        if _FP8_WO_A_UE8M0:
            from deep_gemm import transform_sf_into_required_layout

        if is_nextn:
            layers = [self.model.decoder]
        else:
            layers = [
                self.model.layers[layer_id]
                for layer_id in range(self.model.start_layer, self.model.end_layer)
            ]
        for layer in layers:
            attn = layer.self_attn
            G = attn.n_local_groups
            R = attn.o_lora_rank
            D = attn.wo_a.weight.shape[1]

            if _wo_a_weight_scale_to_e8m0 is not None:
                # ROCm: aiter's mxscale GEMM reads uint8 e8m0 block scales, and
                # requantizes the weight when the checkpoint's scales are not
                # already powers of two. It starts from the row-major weight
                # (and applies the layout its kernel reads itself), so check the
                # linear method honoured keep_plain_weight_layout: a preshuffled
                # weight has the same shape, dtype and strides and would only
                # show up as garbage output.
                assert not getattr(attn.wo_a, "aiter_bpreshuffled", False), (
                    "DSV4 wo_a was B-preshuffled by the fp8 linear method; the "
                    "aiter mxscale absorb GEMM needs the row-major weight"
                )
                weight, scale = _wo_a_weight_scale_to_e8m0(
                    attn.wo_a.weight.data,
                    attn.wo_a.weight_scale_inv.data,
                    G,
                    R,
                )
                attn.wo_a.weight.data = weight.view(G * R, D)
                attn.wo_a.weight_scale_inv.data = scale
                attn.wo_a.weight_scale_inv.format_ue8m0 = True
                continue

            raw_scale = attn.wo_a.weight_scale_inv.data.view(G, R // 128, D // 128)
            if _FP8_WO_A_UE8M0:
                attn.wo_a.weight_scale_inv.data = transform_sf_into_required_layout(
                    raw_scale,
                    mn=R,
                    k=D,
                    recipe=(1, 128, 128),
                    num_groups=G,
                    is_sfa=False,
                )
                attn.wo_a.weight_scale_inv.format_ue8m0 = True
            else:
                attn.wo_a.weight_scale_inv.data = raw_scale.contiguous()
                attn.wo_a.weight_scale_inv.format_ue8m0 = False

    def _load_npu_engram_gate_basis(self) -> None:
        """Load the ModelSlim sidecar once, shared by this rank's Engram layers."""
        if (
            not _is_npu
            or self.quant_config is None
            or self.quant_config.get_name() != "modelslim"
        ):
            return
        rotation = getattr(self.config, "engram_rotation_config", None)
        if not rotation:
            return
        expected = {
            "value_projection_rotated": True,
            "value_basis": "quarot_global",
            "key_and_gate_basis": "original",
            "runtime_delta_rotation": False,
        }
        if not isinstance(rotation, dict) or any(
            rotation.get(key) != value for key, value in expected.items()
        ):
            raise ValueError(f"Unsupported ModelSlim Engram rotation: {rotation}")
        if getattr(self.model, "engram_gate_basis", None) is not None:
            return
        engram = next(
            (
                layer.engram
                for layer in self.model.layers
                if getattr(layer, "engram", None) is not None
            ),
            None,
        )
        if engram is None:
            return
        if engram.q_weight.is_meta:
            raise ValueError("Load Engram weights before loading the gate rotation")

        from pathlib import Path

        from safetensors import safe_open

        from sglang.srt.runtime_context import get_context, get_model

        if get_context().is_config_namespace_published("model"):
            from sglang.srt.model_loader.loader import loaded_checkpoint_files

            # A checkpoint's config can still name a different, existing directory.
            config = get_model()
            loaded = loaded_checkpoint_files(config.model_path, config.revision)
            model_path = loaded[0] if loaded is not None else config.model_path
        else:
            model_path = getattr(self.config, "_name_or_path", None)
        if not model_path:
            raise ValueError("ModelSlim Engram rotation requires the checkpoint path")
        path = Path(model_path) / "optional" / "quarot.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"ModelSlim Engram rotation requires {path}")
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            if "global_rotation" not in tensors.keys():
                raise ValueError(f"Missing global_rotation in {path}")
            basis = tensors.get_tensor("global_rotation")
        dim = self.config.hidden_size
        if basis.shape != (dim, dim) or not basis.is_floating_point():
            raise ValueError(
                f"global_rotation must be a floating-point [{dim}, {dim}] tensor"
            )
        basis = basis.float()
        if not torch.isfinite(basis).all():
            raise ValueError("global_rotation contains non-finite values")
        self.model.register_buffer(
            "engram_gate_basis",
            basis.to(device=engram.q_weight.device),
            persistent=False,
        )
        logger.info("Loaded ModelSlim Engram gate rotation from %s", path)

    def post_load_weights(self, is_nextn=False, weight_names=None):
        if self.wo_a_fp8:
            self._setup_fp8_wo_a_scales(is_nextn)
        # The DSpark draft shares this head; building its FP8 copy here, before the
        # KV pool is sized, keeps the copy out of the draft's capture headroom.
        if (
            not is_nextn
            and (self.logits_processor.use_fp8_lm_head or self.fp8_lm_head_use.draft)
            and self.pp_group.is_last_rank
        ):
            attach_fp8_lm_head(self.lm_head, use=self.fp8_lm_head_use)

        for module in self.modules():
            if isinstance(module, MQALayer):
                module.setup_mega_attention()

        if is_nextn:
            return
        self._load_npu_engram_gate_basis()
        for layer_id in range(self.model.start_layer, self.model.end_layer):
            layer = self.model.layers[layer_id]
            self_attn = layer.self_attn
            if (
                self_attn.compress_ratio in (4, 128)
                and not self_attn.compressor.ape_converted
            ):
                self_attn.compressor.apply_ape_hotfix()
            if (
                self_attn.compress_ratio == 4
                and not self_attn.indexer.compressor.ape_converted
            ):
                self_attn.indexer.compressor.apply_ape_hotfix()
            self_attn.refresh_attn_sink_cache()
            layer.refresh_mhc_norm_weight_cache()
        layers = self.model.layers
        for i, layer in enumerate(layers):
            if isinstance(layer, DeepseekV4PlatformDecoderLayer):
                layer.bind_next(layers[i + 1] if i + 1 < len(layers) else None)

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.moe.mega_moe import (
            build_mega_moe_shared_weights,
            should_fuse_mega_moe_shared_experts,
        )

        # The only deployments whose fused-collective gates can fire; registration
        # must happen eagerly here, before graph capture.
        if get_platform().is_blackwell and mhc.fused_mhc_tp_ok(get_parallel().tp_size):
            from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
                register_fused_all_reduce_comm,
            )

            register_fused_all_reduce_comm()

        for module in self.modules():
            if isinstance(
                module, deepseek_v2.DeepseekV2MoE
            ) and should_fuse_mega_moe_shared_experts(module):
                module.mega_shared_l1_weights, module.mega_shared_l2_weights = (
                    build_mega_moe_shared_weights(module.shared_experts)
                )

        merged_wqb_count = 0
        for module in self.modules():
            if (
                isinstance(module, MQALayer)
                and module._maybe_build_merged_wqb_indexer() is not None
            ):
                merged_wqb_count += 1
        if merged_wqb_count > 0 and _is_cuda:
            torch.cuda.empty_cache()

        if _is_gfx95_supported:
            # only MQALayer routes wo_b through _hip.fused_wo_b
            _hip.prepare_fused_wo_b(
                [m.wo_b for m in self.modules() if isinstance(m, MQALayer)]
            )

    @torch.no_grad()
    def _prewarm_vision_kernels(self) -> None:
        """Compile the fused ViT and span kernels before the first image arrives."""
        self.vision.prewarm_fused_kernels()
        # The span kernel specializes on the hidden size and dtype only.
        features = torch.zeros(
            (4, self.config.hidden_size),
            device=self.image_start.device,
            dtype=self.image_start.dtype,
        )
        pack_vision_span(
            features, self.image_start, self.image_newline, self.image_end, 2, 2
        )
        torch.cuda.synchronize(self.image_start.device)
    def _prewarm_mhc_kernels(self) -> None:
        """One-shot MHC JIT prewarm at load time, synced across ranks.

        Runs before any forward so the compile burst stays off the serving
        path; the barrier keeps ranks from proceeding while a peer is still
        compiling. The early returns below must stay rank-uniform.

        With _share_mhc_prewarm the ranks of a node, which share the on-disk
        JIT caches, each compile their share of the kernels first and, after a
        barrier, load the rest.
        """
        if self._mhc_prewarmed_at_load:
            return
        self._mhc_prewarmed_at_load = True
        if _is_npu or _is_xpu or not envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get():
            return
        layer = next(
            (m for m in self.model.layers if isinstance(m, DeepseekV4DecoderLayer)),
            None,
        )
        if layer is None:
            return

        from sglang.kernels.ops.layernorm.mhc import (
            mhc_post,
            prewarm_mhc_pre,
            prewarm_mhc_pre_sharded,
        )

        tp_group = get_parallel().tp_group
        share = (0, 1)
        if self._share_mhc_prewarm:
            hosts = tp_group.all_gather_object(socket.gethostname())
            me = tp_group.rank_in_group
            node_ranks = [r for r, host in enumerate(hosts) if host == hosts[me]]
            share = (node_ranks.index(me), len(node_ranks))

        tic = time.perf_counter()
        residual = torch.zeros(
            (1, layer.hc_mult, layer.hidden_size),
            dtype=torch.bfloat16,
            device=layer.hc_attn_fn.device,
        )
        pre_kwargs = dict(
            # Template carrying dtype/device; buckets allocate their own sizes.
            residual=residual,
            fn=layer.hc_attn_fn,
            hc_scale=layer.hc_attn_scale,
            hc_base=layer.hc_attn_base,
            rms_eps=layer.rms_norm_eps,
            hc_pre_eps=layer.hc_eps,
            hc_sinkhorn_eps=layer.hc_eps,
            hc_post_mult_value=MHC_POST_MULT_VALUE,
            sinkhorn_repeat=layer.hc_sinkhorn_iters,
            n_splits=1,
            n_splits_pre=32,
            norm_weight=layer.input_layernorm.weight.data,
            norm_eps=layer.input_layernorm.variance_epsilon,
        )

        def run_mhc_post() -> None:
            mhc_post(
                x=residual.new_zeros((1, layer.hidden_size)),
                residual=residual,
                post_layer_mix=torch.zeros(
                    (1, layer.hc_mult, 1),
                    dtype=torch.float32,
                    device=residual.device,
                ),
                comb_res_mix=torch.zeros(
                    (1, layer.hc_mult, layer.hc_mult),
                    dtype=torch.float32,
                    device=residual.device,
                ),
            )

        if self._share_mhc_prewarm:
            num_buckets = prewarm_mhc_pre_sharded(**pre_kwargs, bucket_share=share)
            # mhc_post is one more kernel, taken by the next rank in the bucket rotation.
            if num_buckets % share[1] == share[0]:
                run_mhc_post()
        else:
            prewarm_mhc_pre(**pre_kwargs)
            run_mhc_post()
        torch.cuda.synchronize()
        compile_secs = time.perf_counter() - tic
        if self._share_mhc_prewarm:
            tp_group.barrier()
            sync_secs = time.perf_counter() - tic - compile_secs
            prewarm_mhc_pre_sharded(**pre_kwargs)
            run_mhc_post()
            torch.cuda.synchronize()
        # Runs before init_memory_pool(); don't let transients skew pool sizing.
        torch.cuda.empty_cache()
        tp_group.barrier()
        if self._share_mhc_prewarm:
            logger.info(
                "DeepSeek V4 MHC prewarm at load: compile share %d/%d %.1fs, "
                "rank sync +%.1fs, load all +%.1fs",
                share[0],
                share[1],
                compile_secs,
                sync_secs,
                time.perf_counter() - tic - compile_secs - sync_secs,
            )
        else:
            logger.info(
                "DeepSeek V4 MHC prewarm at load: compile %.1fs, rank sync +%.1fs",
                compile_secs,
                time.perf_counter() - tic - compile_secs,
            )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn=False):
        if self.encoder_only:
            self._load_encoder_only_weights(weights)
            return
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()

        if is_nextn:
            if hasattr(self.config, "num_nextn_predict_layers"):
                num_nextn_layers = self.config.num_nextn_predict_layers
                assert num_nextn_layers == 1, "Only 1 nextn layer is supported"
                nextn_layer_id = (
                    0
                    if self.config.num_hidden_layers == 1
                    else self.config.num_hidden_layers
                )
            else:
                raise ValueError("num_nextn_predict_layers is not in the config")

        # Must mirror MQALayer.__init__'s `quantize_wo_a`: dequantizing wo_a here
        # while the layer allocated an FP8 parameter (or vice versa) fails the
        # weight loader's dtype check.
        if not (
            self.wo_a_fp8 or self.wo_a_fp8_block32 or self.use_npu_arch35_mxfp8_wo_a
        ):
            weights = _prepare_deepseek_v4_weights(weights, self.quant_config)

        stacked_params_mapping = DEEPSEEK_V4_STACKED_PARAMS_MAPPING

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )

        if is_wint4afp8_or_wint4a16_config(self.quant_config):
            expert_params_mapping += FusedMoE.make_expert_input_scale_params_mapping(
                num_experts=self.config.n_routed_experts
            )

        cache_compressor_weight = {}
        COMPRESSOR_PART = ".compressor.w"

        cache_wqkv_a_weight: dict[str, dict[str, torch.Tensor]] = {}
        skipped_by_group: dict[str, int] = {}
        # V4 checkpoints must load every compressor / indexer tensor.
        is_dsv41 = getattr(self.config, "model_type", None) == "deepseek_v41"

        def auto_weight_loader(module):
            return getattr(module, "weight_loader", default_weight_loader)

        if is_nextn:
            nextn_layer_prefix = f"model.layers.{nextn_layer_id}"
            nextn_spec_weight_names_out_of_layer = [
                "shared_head.norm",
                "shared_head.head",
                "embed_tokens",
                ".e_proj",
                "h_proj",
                "enorm",
                "hnorm",
                "hc_head_base",
                "hc_head_fn",
                "hc_head_scale",
            ]

        if self.num_fused_shared_experts > 0:
            assert self.num_fused_shared_experts == 1
            log_info_on_rank0(logger, "Shared experts fusion optimization enabled.")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            weight_names = []
            for name, loaded_weight in weights:
                if (
                    (self.wo_a_fp8 or self.use_npu_arch35_mxfp8_wo_a)
                    and name.endswith(".wo_a.weight")
                    and loaded_weight.dtype != torch.float8_e4m3fn
                ):
                    raise ValueError(
                        f"FP8 wo_a is enabled but {name} has "
                        f"dtype {loaded_weight.dtype}, expected "
                        "torch.float8_e4m3fn. This checkpoint does not provide "
                        "a supported fp8-quantized wo_a."
                    )
                if (
                    self.wo_a_fp8_block32
                    and name.endswith(".wo_a.weight")
                    and loaded_weight.dtype != torch.float8_e4m3fn
                ):
                    raise ValueError(
                        f"The SM90 attn_proj FP8 wo_a needs {name} in "
                        f"torch.float8_e4m3fn, got {loaded_weight.dtype}; rerun "
                        "with SGLANG_OPT_DSV41_SM90_DISABLE=attn_proj."
                    )
                try:
                    use_async_loading = should_async_load(loaded_weight)

                    name = remap_weight_name_to_dpsk_hf_format(
                        name,
                        is_nextn=is_nextn,
                        num_hidden_layers=self.config.num_hidden_layers,
                    )
                    if _is_npu:
                        name = name.replace("weight_packed", "weight")

                    # V4.1 checkpoint tensors with no module in the text model yet.
                    skip_group = None
                    if not is_dsv41:
                        pass
                    elif self.vision is None and name.startswith(
                        VISION_WEIGHT_PREFIXES
                    ):
                        skip_group = "vision"
                    elif not self.takes_image_inputs and name.endswith(
                        ".gate.e_score_correction_bias_vl"
                    ):
                        skip_group = "gate.bias_vl"
                    if skip_group is not None:
                        skipped_by_group[skip_group] = (
                            skipped_by_group.get(skip_group, 0) + 1
                        )
                        continue

                    layer_id = get_layer_id(name)
                    if (
                        layer_id is not None
                        and hasattr(self.model, "start_layer")
                        and (
                            layer_id < self.model.start_layer
                            or layer_id >= self.model.end_layer
                        )
                    ):
                        continue
                    if (
                        self.num_fused_shared_experts > 0
                        and "mlp.shared_experts" in name
                    ):
                        name = name.replace(
                            "mlp.shared_experts",
                            f"mlp.experts.{self.config.n_routed_experts}",
                        )

                    weight_names.append(name)

                    if not is_nextn:
                        if hasattr(self.config, "num_nextn_predict_layers"):
                            num_nextn_layers = self.config.num_nextn_predict_layers
                            if num_nextn_layers > 0 and name.startswith("model.layers"):
                                name_list = name.split(".")
                                if (
                                    len(name_list) >= 3
                                    and int(name_list[2])
                                    >= self.config.num_hidden_layers
                                ):
                                    continue

                            if name.startswith("mtp"):
                                continue
                    else:
                        if "shared_head.head" in name or "embed_tokens" in name:
                            continue

                        if not name.startswith(nextn_layer_prefix):
                            continue

                        in_decoder = True
                        for weight_name in nextn_spec_weight_names_out_of_layer:
                            if weight_name in name:
                                in_decoder = False
                                name = name.replace(nextn_layer_prefix, "model")
                                break

                        if in_decoder:
                            name = name.replace(nextn_layer_prefix, "model.decoder")

                    if "rotary_emb.inv_freq" in name:
                        continue
                    for param_name, weight_name, shard_id in stacked_params_mapping:
                        if weight_name not in name:
                            continue
                        if ("mlp.experts." in name) and name not in params_dict:
                            continue
                        name = name.replace(weight_name, param_name)
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        if name not in params_dict and name.startswith("mtp"):
                            break
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        maybe_executor_submit(
                            executor=executor,
                            futures=futures,
                            use_async=use_async_loading,
                            func=weight_loader,
                            func_args=(param, loaded_weight, shard_id),
                        )
                        loaded_params.add(name)
                        break
                    else:
                        skip_unmaterialized_expert_param = False
                        for mapping in expert_params_mapping:
                            param_name, weight_name, expert_id, shard_id = mapping
                            if weight_name not in name:
                                continue
                            resolved_name = name.replace(weight_name, param_name)
                            if resolved_name not in params_dict:
                                skip_unmaterialized_expert_param = True
                                continue
                            param = params_dict[resolved_name]
                            weight_loader = param.weight_loader
                            maybe_executor_submit(
                                executor=executor,
                                futures=futures,
                                use_async=use_async_loading,
                                func=weight_loader,
                                func_args=(
                                    param,
                                    loaded_weight,
                                    resolved_name,
                                ),
                                func_kwargs={
                                    "shard_id": shard_id,
                                    "expert_id": expert_id,
                                },
                            )
                            loaded_params.add(resolved_name)
                            break
                        else:
                            if skip_unmaterialized_expert_param:
                                continue
                            if name.endswith(".bias") and name not in params_dict:
                                continue
                            if (
                                ".embed_tokens." in name
                                and not self.pp_group.is_first_rank
                            ):
                                continue
                            if (
                                name == "model.norm.weight"
                                and not self.pp_group.is_last_rank
                            ):
                                continue
                            if (
                                name.startswith("model.hc_head_")
                                or name == "lm_head.weight"
                            ) and not self.pp_group.is_last_rank:
                                continue
                            elif (
                                COMPRESSOR_PART in name
                                and ".wkv_gate." not in name
                                and (name.rsplit(".", 2)[0] + ".wkv_gate.weight")
                                in params_dict
                            ):
                                # Split-projection modules load per parameter instead.
                                is_kv = name.endswith(".wkv.weight")
                                is_wgate = name.endswith(".wgate.weight")
                                assert is_kv != is_wgate
                                key = name.rsplit(".", 2)[0]
                                assert key.endswith(".compressor")
                                if key not in cache_compressor_weight:
                                    cache_compressor_weight[key] = (
                                        is_kv,
                                        _clone_if_runai_streamed_tensor(loaded_weight),
                                    )
                                else:
                                    assert key in cache_compressor_weight
                                    cached_is_kv, cached_weight = (
                                        cache_compressor_weight[key]
                                    )
                                    assert cached_is_kv != is_kv
                                    kv = loaded_weight if is_kv else cached_weight
                                    wgate = loaded_weight if is_wgate else cached_weight
                                    fused_weight = torch.cat([kv, wgate], dim=0)
                                    param_name = key + ".wkv_gate.weight"
                                    param = params_dict[param_name]
                                    weight_loader = auto_weight_loader(param)
                                    maybe_executor_submit(
                                        executor=executor,
                                        futures=futures,
                                        use_async=use_async_loading,
                                        func=weight_loader,
                                        func_args=(param, fused_weight),
                                    )
                                    loaded_params.add(param_name)
                                    cache_compressor_weight.pop(key)
                            elif (
                                ".compressor." not in name
                                and ".engram." not in name
                                and name.replace(".wq_a.", ".wqkv_a.").replace(
                                    ".wkv.", ".wqkv_a."
                                )
                                in params_dict
                                and (
                                    name.endswith(".wq_a.weight")
                                    or name.endswith(".wq_a.weight_scale_inv")
                                    or name.endswith(".wkv.weight")
                                    or name.endswith(".wkv.weight_scale_inv")
                                    or name.endswith(".wq_a.qweight")
                                    or name.endswith(".wkv.qweight")
                                    or name.endswith(".wq_a.qweight_type")
                                    or name.endswith(".wkv.qweight_type")
                                )
                            ):
                                is_q = ".wq_a." in name
                                param_name = name.replace(
                                    ".wq_a." if is_q else ".wkv.", ".wqkv_a."
                                )
                                bucket = cache_wqkv_a_weight.setdefault(param_name, {})
                                shard_key = "q" if is_q else "kv"
                                assert (
                                    shard_key not in bucket
                                ), f"duplicate shard {shard_key} for {param_name}"
                                bucket[shard_key] = _clone_if_runai_streamed_tensor(
                                    loaded_weight
                                )
                                if len(bucket) == 2:
                                    fused_weight = _fuse_deepseek_v4_wqkv_a_pair(
                                        param_name, bucket
                                    )
                                    param = params_dict[param_name]
                                    weight_loader = auto_weight_loader(param)
                                    maybe_executor_submit(
                                        executor=executor,
                                        futures=futures,
                                        use_async=use_async_loading,
                                        func=weight_loader,
                                        func_args=(param, fused_weight),
                                    )
                                    loaded_params.add(param_name)
                                    cache_wqkv_a_weight.pop(param_name)
                            else:
                                if (
                                    "k_scale" in name or "v_scale" in name
                                ) and name not in params_dict:
                                    for scale in ["k_scale", "v_scale"]:
                                        if scale in name:
                                            name = name.replace(
                                                f"{scale[0]}_proj", "attn_mqa"
                                            )
                                            break
                                if name not in params_dict:
                                    if not name.startswith("mtp"):
                                        logger.warning(
                                            f"{name} not found in params_dict."
                                        )
                                    continue
                                param = params_dict[name]

                                weight_loader = auto_weight_loader(param)
                                maybe_executor_submit(
                                    executor=executor,
                                    futures=futures,
                                    use_async=use_async_loading,
                                    func=weight_loader,
                                    func_args=(param, loaded_weight),
                                )
                                loaded_params.add(name)
                except Exception as e:
                    e.add_note(f"{name=} {loaded_weight.shape=}")
                    raise

            for future in concurrent.futures.as_completed(futures):
                future.result()

        assert len(cache_compressor_weight) == 0
        assert len(cache_wqkv_a_weight) == 0, cache_wqkv_a_weight.keys()
        if skipped_by_group:
            log_info_on_rank0(
                logger,
                "Skipped checkpoint tensors not wired yet: "
                + ", ".join(f"{k}={v}" for k, v in sorted(skipped_by_group.items())),
            )
        unloaded_params = params_dict.keys() - loaded_params

        skipped_checking_patterns = [
            "attn_mqa.k_scale",
            "attn_mqa.v_scale",
            "blockscale_swizzled",
        ]
        if not self.pp_group.is_first_rank:
            skipped_checking_patterns.append("embed_tokens")
        if not self.pp_group.is_last_rank:
            skipped_checking_patterns.append("model.norm.")
            skipped_checking_patterns.extend(["lm_head", "hc_head_"])
        if is_nextn:
            skipped_checking_patterns.extend(["lm_head", "embed_tokens"])
        unloaded_params = {
            p
            for p in unloaded_params
            if all(
                skipped_checking_pattern not in p
                for skipped_checking_pattern in skipped_checking_patterns
            )
        }
        if unloaded_params:
            logger.warning(
                f"Some weights are not initialized from checkpoints: {unloaded_params}"
            )

        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)

        if not is_nextn:
            for i, layer in enumerate(self.model.layers):
                if getattr(layer, "engram", None) is not None:
                    layer.engram.embed.finish_load(label=f"layer {i}")
            self._prewarm_mhc_kernels()

    def _load_encoder_only_weights(self, weights) -> None:
        params_dict = dict(self.named_parameters())
        loaded: Set[str] = set()
        for name, loaded_weight in iter_vision_weights(weights):
            if name not in params_dict:
                raise ValueError(f"Unexpected vision checkpoint tensor {name}")
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded.add(name)
        missing = sorted(params_dict.keys() - loaded)
        if missing:
            raise ValueError(f"Checkpoint lacks vision weights: {missing}")
        if self.vision.fused:
            self._prewarm_vision_kernels()

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        if (
            isinstance(self.lm_head, ParallelLMHead)
            and self.lm_head.fp8_head is not None
        ):
            self.lm_head.fp8_head.requantize_(head)
        # Hot weight reload (RL workflows). Use the device-agnostic module
        # accessor so this works on both CUDA/HIP and NPU.
        torch.get_device_module().empty_cache()
        torch.get_device_module().synchronize()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.n_routed_experts,
            num_groups=None,
        )


EntryClass = [DeepseekV4ForCausalLM]


def _dequant_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    from einops import rearrange

    assert (
        weight.dtype == torch.float8_e4m3fn
    ), f"expected fp8_e4m3fn, got {weight.dtype}"
    assert scale.dtype in (
        torch.float8_e8m0fnu,
        torch.float32,
    ), f"expected fp8_e8m0fnu or float32, got {scale.dtype}"

    # Block size is per-checkpoint: V4 128x128, V4.1 32x32.
    bn = weight.shape[0] // scale.shape[0]
    bk = weight.shape[1] // scale.shape[1]
    weight_f32 = rearrange(
        weight.float(), "(sn bn) (sk bk) -> sn bn sk bk", bn=bn, bk=bk
    )
    result = rearrange(
        weight_f32 * scale.float()[:, None, :, None], "sn bn sk bk -> (sn bn) (sk bk)"
    )

    return result.to(torch.bfloat16)


def _clone_if_runai_streamed_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if getattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, False):
        return tensor.clone().detach()
    return tensor


def _dequant_fp8_wo_a_streaming(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    pending: dict[str, dict[str, torch.Tensor]] = {}
    saw_wo_a_scale = False
    emitted = False

    for name, tensor in weights:
        if name.endswith(".wo_a.weight"):
            prefix = name[: -len(".weight")]
            bucket = pending.setdefault(prefix, {})
            scale = bucket.pop("scale", None)
            if scale is not None:
                pending.pop(prefix, None)
                emitted = True
                yield name, _dequant_fp8(tensor, scale)
            else:
                bucket["weight"] = _clone_if_runai_streamed_tensor(tensor)
            continue

        if name.endswith(".wo_a.scale"):
            saw_wo_a_scale = True
            prefix = name[: -len(".scale")]
            bucket = pending.setdefault(prefix, {})
            weight = bucket.pop("weight", None)
            if weight is not None:
                pending.pop(prefix, None)
                emitted = True
                yield prefix + ".weight", _dequant_fp8(weight, tensor)
            else:
                bucket["scale"] = _clone_if_runai_streamed_tensor(tensor)
            continue

        yield name, tensor

    if emitted:
        logger.info("Finished streaming dequant fp8 wo_a")
    for prefix, bucket in pending.items():
        if "weight" in bucket:
            assert not saw_wo_a_scale, f"{prefix}.scale is missing"
            yield prefix + ".weight", bucket["weight"]
        if "scale" in bucket:
            yield prefix + ".scale", bucket["scale"]


def _dequant_fp8_wo_a(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    weights_dict = dict(weights)

    for name in list(weights_dict.keys()):
        if name not in weights_dict:
            continue
        if not name.endswith(".wo_a.weight"):
            continue
        scale_name = name.replace(".wo_a.weight", ".wo_a.scale")
        assert scale_name in weights_dict
        weight = weights_dict.pop(name)
        scale = weights_dict.pop(scale_name)
        yield name, _dequant_fp8(weight, scale)

    yield from weights_dict.items()


def _prepare_deepseek_v4_weights(
    weights: Iterable[Tuple[str, torch.Tensor]],
    quant_config: Optional[QuantizationConfig],
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Keep Expert Pack GGUF weights on the streaming load path."""

    if quant_config is not None and quant_config.get_name() == "expert_pack":
        logger.info("Keep Expert Pack GGUF weights on the streaming load path")
        return weights
    if quant_config is not None and quant_config.get_name() == "quark":
        weights = _rename_quark_fp8_block_scales(weights)
    return _dequant_fp8_wo_a_streaming(weights)


def _rename_quark_fp8_block_scales(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    # Quark spells the FP8-block scale ".weight_scale" where native V4 spells it
    # ".scale" (both e8m0); MXFP4 scales are uint8 and keep their name.
    for name, tensor in weights:
        if name.endswith(".weight_scale") and tensor.dtype == torch.float8_e8m0fnu:
            name = name.removesuffix(".weight_scale") + ".scale"
        yield name, tensor


def _fuse_deepseek_v4_wqkv_a_pair(
    param_name: str, bucket: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Fuse Q/KV rows while preserving their common GGUF type scalar."""

    q = bucket["q"]
    kv = bucket["kv"]
    if param_name.endswith(".qweight_type"):
        if q.numel() != 1 or kv.numel() != 1 or q.item() != kv.item():
            raise ValueError(
                f"cannot fuse different GGUF qweight types for {param_name}: "
                f"q={q.tolist()} kv={kv.tolist()}"
            )
        return q
    return torch.cat([q, kv], dim=0)
