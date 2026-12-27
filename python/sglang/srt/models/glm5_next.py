import functools
import logging
import math
from array import array
from contextlib import nullcontext
from typing import Iterable, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.attention import kda_fused_decode
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.kernels.ops.gemm import fp8_scaled_mm
from sglang.kernels.ops.gemm.fp8_kernel import (
    get_w8a8_channelwise_fp8_config,
    triton_scaled_mm,
)
from sglang.kernels.ops.layernorm.mhc import hc_contract
from sglang.kernels.ops.layernorm.mhc import hc_post as _hc_post_fn
from sglang.kernels.ops.layernorm.mhc import hc_pre as _hc_pre_fn
from sglang.kernels.ops.layernorm.norm import (
    RMSNormMode,
    can_use_dual_rmsnorm_mxfp8_g32,
    can_use_rmsnorm_mxfp8_g32,
    precompile_dual_rmsnorm_mxfp8_g32,
    precompile_rmsnorm,
)
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.batch_overlap.two_batch_overlap import (
    model_forward_stages,
)
from sglang.srt.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig
from sglang.srt.configs.mamba_utils import mamba2_state_dtype
from sglang.srt.configs.model_config import dsa_layer_skips_topk, is_deepseek_dsa
from sglang.srt.distributed.utils import divide
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
)
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention import vision_utils
from sglang.srt.layers.attention.dsa.utils import (
    maybe_prefetch_next_full_attention_kv,
)
from sglang.srt.layers.attention.vision import VisionAttention
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.conv import Conv2dLayer
from sglang.srt.layers.cp.async_projection import (
    kda_cp_async_tp_enabled,
    prepare_kda_cp_async_graph,
    try_kda_cp_async_projection,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import (
    PLAIN_RESIDUAL_OPS,
    AttentionInputs,
    MHCState,
    SumGroup,
    TokenAxis,
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
    is_dense_ffn_fully_dp,
)
from sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion import (
    CustomAllReduceFusion,
    install_terminal_finalize,
    push_plane_fusion_supported,
    take_attn_input_fp8,
)
from sglang.srt.layers.layer_boundary.fusions.dp_add_norm import DpAddNormFusion
from sglang.srt.layers.layer_boundary.residual import access as residual_access
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelBatchedLinear,
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    MergedColumnParallelRepeatedLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import post_experts_output_is_complete
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    get_num_fused_shared_experts,
    is_moe_input_scattered_across_dp_ranks,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    cutlass_fp8_supported,
    use_triton_w8a8_fp8_kernel,
)
from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
    register_fused_all_reduce_comm,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.quantization.vision import (
    VISION_ATTN_QKV_MAPPER,
    resolve_vision_quant_config,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import (
    PPMissingLayer,
    add_prefix,
    bind_or_assign,
    set_weight_attrs,
)
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.lora.utils import get_default_hidden_dim
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    prepare_mm_inputs,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
    apply_mhc_post_pre_boundary,
    is_cross_layer_mhc_fusion_enabled,
)
from sglang.srt.models.deepseek_common.cp_moe_fp8_transport import (
    CpMoeFp8Bind,
    cp_moe_fp8_row_transport,
    cp_moe_fp8_transport_supported,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
    _load_fused_indexer_wk,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP as Glm5NextMLP
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE as Glm5NextMoE
from sglang.srt.models.deepseek_v2 import GatheredMxfp8MoEInput
from sglang.srt.models.glm4v import glm4v_vision_reduces_over_attn_tp
from sglang.srt.models.glm_ocr import (
    GlmOcrRMSNorm,
    GlmOcrVisionBlock,
    GlmOcrVisionMLP,
    GlmOcrVisionModel,
    GlmOcrVisionPatchEmbed,
    GlmOcrVisionPatchMerger,
)
from sglang.srt.models.utils import configure_eagle3_capture
from sglang.srt.multimodal.encoder_preprocessing import EncoderMediaProcessorConfig
from sglang.srt.multimodal.mm_utils import (
    run_dp_presharded_mrope_vision_model,
    run_dp_sharded_mrope_vision_model,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_forward,
    get_lora,
    get_mm,
    get_model,
    get_parallel,
    get_platform,
    get_spec,
    linear_attn_parallel_group,
    linear_attn_tp_size,
    should_skip_vision_tower,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_device_sm,
    is_cpu,
    is_cuda,
    is_npu,
)
from sglang.srt.utils.aiter import use_aiter_gfx95
from sglang.srt.utils.common import BumpAllocator, LazyValue
from sglang.srt.utils.device import get_device_capability
from sglang.srt.utils.log_utils import log_info_on_rank0

_is_cpu = is_cpu() and cpu_has_amx_support()
_is_cuda = is_cuda()
_device_sm = get_device_sm()
_use_aiter_gfx95 = use_aiter_gfx95()

if _use_aiter_gfx95:
    from sglang.srt.layers.rocm_linear_utils import (
        get_dsv3_gemm_output_zero_allocator_size,
    )

logger = logging.getLogger(__name__)

# Matches deepseek_v4_mhc.MHC_POST_MULT_VALUE; the fused and unfused boundaries
# must agree on it.
_MHC_POST_MULT_VALUE = 2.0

# Conservative cap, not the crossover: at GLM-5.3-Flash's hc_mult=4 and
# hidden_size=4096 the fusion wins to 16 tokens and reaches parity at 24, with
# 17-23 unmeasured. Past it the pre-norm GEMM drops mhc_pre's split-K kernel.
_MHC_FUSED_BOUNDARY_MAX_TOKENS = 16

# Measured at 8 and 16 KDA heads per rank: on H200 the fused decode kernel wins
# below this many (token, head) blocks and the unfused packed chain streams the
# fp32 state faster from here on; on B200 the fused kernel wins up to 256 tokens.
# Per-device tables in kernels/ops/attention/configs/kda_fused_decode override it
# per state dtype.
_KDA_FUSED_DECODE_MAX_BLOCKS_SM90 = 2048


# The fused input projection runs qkv_proj, f_a_proj and g_a_proj (with b_proj) as
# one GEMM, so they switch to FP8 together.
_KDA_FP8_INPUT_MODULES = frozenset({"qkv_proj", "f_a_proj", "g_a_proj"})
_KDA_FP8_MODULES = _KDA_FP8_INPUT_MODULES | {"o_proj"}
_KDA_FP8_UNSUPPORTED_LOAD_FORMATS = (
    "remote_instance",
    "sharded_state",
    "presharded",
    "remote",
)


def _kda_fp8_modules() -> frozenset:
    modules = frozenset(envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.get())
    if not modules:
        return modules
    if unknown := modules - _KDA_FP8_MODULES:
        raise ValueError(
            f"Unknown SGLANG_OPT_GLM53_KDA_PTPC_MODULES modules {sorted(unknown)}; "
            f"supported: {sorted(_KDA_FP8_MODULES)}"
        )
    if modules & _KDA_FP8_INPUT_MODULES not in (frozenset(), _KDA_FP8_INPUT_MODULES):
        raise ValueError(
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES must select qkv_proj, f_a_proj "
            "and g_a_proj together"
        )
    # Measured on H200 and H20; the GPU test covers H100, H200 and H20.
    if not cutlass_fp8_supported() or get_device_capability()[0] != 9:
        raise ValueError(
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES requires a Hopper GPU (SM90)"
        )
    if envs.SGLANG_FORCE_FP8_MARLIN.get():
        raise ValueError(
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES runs FP8 GEMMs; unset SGLANG_FORCE_FP8_MARLIN"
        )
    # LoRA wraps the projections in layers this path is not tested with.
    if get_lora().enable_lora or get_lora().lora_paths:
        raise ValueError("SGLANG_OPT_GLM53_KDA_PTPC_MODULES is not supported with LoRA")
    # These formats copy a seed's or a saved model's processed tensors into parameters
    # built from the checkpoint; a transfer-engine seed serves its FP8 tensors to them.
    load_format = get_model().load_format
    if load_format in _KDA_FP8_UNSUPPORTED_LOAD_FORMATS:
        raise ValueError(
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES is not supported with "
            f"--load-format {load_format}: the KDA projections are quantized at load"
        )
    if get_model().remote_instance_weight_loader_start_seed_via_transfer_engine:
        raise ValueError(
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES is not supported with "
            "--remote-instance-weight-loader-start-seed-via-transfer-engine: "
            "the KDA projections are quantized at load"
        )
    # Without an expert backup, elastic EP reloads lost experts with
    # update_weights_from_disk, which these projections refuse, and it does not check
    # the refusal.
    if get_exec().moe.elastic_ep_backend is not None:
        raise ValueError(
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES is not supported with "
            "--elastic-ep-backend: the KDA projections are quantized at load"
        )
    # The FP8 path picks its kernel by token count, so outputs change with the batch.
    if get_exec().deterministic.enable_deterministic_inference:
        raise ValueError(
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES is not supported with "
            "--enable-deterministic-inference: the FP8 kernel depends on the batch size"
        )
    _warn_kda_fp8_experimental()
    return modules


@functools.cache  # once per process (each rank logs it); the check runs for every KDA layer
def _warn_kda_fp8_experimental() -> None:
    logger.warning(
        "SGLANG_OPT_GLM53_KDA_PTPC_MODULES is experimental: "
        "accuracy is not validated across workloads."
    )


class _KdaFp8Config(Fp8Config):
    def get_quant_method(self, layer: nn.Module, prefix: str) -> Fp8LinearMethod:
        return _KdaFp8LinearMethod(self)


class _KdaFp8LinearMethod(Fp8LinearMethod):
    """Online FP8 for a BF16 KDA projection."""

    def create_weights(self, layer: nn.Module, *args, **kwargs) -> None:
        # The BF16 weight gets a pool of its own: a tensor sharing its allocator
        # segment would keep the segment from being released after quantization.
        self._bf16_pool = torch.cuda.MemPool() if torch.cuda.is_available() else None
        self._quantized = False
        with self._use_bf16_pool():
            super().create_weights(layer, *args, **kwargs)

    def _use_bf16_pool(self):
        if self._bf16_pool is None:
            return nullcontext()
        return torch.cuda.use_mem_pool(self._bf16_pool)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        # end_weight_update runs post-load processing again; the weights are FP8 already,
        # and updates through sglang are refused before they write.
        if self._quantized:
            return
        weight = layer.weight.data
        # apply_fp8_linear takes the CUTLASS GEMM only when N % 16 == 0.
        if pad := -weight.shape[0] % 16:
            with self._use_bf16_pool():
                layer.weight.data = F.pad(weight, (0, 0, 0, pad))
        del weight
        # With no reference left, empty_cache() releases the pool once the loader
        # drops the BF16 tensors, which happens after this method returns.
        self._bf16_pool = None
        super().process_weights_after_loading(layer)
        # Releases the previous projection's pool now rather than at the end of loading.
        torch.cuda.empty_cache()
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported with "
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES: the KDA projections are quantized at load. "
            "Unset it and restart to update weights."
        )
        layer._weight_export_error = (
            "Weight export is not supported with "
            "SGLANG_OPT_GLM53_KDA_PTPC_MODULES: the KDA projections are quantized at load. "
            "Unset it and restart to export weights."
        )
        # The cases where apply_fp8_linear takes its dynamic per-token CUTLASS path;
        # it also needs K % 16 == 0 (N is padded above).
        self._dynamic_per_token = not (
            self.use_marlin
            or use_triton_w8a8_fp8_kernel
            or layer.input_scale is not None
            or layer.weight.shape[0] % 16
        )
        # An out-of-tree platform may replace the kernel fp8_scaled_mm selects.
        self._in_tree_platform = not current_platform.is_out_of_tree()
        self._quantized = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._dynamic_per_token and bias is None:
            out = self._apply_dynamic_per_token(layer=layer, x=x)
        else:
            out = super().apply(layer, x, bias)
        return out[..., : layer.output_size_per_partition]

    def _apply_dynamic_per_token(
        self, layer: nn.Module, x: torch.Tensor
    ) -> torch.Tensor:
        # The kernels apply_fp8_linear picks here, minus its per-call branching,
        # whose host time eager prefill pays on every projection.
        weight, weight_scale = layer.weight, layer.weight_scale
        x_2d = x.view(-1, x.shape[-1])
        num_tokens = x_2d.shape[0]
        x_q, x_scale = sglang_per_token_quant_fp8(x_2d)
        tile = get_w8a8_channelwise_fp8_config(
            N=weight.shape[1], K=weight.shape[0], M=num_tokens
        )
        if tile is not None:
            out = triton_scaled_mm(
                x_q,
                weight,
                x_scale,
                weight_scale,
                x.dtype,
                None,
                block_size_m=tile["BLOCK_SIZE_M"],
                block_size_n=tile["BLOCK_SIZE_N"],
                block_size_k=tile["BLOCK_SIZE_K"],
                use_heuristic=False,
                num_warps=tile["num_warps"],
                num_stages=tile["num_stages"],
            )
        elif (
            num_tokens < 8192
            and self._in_tree_platform
            and get_fused_op_backend() is None
        ):
            import sgl_kernel

            # fp8_scaled_mm selects this kernel below 8192 rows unless a backend is forced.
            out = sgl_kernel.fp8_scaled_mm(
                x_q, weight, x_scale, weight_scale, x.dtype, None
            )
        else:
            out = fp8_scaled_mm(x_q, weight, x_scale, weight_scale, out_dtype=x.dtype)
        return out.view(*x.shape[:-1], weight.shape[1])


# Push-plane boundary caps: single-node NVSwitch falls back to FlashInfer's
# all-reduce + norm fusion past 28 rows; multi-node MNNVL stays on 2-shot
# push-AR to 64 rows. _FP8_INPUT_MIN_ROWS is where qkv_a / q_b leave bf16 GEMV.
_PUSH_AR_MAX_ROWS = 28
_PUSH_AR_MULTINODE_MAX_ROWS = 64
_PUSH_AR_MAX_FINALIZE_ROWS = 64
_FP8_INPUT_MIN_ROWS = 8
# SMs the decode shared expert runs on beside MegaMoE (SM107 DEP8).
_MEGA_MOE_SHARED_EXPERT_SMS = 16
_PUSH_AR_MULTINODE_TWO_SHOT_MIN_ROWS = 32


def _push_ar_comm_disabled() -> bool:
    if not get_context().is_config_namespace_published("exec"):
        return False
    comm = get_exec().comm
    return bool(
        comm.disable_custom_all_reduce
        or comm.enforce_disable_flashinfer_allreduce_fusion
    )


def _uses_push_ar_fusion() -> bool:
    """Fuse the decode TP boundaries into one push-plane kernel each on Blackwell."""
    return (
        get_platform().is_sm100
        and get_parallel().tp_size > 1
        and not _push_ar_comm_disabled()
        and push_plane_fusion_supported()
    )


def _uses_dp_add_norm_fusion() -> bool:
    """Fuse the MoE shared-expert add, the residual add, the input norm and the qkv_a
    FP8 quant at each attention-DP decode input (no collective there)."""
    return _is_cuda and is_dp_attention_enabled()


@torch.compile(disable=is_npu())
def swiglu_clamped(y: torch.Tensor, limit: Optional[float]):
    gate, up = torch.chunk(y, 2, dim=-1)
    if limit is not None:
        gate = torch.clamp(gate, max=limit)
        up = torch.clamp(up, min=-limit, max=limit)
    return F.silu(gate) * up


class Glm5NextVisionMLP(GlmOcrVisionMLP):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        swiglu_limit: Optional[float],
        bias: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
    ):
        super().__init__(
            in_features=in_features,
            hidden_features=hidden_features,
            bias=bias,
            quant_config=quant_config,
            prefix=prefix,
            use_data_parallel=use_data_parallel,
        )
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor):
        gate_up, _ = self.gate_up_proj(x)
        x = swiglu_clamped(gate_up, self.swiglu_limit)
        x, _ = self.down_proj(x)
        return x


class Glm5NextVisionPatchMerger(GlmOcrVisionPatchMerger):
    def __init__(
        self,
        d_model: int,
        context_dim: int,
        swiglu_limit: Optional[float],
        layer_norm_eps: float,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        prefix: str = "",
        use_data_parallel: bool = False,
    ) -> None:
        super().__init__(
            d_model=d_model,
            context_dim=context_dim,
            quant_config=quant_config,
            bias=bias,
            prefix=prefix,
            use_data_parallel=use_data_parallel,
            layer_norm_eps=layer_norm_eps,
        )
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor):
        x, _ = self.proj(x)
        x = self.extra_activation_func(self.post_projection_norm(x))
        gate_up, _ = self.gate_up_proj(x)
        x = swiglu_clamped(gate_up, self.swiglu_limit)
        x, _ = self.down_proj(x)
        return x


class Glm5NextVisionBlock(GlmOcrVisionBlock):
    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        num_heads: int,
        swiglu_limit: Optional[float],
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        attn_qkv_bias: bool = True,
        num_dummy_heads: int = 0,
        rms_norm_eps: float = 1e-5,
        use_data_parallel: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.norm1 = RMSNorm(dim, eps=rms_norm_eps)
        self.norm2 = RMSNorm(dim, eps=rms_norm_eps)
        self.attn = VisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            projection_size=dim,
            use_qkv_parallel=True,
            qkv_bias=attn_qkv_bias,
            proj_bias=True,
            qk_normalization_by_head_size=True,
            layer_norm_eps=rms_norm_eps,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
            num_dummy_heads=num_dummy_heads,
            use_data_parallel=use_data_parallel,
            use_dp_attention_reduce=glm4v_vision_reduces_over_attn_tp(
                use_data_parallel
            ),
        )
        self.mlp = Glm5NextVisionMLP(
            dim,
            intermediate_dim,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            use_data_parallel=use_data_parallel,
            swiglu_limit=swiglu_limit,
        )


class Glm5NextVisionModel(GlmOcrVisionModel):
    def __init__(
        self,
        vision_config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.out_hidden_size = vision_config.out_hidden_size
        self.intermediate_size = vision_config.intermediate_size
        self.use_data_parallel = use_data_parallel

        self.patch_embed = GlmOcrVisionPatchEmbed(
            patch_size=vision_config.patch_size,
            temporal_patch_size=vision_config.temporal_patch_size,
            in_channels=vision_config.in_channels,
            hidden_size=self.hidden_size,
        )

        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = get_rope(
            head_size=head_dim,
            rotary_dim=head_dim // 2,
            max_position=8192,
            base=10000.0,
            is_neox_style=True,
        )

        self.blocks = nn.ModuleList(
            [
                Glm5NextVisionBlock(
                    dim=self.hidden_size,
                    intermediate_dim=self.intermediate_size,
                    num_heads=self.num_heads,
                    quant_config=quant_config,
                    prefix=add_prefix(f"blocks.{layer_idx}", prefix),
                    rms_norm_eps=vision_config.rms_norm_eps,
                    attn_qkv_bias=vision_config.attention_bias,
                    use_data_parallel=use_data_parallel,
                    swiglu_limit=vision_config.swiglu_limit,
                )
                for layer_idx in range(vision_config.depth)
            ]
        )
        projection_intermediate_size = getattr(
            vision_config, "projection_intermediate_size", None
        )
        self.merger = Glm5NextVisionPatchMerger(
            d_model=vision_config.out_hidden_size,
            context_dim=(
                projection_intermediate_size
                if projection_intermediate_size is not None
                else vision_config.intermediate_size
            ),
            quant_config=quant_config,
            bias=False,
            prefix=add_prefix("merger", prefix),
            use_data_parallel=use_data_parallel,
            swiglu_limit=vision_config.swiglu_limit,
            layer_norm_eps=vision_config.rms_norm_eps,
        )

        # These non-overlapping patches are equivalent to unfold + linear and
        # avoid MIOpen's expensive per-shape convolution search on ROCm.
        self.downsample = Conv2dLayer(
            in_channels=vision_config.hidden_size,
            out_channels=vision_config.out_hidden_size,
            kernel_size=vision_config.spatial_merge_size,
            stride=vision_config.spatial_merge_size,
            disable_linear=False,
        )
        self.post_layernorm = GlmOcrRMSNorm(
            vision_config.hidden_size, eps=vision_config.rms_norm_eps
        )


class Glm5NextLinearAttention(nn.Module):
    _PACKED_MODULES_MAPPING = {
        "fused_qkvbfg_a_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
            "b_proj",
            "f_a_proj",
            "g_a_proj",
        ],
        "fused_bfg_a_proj": ["b_proj", "f_a_proj", "g_a_proj"],
        "fused_fg_b_proj": ["f_b_proj", "g_b_proj"],
    }

    @classmethod
    def _can_fuse_proj(
        cls,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        *fused_projs: str,
    ) -> bool:
        if get_lora().enable_lora or get_lora().lora_paths:
            return False
        if quant_config is None:
            return True
        if quant_config.get_name() not in {
            "fp8",
            "mxfp8",
            "modelopt_fp8",
            "modelopt_fp4",
            "modelopt_mixed",
            "quark",
        }:
            return False

        source_projs = [
            proj
            for fused_proj in fused_projs
            for proj in cls._PACKED_MODULES_MAPPING[fused_proj]
        ]
        if "fused_qkvbfg_a_proj" in fused_projs:
            source_projs.append("qkv_proj")
        return all(
            quant_config.is_linear_unquantized(f"{prefix}.{proj}")
            for proj in source_projs
        )

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        config: Glm5NextTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        rms_norm_eps: float = 1e-5,
        prefix: str = "",
        reduce_results: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        head_shard_size = linear_attn_tp_size()
        head_parallel_group = linear_attn_parallel_group()

        self.hidden_size = hidden_size
        # Bound from the attention stage declaration after boundary planning.
        self.kda_cp_async_input_gather = False
        self.config = config
        self.head_dim = config.linear_attn_config["head_dim"]
        self.num_heads = config.linear_attn_config["num_heads"]
        self.num_k_heads = config.linear_attn_config["num_heads"]
        self.num_v_heads = config.linear_attn_config["num_heads"]
        self.head_k_dim = config.linear_attn_config["head_dim"]
        self.head_v_dim = config.linear_attn_config["head_dim"]
        self.layer_idx = layer_idx
        self.prefix = prefix
        assert self.num_heads % head_shard_size == 0
        self.local_num_heads = divide(self.num_heads, head_shard_size)

        projection_size = self.head_dim * self.num_heads
        self.conv_size = config.linear_attn_config["short_conv_kernel_size"]

        self.do_fuse_qkvbfg = self._can_fuse_proj(
            quant_config, prefix, "fused_qkvbfg_a_proj", "fused_fg_b_proj"
        )
        self.fuse_bfg = not self.do_fuse_qkvbfg and self._can_fuse_proj(
            quant_config, prefix, "fused_bfg_a_proj", "fused_fg_b_proj"
        )
        fp8_modules = _kda_fp8_modules()
        fp8_input_proj = _KDA_FP8_INPUT_MODULES <= fp8_modules
        if fp8_input_proj and not self.do_fuse_qkvbfg:
            raise ValueError(
                "SGLANG_OPT_GLM53_KDA_PTPC_MODULES=qkv_proj,f_a_proj,g_a_proj needs "
                "the fused [q|k|v|b|f_a|g_a] projection; the quant config must support "
                "the fusion and leave these projections in BF16"
            )
        if (
            "o_proj" in fp8_modules
            and quant_config is not None
            and not quant_config.is_linear_unquantized(f"{prefix}.o_proj")
        ):
            raise ValueError(
                "SGLANG_OPT_GLM53_KDA_PTPC_MODULES=o_proj needs a BF16 o_proj in the checkpoint"
            )
        # The checkpoint keeps these projections BF16; quantize them on load.
        fp8_online_config = (
            _KdaFp8Config(is_checkpoint_fp8_serialized=False) if fp8_modules else None
        )
        if self.do_fuse_qkvbfg:
            self.qkvb_sizes = [
                projection_size,
                projection_size,
                projection_size,
                self.num_heads,
            ]
            self.fg_sizes = [self.head_dim, self.head_dim]

            self.fused_qkvbfg_a_proj = MergedColumnParallelRepeatedLinear(
                self.hidden_size,
                self.qkvb_sizes,
                self.fg_sizes,
                quant_config=fp8_online_config if fp8_input_proj else None,
                prefix=f"{prefix}.fused_qkvbfg_a_proj",
                parallel_group=head_parallel_group,
            )
            self.split_sizes = [
                3 * projection_size // head_shard_size,
                self.num_heads // head_shard_size,
                2 * self.head_dim,
            ]
            self.fused_fg_b_proj = ColumnParallelBatchedLinear(
                2,
                self.head_dim,
                projection_size,
                dtype=self.fused_qkvbfg_a_proj.params_dtype,
                parallel_group=head_parallel_group,
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                self.hidden_size,
                self.head_dim,
                self.num_heads,
                self.num_k_heads,
                bias=False,
                quant_config=quant_config,
                parallel_group=head_parallel_group,
                prefix=f"{prefix}.qkv_proj",
            )

            if self.fuse_bfg:
                self.fused_bfg_a_proj = MergedColumnParallelRepeatedLinear(
                    self.hidden_size,
                    [self.num_heads],
                    [self.head_dim, self.head_dim],
                    quant_config=None,
                    prefix=f"{prefix}.fused_bfg_a_proj",
                    parallel_group=head_parallel_group,
                )
                self.bfg_split_sizes = [self.local_num_heads, 2 * self.head_dim]
                self.fused_fg_b_proj = ColumnParallelBatchedLinear(
                    2,
                    self.head_dim,
                    projection_size,
                    dtype=self.fused_bfg_a_proj.params_dtype,
                    parallel_group=head_parallel_group,
                )
            else:
                self.f_a_proj = ReplicatedLinear(
                    self.hidden_size,
                    self.head_dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.f_a_proj",
                )

                self.f_b_proj = ColumnParallelLinear(
                    self.head_dim,
                    projection_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.f_b_proj",
                    parallel_group=head_parallel_group,
                )

                self.b_proj = ColumnParallelLinear(
                    self.hidden_size,
                    self.num_heads,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.b_proj",
                    parallel_group=head_parallel_group,
                )

                self.g_a_proj = ReplicatedLinear(
                    self.hidden_size,
                    self.head_dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.g_a_proj",
                )
                self.g_b_proj = ColumnParallelLinear(
                    self.head_dim,
                    projection_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.g_b_proj",
                    parallel_group=head_parallel_group,
                )

        self.dt_bias = nn.Parameter(
            torch.empty(divide(projection_size, head_shard_size), dtype=torch.float32)
        )

        set_weight_attrs(
            self.dt_bias,
            {
                "weight_loader": sharded_weight_loader(
                    0, parallel_group=head_parallel_group
                )
            },
        )

        self.qkv_conv1d = MergedColumnParallelLinear(
            input_size=self.conv_size,
            output_sizes=[projection_size, projection_size, projection_size],
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.qkv_conv1d",
            parallel_group=head_parallel_group,
        )
        # ColumnParallelLinear's loader cannot reshape conv1d weights, so add the
        # singleton dimension after construction.
        self.qkv_conv1d.weight.data = self.qkv_conv1d.weight.data.unsqueeze(1)

        self.A_log = nn.Parameter(
            torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32)
        )
        set_weight_attrs(
            self.A_log,
            {
                "weight_loader": sharded_weight_loader(
                    2, parallel_group=head_parallel_group
                )
            },
        )

        self.o_norm = FusedRMSNormGated(
            self.head_dim, eps=rms_norm_eps, activation="sigmoid"
        )
        self.o_proj = RowParallelLinear(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=(
                fp8_online_config if "o_proj" in fp8_modules else quant_config
            ),
            prefix=f"{prefix}.o_proj",
            reduce_results=reduce_results,
            parallel_group=head_parallel_group,
        )

        conv_weights = self.qkv_conv1d.weight.squeeze(1)
        bias = self.qkv_conv1d.bias

        self.attn = RadixLinearAttention(
            layer_id=self.layer_idx,
            num_q_heads=self.local_num_heads,
            num_k_heads=self.local_num_heads,
            num_v_heads=self.local_num_heads,
            head_q_dim=self.head_k_dim,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            conv_weights=conv_weights,
            bias=bias,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )

        self.attn.lower_bound = config.linear_attn_config.get("gate_lower_bound", None)
        # Set by _prepare_fused_decode() once weights are loaded: decode batches
        # below the cap offer the fused KDA kernel, 0 keeps the unfused chain.
        self.attn._k3_fused_decode_args = None
        self._kda_fused_decode_max_tokens = 0
        self._direct_weight_update_error = None

    def kda_cp_async_projection_weight(self):
        if not self.do_fuse_qkvbfg:
            return None
        projection = self.fused_qkvbfg_a_proj
        weight = projection.weight
        if (
            getattr(projection, "bias", None) is not None
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or weight.shape[1] != self.hidden_size
            or not weight.is_contiguous()
        ):
            return None
        return weight

    def _prepare_fused_decode(self) -> None:
        """Static inputs of the fused KDA decode kernel, stashed on the attention
        layer for the KDA backend: per-segment transposed fp32 conv weights, dense
        conv bias and fp32 output-norm weight. Rebuilt in place on later weight
        loads, since captured CUDA graphs hold these buffers."""
        layer = self.attn
        seg = self.local_num_heads * self.head_dim
        if (
            not _is_cuda
            # The kernel stages the state with TMA (a trap below SM90) and was
            # measured on Hopper and datacenter Blackwell only.
            or _device_sm // 10 not in (9, 10)
            or self.local_num_heads not in kda_fused_decode.SUPPORTED_HEADS
            or self.head_dim != 128
            or self.conv_size != 4
            or layer.lower_bound is None
            or layer.conv_weights.dtype != torch.float32
        ):
            return
        wt = layer.conv_weights.t()  # [4, 3 * seg]
        conv_bias = (
            layer.bias.float()
            if layer.bias is not None
            else torch.zeros(3 * seg, dtype=torch.float32, device=wt.device)
        )
        fresh = (
            wt[:, :seg].contiguous(),
            wt[:, seg : 2 * seg].contiguous(),
            wt[:, 2 * seg :].contiguous(),
            conv_bias.contiguous(),
            layer.A_log.detach().reshape(-1),
            self.o_norm.weight.data.float().contiguous(),
        )
        old = layer._k3_fused_decode_args
        layer._k3_fused_decode_args = (
            *(
                bind_or_assign(None if old is None else old[i], t)
                for i, t in enumerate(fresh)
            ),
            float(self.o_norm.eps),
        )
        self._kda_fused_decode_max_tokens = (
            kda_fused_decode.max_fused_blocks(
                # The KDA pool's KimiLinearCacheParams take their dtype from here too.
                state_dtype=mamba2_state_dtype(None).temporal,
                device=torch.cuda.current_device(),
                default=_KDA_FUSED_DECODE_MAX_BLOCKS_SM90,
            )
            // self.local_num_heads
            if _device_sm // 10 == 9
            else math.inf
        )
        self._direct_weight_update_error = (
            "load_format='direct' does not refresh the GLM-5.3-Flash fused KDA "
            "decode buffers; update weights with the default load format."
        )

    def forward_qkvbfg(self, hidden_states: torch.Tensor, forward_batch: ForwardBatch):
        qkv, _ = self.qkv_proj(hidden_states)

        if self.fuse_bfg:
            fused_states = self.fused_bfg_a_proj(hidden_states)
            beta, fg_a_states = torch.split(fused_states, self.bfg_split_sizes, dim=-1)
            forget_gate, g_proj_states = self.fused_fg_b_proj(
                fg_a_states.view(-1, 2, self.head_dim).transpose(0, 1)
            )
        else:
            beta = self.b_proj(hidden_states)[0]
            forget_gate = self.f_b_proj(self.f_a_proj(hidden_states)[0])[0]
            g_proj_states = self.g_b_proj(self.g_a_proj(hidden_states)[0])[0]

        return (
            qkv,
            beta,
            forget_gate,
            g_proj_states,
        )

    def forward_qkvbfg_fused(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        projected_states: Optional[torch.Tensor] = None,
    ):
        fused_states = (
            self.fused_qkvbfg_a_proj(hidden_states)
            if projected_states is None
            else projected_states
        )

        qkv, beta, fg_a_states = torch.split(fused_states, self.split_sizes, dim=-1)

        forget_gate, g_proj_states = self.fused_fg_b_proj(
            fg_a_states.view(-1, 2, self.head_dim).transpose(0, 1)
        )

        return (
            qkv,
            beta,
            forget_gate,
            g_proj_states,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return hidden_states

        from sglang.srt.layers.cp.interleave import (
            attn_cp_interleave_gather,
            cp_interleave_to_sequence_order,
            cp_sequence_to_interleave_order,
            is_interleave_extend,
        )

        gathered_rows = hidden_states.shape[0]
        projected_states = None
        if self.kda_cp_async_input_gather and is_interleave_extend(forward_batch):
            gathered_rows *= get_parallel().attn_cp_size
            weight = self.kda_cp_async_projection_weight()
            if weight is not None:
                projected_states = try_kda_cp_async_projection(hidden_states, weight)
            if projected_states is None:
                hidden_states = attn_cp_interleave_gather(hidden_states)
        if projected_states is None:
            hidden_states = cp_interleave_to_sequence_order(
                hidden_states, forward_batch
            )
        else:
            # A bias-free row-wise projection commutes with the CP token reorder.
            projected_states = cp_interleave_to_sequence_order(
                projected_states, forward_batch
            )

        if self.do_fuse_qkvbfg:
            mixed_qkv, beta, forget_gate, g_proj_states = self.forward_qkvbfg_fused(
                hidden_states, forward_batch, projected_states=projected_states
            )
        else:
            mixed_qkv, beta, forget_gate, g_proj_states = self.forward_qkvbfg(
                hidden_states, forward_batch
            )

        if not forward_batch.logical_forward_mode.is_decode():
            forget_gate = forget_gate.unsqueeze(0)
        beta = beta.unsqueeze(0)

        # Offer the output-norm gate to the fused decode kernel (the same
        # attempt-and-verify handoff as Kimi-K3); an unconsumed stash means the
        # backend ran the unfused chain and o_norm is applied here.
        fused_onorm = (
            forward_batch.forward_mode.is_decode()
            and mixed_qkv.shape[0] < self._kda_fused_decode_max_tokens
        )
        if fused_onorm:
            self.attn._k3_onorm_gate = g_proj_states
            self.attn._k3_onorm_consumed = False

        core_attn_out = self.attn(
            forward_batch,
            mixed_qkv=mixed_qkv,
            a=forget_gate,
            b=beta,
        )

        if fused_onorm:
            self.attn._k3_onorm_gate = None
            fused_onorm = self.attn._k3_onorm_consumed
        if not fused_onorm:
            norm_gate = g_proj_states.unflatten(-1, (-1, self.head_dim))
            core_attn_out = self.o_norm(core_attn_out, norm_gate)
        core_attn_out = core_attn_out.squeeze(0).flatten(-2)

        return cp_sequence_to_interleave_order(
            self.o_proj(core_attn_out)[0], forward_batch, gathered_rows
        )


def _shares_storage(*, a: torch.Tensor, b: Optional[torch.Tensor]) -> bool:
    return (
        isinstance(b, torch.Tensor)
        and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


class Glm5NextDecoderLayer(nn.Module):
    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        moe_quant_config_override: Optional[QuantizationConfig] = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        cp_moe_fp8_transport: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.config = config
        rope_theta = config.rope_theta
        rope_scaling = config.rope_scaling
        max_position_embeddings = config.max_position_embeddings
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        self.layer_id = layer_id
        self.is_nextn = is_nextn
        self.is_linear_attn = config.is_kda_layer(layer_id)
        # DSA layer-split KV prefetch: global id of the next local
        # full-attention layer, wired by the model after make_pp_layers.
        self.next_full_attention_layer_id: Optional[int] = None

        if self.is_linear_attn:
            self.self_attn = Glm5NextLinearAttention(
                layer_idx=layer_id,
                hidden_size=config.hidden_size,
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                rms_norm_eps=config.rms_norm_eps,
                reduce_results=False,
            )
        else:
            self.self_attn = DeepseekV2AttentionMLA(
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=config.qk_nope_head_dim,
                qk_rope_head_dim=config.qk_rope_head_dim,
                v_head_dim=config.v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=config.kv_lora_rank,
                rope_theta=rope_theta,
                rope_scaling=rope_scaling,
                max_position_embeddings=max_position_embeddings,
                quant_config=quant_config,
                layer_id=layer_id,
                reduce_results=False,
                prefix=add_prefix("self_attn", prefix),
                alt_stream=alt_stream,
                is_nextn=is_nextn,
                # A NoPE checkpoint rotates nothing in MLA; one that carries a
                # rope split applies it here.
                skip_rope=config.qk_rope_head_dim == 0,
            )

        if config.q_lora_rank is None and envs.SGLANG_USE_AG_AFTER_QLORA.get():
            raise ValueError(
                "SGLANG_USE_AG_AFTER_QLORA only supports the model with q_lora_rank"
            )

        self.is_layer_sparse = self._is_layer_sparse(
            config, layer_id, is_nextn=is_nextn
        )

        if self.is_layer_sparse:
            self.mlp = Glm5NextMoE(
                config=config,
                quant_config=moe_quant_config_override or quant_config,
                prefix=add_prefix("mlp", prefix),
                layer_id=self.layer_id,
                alt_stream=alt_stream,
                is_nextn=is_nextn,
                reduce_results=False,
            )
            self.mlp.mega_moe_decode_reserved_sms = _MEGA_MOE_SHARED_EXPERT_SMS
        else:
            mlp_parallel_group = "replicated" if is_dense_ffn_fully_dp() else "tp"
            self.mlp = Glm5NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group=mlp_parallel_group,
                swiglu_limit=config.swiglu_limit,
                reduce_results=False,
                allow_fused_down=False,
            )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        if self.config.mhc:
            hc_mult = config.hc_mult
            mix_hc = (2 + hc_mult) * hc_mult
            hc_dim = hc_mult * config.hidden_size

            # Keep mHC params directly on the decoder layer so their names match
            # the checkpoint verbatim.
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
            self.hc_attn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32)
            )

            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
            self.hc_ffn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32)
            )

        terminal = layer_id == (1 if is_nextn else config.num_hidden_layers) - 1
        mhc = None
        if self.config.mhc:
            mhc = MHCState(
                hc_mult=config.hc_mult,
                hc_attn_pre=self.hc_attn_pre,
                hc_ffn_pre=self.hc_ffn_pre,
                hc_post=self.hc_post,
                hc_ffn_post_pre=(
                    self.hc_ffn_post_pre
                    if is_cross_layer_mhc_fusion_enabled()
                    else None
                ),
                is_last_layer=terminal,
            ).residual_ops()
        attn, ffn = self.stage_facts(
            config,
            layer_id,
            is_nextn=is_nextn,
            mhc=mhc,
            cp_moe_fp8_transport=cp_moe_fp8_transport,
            moe=self.mlp,
        )
        fusion_options = {}
        if _uses_push_ar_fusion() and not is_nextn and not config.mhc:
            fusion_options["fusions"] = CustomAllReduceFusion(
                hidden_size=config.hidden_size,
                max_rows=_PUSH_AR_MAX_ROWS,
                multinode_max_rows=_PUSH_AR_MULTINODE_MAX_ROWS,
                max_finalize_rows=_PUSH_AR_MAX_FINALIZE_ROWS,
                defers_finalize=self.is_layer_sparse
                and (
                    self.mlp.experts.supports_deferred_finalize
                    or self.mlp.experts.supports_routed_deferred_finalize
                )
                and self.mlp.num_fused_shared_experts == 0
                and not self.mlp._shared_expert_tp1,
            )
        elif _uses_dp_add_norm_fusion() and not is_nextn and not config.mhc:
            fusion_options["fusions"] = DpAddNormFusion(hidden_size=config.hidden_size)
        if self.is_linear_attn:
            # Reuse the boundary's ownership decision; decode must not query
            # the CP topology in each KDA layer on every token.
            self.self_attn.kda_cp_async_input_gather = attn.gathers_attn_cp_input
        self.attn_boundary, self.ffn_boundary = append_stages(
            (
                attn,
                self.input_layernorm,
                {
                    "qkv_latent_func": (
                        None
                        if self.is_linear_attn
                        else self._qkv_latent_from_fused_fp8
                        if fusion_options
                        else self.self_attn.prepare_qkv_latent
                    ),
                    **fusion_options,
                },
            ),
            (ffn, self.post_attention_layernorm, fusion_options),
        )

    def _oproj_push_scope(self, forward_batch, *, sp_active: bool):
        """The attention -> FFN-input span over which this forward's MLA o_proj pushes
        its output into the plane, when the FFN-input boundary will take it pre-pushed;
        a no-op scope otherwise."""
        if sp_active or self.is_linear_attn:
            return nullcontext()
        fusion = self.ffn_boundary.fusions
        o_proj = self.self_attn.o_proj
        if not isinstance(fusion, CustomAllReduceFusion) or not (
            fusion.ffn_input_takes_push(self.ffn_boundary.plan, forward_batch, o_proj)
        ):
            return nullcontext()
        return fusion.oproj_push_scope(self.self_attn, o_proj)

    def _qkv_latent_from_fused_fp8(self, hidden_states, forward_batch):
        quant = take_attn_input_fp8(hidden_states)
        if quant is not None:
            return self.self_attn.fused_qkv_a_proj_with_mqa(quant)[0]
        return self.self_attn.prepare_qkv_latent(hidden_states, forward_batch)

    def _qkv_a_takes_fp8(self) -> bool:
        proj = getattr(self.self_attn, "fused_qkv_a_proj_with_mqa", None)
        scale = getattr(proj, "weight_scale_inv", None)
        return scale is not None and scale.dtype == torch.int32

    def _qkv_a_takes_mxfp8(self) -> bool:
        from sglang.srt.layers.quantization.mxfp8_input import (
            accepts_mxfp8_swizzled_input,
        )

        proj = getattr(self.self_attn, "fused_qkv_a_proj_with_mqa", None)
        return accepts_mxfp8_swizzled_input(proj)

    @classmethod
    def stage_facts(
        cls,
        config,
        layer_id,
        *,
        is_nextn=False,
        mhc=None,
        cp_moe_fp8_transport=False,
        moe=None,
    ):
        """The attention and FFN stages the layer at ``layer_id`` declares:
        the model's shared declaration function (see make_layers), which the
        layer declares itself with. The config selects the residual: a plain
        one, or hyper-connection streams, read and updated by ``mhc``, the
        layer's own reads and updates of them; without it, the stages
        declare what those do. ``moe`` is the layer's MoE, which binds the
        CP MoE FP8 transport when ``cp_moe_fp8_transport`` applies."""
        if config.mhc:
            residual = MHCState.facts() if mhc is None else mhc
        else:
            residual = PLAIN_RESIDUAL_OPS
        sparse = cls._is_layer_sparse(config, layer_id, is_nextn=is_nextn)
        row_transport = None
        if cp_moe_fp8_transport and sparse:
            row_transport = cp_moe_fp8_row_transport(
                CpMoeFp8Bind(moe) if moe is not None else None
            )
        return (
            declare_attn(
                read=residual.attn_readout,
                update=residual.attn_update,
                gathers_attn_cp_input=(
                    config.is_kda_layer(layer_id) and kda_cp_async_tp_enabled()
                ),
                tp_group=SumGroup.TP
                if config.is_kda_layer(layer_id)
                and linear_attn_parallel_group() == "tp"
                else SumGroup.ATTN_TP,
            ),
            declare_ffn(
                sparse=sparse,
                next_layer_sparse=cls._is_layer_sparse(
                    config, layer_id + 1, is_nextn=False
                ),
                read=residual.ffn_readout,
                update=residual.ffn_update,
                row_transport=row_transport,
            ),
        )

    def _hc_pre(
        self, hc_fn, hc_scale, hc_base, hidden_states, out_norm_weight, out_norm_eps
    ):
        return _hc_pre_fn(
            x=hidden_states,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            hc_mult=self.config.hc_mult,
            rms_eps=self.config.rms_norm_eps,
            hc_eps=self.config.hc_eps,
            sinkhorn_iters=self.config.hc_sinkhorn_iters,
            post_mult_value=_MHC_POST_MULT_VALUE,
            hc_norm_weight=None,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
        )

    def hc_attn_pre(self, hidden_states, out_norm_weight, out_norm_eps):
        return self._hc_pre(
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            hidden_states,
            out_norm_weight,
            out_norm_eps,
        )

    def hc_ffn_pre(self, hidden_states, out_norm_weight, out_norm_eps):
        return self._hc_pre(
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            hidden_states,
            out_norm_weight,
            out_norm_eps,
        )

    def hc_ffn_post_pre(
        self, hidden_states, residual, h_res, h_post, out_norm_weight, out_norm_eps
    ):
        # Fuses hc_post into the pre-norm GEMM; the mhc_pre big-fuse stage
        # still launches separately, so this is two launches instead of three.
        assert self.config.mhc, "hc_ffn_post_pre is only valid when config.mhc=True"
        num_tokens, hidden_size = hidden_states.shape
        # The fused boundary is used only up to a token count, so in batch-invariant
        # mode a token's kernels would follow its batch size.
        if (
            not _is_cpu and num_tokens > _MHC_FUSED_BOUNDARY_MAX_TOKENS
        ) or is_batch_invariant_mode_enabled():
            return None
        hc_mult = self.config.hc_mult
        fused = apply_mhc_post_pre_boundary(
            layer_input=hidden_states,
            residual=residual.view(num_tokens, hc_mult, hidden_size),
            post=h_post.view(num_tokens, hc_mult),
            comb=h_res.view(num_tokens, hc_mult, hc_mult),
            hc_fn=self.hc_ffn_fn,
            hc_scale=self.hc_ffn_scale,
            hc_base=self.hc_ffn_base,
            hc_mult=hc_mult,
            rms_eps=self.config.rms_norm_eps,
            hc_eps=self.config.hc_eps,
            hc_post_mult=_MHC_POST_MULT_VALUE,
            sinkhorn_iters=self.config.hc_sinkhorn_iters,
            norm_weight=out_norm_weight,
            norm_eps=out_norm_eps,
            # Matches DeepSeek-V4's two hc_ffn_fn boundaries; the Triton tier's
            # parameter is hc_fn_t and this fn has the same [mix_hc, hc_dim] layout.
            fn_transpose=True,
        )
        if fused is None:
            return None
        next_residual, layer_input, post, comb, norm_fused = fused
        return (
            layer_input,
            next_residual.reshape(num_tokens, -1),
            comb.reshape(num_tokens, hc_mult * hc_mult),
            post.reshape(num_tokens, hc_mult),
            norm_fused,
        )

    def hc_post(self, hidden_states, residual, h_res, h_post):
        assert self.config.mhc, "hc_post is only valid when config.mhc=True"
        return _hc_post_fn(
            x=hidden_states,
            residual=residual,
            h_post=h_post,
            h_res=h_res,
            hc_mult=self.config.hc_mult,
        )

    @staticmethod
    def _is_layer_sparse(config, layer_id: int, is_nextn: bool) -> bool:
        return is_nextn or (
            config.n_routed_experts is not None
            and layer_id >= config.first_k_dense_replace
            and layer_id % config.moe_layer_freq == 0
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: Optional[BumpAllocator] = None,
        gemm_output_zero_allocator: BumpAllocator = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        capture_output=None,
    ):
        hidden_states_orig = residual_access.buffer(hidden_states)

        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture=capture_output
        )
        # LayerNorm SP keeps the residual and mHC on this rank's rows; attention
        # and the FFN run on the gathered rows and hand back this rank's rows.
        sp_active = get_forward().sp_active

        with self._oproj_push_scope(forward_batch, sp_active=sp_active):
            if sp_active:
                hidden_states, topk_indices = self._run_attn_sp(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    zero_allocator=zero_allocator,
                    prev_topk_indices=prev_topk_indices,
                )
            else:
                hidden_states, topk_indices = self._run_attn(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    zero_allocator=zero_allocator,
                    input_on_attn_tp_slices=self.attn_boundary.input_on_attn_tp_slices,
                    prev_topk_indices=prev_topk_indices,
                )
            get_attn_tp_context().clear_attn_inputs()

            hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
            if (
                not sp_active
                and isinstance(self.mlp, Glm5NextMoE)
                and get_parallel().attn_cp_size > 1
            ):
                from sglang.srt.layers.layer_boundary.prepare import (
                    attn_cp_gather_override,
                )

                with attn_cp_gather_override(
                    forward_batch, self.mlp.cp_pre_gather_mxfp8
                ):
                    hidden_states = self.ffn_boundary.prepare(
                        hidden_states, forward_batch
                    )
            elif (
                not sp_active
                and self.is_layer_sparse
                and not self.config.mhc
                and not torch.compiler.is_compiling()
                and self.mlp.supports_mxfp8_dp_gather
            ):
                hidden_states = self.ffn_boundary.prepare(
                    hidden_states,
                    forward_batch,
                    dp_operand_gather=self.mlp.gather_prefill_operand,
                )
            else:
                hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)

        if isinstance(hidden_states, GatheredMxfp8MoEInput):
            with self.ffn_boundary.exit(forward_batch) as ffn_exit:
                hidden_states = self.mlp.forward_gathered_mxfp8(hidden_states)
            return ffn_exit.finish(hidden_states), topk_indices

        if isinstance(self.mlp, Glm5NextMLP):
            gemm_output_zero_allocator = None

        if sp_active:
            hidden_states = layernorm_sp.run_replicated_token_rows(
                hidden_states,
                lambda full_rows: self.mlp(
                    full_rows, forward_batch, gemm_output_zero_allocator
                ),
                output_is_tp_partial=self._sp_mlp_output_is_tp_partial(),
                total_rows=positions.shape[-1],
            )
            return self.ffn_boundary.finish(hidden_states, forward_batch), topk_indices

        if self.ffn_boundary.uses_row_transport(forward_batch):
            transport = self.ffn_boundary.transport_context(forward_batch)
            with self.ffn_boundary.exit(forward_batch) as output:
                hidden_states = output.finish(
                    transport.forward(gemm_output_zero_allocator)
                )
            return (hidden_states, topk_indices)

        if (
            isinstance(self.mlp, Glm5NextMoE)
            and not self.mlp.experts.moe_runner_config.inplace
            and not torch.compiler.is_compiling()
            and isinstance(hidden_states_orig, torch.Tensor)
            and hidden_states_orig.shape[0] == hidden_states.shape[0]
            # GLM LoopLM's region entry writes its input as the residual; when the add+norm
            # updated it in place, the MoE output must not reuse that storage.
            and not _shares_storage(
                a=hidden_states_orig, b=forward_batch.residual_stream.residual
            )
        ):
            from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

            _mlp_ctx = moe_output_buffer_ctx(hidden_states_orig)
        else:
            _mlp_ctx = nullcontext()

        with self.ffn_boundary.exit(forward_batch) as ffn_exit, _mlp_ctx:
            extra = {}
            if (
                self.is_layer_sparse
                and not self.is_nextn
                and not self.config.mhc
                and hidden_states.shape[0] == 384
                and forward_batch.forward_mode.is_target_verify()
                and not torch.compiler.is_compiling()
                and not forward_batch.can_run_tbo
                and not is_batch_invariant_mode_enabled()
                and self.mlp.supports_mxfp8_dp_finalize
                and get_is_capture_mode()
            ):
                target = ffn_exit.prepare_mxfp8_finalize_scatter(
                    hidden_states, forward_batch
                )
                if target is not None:
                    extra["dp_finalize_target"] = target
            elif (
                self.is_layer_sparse
                and not self.is_nextn
                and not self.config.mhc
                and get_parallel().attn_cp_size > 1
                and not torch.compiler.is_compiling()
                and not forward_batch.can_run_tbo
                and not is_batch_invariant_mode_enabled()
                and not self.mlp._shared_expert_tp1
                and self.mlp.num_fused_shared_experts == 0
                and self.mlp.experts.supports_routed_deferred_finalize
            ):
                target = ffn_exit.prepare_cp_finalize_scatter(
                    hidden_states, forward_batch
                )
                if target is not None:
                    extra["cp_finalize_target"] = target
            hidden_states = self.mlp(
                hidden_states, forward_batch, gemm_output_zero_allocator, **extra
            )
        hidden_states = ffn_exit.finish(hidden_states)

        return (hidden_states, topk_indices)

    def _run_attn(self, **kwargs):
        forward_batch = kwargs.get("forward_batch")
        # Layer-split prefetch: linear-attention layers kick the next
        # full-attention layer's owner-broadcast before their own attention, so
        # the HCCL transfer overlaps this layer and the following ones.
        # Full-attention layers must NOT kick: the broadcast would overwrite the
        # single remote scratch they are about to read (the next linear layer
        # picks their target up, always 1-3 layers ahead).
        if forward_batch is not None and getattr(self, "is_linear_attn", False):
            maybe_prefetch_next_full_attention_kv(
                forward_batch, self.next_full_attention_layer_id
            )
        output = self.self_attn(**kwargs)
        if isinstance(output, tuple):
            return output
        return output, None

    def _run_attn_sp(
        self,
        *,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        prev_topk_indices,
    ):
        topk_indices = None

        def attn_on_full_rows(full_rows):
            nonlocal topk_indices
            if not self.is_linear_attn:
                # MLA reads its QKV latent from the boundary's cached input, which
                # holds this rank's rows; point it at the gathered rows instead.
                get_attn_tp_context().set_attn_inputs(
                    AttentionInputs(
                        full_rows, forward_batch, self.self_attn.prepare_qkv_latent
                    )
                )
            output, topk_indices = self._run_attn(
                positions=positions,
                hidden_states=full_rows,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                input_on_attn_tp_slices=False,
                prev_topk_indices=prev_topk_indices,
            )
            return output

        hidden_states = layernorm_sp.run_replicated_token_rows(
            hidden_states,
            attn_on_full_rows,
            output_is_tp_partial=True,
            total_rows=positions.shape[-1],
        )
        return hidden_states, topk_indices

    def _sp_mlp_output_is_tp_partial(self) -> bool:
        if isinstance(self.mlp, Glm5NextMoE):
            return not post_experts_output_is_complete(is_tp_path=True)
        return not is_dense_ffn_fully_dp()


class Glm5NextModel(nn.Module):
    def __init__(
        self,
        config: Glm5NextTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.padding_id = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.first_k_dense_replace = config.first_k_dense_replace
        self.pp_group = get_parallel().pp_group

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                **get_embedding_tp_kwargs(),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.alt_stream = (
            torch.cuda.Stream()
            if (
                _is_cuda
                or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
            )
            else None
        )

        self.cp_moe_fp8_transport = cp_moe_fp8_transport_supported()
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: self._build_layer(idx, prefix, quant_config),
            prefix=add_prefix("layers", prefix),
            stage_facts=lambda idx: Glm5NextDecoderLayer.stage_facts(
                config, idx, cp_moe_fp8_transport=self.cp_moe_fp8_transport
            ),
            layer_range=self.pipeline_layer_range(),
        )
        # Layer split: each KDA layer kicks the next full-attention layer's
        # owner-broadcast; the full-attention layers themselves must not (it would
        # overwrite the scratch they are about to read). Each full layer's
        # preceding KDA run shares the same target (idempotent via the pending check).
        local_full_layers = [
            i
            for i in config.full_attention_layer_ids
            if self.start_layer <= i < self.end_layer
        ]
        for f_idx, full_layer_id in enumerate(local_full_layers):
            kick_start = (
                local_full_layers[f_idx - 1] + 1 if f_idx > 0 else self.start_layer
            )
            for i in range(kick_start, full_layer_id):
                self.layers[i].next_full_attention_layer_id = full_layer_id
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)
        self.finalize_norm = (
            install_terminal_finalize(self.layers, self.norm)
            if self.pp_group.is_last_rank and _uses_push_ar_fusion()
            else None
        )

        self.gemm_output_zero_allocator_size = 0
        if (
            _use_aiter_gfx95
            and config.n_routed_experts == 256
            and self.embed_tokens.embedding_dim == 7168
        ):
            num_moe_layers = sum(
                [
                    1
                    for i in range(len(self.layers))
                    if isinstance(self.layers[i].mlp, Glm5NextMoE)
                ]
            )

            allocate_size = 0
            for i in range(len(self.layers)):
                if isinstance(self.layers[i].mlp, Glm5NextMoE):
                    a2a_backend = get_moe_a2a_backend()
                    is_a2a_moe = (
                        a2a_backend.is_deepep()
                        or a2a_backend.is_mori()
                        or a2a_backend.is_mooncake()
                    )
                    tp_size = 1 if is_a2a_moe else get_parallel().tp_size
                    intermediate_size = (
                        config.moe_intermediate_size * config.n_shared_experts
                    )
                    share_expert_output_size_per_partition = divide(
                        intermediate_size * 2, tp_size
                    )
                    allocate_size = share_expert_output_size_per_partition
                    break

            self.gemm_output_zero_allocator_size = (
                get_dsv3_gemm_output_zero_allocator_size(
                    config.n_routed_experts,
                    num_moe_layers,
                    allocate_size,
                    self.embed_tokens.embedding_dim,
                )
            )
        self.layers_to_capture = []
        self.dflash_capture = False
        self.enable_a2a_moe = is_moe_input_scattered_across_dp_ranks()

    def pipeline_layer_range(self):
        return None

    def receive_pipeline_input(self, proxy, forward_batch):
        return self.layers[self.start_layer].attn_boundary.from_pp(proxy, forward_batch)

    def get_input_embeddings(self) -> torch.Tensor:
        return self.embed_tokens

    def _build_layer(self, idx: int, prefix: str, quant_config) -> nn.Module:
        """One decoder layer; the extension point a repeated-layer model takes."""
        return Glm5NextDecoderLayer(
            config=self.config,
            layer_id=idx,
            quant_config=quant_config,
            prefix=prefix,
            alt_stream=self.alt_stream,
            cp_moe_fp8_transport=self.cp_moe_fp8_transport,
        )

    @staticmethod
    def _captures_attn_tp_slices(layer, forward_batch) -> bool:
        # The capture sees the previous FFN's output rows for this batch, which
        # stay whole on an unpadded batch (--disable-attn-tp-gather).
        plan = layer.attn_boundary.plan
        edge = plan.edges[plan.variant_for(forward_batch)].incoming
        return TokenAxis.ATTN_TP in edge.produced.layout.sharded

    def _prepare_aux_hidden_state(self, aux_hidden_state: torch.Tensor) -> torch.Tensor:
        if self.dflash_capture and self.config.mhc:
            aux_hidden_state = hc_contract(aux_hidden_state, self.config.hc_mult)
        return aux_hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        total_num_layers = self.end_layer - self.start_layer
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.receive_pipeline_input(pp_proxy_tensors, forward_batch)
        device = hidden_states.device
        zero_allocator = BumpAllocator(
            buffer_size=total_num_layers * 2 * (2 if forward_batch.can_run_tbo else 1),
            dtype=torch.float32,
            device=device,
        )

        has_gemm_output_zero_allocator = hasattr(
            self, "gemm_output_zero_allocator_size"
        )

        gemm_output_zero_allocator = (
            BumpAllocator(
                buffer_size=self.gemm_output_zero_allocator_size,
                dtype=torch.float32,
                device=device,
            )
            if has_gemm_output_zero_allocator
            and self.gemm_output_zero_allocator_size > 0
            else None
        )

        normal_start_layer = self.start_layer
        normal_end_layer = self.end_layer
        if forward_batch.can_run_tbo and not self.dflash_capture:
            if (
                self.first_k_dense_replace > normal_start_layer
                and self.first_k_dense_replace < normal_end_layer
            ):
                normal_end_layer = self.first_k_dense_replace
            elif self.first_k_dense_replace < normal_start_layer:
                normal_end_layer = normal_start_layer = 0
        aux_hidden_states = AuxHiddenStateList()
        topk_indices = (
            pp_proxy_tensors.tensors.get("topk_indices")
            if pp_proxy_tensors is not None
            else None
        )
        for i in range(normal_start_layer, normal_end_layer):
            # NOTE: torch dynamo does not support graph break in context manager
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:

                def capture_output(aux_hidden_state, *, owned=False):
                    aux_hidden_state = self._prepare_aux_hidden_state(aux_hidden_state)
                    owned = owned or (self.dflash_capture and self.config.mhc)
                    if (
                        self.enable_a2a_moe
                        and i > self.first_k_dense_replace
                        and self._captures_attn_tp_slices(
                            layer=self.layers[i], forward_batch=forward_batch
                        )
                    ):
                        group = get_parallel().attn_tp_group
                        aux_hidden_state = group.all_gather(aux_hidden_state, dim=0)
                        owned = owned or group.world_size > 1
                    aux_hidden_states.capture(aux_hidden_state, owned=owned)

                layer = self.layers[i]
                (hidden_states, topk_indices) = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    zero_allocator,
                    gemm_output_zero_allocator,
                    prev_topk_indices=topk_indices,
                    capture_output=capture_output
                    if i in self.layers_to_capture
                    else None,
                )

        if normal_end_layer != self.end_layer:
            hidden_states = model_forward_stages(
                layers=self.layers[normal_end_layer : self.end_layer],
                enable_tbo=True,
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
                zero_allocator=zero_allocator,
            )

        if not self.pp_group.is_last_rank:
            proxy = residual_batch.to_pp(hidden_states, forward_batch)
            if (
                topk_indices is not None
                and is_deepseek_dsa(self.config)
                and dsa_layer_skips_topk(self.config, self.end_layer)
            ):
                proxy.tensors["topk_indices"] = topk_indices
            return proxy
        else:
            if forward_batch.forward_mode.is_idle():
                hidden_states = residual_batch.complete_output(
                    hidden_states, forward_batch
                )
            else:
                hidden_states = residual_batch.final_norm(
                    hidden_states,
                    forward_batch,
                    self.norm,
                    finalize_norm=self.finalize_norm,
                )

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


class Glm5NextForConditionalGeneration(nn.Module):
    supports_pd_decode_metadata_only_mm_inputs = True
    vision_weight_prefixes = ("visual.",)

    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_substr={
            "model.visual": "visual",
            **(
                {
                    # ModelSlim W8A8 checkpoint naming variants.
                    ".forget_gate.": ".",
                    ".attn_hc.": ".hc_attn_",
                    ".ffn_hc.": ".hc_ffn_",
                }
                if is_npu()
                else {}
            ),
        },
        orig_to_new_prefix={
            "model.language_model.": "model.",
        },
        orig_to_new_suffix={".attn.qkv": ".attn.qkv_proj"},
    )
    packed_modules_mapping = {
        "fused_qkv_a_proj_with_mqa": ["q_a_proj", "kv_a_proj_with_mqa"],
        **Glm5NextLinearAttention._PACKED_MODULES_MAPPING,
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "qkv_conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    fall_back_to_pt_during_load = False

    def precompile_kernels_after_loading(self) -> None:
        if _uses_push_ar_fusion():
            # Decode and verify batches up to 341 rows at hidden 6144.
            register_fused_all_reduce_comm(
                max_push_size=4 * 1024 * 1024,
                max_push_blocks=512,
                multinode_two_shot_min_tokens=_PUSH_AR_MULTINODE_TWO_SHOT_MIN_ROWS,
            )
        # The weight scales are packed to int32 only once loading is done.
        from sglang.srt.layers.moe.mega_moe import (
            should_auto_fuse_mega_moe_shared_experts,
        )
        from sglang.srt.layers.quantization.mxfp8_input import (
            accepts_mxfp8_swizzled_input,
        )

        is_sm100 = get_platform().is_sm100
        can_mxfp8_norm = (
            is_sm100
            and not self.config.mhc
            and can_use_rmsnorm_mxfp8_g32(self.config.hidden_size, torch.bfloat16)
        )
        fp8_layers = q_a_layers = 0
        mxfp8_attn_layers = mxfp8_ffn_layers = mxfp8_q_a_layers = 0
        mxfp8_input_norm_layers = mxfp8_post_norm_layers = 0
        fusion = None
        for layer_id in range(self.start_layer, self.end_layer):
            layer = self.model.layers[layer_id]
            enable = getattr(layer.self_attn, "enable_q_a_norm_fp8", None)
            if enable is not None and enable(_FP8_INPUT_MIN_ROWS):
                q_a_layers += 1
            enable_mx = getattr(layer.self_attn, "enable_q_a_norm_mxfp8", None)
            if is_sm100 and enable_mx is not None and enable_mx():
                mxfp8_q_a_layers += 1
            fusion = getattr(layer.__dict__.get("attn_boundary"), "fusions", None)
            if fusion is not None and layer._qkv_a_takes_fp8():
                fusion.attn_input_fp8_min_rows = _FP8_INPUT_MIN_ROWS
                fp8_layers += 1
            ffn_proj = getattr(
                getattr(layer.mlp, "shared_experts", None), "gate_up_proj", None
            ) or getattr(layer.mlp, "gate_up_proj", None)
            ffn_takes_mxfp8 = accepts_mxfp8_swizzled_input(ffn_proj)
            fused_shared_decode = getattr(
                layer.mlp, "_supports_fused_shared_mxfp8_decode", False
            )
            if fused_shared_decode:
                layer.mlp._get_fused_shared_mxfp8_weights()
            qkv_takes_mxfp8 = layer._qkv_a_takes_mxfp8()
            if is_sm100 and fusion is not None:
                if qkv_takes_mxfp8:
                    fusion.attn_input_mxfp8 = True
                    mxfp8_attn_layers += 1
                if (
                    isinstance(fusion, CustomAllReduceFusion)
                    and ffn_takes_mxfp8
                    and not fused_shared_decode
                ):
                    fusion.ffn_input_mxfp8 = True
                    mxfp8_ffn_layers += 1
            if (
                can_mxfp8_norm
                and type(layer.input_layernorm) is RMSNorm
                and qkv_takes_mxfp8
            ):
                layer.input_layernorm._attach_mxfp8_g32 = True
                mxfp8_input_norm_layers += 1
            skip_post_norm_mxfp8 = isinstance(layer.mlp, Glm5NextMoE) and (
                should_auto_fuse_mega_moe_shared_experts(layer.mlp)
                or get_parallel().attn_cp_size > 1
            )
            if (
                can_mxfp8_norm
                and type(layer.post_attention_layernorm) is RMSNorm
                and ffn_takes_mxfp8
                and not skip_post_norm_mxfp8
            ):
                layer.post_attention_layernorm._attach_mxfp8_g32 = True
                mxfp8_post_norm_layers += 1
        if fp8_layers or q_a_layers:
            log_info_on_rank0(
                logger,
                f"FP8 inputs: qkv_a from the {type(fusion).__name__} boundary on "
                f"{fp8_layers} layers, q-LoRA norm on {q_a_layers} layers",
            )
        if (
            mxfp8_attn_layers
            or mxfp8_ffn_layers
            or mxfp8_q_a_layers
            or mxfp8_input_norm_layers
            or mxfp8_post_norm_layers
        ):
            log_info_on_rank0(
                logger,
                f"MXFP8 inputs: attn_boundary={mxfp8_attn_layers}, "
                f"ffn_boundary={mxfp8_ffn_layers}, q_a_norm={mxfp8_q_a_layers}, "
                f"input_norm={mxfp8_input_norm_layers}, post_norm={mxfp8_post_norm_layers}",
            )
        if q_a_layers:
            precompile_rmsnorm(
                self.config.q_lora_rank,
                torch.bfloat16,
                RMSNormMode.PLAIN,
                False,
                g128=True,
            )
        if mxfp8_q_a_layers:
            precompile_rmsnorm(
                self.config.q_lora_rank,
                torch.bfloat16,
                RMSNormMode.PLAIN,
                False,
                mxfp8_g32=True,
            )
            if can_use_dual_rmsnorm_mxfp8_g32(
                self.config.q_lora_rank, self.config.kv_lora_rank, torch.bfloat16
            ):
                precompile_dual_rmsnorm_mxfp8_g32(
                    self.config.q_lora_rank,
                    self.config.kv_lora_rank,
                    torch.bfloat16,
                )
        if is_sm100 and not self.config.mhc and get_parallel().attn_cp_size > 1:
            from sglang.kernels.ops.moe.moe_finalize_cp_reduce_scatter import (
                preinitialize_cp_finalize_workspace,
            )

            cp_variants = _collect_cp_finalize_variants(
                self.model.layers[self.start_layer : self.end_layer]
            )
            preinitialize_cp_finalize_workspace(
                get_parallel().attn_cp_group,
                torch.device("cuda", torch.cuda.current_device()),
                variants=cp_variants,
            )
        if mxfp8_input_norm_layers or mxfp8_post_norm_layers:
            for mode in (RMSNormMode.PLAIN, RMSNormMode.FUSED_ADD):
                precompile_rmsnorm(
                    self.config.hidden_size,
                    torch.bfloat16,
                    mode,
                    False,
                    mxfp8_g32=True,
                )
        if isinstance(fusion, DpAddNormFusion):
            if mxfp8_attn_layers:
                precompile_rmsnorm(
                    self.config.hidden_size,
                    torch.bfloat16,
                    RMSNormMode.FUSED_ADD,
                    False,
                    addend=True,
                    mxfp8_g32=True,
                )
            for g128 in (False, True):
                precompile_rmsnorm(
                    self.config.hidden_size,
                    torch.bfloat16,
                    RMSNormMode.FUSED_ADD,
                    False,
                    addend=True,
                    g128=g128,
                )

    # An encoder-only server loads images as Glm4vImageProcessor does unified;
    # its GPU decode applies only under SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.
    encoder_media_processor_config = EncoderMediaProcessorConfig(
        image_decode_mode=True, smart_rgb_conversion=True
    )

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        if self.config.is_kda_layer(layer_idx):
            linear = self.config.linear_attn_config
            width = linear["num_heads"] * linear["head_dim"]
            if module_name == "qkv_proj":
                return self.config.hidden_size, 3 * width
            if module_name == "o_proj":
                return width, self.config.hidden_size
        return get_default_hidden_dim(module_name, self.config, layer_idx)

    def __init__(
        self,
        config: Glm5NextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        vision_utils.update_vit_attn_dummy_heads_config(config)
        self.mm_config = config
        text_config = config.text_config
        self.encoder_only = bool(getattr(config, "encoder_only", False))
        self.language_only = bool(getattr(config, "language_only", False))

        self.fuse_qkv_a_proj = (
            not self.encoder_only
            and getattr(text_config, "q_lora_rank", None) is not None
        )

        self.pp_group = get_parallel().pp_group
        # Images are embedded on the first pipeline stage only.
        self.builds_visual = (
            not self.language_only
            and self.pp_group.is_first_rank
            and not should_skip_vision_tower(config)
        )
        self.config = text_config
        self.quant_config = quant_config
        self.use_dsa = is_deepseek_dsa(text_config)
        self.num_fused_shared_experts = 0
        self.model = None
        self.lm_head = None
        self.logits_processor = None
        if not self.encoder_only:
            # The weight loader reads this after the build.
            self.num_fused_shared_experts = get_num_fused_shared_experts()
            if self.num_fused_shared_experts:
                log_info_on_rank0(logger, "Shared experts fusion optimization enabled.")
            self.model = self._build_model(
                text_config, quant_config, add_prefix("model", prefix)
            )
            if self.pp_group.is_last_rank:
                if self.pp_group.world_size == 1 and text_config.tie_word_embeddings:
                    self.lm_head = self.model.embed_tokens
                else:
                    self.lm_head = ParallelLMHead(
                        text_config.vocab_size,
                        text_config.hidden_size,
                        quant_config=quant_config,
                        prefix=add_prefix("lm_head", prefix),
                        use_attn_tp_group=get_parallel().enable_dp_lm_head,
                    )
            else:
                self.lm_head = PPMissingLayer()
            self.logits_processor = LogitsProcessor(text_config)

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: (
                {
                    layer_id: layer.mlp.get_moe_weights()
                    for layer_id, layer in enumerate(self.model.layers)
                    if isinstance(layer.mlp, Glm5NextMoE)
                }
                if self.model is not None
                else {}
            )
        )
        self.capture_aux_hidden_states = False

        if not self.encoder_only:
            get_attn_tp_context().init_context(
                getattr(text_config, "q_lora_rank", None),
                self.use_dsa,
                text_config.mhc,
            )

        self.use_data_parallel = get_mm().mm_enable_dp_encoder
        self.visual = None
        if self.builds_visual:
            vision_quant_config = resolve_vision_quant_config(
                quant_config,
                allow_serialized_fp8=True,
                pass_through_other=True,
                vision_name_mapper=VISION_ATTN_QKV_MAPPER,
            )
            self.visual = Glm5NextVisionModel(
                config.vision_config,
                quant_config=vision_quant_config,
                prefix=add_prefix("visual", prefix),
                use_data_parallel=self.use_data_parallel,
            )
        self.is_mrope_enabled = not self.encoder_only and "mrope_section" in (
            self.config.rope_scaling or {}
        )

    def prepare_kda_cp_async_graph(self, max_local_tokens, device):
        # Only this model consumes the workspace. Shared CP BCG initialization
        # must not reserve symmetric memory for Kimi or other architectures.
        eligible = self.model is not None and any(
            isinstance(module, Glm5NextLinearAttention)
            and module.kda_cp_async_projection_weight() is not None
            for module in self.model.modules()
        )
        prepare_kda_cp_async_graph(
            max_local_tokens,
            self.config.hidden_size,
            device,
            projection_eligible=eligible,
        )

    def get_input_embeddings(self) -> nn.Embedding:
        if self.model is None:
            raise AttributeError(
                "get_input_embeddings() is not available in encoder-only mode"
            )
        return self.model.embed_tokens

    def _build_model(self, text_config, quant_config, prefix: str) -> nn.Module:
        """The backbone; the extension point a repeated-layer model takes."""
        return Glm5NextModel(text_config, quant_config, prefix=prefix)

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        # Kept in lockstep with the wrapper gate below: a divergence drops the
        # shared-expert weights and runs the fused slot uninitialized.
        text_config = getattr(hf_config, "text_config", hf_config)
        if not getattr(text_config, "n_shared_experts", None):
            return "No shared experts are defined in the config."
        if getattr(text_config, "n_shared_experts", None) != 1:
            return "Shared experts fusion requires exactly one shared expert."
        if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
            first_sparse_layer = getattr(text_config, "first_k_dense_replace", 0)
            for layer_id in range(first_sparse_layer, text_config.num_hidden_layers):
                moe_prefix = f"model.layers.{layer_id}.mlp"
                if quant_config.is_layer_excluded(
                    f"{moe_prefix}.shared_experts"
                ) and not quant_config.is_layer_excluded(f"{moe_prefix}.experts"):
                    return (
                        "ModelOpt FP4 keeps shared experts unquantized while routed "
                        "experts are quantized."
                    )
        if get_parallel().moe_ep_size > 1:
            return (
                "Shared experts fusion is not supported together with expert "
                "parallelism yet."
            )

        if _is_cuda:
            if _device_sm is not None and _device_sm < 80:
                return "Shared experts fusion requires SM80 or newer GPUs."
            if get_moe_a2a_backend().is_deepep():
                return (
                    "Shared experts fusion is not supported when Deepep MoE backend "
                    "is enabled."
                )
        else:
            if not _use_aiter_gfx95:
                return "HIP shared experts fusion requires AITER on a gfx950 device."
            if not get_moe_a2a_backend().is_none():
                return (
                    "HIP shared experts fusion is not supported when an MoE A2A "
                    "backend is enabled."
                )
            parallel = get_parallel()
            if (
                parallel.tp_size not in (4, 8)
                or parallel.moe_tp_size != parallel.tp_size
            ):
                return "HIP shared experts fusion is validated only for TP4 and TP8."
            if (
                getattr(text_config, "model_type", None) != "glm5_next_text"
                or getattr(text_config, "hidden_size", None) != 4096
                or getattr(text_config, "moe_intermediate_size", None) != 2048
                or getattr(text_config, "n_routed_experts", None) != 288
                or getattr(text_config, "num_experts_per_tok", None) != 8
            ):
                return (
                    "HIP shared experts fusion is validated only for the "
                    "GLM-5.3-Flash E=288/topk=8 expert geometry."
                )
            if (
                getattr(text_config, "hidden_act", None) != "silu"
                or getattr(text_config, "swiglu_limit", None) != 10.0
            ):
                return (
                    "HIP shared experts fusion requires the validated "
                    "clamped SiLU G1U1 activation."
                )
            if quant_config is not None and quant_config.get_name() == "quark":
                return cls._quark_mxfp4_shared_fusion_disable_reason(
                    text_config, quant_config
                )
            if (
                quant_config is None
                or quant_config.get_name() != "fp8"
                or not getattr(quant_config, "is_checkpoint_fp8_serialized", False)
                or getattr(quant_config, "weight_block_size", None) != [128, 128]
                or getattr(quant_config, "activation_scheme", None) != "dynamic"
            ):
                return (
                    "HIP shared experts fusion requires serialized dynamic "
                    "128x128 block-FP8 experts."
                )
            ignored_layers = getattr(quant_config, "ignored_layers", [])
            packed_mapping = getattr(quant_config, "packed_modules_mapping", {})
            first_sparse_layer = getattr(text_config, "first_k_dense_replace", 0)
            for layer_id in range(first_sparse_layer, text_config.num_hidden_layers):
                moe_prefix = f"model.layers.{layer_id}.mlp"
                if is_layer_skipped(
                    f"{moe_prefix}.experts", ignored_layers, packed_mapping
                ) or is_layer_skipped(
                    f"{moe_prefix}.shared_experts", ignored_layers, packed_mapping
                ):
                    return (
                        "HIP shared experts fusion requires routed and shared "
                        "experts to use the same block-FP8 layout."
                    )
        return None

    @staticmethod
    def _quark_mxfp4_shared_fusion_disable_reason(text_config, quant_config):
        from sglang.srt.layers.quantization.quark.utils import (
            deep_compare,
            should_ignore_layer,
        )

        reason = (
            "HIP shared experts fusion requires routed and shared experts to "
            "use the same Quark MXFP4 layout."
        )
        if not quant_config.can_fuse_shared_expert():
            return reason
        lookup_stub = torch.nn.Module()
        first_sparse_layer = getattr(text_config, "first_k_dense_replace", 0)
        for layer_id in range(first_sparse_layer, text_config.num_hidden_layers):
            moe_prefix = f"model.layers.{layer_id}.mlp"
            routed_name = f"{moe_prefix}.experts"
            shared_names = [
                f"{moe_prefix}.shared_experts.{proj}"
                for proj in ("gate_up_proj", "down_proj")
            ]
            if any(
                should_ignore_layer(
                    name,
                    ignore=quant_config.exclude_layers,
                    fused_mapping=quant_config.packed_modules_mapping,
                )
                for name in (routed_name, *shared_names)
            ):
                return reason
            try:
                routed = quant_config._find_matched_config(routed_name, lookup_stub)
                shared = [
                    quant_config._find_matched_config(name, lookup_stub)
                    for name in shared_names
                ]
            except ValueError:
                return reason
            if not quant_config._is_mx_fp4(
                routed.get("weight"), routed.get("input_tensors")
            ) or not all(deep_compare(routed, cfg) for cfg in shared):
                return reason
        return None

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        """Return the model's fusable shared-expert count."""
        num_shared_experts = hf_config.text_config.n_shared_experts
        assert num_shared_experts == 1, (
            f"Only 1 fused shared expert is supported for {cls.__name__}"
        )
        return num_shared_experts

    def wants_prefill_autotune(self) -> bool:
        backend = get_moe_runner_backend()
        return (
            (backend.is_flashinfer_trtllm() or backend.is_flashinfer_trtllm_routed())
            and self.moe_a2a_backend.is_none()
            and not is_dp_attention_enabled()
        )

    def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> int:
        from sglang.srt.layers.moe.topk import TopKOutputFormat

        seen = set()
        for module in self.model.modules():
            if not isinstance(module, Glm5NextMoE):
                continue
            experts = module.experts
            key = (experts.w13_weight.shape, experts.w2_weight.shape)
            if key in seen:
                continue
            seen.add(key)
            hidden_states = torch.randn(
                (num_tokens, module.gate.weight.shape[1]),
                dtype=dtype,
                device=experts.w13_weight.device,
            )
            router_logits = module.gate(hidden_states)
            topk_output = module.topk(hidden_states, router_logits)
            experts(hidden_states, topk_output)
            max_defer = module._effective_deferred_finalize_max_tokens()
            supports_defer = (
                experts.supports_deferred_finalize
                if topk_output.format == TopKOutputFormat.BYPASSED
                else experts.supports_routed_deferred_finalize
            )
            if (
                experts.runner_backend is not None
                and (
                    experts.runner_backend.is_flashinfer_trtllm()
                    or experts.runner_backend.is_flashinfer_trtllm_routed()
                )
                and module.shared_experts is not None
                and not module._shared_expert_tp1
                and module.num_fused_shared_experts == 0
                and supports_defer
                and (max_defer <= 0 or num_tokens <= max_defer)
            ):
                experts.forward_deferred_finalize(hidden_states, topk_output)
            del hidden_states, router_logits, topk_output
        if envs.SGLANG_FLASHINFER_AUTOTUNE_EXTEND.get():
            return 0
        return len(seen)

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        configure_eagle3_capture(self, layer_ids)

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if not self.pp_group.is_last_rank:
            return

        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )

        self.capture_aux_hidden_states = True
        self.model.dflash_capture = True
        # Capturing before layer k + 1 gives the completed output of layer k.
        self.model.layers_to_capture = [val + 1 for val in layer_ids]

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        require_vision_tower(self.visual, type(self).__name__)
        pixel_values = torch.cat([item.feature for item in items], dim=0).type(
            self.visual.dtype
        )
        image_grid_thw = torch.concat([item.image_grid_thw for item in items], dim=0)
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual, pixel_values, image_grid_thw.tolist(), rope_type="rope_3d"
            )
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        return image_embeds

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        require_vision_tower(self.visual, type(self).__name__)
        pixel_values = torch.cat([item.feature for item in items], dim=0).type(
            self.visual.dtype
        )
        video_grid_thw = torch.concat([item.video_grid_thw for item in items], dim=0)

        temp_frames_hw = []
        for t, h, w in video_grid_thw:
            repeated_row = (
                torch.tensor([1, h.item(), w.item()]).unsqueeze(0).repeat(t, 1)
            )
            temp_frames_hw.append(repeated_row)
        flattened_video_grid_thw = torch.cat(temp_frames_hw, dim=0)

        assert pixel_values.dim() == 2, pixel_values.dim()
        assert video_grid_thw.dim() == 2, video_grid_thw.dim()
        if items and getattr(items[0], "dp_decode_sharded", False):
            if len(items) != 1:
                raise ValueError("DP-sharded video decode requires one video item")
            dp_meta = items[0].dp_meta
            height = int(video_grid_thw[0][1])
            width = int(video_grid_thw[0][2])
            global_grid = [[1, height, width]] * int(dp_meta["n_units"])
            return run_dp_presharded_mrope_vision_model(
                self.visual,
                pixel_values,
                flattened_video_grid_thw.tolist(),
                global_grid,
                dp_meta["gpu_sample_counts"],
            )

        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual,
                pixel_values,
                flattened_video_grid_thw.tolist(),
                rope_type="rope_3d",
            )
        video_embeds = self.visual(pixel_values, grid_thw=flattened_video_grid_thw)
        return video_embeds

    def prepare_cp_inputs(self, forward_batch, **kwargs):
        """Finish multimodal embedding injection before the runner shards tokens."""
        input_embeds = kwargs.pop("input_embeds", None)
        positions = (
            forward_batch.mrope_positions
            if self.is_mrope_enabled
            else forward_batch.positions
        )
        if not self.pp_group.is_first_rank:
            # The residual stream arrives from the previous stage, not an embedding.
            return None, positions, kwargs
        if input_embeds is None or forward_batch.contains_mm_inputs():
            input_embeds = prepare_mm_inputs(
                forward_batch.input_ids,
                forward_batch,
                self.model,
                kwargs,
                multimodal_model=self,
            )
        return input_embeds, positions, kwargs

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions

        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            if input_embeds is not None and not forward_batch.contains_mm_inputs():
                # Preserve input_embeds / replace_embeds supplied by the runner.
                # The MM routine otherwise performs a fresh token lookup.
                hidden_states = self.model(
                    input_ids=input_ids,
                    positions=positions,
                    forward_batch=forward_batch,
                    input_embeds=input_embeds,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
            else:
                hidden_states = general_mm_embed_routine(
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    language_model=self.model,
                    multimodal_model=self,
                    positions=positions,
                    pp_proxy_tensors=pp_proxy_tensors,
                )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        if self.pp_group.is_last_rank:
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
            )
        return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn=False):
        weights = Glm5NextForConditionalGeneration.hf_to_sglang_mapper.apply(weights)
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

        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            (".fused_qkvbfg_a_proj", ".q_proj", 0),
            (".fused_qkvbfg_a_proj", ".k_proj", 1),
            (".fused_qkvbfg_a_proj", ".v_proj", 2),
            (".fused_qkvbfg_a_proj", ".b_proj", 3),
            (".fused_qkvbfg_a_proj", ".f_a_proj", 4),
            (".fused_qkvbfg_a_proj", ".g_a_proj", 5),
            (".fused_fg_b_proj", ".f_b_proj", 0),
            (".fused_fg_b_proj", ".g_b_proj", 1),
            (".fused_bfg_a_proj", ".b_proj", 0),
            (".fused_bfg_a_proj", ".f_a_proj", 1),
            (".fused_bfg_a_proj", ".g_a_proj", 2),
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".qkv_conv1d", ".q_conv1d", 0),
            (".qkv_conv1d", ".k_conv1d", 1),
            (".qkv_conv1d", ".v_conv1d", 2),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )

        if is_nextn:
            nextn_layer_prefix = f"model.layers.{nextn_layer_id}"
            nextn_spec_weight_names = [
                "shared_head.norm",
                "eh_proj",
                "enorm",
                "hnorm",
            ]

        fuse_qkv_a_proj = getattr(self, "fuse_qkv_a_proj", False)
        cached_a_proj: dict[str, torch.Tensor] = {} if fuse_qkv_a_proj else None
        qc = self.quant_config
        if qc is not None and qc.get_name() in {"awq", "awq_marlin", "moe_wna16"}:
            fused_cat_dim = 1
        else:
            fused_cat_dim = 0

        params_dict = dict(self.named_parameters())

        def maybe_map_fp8_block_scale_name(name: str) -> str:
            # Quark stores dequantization scales without native block-FP8's
            # "_inv" suffix, including fused w13/w2 expert parameters.
            if name not in params_dict and name.endswith("weight_scale"):
                candidate = name + "_inv"
                if candidate in params_dict:
                    return candidate
            return name

        weight_names = []
        pending_indexer_wk = {}
        for name, loaded_weight in weights:
            is_visual_weight = "visual" in name
            if getattr(self, "encoder_only", False) and not is_visual_weight:
                continue
            if is_visual_weight and not self.builds_visual:
                continue

            if "language_model." in name:
                name = name.replace("language_model.", "")
            if "model.visual." in name:
                name = name.replace("model.visual.", "visual.")

            if "visual" in name:
                name = name.replace("attn.qkv.", "attn.qkv_proj.")
                loaded_weight = vision_utils.pad_vit_attn_dummy_heads(
                    self.mm_config, name, loaded_weight
                )

            weight_names.append(name)

            if self.num_fused_shared_experts > 0 and "mlp.shared_experts" in name:
                name = name.replace(
                    "mlp.shared_experts",
                    f"mlp.experts.{self.config.n_routed_experts}",
                )

            if not is_nextn:
                if hasattr(self.config, "num_nextn_predict_layers"):
                    num_nextn_layers = self.config.num_nextn_predict_layers
                    if num_nextn_layers > 0 and name.startswith("model.layers"):
                        name_list = name.split(".")
                        if (
                            len(name_list) >= 3
                            and int(name_list[2]) >= self.config.num_hidden_layers
                        ):
                            continue
            else:
                if not name.startswith(nextn_layer_prefix):
                    continue

                if "shared_head.head" in name or "embed_tokens" in name:
                    continue

                is_decoder = True
                for weight_name in nextn_spec_weight_names:
                    if weight_name in name:
                        name = name.replace(nextn_layer_prefix, "model")
                        is_decoder = False
                        break
                if is_decoder:
                    name = name.replace(nextn_layer_prefix, "model.decoder")

            if "rotary_emb.inv_freq" in name:
                continue
            if "hc_head" in name:
                continue
            if (
                ".indexer.wk." in name or ".indexer.weights_proj." in name
            ) and _load_fused_indexer_wk(
                name,
                loaded_weight,
                params_dict,
                pending_indexer_wk,
                self.quant_config,
            ):
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "mlp.experts" in name:
                    continue
                candidate = name.replace(weight_name, param_name)
                candidate = maybe_map_fp8_block_scale_name(candidate)
                if (
                    param_name
                    in {
                        ".fused_qkvbfg_a_proj",
                        ".fused_bfg_a_proj",
                        ".fused_fg_b_proj",
                        ".qkv_proj",
                        ".qkv_conv1d",
                    }
                    and candidate not in params_dict
                ):
                    continue
                name = candidate
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name = name.replace(weight_name, param_name)
                    name = maybe_map_fp8_block_scale_name(name)
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    if is_expert_weight:
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        continue

                    if fuse_qkv_a_proj and (
                        "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                    ):
                        cached_a_proj[name] = loaded_weight
                        q_a_proj_name = (
                            name
                            if "q_a_proj" in name
                            else name.replace("kv_a_proj_with_mqa", "q_a_proj")
                        )
                        kv_a_proj_name = (
                            name
                            if "kv_a_proj_with_mqa" in name
                            else name.replace("q_a_proj", "kv_a_proj_with_mqa")
                        )
                        if (
                            q_a_proj_name in cached_a_proj
                            and kv_a_proj_name in cached_a_proj
                        ):
                            fused_weight = torch.cat(
                                [
                                    cached_a_proj[q_a_proj_name],
                                    cached_a_proj[kv_a_proj_name],
                                ],
                                dim=fused_cat_dim,
                            )
                            target = (
                                name.replace("q_a_proj", "fused_qkv_a_proj_with_mqa")
                                if "q_a_proj" in name
                                else name.replace(
                                    "kv_a_proj_with_mqa",
                                    "fused_qkv_a_proj_with_mqa",
                                )
                            )
                            target = maybe_map_fp8_block_scale_name(target)
                            if target in params_dict:
                                param = params_dict[target]
                                weight_loader = getattr(
                                    param, "weight_loader", default_weight_loader
                                )
                                weight_loader(param, fused_weight)
                            cached_a_proj.pop(q_a_proj_name, None)
                            cached_a_proj.pop(kv_a_proj_name, None)
                        continue

                    name = maybe_map_fp8_block_scale_name(name)
                    if name not in params_dict:
                        continue

                    if name.endswith(".A_log") and loaded_weight.dim() == 1:
                        loaded_weight = loaded_weight.view(1, 1, -1, 1)

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)

        if pending_indexer_wk:
            raise ValueError(
                "Incomplete DSA indexer wk weights: "
                + ", ".join(sorted(pending_indexer_wk)[:6])
            )

        # Weight-loading unit tests run this unbound on a stand-in with no decoder stack.
        if not is_nextn and isinstance(self, Glm5NextForConditionalGeneration):
            self._prepare_fused_decode_layers()

        if getattr(self, "encoder_only", False):
            run_post = False
        elif is_nextn:
            decoder_attn = getattr(self.model.decoder, "self_attn", None)
            run_post = decoder_attn is not None and hasattr(decoder_attn, "kv_b_proj")
        else:
            run_post = True
        if run_post:
            DeepseekV2WeightLoaderMixin.post_load_weights(
                self, is_nextn=is_nextn, weight_names=weight_names
            )

    def post_load_weights(self, is_nextn: bool = False, weight_names=None):
        if self.encoder_only:
            return
        DeepseekV2WeightLoaderMixin.post_load_weights(
            self, is_nextn=is_nextn, weight_names=weight_names
        )
        # Loaders that skip load_weights (dummy, sharded state, remote instance)
        # call only this.
        if not is_nextn:
            self._prepare_fused_decode_layers()

    def _prepare_fused_decode_layers(self) -> None:
        if self.model is None:
            return
        for layer in self.model.layers:
            if not isinstance(layer, PPMissingLayer) and isinstance(
                layer.self_attn, Glm5NextLinearAttention
            ):
                layer.self_attn._prepare_fused_decode()

    def get_embed_and_head(self):
        if self.model is None or self.lm_head is None:
            raise AttributeError(
                "get_embed_and_head() is not available in encoder-only mode"
            )
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        if self.model is None or self.lm_head is None:
            raise AttributeError(
                "set_embed_and_head() is not available in encoder-only mode"
            )
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        config = getattr(config, "text_config", config)
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.n_routed_experts,
            num_groups=None,
        )


def _ffn_boundary_has_cp_reduce_scatter(layer) -> bool:
    """Whether any bound FFN exit path on ``layer`` uses equal-shard CP ReduceScatter."""
    from sglang.srt.layers.layer_boundary.ops import attn_cp_reduce_scatter_output

    boundary = getattr(layer, "ffn_boundary", None)
    plan = getattr(boundary, "plan", None)
    paths = getattr(plan, "paths", None)
    if not paths:
        return False
    return any(
        not path.writes_at_handoff
        and path.output.transform is None
        and path.output.sum_impl is None
        and not path.returns_over_dp
        and path.output_move_completes_sum
        and path.output_move is attn_cp_reduce_scatter_output
        for path in paths.values()
    )


def _collect_cp_finalize_variants(layers) -> tuple[tuple[torch.dtype, int, bool], ...]:
    """Return canonical CP finalize+RS variants reachable across ``layers``."""
    variants: set[tuple[torch.dtype, int, bool]] = set()
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if (
            getattr(layer, "is_layer_sparse", False)
            and isinstance(mlp, Glm5NextMoE)
            and not mlp._shared_expert_tp1
            and mlp.num_fused_shared_experts == 0
            and getattr(mlp.experts, "supports_routed_deferred_finalize", False)
            and _ffn_boundary_has_cp_reduce_scatter(layer)
        ):
            top_k = int(mlp.config.num_experts_per_tok)
            has_shared = mlp.shared_experts is not None
            variants.add((torch.float32, top_k, has_shared))
            variants.add((torch.bfloat16, top_k, has_shared))
    return tuple(sorted(variants, key=lambda v: (str(v[0]), v[1], v[2])))


EntryClass = [Glm5NextForConditionalGeneration]
