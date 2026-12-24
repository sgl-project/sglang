# Adapted from the DFlash reference implementation (HF) but implemented with
# SGLang primitives (RadixAttention + SGLang KV cache). Most drafts borrow the
# target embedding and LM head; Nemotron 3.5 drafts carry their own embedding.

from __future__ import annotations

import copy
import logging
from functools import partial
from typing import TYPE_CHECKING, Any, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.kernels.ops.speculative.dflash import (
    dflash_grouped_conv,
    selector_walk_triton,
)
from sglang.srt.arg_groups.choices import DFLASH_MLA_ONLY_DRAFT_BACKENDS
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.configs.laguna import normalize_gating
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
)
from sglang.srt.layers.qk_norm import apply_qk_norm
from sglang.srt.layers.quantization.row_fp8_weights import (
    PREPACKED_NVFP4_SUFFIXES,
    PrepackedNvFp4Linear,
    expand_row_scale_weights,
    get_row_fp8_precision,
    has_learned_mask_embedding,
    reject_unexpanded_row_fp8_weight,
    should_apply_row_fp8_w8a8_corrections,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    bf16_gemm_dispatch,
    get_bf16_gemm_backend,
    register_gfx950_unquantized_gemm_shapes,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import bind_or_assign, set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, layer_window_locs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.utils import keeps_no_quant_config
from sglang.srt.runtime_context import get_parallel, get_spec, process_model_config
from sglang.srt.speculative.dflash_candidate_topk import (
    candidate_topk,
    muse_gfx95_like,
    unsharded_head_vocab_size,
)
from sglang.srt.speculative.dflash_utils import (
    can_dflash_slice_qkv_weight,
    get_dflash_attention_sliding_window_size,
    get_dflash_layer_types,
    is_dense_head_weight,
    is_nemotron_35_draft_config,
    parse_dflash_draft_config,
)
from sglang.srt.speculative.draft_lm_head_nvfp4 import derived_weights_region
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import (
    BumpAllocator,
    is_cuda,
    is_flashinfer_available,
    is_gfx95_supported,
    is_hip,
    is_npu,
)
from sglang.srt.utils.device import get_compiler_backend

_is_cuda = is_cuda()
_is_npu = is_npu()
# Imported after sglang.srt.layers.quantization to avoid its circular import
# through modelslim -> linear_method_npu.
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (  # noqa: E402
    is_npu_mxfp8_act_linear,
    is_npu_mxfp8_act_quant_config,
    is_npu_w8a8_mxfp8_linear,
)
_tl_dflash_grouped_conv = None
_tl_dflash_conv_finish_add_rmsnorm = None
_tl_draft_split_qkv_qknorm_rope = None
_tl_draft_split_qkv_qknorm_rope_kvcache = None
_tl_draft_kv_knorm_rope_store = None
_tl_draft_kv_knorm_rope_store_all_layers = None
if _is_npu:
    from sgl_kernel_npu.operators.norm import split_qkv_rmsnorm_rope

    _tl_dflash_mod = None
    try:
        from sgl_kernel_npu.operators.speculative import muse_glimmer as _sgl_mg

        if _sgl_mg.is_muse_glimmer_tilelang_available():
            _tl_dflash_mod = _sgl_mg
    except Exception:
        _tl_dflash_mod = None
    if _tl_dflash_mod is None:
        try:
            from sglang.srt.hardware_backend.npu.modules import (
                muse_glimmer_tilelang as _local_mg,
            )

            if _local_mg.is_tilelang_available():
                _tl_dflash_mod = _local_mg
        except Exception:
            _tl_dflash_mod = None
    if _tl_dflash_mod is not None:
        _tl_dflash_grouped_conv = getattr(
            _tl_dflash_mod, "tilelang_dflash_grouped_conv", None
        )
        _tl_dflash_conv_finish_add_rmsnorm = getattr(
            _tl_dflash_mod, "fused_dflash_conv_finish_add_rmsnorm", None
        )
        _tl_draft_split_qkv_qknorm_rope = getattr(
            _tl_dflash_mod, "fused_draft_split_qkv_qknorm_rope", None
        )
        _tl_draft_split_qkv_qknorm_rope_kvcache = getattr(
            _tl_dflash_mod, "fused_draft_split_qkv_qknorm_rope_kvcache", None
        )
        _tl_draft_kv_knorm_rope_store = getattr(
            _tl_dflash_mod, "fused_draft_kv_knorm_rope_store", None
        )
        _tl_draft_kv_knorm_rope_store_all_layers = getattr(
            _tl_dflash_mod, "fused_draft_kv_knorm_rope_store_all_layers", None
        )
_is_gfx95 = is_hip() and is_gfx95_supported()
if muse_gfx95_like:
    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
        rowmajor_gemm,
        rowmajor_gemm_applies,
        rowmajor_gemm_partials,
    )
    from sglang.kernels.ops.speculative.dflash_candidates import MAX_PACKED_ID
    from sglang.kernels.ops.speculative.dflash_grouped_conv import (
        conv_applies,
        conv_finish_add_rmsnorm,
        conv_prepare,
    )

# MI355X, TP4 Muse Spark draft (SGLANG_ROCM_MUSE_DFLASH_DENSE): the QKV [2560, 8192], MLP down [8192, 7168] and
# gate/up [14336, 8192] weights on the row-major split-K GEMM at the widths it is tuned for (the ROW_MAJOR table);
# the gate/up from 33 to 128 rows on hipBLASLt, since aiter's tuned table picks a slower split-K kernel there with
# HBM-resident weights (63.5 vs 48.5 us at 64 rows, with the SiLU-and-mul).
_GFX950_ROWMAJOR_WEIGHTS = ((2560, 8192), (8192, 7168), (14336, 8192))
_GFX950_HIPBLASLT_WEIGHTS = ((14336, 8192),)
_GFX950_HIPBLASLT_ROWS = range(33, 129)
if TYPE_CHECKING:
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)


def _logical_linear_weight_shape(
    param: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    output_features: int,
) -> Tuple[int, ...]:
    """Return a checkpoint linear weight shape in logical elements."""
    loaded_shape = tuple(loaded_weight.shape)
    pack_factor = getattr(param, "pack_factor", None)
    if pack_factor is None or loaded_shape != tuple(param.shape):
        return loaded_shape

    logical_numel = int(loaded_weight.numel() * pack_factor)
    if logical_numel % output_features == 0:
        return (output_features, logical_numel // output_features)
    return (logical_numel,)


def _is_pow2_above_one(n: int) -> bool:
    return n > 1 and n & (n - 1) == 0


def _width_adapter(in_features: int, out_features: int) -> nn.Module:
    if in_features == out_features:
        return nn.Identity()
    return nn.Linear(in_features, out_features, bias=False)


def _get_dflash_attention_type(config, *, default: AttentionType) -> AttentionType:
    """Honor explicit causality while preserving legacy layer defaults."""
    text_config = config.get_text_config()
    is_causal = getattr(text_config, "is_causal", None)
    if is_causal is None:
        return default
    return AttentionType.DECODER if is_causal else AttentionType.ENCODER_ONLY


def _get_dflash_layer_attention_params(
    config, layer_id: int
) -> Tuple[int, AttentionType]:
    layer_types = get_dflash_layer_types(config)
    if layer_types is None:
        return -1, AttentionType.ENCODER_ONLY
    if layer_id >= len(layer_types):
        raise ValueError(
            "DFLASH config.layer_types must contain one entry per draft layer. "
            f"Got {len(layer_types)} entries, layer_id={layer_id}."
        )

    layer_type = layer_types[layer_id]
    if layer_type == "full_attention":
        return -1, _get_dflash_attention_type(
            config, default=AttentionType.ENCODER_ONLY
        )
    if layer_type == "sliding_attention":
        sliding_window_size = get_dflash_attention_sliding_window_size(config)
        assert sliding_window_size is not None
        return sliding_window_size, _get_dflash_attention_type(
            config, default=AttentionType.DECODER
        )
    raise ValueError(
        f"Unsupported DFLASH draft layer type. layer_types[{layer_id}]={layer_type!r}."
    )


_ROPE_DIM_SUPERSEDED_KEYS = frozenset(
    {"rope_dim", "partial_rotary_factor", "mrope_section", "mrope_interleaved"}
)


def _is_ergo_model() -> bool:
    try:
        config = process_model_config()
    except Exception:
        return False
    return getattr(getattr(config, "hf_config", None), "model_type", None) == "ergo"


class DFlashAttention(nn.Module):
    def __init__(
        self, config, layer_id: int, quant_config=None, prefix: str = ""
    ) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        tp_size = int(get_parallel().tp_size)
        total_num_heads = int(config.num_attention_heads)
        total_num_kv_heads = int(
            getattr(config, "num_key_value_heads", total_num_heads)
        )
        head_dim = int(getattr(config, "head_dim", hidden_size // total_num_heads))

        self.hidden_size = hidden_size
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        assert self.total_num_heads % tp_size == 0, (
            f"DFlashAttention requires total_num_heads divisible by tp_size. "
            f"total_num_heads={self.total_num_heads}, tp_size={tp_size}."
        )
        self.num_heads = self.total_num_heads // tp_size
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0, (
                f"DFlashAttention requires total_num_kv_heads divisible by tp_size when >= tp_size. "
                f"total_num_kv_heads={self.total_num_kv_heads}, tp_size={tp_size}."
            )
        else:
            assert tp_size % self.total_num_kv_heads == 0, (
                f"DFlashAttention requires tp_size divisible by total_num_kv_heads when total_num_kv_heads < tp_size. "
                f"total_num_kv_heads={self.total_num_kv_heads}, tp_size={tp_size}."
            )
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim

        attention_bias = bool(getattr(config, "attention_bias", False))
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        self.qkv_proj = self._build_qkv_proj(attention_bias, quant_config, prefix)
        self.o_proj = RowParallelLinear(
            self.total_num_heads * head_dim,
            hidden_size,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj" if prefix else "o_proj",
        )

        self.use_gemma_norm = bool(getattr(config, "use_gemma_norm", False))
        norm_cls = GemmaRMSNorm if self.use_gemma_norm else RMSNorm
        self.q_norm = norm_cls(head_dim, eps=rms_norm_eps)
        self.k_norm = norm_cls(head_dim, eps=rms_norm_eps)

        rope_theta, rope_scaling = get_rope_config(config)
        rotary_dim = head_dim
        partial_rotary_factor = float(getattr(config, "partial_rotary_factor", 1.0))
        if rope_scaling is not None and "rope_dim" in rope_scaling:
            # An explicit rope_dim is the trained rotary width (HF Qwen3 ignores the
            # copied target partial/M-RoPE fields); drafts only see 1-D positions.
            rotary_dim = int(rope_scaling["rope_dim"])
            partial_rotary_factor = 1.0
            rope_scaling = {
                k: v
                for k, v in rope_scaling.items()
                if k not in _ROPE_DIM_SUPERSEDED_KEYS
            }
        rope_is_neox_style = bool(
            getattr(
                config, "rope_is_neox_style", getattr(config, "is_neox_style", True)
            )
        )
        max_position_embeddings = int(getattr(config, "max_position_embeddings", 32768))
        self.rotary_emb = get_rope(
            head_dim,
            rotary_dim=rotary_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=rope_is_neox_style,
            partial_rotary_factor=partial_rotary_factor,
        )

        self.scaling = head_dim**-0.5
        rotary = self.rotary_emb
        self.use_table_qk_norm_rope = (
            not _is_npu
            and not self.use_gemma_norm
            and hasattr(rotary, "cos_sin_cache")
            and getattr(rotary, "rotary_dim", None) == head_dim
            and getattr(rotary, "is_neox_style", False)
        )
        self.sliding_window_size, self.attn_type = _get_dflash_layer_attention_params(
            config, layer_id
        )
        draft_cfg = parse_dflash_draft_config(draft_hf_config=config)
        self.v_scale: Optional[float] = draft_cfg.attention_value_scale
        self.attention_sink_bias = None
        if is_nemotron_35_draft_config(config) and bool(
            getattr(config, "attention_sink_bias", False)
        ):
            draft_attention_backend = get_spec().speculative_draft_attention_backend
            if draft_attention_backend != "trtllm_mha":
                raise ValueError(
                    "Nemotron 3.5 DSpark attention sinks require "
                    "--speculative-draft-attention-backend trtllm_mha, "
                    f"got {draft_attention_backend!r}."
                )
            self.attention_sink_bias = nn.Parameter(
                torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
            )
            set_weight_attrs(
                self.attention_sink_bias,
                {"weight_loader": sharded_weight_loader(0, parallel_group="tp")},
            )
        elif draft_cfg.attention_sink_bias:
            # Per-head sink bias; each TP rank owns its slice of the
            # all-heads checkpoint tensor.
            self.attention_sink_bias = nn.Parameter(
                torch.empty(self.num_heads, dtype=torch.float32 if _is_npu else None),
                requires_grad=False,
            )
            set_weight_attrs(
                self.attention_sink_bias,
                {"weight_loader": sharded_weight_loader(0, parallel_group="tp")},
            )
        self.attn = RadixAttention(
            num_heads=self.num_heads,
            head_dim=head_dim,
            scaling=self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=self.sliding_window_size,
            attn_type=self.attn_type,
            quant_config=quant_config,
        )
        # Whether the draft block's K/V are also written to the draft KV cache.
        self.save_kv_cache = True
        self._can_fuse_fp8_kv = (
            self.use_table_qk_norm_rope
            and not is_hip()
            and not muse_gfx95_like
            and head_dim in (64, 128, 256)
            and self.v_scale is None
            and _is_ergo_model()
        )

    def _build_qkv_proj(self, bias: bool, quant_config, prefix: str) -> nn.Module:
        return QKVParallelLinear(
            hidden_size=self.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj" if prefix else "qkv_proj",
        )

    def forward_prepare_npu(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)

        if self.use_gemma_norm:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q, k = apply_qk_norm(
                q, k, self.q_norm, self.k_norm, self.head_dim, allow_inplace=False
            )
            q, k = self.rotary_emb(positions, q, k)
            return q, k, v

        if (
            _tl_draft_split_qkv_qknorm_rope is not None
            and getattr(self.q_norm, "bias", None) is None
            and getattr(self.k_norm, "bias", None) is None
            and hasattr(self.rotary_emb, "cos_sin_cache")
            and getattr(self.rotary_emb, "rotary_dim", None) == self.head_dim
            and getattr(self.rotary_emb, "is_neox_style", False)
        ):
            tl_qkv = _tl_draft_split_qkv_qknorm_rope(
                qkv,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_norm.weight,
                self.k_norm.weight,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.q_norm.variance_epsilon,
            )
            if tl_qkv is not None:
                return tl_qkv

        if self.attn.layer_id == 0:
            self.rotary_emb.get_cos_sin_with_position(positions)
        q, k, v = split_qkv_rmsnorm_rope(
            qkv,
            self.rotary_emb.position_sin,
            self.rotary_emb.position_cos,
            self.q_size,
            self.kv_size,
            self.head_dim,
            eps=self.q_norm.variance_epsilon,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            q_bias=getattr(self.q_norm, "bias", None),
            k_bias=getattr(self.k_norm, "bias", None),
        )
        return q, k, v

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if _is_npu:
            fm = getattr(forward_batch, "forward_mode", None)
            attn_backend = get_attn_backend() if fm is not None else None
            pool = getattr(attn_backend, "token_to_kv_pool", None)
            if (
                fm is not None
                and self.save_kv_cache
                and _tl_draft_split_qkv_qknorm_rope_kvcache is not None
                and self.v_scale is None
                and not self.use_gemma_norm
                and (fm.is_decode() or fm.is_target_verify())
                and not fm.is_idle()
                and pool is not None
                and not getattr(pool, "is_quantized_kv_cache", False)
                and not getattr(pool, "is_modelslim_mxfp8", False)
                and forward_batch.out_cache_loc is not None
                and not getattr(attn_backend, "use_mla", False)
                and not getattr(attn_backend, "use_quant_flash_attn", False)
                and getattr(self.q_norm, "bias", None) is None
                and getattr(self.k_norm, "bias", None) is None
                and hasattr(self.rotary_emb, "cos_sin_cache")
                and getattr(self.rotary_emb, "rotary_dim", None) == self.head_dim
                and getattr(self.rotary_emb, "is_neox_style", False)
            ):
                layers_mapping = getattr(pool, "layers_mapping", None)
                if (
                    layers_mapping is not None
                    and layers_mapping[self.attn.layer_id][1]
                ):
                    kv_loc = attn_backend.forward_metadata.swa_out_cache_loc
                else:
                    kv_loc = forward_batch.out_cache_loc
                if kv_loc is not None:
                    k_cache, v_cache = pool.get_kv_buffer(self.attn.layer_id)
                    if (
                        k_cache is not None
                        and v_cache is not None
                        and k_cache.dtype == torch.bfloat16
                        and v_cache.dtype == torch.bfloat16
                        and k_cache.is_contiguous()
                        and v_cache.is_contiguous()
                    ):
                        qkv, _ = self.qkv_proj(hidden_states)
                        q_fused = _tl_draft_split_qkv_qknorm_rope_kvcache(
                            qkv,
                            positions,
                            self.rotary_emb.cos_sin_cache,
                            self.q_norm.weight,
                            self.k_norm.weight,
                            k_cache,
                            v_cache,
                            kv_loc,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            self.q_norm.variance_epsilon,
                        )
                        if q_fused is not None:
                            if self.attention_sink_bias is None:
                                attn_output = self.attn(
                                    q_fused,
                                    None,
                                    None,
                                    forward_batch,
                                    save_kv_cache=False,
                                )
                            else:
                                attn_output = self.attn(
                                    q_fused,
                                    None,
                                    None,
                                    forward_batch,
                                    sinks=self.attention_sink_bias,
                                    save_kv_cache=False,
                                )
                            attn_output = self.apply_attention_output(
                                attn_output, hidden_states
                            )
                            output, _ = self.o_proj(attn_output)
                            return output
            q, k, v = self.forward_prepare_npu(positions, hidden_states)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            q_fp8 = (
                self._norm_rope_store_kv(qkv, positions, forward_batch)
                if self._can_fuse_fp8_kv and qkv.dtype == torch.bfloat16
                else None
            )
            if q_fp8 is not None:
                kwargs = {"save_kv_cache": False}
                if self.attention_sink_bias is not None:
                    kwargs["sinks"] = self.attention_sink_bias
                attn_output = self.attn(q_fp8, None, None, forward_batch, **kwargs)
                attn_output = self.apply_attention_output(attn_output, hidden_states)
                output, _ = self.o_proj(attn_output)
                return output
            if self.use_table_qk_norm_rope and qkv.dtype == torch.bfloat16:
                from sglang.kernels.ops.attention.table_qk_norm_rope import (
                    table_qk_norm_rope_,
                )

                # ROCm Muse path: K and V land in their own contiguous rows, which the
                # attention backend would otherwise copy them into.
                kv_out = None
                if muse_gfx95_like:
                    kv_out = (
                        qkv.new_empty((qkv.shape[0], self.kv_size)),
                        qkv.new_empty((qkv.shape[0], self.kv_size)),
                    )
                # Q lands in its own contiguous rows too, which the attention backend
                # would otherwise copy it into.
                q_out = qkv.new_empty((qkv.shape[0], self.q_size))
                table_qk_norm_rope_(
                    qkv,
                    positions,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.rotary_emb.cos_sin_cache,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.q_norm.variance_epsilon,
                    kv_out=kv_out,
                    q_out=q_out,
                )
                q = q_out
                if kv_out is None:
                    _, k, v = qkv.split(
                        [self.q_size, self.kv_size, self.kv_size], dim=-1
                    )
                else:
                    k, v = kv_out
            else:
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                # In-place QK kernels use weight directly; Gemma requires 1 + weight.
                q, k = apply_qk_norm(
                    q,
                    k,
                    self.q_norm,
                    self.k_norm,
                    self.head_dim,
                    allow_inplace=not self.use_gemma_norm,
                )
                q, k = self.apply_qk_rope(positions, q, k)
        if self.v_scale is not None:
            v = v * self.v_scale
        # save_kv_cache is passed only when off, so the default call stays as before.
        kwargs = {} if self.save_kv_cache else {"save_kv_cache": False}
        if self.attention_sink_bias is None:
            attn_output = self.attn(q, k, v, forward_batch, **kwargs)
        else:
            attn_output = self.attn(
                q, k, v, forward_batch, sinks=self.attention_sink_bias, **kwargs
            )
        attn_output = self.apply_attention_output(attn_output, hidden_states)
        output, _ = self.o_proj(attn_output)
        return output

    def apply_attention_output(
        self, attn_output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return attn_output

    def _norm_rope_store_kv(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        if not self._can_fuse_fp8_kv or not self.save_kv_cache or not qkv.is_cuda:
            return None
        rope = self.rotary_emb
        if (
            torch.cuda.get_device_capability(qkv.device)[0] < 9
            or qkv.ndim != 2
            or qkv.stride(1) != 1
            or qkv.dtype != torch.bfloat16
            or qkv.shape[1] != (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
            or self.q_norm.weight.shape != (self.head_dim,)
            or self.k_norm.weight.shape != (self.head_dim,)
            or not self.q_norm.weight.is_contiguous()
            or not self.k_norm.weight.is_contiguous()
            or rope.cos_sin_cache.shape[1:] != (self.head_dim,)
            or positions.shape != (qkv.shape[0],)
            or not positions.is_contiguous()
            or positions.dtype not in (torch.int32, torch.int64)
            or positions.device != qkv.device
            or not rope.cos_sin_cache.is_contiguous()
            or rope.cos_sin_cache.dtype != torch.float32
        ):
            return None
        fused_kv_write_target = getattr(
            get_attn_backend(), "fused_kv_write_target", None
        )
        target = (
            fused_kv_write_target(self.attn, forward_batch)
            if fused_kv_write_target is not None
            else None
        )
        if (
            target is None
            or not target.quantize_q
            or not (
                target.cache_loc.shape == (qkv.shape[0],)
                and target.cache_loc.is_contiguous()
                and target.cache_loc.dtype in (torch.int32, torch.int64)
                and all(
                    t.device == qkv.device
                    for t in (
                        target.k_cache,
                        target.v_cache,
                        target.cache_loc,
                        target.k_scale,
                        target.v_scale,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        rope.cos_sin_cache,
                    )
                )
            )
        ):
            return None
        from sglang.kernels.ops.attention.table_qk_norm_rope import (
            table_qk_norm_rope_fp8_kv,
        )

        return table_qk_norm_rope_fp8_kv(
            qkv,
            positions,
            self.q_norm.weight,
            self.k_norm.weight,
            rope.cos_sin_cache,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_norm.variance_epsilon,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
        )

    def apply_qk_rope(self, positions, q, k):
        return self.rotary_emb(positions, q, k)

    def kv_proj_only(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project hidden_states to K/V only (skip Q).

        This is used by DFlash to materialize ctx tokens into the draft KV cache:
        we only need K/V for the cached tokens; Q is never consumed.
        """
        # Fast path for unquantized weights: slice the fused QKV weight and run one GEMM.
        can_slice_qkv_weight, _ = can_dflash_slice_qkv_weight(self.qkv_proj)
        if can_slice_qkv_weight:
            kv_slice = slice(self.q_size, self.q_size + 2 * self.kv_size)
            weight = self.qkv_proj.weight[kv_slice]
            bias = (
                self.qkv_proj.bias[kv_slice] if self.qkv_proj.bias is not None else None
            )
            kv = F.linear(hidden_states, weight, bias)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        elif (
            _is_npu
            and is_npu_w8a8_mxfp8_linear(self.qkv_proj)
            and self.qkv_proj.bias is None
            and hasattr(self.qkv_proj, "weight_scale_inv")
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
        ):
            # Ascend 950 MXFP8 column-slice fast path: weight [K, Q+2KV] and
            # weight_scale_inv [K//64, Q+2KV, 2] are transpose views, so slicing
            # [:, q_size:] preserves stride-1 K-reduction and skips computing Q.
            from sgl_kernel_npu.operators import quant as npu_quant_ops

            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                _npu_w8a8_mxfp8_quant_matmul,
            )

            kv_slice = slice(self.q_size, self.q_size + 2 * self.kv_size)
            orig_dtype = hidden_states.dtype
            x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            qx, xs = npu_quant_ops.dynamic_mx_quant(x_2d, dst_type=torch.float8_e4m3fn)
            kv = _npu_w8a8_mxfp8_quant_matmul(
                qx,
                self.qkv_proj.weight[:, kv_slice],
                self.qkv_proj.weight_scale_inv[:, kv_slice, :],
                xs,
                output_dtype=orig_dtype,
            ).reshape(*hidden_states.shape[:-1], 2 * self.kv_size)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        elif (
            _is_npu
            and getattr(self.qkv_proj, "quant_method", None).__class__.__name__
            in ("NPUMXFP4W4A8LinearMethod", "NPUMXFP4W4A8OfflineLinearMethod")
            and self.qkv_proj.bias is None
            and hasattr(self.qkv_proj, "weight_scale")
        ):
            # Ascend 950 W4A8 cached KV column-slice fast path (FRACTAL_NZ requires
            # ND round-trip once, cached with base tensors for capture-stable refresh).
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                concat_npu_w4a8_weights_nd_to_nz,
                npu_w4a8_mxfp4_linear,
            )

            kv_slice = slice(self.q_size, self.q_size + 2 * self.kv_size)
            cached_kv = getattr(self, "_npu_kv_w4a8_slice", None)
            if (
                cached_kv is None
                and not torch.get_device_module().is_current_stream_capturing()
            ):
                cached_kv = concat_npu_w4a8_weights_nd_to_nz(
                    ((self.qkv_proj.weight.data, kv_slice),),
                    ((self.qkv_proj.weight_scale.data, kv_slice),),
                )
                self._npu_kv_w4a8_slice = cached_kv
            if cached_kv is not None:
                kv = npu_w4a8_mxfp4_linear(hidden_states, cached_kv[0], cached_kv[1])
                k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
            else:
                qkv, _ = self.qkv_proj(hidden_states)
                _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        else:
            # Fallback: compute full QKV and discard Q (keeps compatibility with quantized weights).
            qkv, _ = self.qkv_proj(hidden_states)
            _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # Keep V scaling consistent with forward() so ctx and self-generated V
        # align in the draft cache.
        if self.v_scale is not None:
            v = v * self.v_scale
        return k, v

    def apply_k_norm(self, k: torch.Tensor) -> torch.Tensor:
        k_by_head = k.reshape(-1, self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        return k_by_head.view_as(k)

    def apply_k_rope(self, positions: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # Match K shape so RoPE kernel head-count check passes on all backends.
        dummy_q = k.new_empty(k.shape)
        _, k = self.rotary_emb(positions, dummy_q, k)
        return k


class DFlashMLAAttention(DeepseekV2AttentionMLA):
    def __init__(
        self, config, layer_id: int, quant_config=None, prefix: str = ""
    ) -> None:
        if quant_config is not None:
            raise ValueError("DFLASH mla drafts require unquantized draft weights.")
        sliding_window_size, attn_type = _get_dflash_layer_attention_params(
            config, layer_id
        )
        if sliding_window_size > -1 or attn_type != AttentionType.DECODER:
            from sglang.srt.speculative.draft_worker_common import (
                resolve_draft_worker_attention_backend,
            )

            # DSPARK builds this layer too; its worker resolves without the DFLASH label.
            is_dflash = SpeculativeAlgorithm.from_string(
                get_spec().speculative_algorithm
            ).is_dflash()
            draft_attention_backend = resolve_draft_worker_attention_backend(
                algo_label="DFLASH" if is_dflash else None
            )
            # triton and ascend honor the per-layer window (ascend via the FIA
            # band in forward_mtp); the other MLA backends ignore it.
            if sliding_window_size > -1 and draft_attention_backend not in (
                "triton",
                "ascend",
                *DFLASH_MLA_ONLY_DRAFT_BACKENDS,
            ):
                raise ValueError(
                    "DFLASH mla sliding_attention layers require "
                    "--speculative-draft-attention-backend triton, ascend, "
                    f"trtllm_mla or cutedsl_mla, got {draft_attention_backend!r}."
                )
            if attn_type != AttentionType.DECODER and (
                draft_attention_backend == "trtllm_mla"
                or (
                    sliding_window_size > -1
                    and draft_attention_backend == "cutedsl_mla"
                )
            ):
                raise ValueError(
                    f"{draft_attention_backend} runs DFLASH MLA draft attention "
                    "causally; this draft sets is_causal=False."
                )
        rope_theta, rope_scaling = get_rope_config(config)
        if rope_scaling is not None and rope_scaling.get(
            "rope_type", rope_scaling.get("type")
        ) in (None, "default"):
            rope_scaling = None
        super().__init__(
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            # SpecForge omits q_lora_rank when Q has no low-rank path.
            q_lora_rank=getattr(config, "q_lora_rank", None),
            kv_lora_rank=config.kv_lora_rank,
            rope_theta=rope_theta,
            # The base class rewrites rope_type in place.
            rope_scaling=dict(rope_scaling) if rope_scaling else None,
            max_position_embeddings=config.max_position_embeddings,
            layer_id=layer_id,
            prefix=prefix,
            attn_type=attn_type,
            sliding_window_size=sliding_window_size,
        )
        if self.q_lora_rank is not None:
            # SpecForge stores the two halves of the fused down projection.
            self.fused_qkv_a_proj_with_mqa.weight.weight_loader = (
                self._load_fused_a_proj_shard
            )

    def _load_fused_a_proj_shard(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: Optional[int] = None,
    ) -> None:
        # None is the already-fused weight, as for stacked linear loaders.
        rows = (
            param.data
            if shard_id is None
            else param.data.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim]
            )[shard_id]
        )
        if rows.shape != loaded_weight.shape:
            raise ValueError(
                f"DFLASH mla fused a_proj shard {shard_id} expects "
                f"{tuple(rows.shape)}, got {tuple(loaded_weight.shape)}."
            )
        rows.copy_(loaded_weight)

    def absorb_kv_b_proj(self) -> None:
        w_kc, w_vc = self.kv_b_proj.weight.unflatten(
            0, (-1, self.qk_nope_head_dim + self.v_head_dim)
        ).split([self.qk_nope_head_dim, self.v_head_dim], dim=1)
        self.w_kc = bind_or_assign(
            self.w_kc, w_kc.transpose(1, 2).contiguous().transpose(1, 2)
        )
        self.w_vc = bind_or_assign(self.w_vc, w_vc.contiguous().transpose(1, 2))

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
    ) -> torch.Tensor:
        get_attn_tp_context().set_attn_inputs(
            AttentionInputs(hidden_states, forward_batch, self.prepare_qkv_latent)
        )
        output = super().forward(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            zero_allocator=zero_allocator,
        )
        get_attn_tp_context().clear_attn_inputs()
        return output

    def project_context_kv(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalized latent and rotated k_pe of context tokens, each [n, 1, dim]."""
        if self.q_lora_rank is None:
            latent, _ = self.kv_a_proj_with_mqa(hidden_states)
        else:
            latent = F.linear(
                hidden_states,
                self.fused_qkv_a_proj_with_mqa.weight[self.q_lora_rank :],
            )
        k_nope = self.kv_a_layernorm(latent[..., : self.kv_lora_rank]).unsqueeze(1)
        k_pe = latent[..., self.kv_lora_rank :].unsqueeze(1)
        _, k_pe = self.rotary_emb(positions, torch.empty_like(k_pe), k_pe)
        return k_nope, k_pe

    def write_context_kv(
        self,
        *,
        pool,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        cache_loc: torch.Tensor,
        swa_cache_loc: Optional[torch.Tensor] = None,
        cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
    ) -> None:
        """With cache_loc_2d, writes only each request's first commit_lens rows."""
        k_nope, k_pe = self.project_context_kv(positions, hidden_states)
        if cache_loc_2d is None:
            pool.set_mla_kv_buffer(
                self.attn_mqa,
                KVWriteLoc(
                    cache_loc,
                    window_locs=layer_window_locs(
                        pool, self.attn_mqa.layer_id, swa_cache_loc
                    ),
                    physical=True,
                ),
                k_nope,
                k_pe,
            )
        else:
            pool.layer_router.layer(self.attn_mqa.layer_id).store_mla_prefix(
                self.attn_mqa,
                KVWriteLoc(
                    cache_loc_2d,
                    window_locs=layer_window_locs(
                        pool,
                        self.attn_mqa.layer_id,
                        None
                        if swa_cache_loc is None
                        else swa_cache_loc.view_as(cache_loc_2d),
                    ),
                    physical=True,
                ),
                commit_lens,
                k_nope,
                k_pe,
            )


class DFlashMLP(nn.Module):
    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        intermediate_size = int(getattr(config, "intermediate_size", 0))
        if intermediate_size <= 0:
            raise ValueError(
                f"Invalid intermediate_size={intermediate_size} for DFlash MLP."
            )

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix="gate_up_proj" if not prefix else f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix="down_proj" if not prefix else f"{prefix}.down_proj",
        )
        hidden_act = getattr(config, "hidden_act", "silu")
        if hidden_act == "silu":
            self.act_fn = SiluAndMul()
        elif hidden_act == "swigluoai":
            from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
                swiglu_no_interleaved_with_alpha_and_limit,
            )

            self.act_fn = partial(
                swiglu_no_interleaved_with_alpha_and_limit,
                gemm1_alpha=float(config.swiglu_alpha),
                gemm1_limit=float(config.swiglu_limit),
            )
        else:
            raise ValueError(
                f"Unsupported DFlash activation: {hidden_act}. "
                "Supported activations are silu and swigluoai."
            )
        # gfx950 only: on gfx1250 the row-major kernel beats hipBLASLt for [14336, 8192]
        # at 33..128 rows.
        self.gate_up_on_hipblaslt = (
            _is_gfx95
            and envs.SGLANG_ROCM_MUSE_DFLASH_DENSE.get()
            and isinstance(self.gate_up_proj.quant_method, UnquantizedLinearMethod)
            and tuple(self.gate_up_proj.weight.shape) in _GFX950_HIPBLASLT_WEIGHTS
        )
        self._enable_npu_swiglu_mx_quant: Optional[bool] = None

    def _can_run_npu_swiglu_mx_quant(self, gate_up: torch.Tensor) -> bool:
        if not _is_npu:
            return False
        if self._enable_npu_swiglu_mx_quant is None:
            self._enable_npu_swiglu_mx_quant = bool(
                is_npu_arch35()
                and isinstance(self.act_fn, SiluAndMul)
                and hasattr(getattr(torch.ops, "npu", None), "npu_swiglu_mx_quant")
                and is_npu_mxfp8_act_linear(self.down_proj)
            )
        return (
            self._enable_npu_swiglu_mx_quant
            and not hasattr(self.down_proj, "base_layer")
            and gate_up.ndim == 2
            and gate_up.shape[0] > 0
            and gate_up.dtype == torch.bfloat16
            and gate_up.shape[-1] % 128 == 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_on_hipblaslt and x.shape[0] in _GFX950_HIPBLASLT_ROWS:
            gate_up = F.linear(x, self.gate_up_proj.weight)
        else:
            gate_up, _ = self.gate_up_proj(x)
        if self._can_run_npu_swiglu_mx_quant(gate_up):
            qx, xs = torch.ops.npu.npu_swiglu_mx_quant(
                gate_up,
                activate_dim=-1,
                activate_left=True,
                dst_type=torch.float8_e4m3fn,
            )
            x, _ = self.down_proj((qx, xs))
            return x
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


@torch.compile(dynamic=True, backend=get_compiler_backend(), disable=_is_npu)
def _grouped_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps):
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((position >= tap).view(-1, 1, 1), shifted, 0)
        out = out + coefficients[:, tap] * shifted
    return out.flatten(-2)


def _is_plain_rmsnorm(norm: RMSNorm) -> bool:
    """Whether ``norm`` computes the plain BF16 add-RMSNorm the fused output convolution implements."""
    return (
        type(norm) is RMSNorm
        and norm.has_weight
        and norm.weight.dtype == torch.bfloat16
        and not norm.cast_x_before_out_mul
        and not norm.fp32_residual
        and norm.override_orig_dtype is None
        and norm.variance_size_override is None
    )


class DFlashGroupedConv(nn.Module):
    """Grouped dynamic depthwise K-tap convolution across one DFlash block.

    Each sublayer is wrapped: `prepare` convolves its input and returns the kernel
    for `finish` to convolve its output, both from one projection of the input.
    """

    def __init__(
        self,
        hidden_size: int,
        block_size: int,
        taps: int,
        group_size: int,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"DFLASH conv_group_size={group_size} must divide "
                f"hidden_size={hidden_size}."
            )
        hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = hidden_size // self.group_size
        # [input/output, tap, channel], the layout training exports.
        base_kernel = torch.zeros(2, self.taps, hidden_size)
        base_kernel[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base_kernel)
        conv_prefix = f"{prefix}.kernel_projection" if prefix else ""
        conv_quant = (
            quant_config
            if (
                _is_npu
                and (
                    is_npu_mxfp8_act_quant_config(quant_config, conv_prefix or None)
                    or (
                        quant_config is not None
                        and quant_config.get_name()
                        in ("mxfp_w4a8", "modelslim_w4a8_mxfp")
                    )
                )
            )
            else None
        )
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * self.taps * self.num_groups,
            bias=False,
            quant_config=conv_quant,
            prefix=conv_prefix,
        )
        # MI355X (SGLANG_ROCM_MUSE_DFLASH_FUSED_CONV): the projection's row-major split-K partials are summed inside the
        # input convolution kernel, and the output convolution runs inside the next residual add + RMSNorm.
        self.fused = muse_gfx95_like and envs.SGLANG_ROCM_MUSE_DFLASH_FUSED_CONV.get()
        # Only extend the existing power-of-two path to Kimi's tested draft shape.
        self.fused_any_num_groups = False
        if (
            self.fused
            and self.num_groups == 448
            and self.group_size == 16
            and envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION.get()
        ):
            hip = current_arch().hip
            self.fused_any_num_groups = hip is not None and hip.gcn_arch == "gfx950"

    def _fused_applies(self, hidden_states: torch.Tensor) -> bool:
        return self.fused and conv_applies(
            hidden_states,
            block_size=self.block_size,
            taps=self.taps,
            num_groups=self.num_groups,
            any_num_groups=self.fused_any_num_groups,
        )

    def _convolve(self, hidden_states, delta, side: int) -> torch.Tensor:
        # NVIDIA and Ascend NPU: Triton grouped conv replaces ~10 eager vector ops/call.
        if (_is_cuda or _is_npu) and hidden_states.is_cuda and hidden_states.dim() == 2:
            return dflash_grouped_conv(
                hidden_states=hidden_states,
                delta=delta,
                base=self.base_kernel[side],
                block_size=self.block_size,
                group_size=self.group_size,
                taps=self.taps,
            )
        # Marked here, not inside: by the time the compiled function traces, the dim
        # is symbolic and the group index costs an integer div and mod per element.
        torch._dynamo.mark_static(hidden_states, 1)
        torch._dynamo.mark_static(delta, 1)
        torch._dynamo.mark_static(delta, 2)
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
        )

    def prepare(self, hidden_states: torch.Tensor):
        if self._fused_applies(hidden_states):
            weight = self.kernel_projection.weight
            if rowmajor_gemm_applies(hidden_states, weight):
                projection = rowmajor_gemm_partials(hidden_states, weight)
            else:
                projection = self.kernel_projection(hidden_states)[0]
            return conv_prepare(
                projection,
                hidden_states,
                self.base_kernel[0],
                block_size=self.block_size,
                taps=self.taps,
                num_groups=self.num_groups,
            )
        proj = self.kernel_projection(hidden_states)[0]
        if (
            _is_npu
            and _tl_dflash_grouped_conv is not None
            and hidden_states.dim() == 2
            and self.taps == 2
        ):
            coef_all = proj.reshape(hidden_states.shape[0], 4, self.num_groups)
            out = _tl_dflash_grouped_conv(
                hidden_states,
                coef_all,
                self.base_kernel[0],
                0,
                self.block_size,
                self.group_size,
                self.taps,
            )
            if out is not None:
                return out, coef_all
        coefficients = proj.reshape(
            *hidden_states.shape[:-1], 2, self.taps, self.num_groups
        )
        return (
            self._convolve(hidden_states, coefficients[..., 0, :, :], side=0),
            coefficients[..., 1, :, :],
        )

    def finish(self, hidden_states: torch.Tensor, coefficients) -> torch.Tensor:
        if (
            _is_npu
            and _tl_dflash_grouped_conv is not None
            and hidden_states.dim() == 2
            and self.taps == 2
            and coefficients.dim() == 3
            and coefficients.shape[1] == 4
        ):
            out = _tl_dflash_grouped_conv(
                hidden_states,
                coefficients,
                self.base_kernel[1],
                1,
                self.block_size,
                self.group_size,
                self.taps,
            )
            if out is not None:
                return out
            coefficients = coefficients[:, 2:, :]
        return self._convolve(hidden_states, coefficients, side=1)

    def finish_add_norm(
        self,
        hidden_states: torch.Tensor,
        coefficients,
        residual: torch.Tensor,
        norm: RMSNorm,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``norm(finish(hidden_states, coefficients), residual)``, in one kernel on the fused path."""
        if (
            _is_npu
            and _tl_dflash_conv_finish_add_rmsnorm is not None
            and _is_plain_rmsnorm(norm)
            and hidden_states.dim() == 2
            and self.taps == 2
            and coefficients.dim() == 3
            and coefficients.shape[1] == 4
        ):
            tl_res = _tl_dflash_conv_finish_add_rmsnorm(
                hidden_states,
                coefficients,
                self.base_kernel[1],
                residual,
                norm.weight,
                norm.variance_epsilon,
                self.block_size,
                self.group_size,
                self.taps,
            )
            if tl_res is not None:
                return tl_res
        if self._fused_applies(hidden_states) and _is_plain_rmsnorm(norm):
            return conv_finish_add_rmsnorm(
                hidden_states,
                coefficients,
                self.base_kernel[1],
                residual,
                norm.weight,
                norm.variance_epsilon,
                block_size=self.block_size,
            )
        return norm(self.finish(hidden_states, coefficients), residual)


class DFlashDecoderLayer(nn.Module):
    attention_cls = DFlashAttention

    def __init__(
        self,
        config,
        layer_id: int,
        attention_cls: type[nn.Module],
        attention_conv: Optional[DFlashGroupedConv] = None,
        mlp_conv: Optional[DFlashGroupedConv] = None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        norm_cls = GemmaRMSNorm if getattr(config, "use_gemma_norm", False) else RMSNorm
        self.input_layernorm = norm_cls(hidden_size, eps=rms_norm_eps)
        attention_prefix = f"{prefix}.self_attn" if prefix else ""
        self.self_attn = attention_cls(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=attention_prefix,
        )
        self.post_attention_layernorm = norm_cls(hidden_size, eps=rms_norm_eps)
        self.post_self_attn_layernorm: Optional[nn.Module] = None
        self.post_feedforward_layernorm: Optional[nn.Module] = None
        mlp_prefix = f"{prefix}.mlp" if prefix else ""
        self.mlp = DFlashMLP(
            config=config, quant_config=quant_config, prefix=mlp_prefix
        )

        self.attention_conv = attention_conv
        self.mlp_conv = mlp_conv

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        input_conv: Optional[Tuple[DFlashGroupedConv, torch.Tensor]] = None,
        **attn_kwargs,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[Tuple[DFlashGroupedConv, torch.Tensor]],
    ]:
        """Returns ``(hidden_states, residual, output_conv)``.

        ``input_conv`` / ``output_conv`` is an output convolution ``(conv, coefficients)`` still to apply to the
        hidden states it travels with; the consumer runs it inside its residual add + RMSNorm.
        """
        if hidden_states.numel() == 0:
            # Keep return types consistent for upstream callers.
            if residual is None:
                residual = hidden_states
            return hidden_states, residual, None

        # Pre-norm attention with fused residual+norm when possible (Qwen3-style).
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif input_conv is not None:
            conv, coefficients = input_conv
            hidden_states, residual = conv.finish_add_norm(
                hidden_states, coefficients, residual, self.input_layernorm
            )
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        attention_kernel = None
        if self.attention_conv is not None:
            hidden_states, attention_kernel = self.attention_conv.prepare(hidden_states)

        attn_out = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            **attn_kwargs,
        )
        if attention_kernel is not None and self.post_self_attn_layernorm is None:
            hidden_states, residual = self.attention_conv.finish_add_norm(
                attn_out, attention_kernel, residual, self.post_attention_layernorm
            )
        else:
            if attention_kernel is not None:
                attn_out = self.attention_conv.finish(attn_out, attention_kernel)
            if self.post_self_attn_layernorm is not None:
                attn_out = self.post_self_attn_layernorm(attn_out)
            hidden_states, residual = self.post_attention_layernorm(attn_out, residual)

        mlp_kernel = None
        if self.mlp_conv is not None:
            hidden_states, mlp_kernel = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if self.post_feedforward_layernorm is not None:
            if mlp_kernel is not None:
                hidden_states = self.mlp_conv.finish(hidden_states, mlp_kernel)
            return self.post_feedforward_layernorm(hidden_states), residual, None
        if mlp_kernel is None:
            return hidden_states, residual, None
        if self.mlp_conv.fused or (
            _is_npu and _tl_dflash_conv_finish_add_rmsnorm is not None
        ):
            return hidden_states, residual, (self.mlp_conv, mlp_kernel)
        return self.mlp_conv.finish(hidden_states, mlp_kernel), residual, None


def _hc_draft_config(config):
    centered = config.dflash_config.get("zero_centered_gamma") or {}
    if centered.get("block_norms", False) != centered.get("hidden_norm", False):
        raise ValueError(
            "DFLASH HC drafts need the same zero-centered gamma for block and "
            f"context norms, got {centered}."
        )
    if not config.dflash_config.get("use_final_hc_mixer", False):
        raise ValueError("DFLASH HC drafts need use_final_hc_mixer.")
    config = copy.copy(config)
    config.use_gemma_norm = bool(centered.get("block_norms", False))
    return config


def _dflash_hc_config(config) -> HyperConnectionConfig:
    dflash_config = config.dflash_config
    return HyperConnectionConfig(
        hc_count=int(dflash_config["hc_count"]),
        hidden_size=int(config.hidden_size),
        params_dtype=torch.get_default_dtype(),
        hc_lowrank=int(dflash_config["hc_lowrank"]),
        rms_norm_eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        hc_per_branch_norm=bool(dflash_config.get("hc_per_branch_norm", True)),
    )


class DFlashHCAttention(DFlashAttention):
    def __init__(
        self, config, layer_id: int, quant_config=None, prefix: str = ""
    ) -> None:
        super().__init__(config, layer_id, quant_config=quant_config, prefix=prefix)
        # Keep non-DMTP checkpoints and multimodal MRoPE on their original path.
        from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

        rope = self.rotary_emb
        self._native_bf16_text_rope = (
            _is_cuda
            and config.dflash_config.get("mtp_t1_residual", False)
            and type(rope) is MRotaryEmbedding
            and rope.head_size == 256
            and rope.rotary_dim == 64
            and rope.is_neox_style
        )
        self.output_gate_proj = (
            ColumnParallelLinear(
                self.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.output_gate_proj" if prefix else "output_gate_proj",
            )
            if config.dflash_config.get("use_attn_output_gate", False)
            else None
        )

    def _can_native_bf16_text_rope(self, positions, k):
        return (
            self._native_bf16_text_rope
            and positions.ndim == 1
            and k.is_cuda
            and k.dtype == torch.bfloat16
            and k.ndim == 2
            and k.stride(1) == 1
        )

    def apply_qk_rope(self, positions, q, k):
        if self._can_native_bf16_text_rope(positions, k) and q.stride(1) == 1:
            from sglang.kernels.ops.attention.rotary_triton import native_bf16_rope

            self.rotary_emb._match_cos_sin_cache_dtype(q)
            return native_bf16_rope(positions, q, k, self.rotary_emb.cos_sin_cache)
        return super().apply_qk_rope(positions, q, k)

    def apply_k_rope(self, positions, k):
        if self._can_native_bf16_text_rope(positions, k):
            from sglang.kernels.ops.attention.rotary_triton import native_bf16_rope

            self.rotary_emb._match_cos_sin_cache_dtype(k)
            return native_bf16_rope(positions, None, k, self.rotary_emb.cos_sin_cache)[
                1
            ]
        return super().apply_k_rope(positions, k)

    def apply_attention_output(
        self, attn_output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.output_gate_proj is None:
            return attn_output
        gate, _ = self.output_gate_proj(hidden_states)
        return attn_output * torch.sigmoid(gate)


class DFlashHCDecoderLayer(nn.Module):
    attention_cls = DFlashHCAttention

    def __init__(
        self,
        config,
        layer_id: int,
        attention_cls: type[nn.Module],
        attention_conv: Optional[DFlashGroupedConv] = None,
        mlp_conv: Optional[DFlashGroupedConv] = None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        hc_config = _dflash_hc_config(config)
        self.attn_hc = GatedResidual(hc_config)
        self.mlp_hc = GatedResidual(hc_config)
        self.self_attn = attention_cls(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn" if prefix else "",
        )
        self.mlp = DFlashMLP(
            config=config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp" if prefix else "",
        )
        self.attention_conv = attention_conv
        self.mlp_conv = mlp_conv
        self.clip_attn_output = config.dflash_config.get("clip_attn_output")
        self.clip_mlp_output = config.dflash_config.get("clip_mlp_output")

    @staticmethod
    def _run_sublayer(hc, streams, conv, block, clip):
        mixed, residuals = hc.mix(streams)
        kernel = None
        if conv is not None:
            mixed, kernel = conv.prepare(mixed)
        output = block(mixed)
        if kernel is not None:
            output = conv.finish(output, kernel)
        if clip:
            output = output.clamp(-clip, clip)
        return hc.combine(output, residuals)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        input_conv=None,
        **attn_kwargs,
    ):
        if hidden_states.numel() == 0:
            return hidden_states, None, None
        hidden_states = self._run_sublayer(
            self.attn_hc,
            hidden_states,
            self.attention_conv,
            lambda x: self.self_attn(
                positions=positions,
                hidden_states=x,
                forward_batch=forward_batch,
                **attn_kwargs,
            ),
            self.clip_attn_output,
        )
        hidden_states = self._run_sublayer(
            self.mlp_hc, hidden_states, self.mlp_conv, self.mlp, self.clip_mlp_output
        )
        return hidden_states, None, None


class DMTPT1Residual(nn.Module):
    def __init__(self, hidden_size: int, rank: int, eps: float) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=eps)
        self.down_proj = nn.Linear(hidden_size, rank, bias=False)
        self.proj = nn.Linear(rank, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(self.down_proj(self.norm(hidden_states)))


class _LinearQuantProbe(LinearBase):
    """Allocation-free LinearBase sentinel for querying quant_config methods."""

    def __init__(self) -> None:
        nn.Module.__init__(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


_LINEAR_QUANT_PROBE = _LinearQuantProbe()


def _is_linear_quantized(quant_config: Optional[Any], prefix: str) -> bool:
    if quant_config is None:
        return False
    method = quant_config.get_quant_method(_LINEAR_QUANT_PROBE, prefix)
    return method is not None and not isinstance(method, UnquantizedLinearMethod)


class DFlashDraftModel(nn.Module):
    """SGLang DFlash draft model with an optional Nemotron embedding.

    Bolt E4B example: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4.

    The checkpoint provides:
      - transformer weights for `layers.*`
      - `fc.weight`, `hidden_norm.weight` for projecting target context features
      - `norm.weight` for final normalization
      - optional `lm_head.*` when `has_own_lm_head` is enabled

    Head completeness is checked on initial loading; later updates may be partial.
    """

    draft_parallel_spec = DraftParallelSpec(tp_execution=DraftTPExecution.SINGLE_GROUP)

    decoder_layer_cls = DFlashDecoderLayer
    supports_fused_context_kv = True
    # project_target_hidden may split the plain (unquantized) fc over the TP ranks, which
    # then all run it together (no DP attention).
    shards_context_fc = True
    # Layer prefixes and a quant_config-aware `fc`, for quantized checkpoints.
    supports_quantization = False
    own_quant_config = staticmethod(keeps_no_quant_config)
    # `project_target_hidden` gathers a TP-split `fc` (SGLANG_OPT_DFLASH_TP_AUX_FC).
    supports_fc_tp_split = True
    # A sequence-parallel target may project its context token shards with this draft's fc
    # (project_context_shard).
    token_shards_context_fc = False
    _embed_cast_dtype: Optional[torch.dtype] = None
    _checkpoint_loaded = False
    mask_embedding: Optional[nn.Parameter]

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        dflash_config = getattr(config, "dflash_config", None) or {}
        self.use_hc = bool(dflash_config.get("use_hc", False))
        if self.use_hc:
            config = _hc_draft_config(config)
        self.config = config

        hidden_size = int(config.hidden_size)
        num_layers = int(config.num_hidden_layers)
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.rms_norm_eps = rms_norm_eps
        use_gemma_norm = bool(getattr(config, "use_gemma_norm", False))
        norm_cls = GemmaRMSNorm if use_gemma_norm else RMSNorm
        if use_gemma_norm:
            # Fused context KV materialization assumes ordinary RMSNorm weights.
            self.supports_fused_context_kv = False
        draft_config = self.draft_config = parse_dflash_draft_config(
            draft_hf_config=config
        )
        # The target model's hidden size. A narrow draft has a smaller hidden_size.
        self.target_hidden_size = draft_config.target_hidden_size or hidden_size
        # Subclass heads and overrides are sized to hidden_size, not the target's.
        if (
            self.target_hidden_size != hidden_size
            and type(self) is not DFlashDraftModel
        ):
            raise ValueError(
                f"{type(self).__name__} does not support a draft narrower than its "
                f"target (hidden_size={hidden_size}, "
                f"target_hidden_size={self.target_hidden_size})."
            )
        # Domino's projector and corrector are sized to hidden_size, not the target's.
        if self.target_hidden_size != hidden_size and draft_config.is_domino:
            raise ValueError(
                "A Domino draft cannot be narrower than its target "
                f"(hidden_size={hidden_size}, "
                f"target_hidden_size={self.target_hidden_size})."
            )
        if self.use_hc and self.decoder_layer_cls is not DFlashDecoderLayer:
            raise ValueError(f"{type(self).__name__} does not support HC drafts.")
        layer_cls = DFlashHCDecoderLayer if self.use_hc else self.decoder_layer_cls
        attention_cls = layer_cls.attention_cls
        if draft_config.is_mla:
            if attention_cls is DFlashAttention:
                attention_cls = DFlashMLAAttention
            elif not issubclass(attention_cls, DFlashMLAAttention):
                raise ValueError(
                    f"{type(self).__name__} does not support mla draft attention."
                )
            # No fused qkv_proj to slice.
            self.supports_fused_context_kv = False
        self.block_size = draft_config.resolve_block_size(default=16)
        self.candidate_selector: Optional[nn.Module] = None
        self.lilicorr: Optional[nn.Module] = None
        self.is_nemotron_35_draft = is_nemotron_35_draft_config(config)
        self._ora_precision = get_row_fp8_precision(config)
        self.quantizable = (
            self.supports_quantization
            or self.is_nemotron_35_draft
            or (
                (draft_config.has_own_lm_head or isinstance(self, DFlash2DraftModel))
                and quant_config is not None
            )
        )
        self._apply_row_fp8_w8a8 = (
            self.quantizable
            and should_apply_row_fp8_w8a8_corrections(
                self._ora_precision,
                quant_config.get_name() if quant_config is not None else None,
            )
        )
        self.own_lm_head = None
        self._own_lm_head_loaded = False
        if draft_config.has_own_lm_head:
            if draft_config.selector_rank or draft_config.is_domino:
                raise ValueError(
                    "An independent DFLASH head cannot be combined with selector or Domino drafts."
                )
            # The head reads the forward's output, which output_adapter widens.
            if self.target_hidden_size != hidden_size:
                raise ValueError(
                    "An independent DFLASH head cannot be combined with a draft "
                    "narrower than its target."
                )
            self.own_lm_head = ParallelLMHead(
                config.vocab_size,
                hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.lm_head" if prefix else "lm_head",
            )
        self.embed_tokens: Optional[VocabParallelEmbedding] = None
        if self.is_nemotron_35_draft:
            embed_prefix = f"{prefix}.embed_tokens" if prefix else "embed_tokens"
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                hidden_size,
                quant_config=quant_config,
                prefix=embed_prefix,
            )
        # Width of the input embeddings: the target's, unless the draft has its own
        # embedding. Adapters map between the two widths; they are no-ops when equal.
        self.input_embeds_hidden_size = (
            hidden_size if self.embed_tokens is not None else self.target_hidden_size
        )
        # standalone learned mask embedding avoids overwriting a real target token row
        self.mask_embedding = (
            nn.Parameter(
                torch.empty(self.input_embeds_hidden_size), requires_grad=False
            )
            if has_learned_mask_embedding(config)
            else None
        )
        self.input_adapter = _width_adapter(self.input_embeds_hidden_size, hidden_size)
        self.output_adapter = _width_adapter(hidden_size, self.target_hidden_size)

        if muse_gfx95_like and envs.SGLANG_ROCM_MUSE_DFLASH_DENSE.get():
            register_gfx950_unquantized_gemm_shapes(
                rowmajor_weights=_GFX950_ROWMAJOR_WEIGHTS
            )

        def grouped_conv(conv_prefix: str = ""):
            if not draft_config.conv_kernel_size:
                return None
            return DFlashGroupedConv(
                hidden_size,
                self.block_size,
                draft_config.conv_kernel_size,
                draft_config.conv_group_size,
                quant_config=quant_config if self.quantizable else None,
                prefix=conv_prefix,
            )

        self.layers = nn.ModuleList(
            [
                layer_cls(
                    config=config,
                    layer_id=i,
                    attention_cls=attention_cls,
                    attention_conv=grouped_conv(
                        f"{prefix}.layers.{i}.attention_conv"
                        if prefix
                        else f"layers.{i}.attention_conv"
                    ),
                    mlp_conv=grouped_conv(
                        f"{prefix}.layers.{i}.mlp_conv" if prefix else f"layers.{i}.mlp_conv"
                    ),
                    quant_config=quant_config,
                    prefix=(
                        (f"{prefix}.layers.{i}" if prefix else f"layers.{i}")
                        if self.quantizable
                        else ""
                    ),
                )
                for i in range(num_layers)
            ]
        )
        if self.use_hc:
            self.hc_count = int(dflash_config["hc_count"])
            self.hc_mixer = GatedResidual(_dflash_hc_config(config), use_combine=False)
            self.norm = None
            self.supports_fused_context_kv = False
        else:
            self.hc_mixer = None
            self.norm = norm_cls(hidden_size, eps=rms_norm_eps)

        # Project per-token target context features:
        # concat(K * target_hidden_size) -> hidden_size,
        # where K is the number of target-layer feature tensors concatenated per token
        # (not necessarily equal to num_layers).
        if draft_config.num_target_layers is not None:
            target_num_layers = int(draft_config.num_target_layers)
        elif draft_config.target_layer_ids is not None:
            target_num_layers = max(draft_config.target_layer_ids) + 1
        else:
            target_num_layers = num_layers
        target_layer_ids = draft_config.resolve_target_layer_ids(
            target_num_layers=target_num_layers, draft_num_layers=num_layers
        )
        num_context_features = len(target_layer_ids)

        self.num_context_features = int(num_context_features)
        fc_prefix = f"{prefix}.fc" if prefix else "fc"
        self._fc_is_quantized = self.quantizable and _is_linear_quantized(
            quant_config, fc_prefix
        )
        # [start, end) fc output columns this rank computes; None = replicated fc.
        self.fc_tp_columns = self._resolve_fc_tp_columns()
        self._fc_ag_comm = None
        if self._fc_is_quantized:
            self.fc = ReplicatedLinear(
                self.num_context_features * self.target_hidden_size,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=fc_prefix,
            )
        elif self.fc_tp_columns is not None:
            start, end = self.fc_tp_columns
            self.fc = nn.Linear(
                self.num_context_features * self.target_hidden_size,
                end - start,
                bias=False,
            )
            logger.info(
                "DFLASH aux fc split across TP: columns [%d, %d) of %d "
                "(SGLANG_OPT_DFLASH_TP_AUX_FC)",
                start,
                end,
                hidden_size,
            )
            if _is_cuda:
                from sglang.srt.layers.communication.muse_spark_gemm_ag import (
                    muse_workspace,
                )

                # Declared at construction, before the workspace is allocated; only
                # on the TP group the fc columns are split over.
                lease = muse_workspace()
                if (
                    lease is not None
                    and lease.group is get_parallel().tp_group.cpu_group
                ):
                    self._fc_ag_comm = lease
        else:
            self.fc = nn.Linear(
                self.num_context_features * self.target_hidden_size,
                hidden_size,
                bias=False,
            )
        self.hidden_norm = norm_cls(hidden_size, eps=rms_norm_eps)

        # The model loader calls load_weights() before set_block_size(). Build
        # Domino projector modules here so their parameters are present while
        # checkpoint weights are loaded.
        self.projector_type = draft_config.projector_type
        self.shift_label = draft_config.shift_label
        self.corrector: Optional[nn.Module] = None
        self.prefix_gru: Optional[nn.GRU] = None
        self.embed_proj: Optional[nn.Sequential] = None
        if draft_config.is_domino:
            assert draft_config.emb_dim is not None
            if draft_config.corrector is not None:
                from sglang.srt.speculative.domino_corrector import TransformerCorrector

                state_size = draft_config.corrector["d_model"]
                self.corrector = TransformerCorrector(
                    hidden_size, draft_config.corrector, rms_norm_eps
                )
            else:
                state_size = draft_config.gru_hidden_dim
                assert state_size is not None
                self.prefix_gru = nn.GRU(
                    input_size=hidden_size,
                    hidden_size=state_size,
                    num_layers=1,
                    batch_first=True,
                    bias=False,
                )
            self.embed_proj = nn.Sequential(
                nn.Linear(
                    hidden_size + state_size,
                    int(draft_config.emb_dim),
                    bias=False,
                ),
                nn.SiLU(),
                nn.Linear(
                    int(draft_config.emb_dim), int(config.vocab_size), bias=False
                ),
            )

    def set_block_size(self, block_size: int) -> None:
        """Adopt the block size the worker resolved.

        The convolutions are built from the checkpoint's block_size, which
        --speculative-num-draft-tokens may override; the layout they index
        depends on it, so the resolved value has to reach them.
        """
        self.block_size = int(block_size)
        for layer in self.layers:
            for conv in (layer.attention_conv, layer.mlp_conv):
                if conv is not None:
                    conv.block_size = self.block_size

    @staticmethod
    def sliding_layer_window_size(config) -> Optional[int]:
        return get_dflash_attention_sliding_window_size(config)

    def get_attention_sliding_window_size(self) -> Optional[int]:
        return self.sliding_layer_window_size(self.config)

    def get_input_embeddings(self) -> Optional[VocabParallelEmbedding]:
        return self.embed_tokens

    def configure_embed_dtype(self, embed_module: Optional[nn.Module]) -> None:
        ew = getattr(embed_module, "weight", None)
        ln = getattr(self.layers[0], "input_layernorm", None) if self.layers else None
        nw = getattr(ln, "weight", None)
        ok = ew is not None and nw is not None and ew.dtype != nw.dtype
        self._embed_cast_dtype = nw.dtype if ok else None

    def prepare_context_hidden_for_kv(
        self, layer: DFlashDecoderLayer, ctx_hidden: torch.Tensor
    ) -> torch.Tensor:
        return ctx_hidden

    def _build_npu_stacked_kv_mxfp8_parts(self):
        if (
            not (_is_npu and is_npu_arch35())
            or _tl_draft_kv_knorm_rope_store is None
            or type(self).prepare_context_hidden_for_kv
            is not DFlashDraftModel.prepare_context_hidden_for_kv
            or not self.layers
        ):
            return None
        w_parts = []
        ws_parts = []
        kv_size0 = None
        mode = None  # "mxfp8" or "w4a8"
        for layer in self.layers:
            attn = layer.self_attn
            if not isinstance(attn, DFlashAttention):
                return None
            qm_name = getattr(attn.qkv_proj, "quant_method", None).__class__.__name__
            if qm_name == "NPUMXFP8LinearMethod":
                layer_mode = "mxfp8"
                has_scale = hasattr(attn.qkv_proj, "weight_scale_inv")
            elif qm_name in (
                "NPUMXFP4W4A8LinearMethod",
                "NPUMXFP4W4A8OfflineLinearMethod",
            ):
                layer_mode = "w4a8"
                has_scale = hasattr(attn.qkv_proj, "weight_scale")
            else:
                return None
            if mode is None:
                mode = layer_mode
            elif mode != layer_mode:
                return None
            if (
                not isinstance(attn, DFlashAttention)
                or hasattr(attn.qkv_proj, "base_layer")
                or getattr(attn.qkv_proj, "mxfp8_tp_padding", None)
                or attn.qkv_proj.bias is not None
                or not has_scale
                or attn.v_scale is not None
                or attn.use_gemma_norm
                or getattr(attn.k_norm, "bias", None) is not None
                or not hasattr(attn.rotary_emb, "cos_sin_cache")
                or getattr(attn.rotary_emb, "rotary_dim", None) != attn.head_dim
                or not getattr(attn.rotary_emb, "is_neox_style", False)
            ):
                return None
            if kv_size0 is None:
                kv_size0 = int(attn.kv_size)
            elif int(attn.kv_size) != kv_size0:
                return None
            kv_sl = slice(attn.q_size, attn.q_size + 2 * attn.kv_size)
            if mode == "w4a8":
                w_parts.append((attn.qkv_proj.weight.data, kv_sl))
                ws_parts.append((attn.qkv_proj.weight_scale.data, kv_sl))
            else:
                w_parts.append(attn.qkv_proj.weight.detach()[:, kv_sl].transpose(0, 1))
                ws_parts.append(
                    attn.qkv_proj.weight_scale_inv.detach()[:, kv_sl, :].transpose(0, 1)
                )
        if mode == "w4a8":
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                concat_npu_w4a8_weights_nd_to_nz,
            )

            w_cat, ws_cat, w_base, ws_base = concat_npu_w4a8_weights_nd_to_nz(
                tuple(w_parts), tuple(ws_parts)
            )
            return w_cat, ws_cat, kv_size0, True, w_base, ws_base
        # Allocate outside inference_mode so derived caches are ordinary tensors
        # that can be refreshed in-place under torch.no_grad() after weight updates.
        with torch.inference_mode(False), torch.no_grad():
            w_parts_norm = [
                p.clone() if p.is_inference() else p for p in w_parts
            ]
            ws_parts_norm = [
                p.clone() if p.is_inference() else p for p in ws_parts
            ]
            w_base = torch.cat(w_parts_norm, dim=0).contiguous()
            ws_base = torch.cat(ws_parts_norm, dim=0).contiguous()
            w_cat = w_base.transpose(0, 1)
            ws_cat = ws_base.transpose(0, 1)
        return w_cat, ws_cat, kv_size0, False, w_base, ws_base

    def _get_npu_stacked_kv_mxfp8(self):
        """Lazily pack all draft layers' MXFP8/W4A8 KV slices into one GEMM weight."""
        cached = getattr(self, "_npu_stacked_kv_mxfp8_cache", None)
        if cached is not None:
            return cached
        built = self._build_npu_stacked_kv_mxfp8_parts()
        if built is None:
            self._npu_stacked_kv_mxfp8_cache = False
            self._npu_stacked_kv_mxfp8_meta = None
            return False
        w_cat, ws_cat, kv_size0, is_w4a8, w_base, ws_base = built
        self._npu_stacked_kv_mxfp8_cache = (w_cat, ws_cat, kv_size0)
        self._npu_stacked_kv_mxfp8_meta = (is_w4a8, w_base, ws_base)
        return self._npu_stacked_kv_mxfp8_cache

    def refresh_npu_derived_weights(self) -> None:
        """Refresh capture-stable derived NPU MXFP8/W4A8 weights after reload/updates."""
        if not _is_npu:
            return
        cached = getattr(self, "_npu_stacked_kv_mxfp8_cache", None)
        if isinstance(cached, tuple):
            built = self._build_npu_stacked_kv_mxfp8_parts()
            if built is None:
                self._npu_stacked_kv_mxfp8_cache = None
                self._npu_stacked_kv_mxfp8_meta = None
            else:
                w_cat, ws_cat, kv_size0, is_w4a8, w_base, ws_base = built
                old_w, old_ws, old_kv = cached
                meta = getattr(self, "_npu_stacked_kv_mxfp8_meta", None)
                old_is_w4a8, old_w_base, old_ws_base = (
                    meta if isinstance(meta, tuple) else (False, old_w, old_ws)
                )
                if (
                    old_kv == kv_size0
                    and old_is_w4a8 == is_w4a8
                    and not old_w_base.is_inference()
                    and not old_ws_base.is_inference()
                    and old_w_base.shape == w_base.shape
                    and old_w_base.dtype == w_base.dtype
                    and old_w_base.device == w_base.device
                    and old_ws_base.shape == ws_base.shape
                    and old_ws_base.dtype == ws_base.dtype
                    and old_ws_base.device == ws_base.device
                ):
                    with torch.inference_mode(False), torch.no_grad():
                        old_w_base.copy_(w_base)
                        old_ws_base.copy_(ws_base)
                else:
                    self._npu_stacked_kv_mxfp8_cache = (w_cat, ws_cat, kv_size0)
                    self._npu_stacked_kv_mxfp8_meta = (is_w4a8, w_base, ws_base)
        elif cached is False:
            self._npu_stacked_kv_mxfp8_cache = None
            self._npu_stacked_kv_mxfp8_meta = None
        for layer in self.layers:
            attn = layer.self_attn
            old_slice = getattr(attn, "_npu_kv_w4a8_slice", None)
            if old_slice is not None and isinstance(attn, DFlashAttention):
                from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                    concat_npu_w4a8_weights_nd_to_nz,
                )

                kv_sl = slice(attn.q_size, attn.q_size + 2 * attn.kv_size)
                new_slice = concat_npu_w4a8_weights_nd_to_nz(
                    ((attn.qkv_proj.weight.data, kv_sl),),
                    ((attn.qkv_proj.weight_scale.data, kv_sl),),
                )
                if (
                    not old_slice[2].is_inference()
                    and not old_slice[3].is_inference()
                    and old_slice[2].shape == new_slice[2].shape
                    and old_slice[3].shape == new_slice[3].shape
                ):
                    with torch.inference_mode(False), torch.no_grad():
                        old_slice[2].copy_(new_slice[2])
                        old_slice[3].copy_(new_slice[3])
                else:
                    attn._npu_kv_w4a8_slice = new_slice
        old_wk = getattr(self, "_npu_stacked_kv_knorm_weights", None)
        if old_wk is not None:
            new_wk = self._build_npu_stacked_kv_knorm_weights()
            if (
                new_wk is not None
                and not old_wk.is_inference()
                and old_wk.shape == new_wk.shape
                and old_wk.dtype == new_wk.dtype
                and old_wk.device == new_wk.device
            ):
                with torch.inference_mode(False), torch.no_grad():
                    old_wk.copy_(new_wk)
            else:
                self._npu_stacked_kv_knorm_weights = new_wk
        for head_attr in ("lm_head", "own_lm_head"):
            head = getattr(self, head_attr, None)
            if head is not None:
                from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                    refresh_npu_mxfp8_weight_cache,
                )

                refresh_npu_mxfp8_weight_cache(getattr(head, "weight", None))

    def _refresh_after_direct_weight_update(self) -> None:
        self.refresh_npu_derived_weights()
        if hasattr(self, "refresh_hot_vocab"):
            self.refresh_hot_vocab()

    def _build_npu_stacked_kv_knorm_weights(self) -> Optional[torch.Tensor]:
        if len(self.layers) != 5:
            return None
        ws = []
        ref_dtype = None
        ref_dev = None
        for layer in self.layers:
            attn = layer.self_attn
            w = getattr(getattr(attn, "k_norm", None), "weight", None)
            if w is None or w.ndim != 1:
                return None
            if ref_dtype is None:
                ref_dtype = w.dtype
                ref_dev = w.device
            elif w.dtype != ref_dtype or w.device != ref_dev:
                return None
            ws.append(w.detach())
        with torch.inference_mode(False), torch.no_grad():
            return torch.stack(ws, dim=0).contiguous()

    def _get_npu_stacked_kv_knorm_weights(self) -> Optional[torch.Tensor]:
        cached = getattr(self, "_npu_stacked_kv_knorm_weights", None)
        if cached is None:
            cached = self._build_npu_stacked_kv_knorm_weights()
            self._npu_stacked_kv_knorm_weights = cached if cached is not None else False
        return cached if isinstance(cached, torch.Tensor) else None

    def write_target_hidden_kv_npu_fused(
        self,
        *,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        pool,
        commit_lens: Optional[torch.Tensor] = None,
        block_size: int = 0,
    ) -> bool:
        """Single-quant, single-GEMM, fused TileLang K-norm+RoPE+KV-store across all draft layers."""
        if (
            ctx_hidden.ndim < 2
            or ctx_hidden.shape[0] <= 0
            or ctx_hidden.dtype != torch.bfloat16
            or any(
                hasattr(getattr(layer.self_attn, "qkv_proj", None), "base_layer")
                for layer in self.layers
            )
        ):
            return False
        packed = self._get_npu_stacked_kv_mxfp8()
        if not packed:
            return False
        if getattr(pool, "is_modelslim_mxfp8", False) or not hasattr(
            pool, "get_key_buffer"
        ):
            return False
        layers_mapping = getattr(pool, "layers_mapping", None)
        k_bufs = []
        v_bufs = []
        for layer in self.layers:
            attn = layer.self_attn.attn
            if layers_mapping is not None and layers_mapping[attn.layer_id][1]:
                return False
            # BF16 KV caches store BF16 directly without applying FP8 k_scale/v_scale
            # (matches NPUMHATokenToKVPool.set_kv_buffer: scaling runs only on dtype cast).
            k_buf = pool.get_key_buffer(attn.layer_id)
            v_buf = pool.get_value_buffer(attn.layer_id)
            if (
                k_buf is None
                or v_buf is None
                or k_buf.dtype != torch.bfloat16
                or v_buf.dtype != torch.bfloat16
                or not k_buf.is_contiguous()
                or not v_buf.is_contiguous()
            ):
                return False
            k_bufs.append(k_buf)
            v_bufs.append(v_buf)
        w_cat, ws_cat, kv_size = packed
        meta = getattr(self, "_npu_stacked_kv_mxfp8_meta", None)
        is_w4a8 = bool(meta[0]) if isinstance(meta, tuple) else False
        x_2d = ctx_hidden.reshape(-1, ctx_hidden.shape[-1])
        if is_w4a8:
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                npu_w4a8_mxfp4_linear,
            )

            kv_all = npu_w4a8_mxfp4_linear(x_2d, w_cat, ws_cat)
        else:
            from sgl_kernel_npu.operators import quant as npu_quant_ops

            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                _npu_w8a8_mxfp8_quant_matmul,
            )

            qx, xs = npu_quant_ops.dynamic_mx_quant(x_2d, dst_type=torch.float8_e4m3fn)
            kv_all = _npu_w8a8_mxfp8_quant_matmul(
                qx, w_cat, ws_cat, xs, output_dtype=torch.bfloat16
            )
        wk_all = (
            self._get_npu_stacked_kv_knorm_weights()
            if _tl_draft_kv_knorm_rope_store_all_layers is not None
            else None
        )
        attn0 = self.layers[0].self_attn
        all_same_cfg = (
            wk_all is not None
            and len(self.layers) == 5
            and all(
                l.self_attn.num_kv_heads == attn0.num_kv_heads
                and l.self_attn.head_dim == attn0.head_dim
                and l.self_attn.k_norm.variance_epsilon
                == attn0.k_norm.variance_epsilon
                and l.self_attn.rotary_emb.cos_sin_cache.data_ptr()
                == attn0.rotary_emb.cos_sin_cache.data_ptr()
                for l in self.layers[1:]
            )
        )
        all5_ok = False
        if all_same_cfg:
            all5_ok = _tl_draft_kv_knorm_rope_store_all_layers(
                kv_all,
                positions,
                attn0.rotary_emb.cos_sin_cache,
                wk_all,
                k_bufs,
                v_bufs,
                cache_loc,
                attn0.num_kv_heads,
                attn0.head_dim,
                attn0.k_norm.variance_epsilon,
                commit_lens=commit_lens,
                block_size=block_size,
            )
        if not all5_ok:
            for idx, layer in enumerate(self.layers):
                attn = layer.self_attn
                ok = _tl_draft_kv_knorm_rope_store(
                    kv_all,
                    idx * 2 * kv_size,
                    positions,
                    attn.rotary_emb.cos_sin_cache,
                    attn.k_norm.weight,
                    k_bufs[idx],
                    v_bufs[idx],
                    cache_loc,
                    attn.num_kv_heads,
                    attn.head_dim,
                    attn.k_norm.variance_epsilon,
                    commit_lens=commit_lens,
                    block_size=block_size,
                )
                if not ok:
                    return False
        if not getattr(self, "_logged_npu_fused_kv_inject", False):
            self._logged_npu_fused_kv_inject = True
            logger.info(
                "DFLASH NPU fused %d-layer %s KV inject active (single quant + stacked GEMM + TileLang store)",
                len(self.layers),
                "W4A8" if is_w4a8 else "MXFP8",
            )
        return True

    @property
    def target_hidden_width(self) -> int:
        return int(self.fc.input_size if self._fc_is_quantized else self.fc.in_features)

    def supports_stacked_mla_context_kv(self) -> bool:
        """Whether one GEMM can write every layer's context KV: each layer reads
        the same projected context row into a low-rank-q MLA attention."""
        return type(self).prepare_context_hidden_for_kv is (
            DFlashDraftModel.prepare_context_hidden_for_kv
        ) and all(
            isinstance(layer.self_attn, DFlashMLAAttention)
            and layer.self_attn.q_lora_rank is not None
            for layer in self.layers
        )

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Project concatenated target-layer hidden states into draft hidden_size."""
        expected = self.target_hidden_width
        if target_hidden.ndim != 2 or int(target_hidden.shape[-1]) != expected:
            raise ValueError(
                "DFLASH target_hidden feature dim mismatch. "
                f"Expected shape [N, {expected}] "
                f"(num_context_features={self.num_context_features}, target_hidden_size={self.target_hidden_size}), "
                f"but got shape={tuple(target_hidden.shape)}. "
                "This usually means the target model is capturing a different number of layer features than "
                "the draft checkpoint/config expects."
            )
        if self._fc_is_quantized:
            projected = self.fc(target_hidden)[0]
        elif self.fc_tp_columns is not None:
            projected = self._gather_fc_columns(self.fc(target_hidden))
        elif (
            self.shards_context_fc
            and muse_gfx95_like
            and get_parallel().tp_size > 1
            and not get_parallel().attn_dp_enabled
            and self.fc.out_features % get_parallel().tp_size == 0
        ):
            projected = self._project_target_hidden_tp(target_hidden)
        else:
            projected = self.fc(target_hidden)
        return self.hidden_norm(projected)

    def _resolve_fc_tp_columns(self) -> Optional[Tuple[int, int]]:
        hidden_size = int(self.config.hidden_size)
        parallel = get_parallel()
        if (
            not envs.SGLANG_OPT_DFLASH_TP_AUX_FC.get()
            or not self.supports_fc_tp_split
            or self._fc_is_quantized
            or parallel.tp_size == 1
            or hidden_size % parallel.tp_size != 0
            # An attention-owning draft runs under a narrowed TP group (draft_tp_context).
            or parallel.attn_dp_enabled
            or parallel.attn_cp_size > 1
        ):
            return None
        width = hidden_size // parallel.tp_size
        return parallel.tp_rank * width, (parallel.tp_rank + 1) * width

    def _gather_fc_columns(self, local: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication.muse_spark_all_gather import (
            all_gather,
            all_gather_supported,
        )

        hidden_size = int(self.config.hidden_size)
        if local.dtype == torch.bfloat16 and all_gather_supported(
            self._fc_ag_comm, local.shape[0], hidden_size
        ):
            # One multicast all-gather of the column slices.
            return all_gather(
                self._fc_ag_comm, local, local.new_empty(local.shape[0], hidden_size)
            )
        # Each element is one rank's value plus zeros, so the all-reduce gathers
        # exactly (a -0.0 comes back as +0.0).
        start, end = self.fc_tp_columns
        full = local.new_zeros(local.shape[0], int(self.config.hidden_size))
        full[:, start:end] = local
        return get_parallel().tp_group.all_reduce(full)

    def _project_target_hidden_tp(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """``fc(target_hidden)`` with each TP rank projecting its contiguous slice of the
        output features and an all-gather of the slices: the replicated fc weight is the
        draft's largest read (Muse Spark: [8192, 5 x 8192] BF16, 671 MB per step per rank)."""
        weight = self.fc.weight
        parallel = get_parallel()
        rows = weight.shape[0] // parallel.tp_size
        shard = weight[parallel.tp_rank * rows : (parallel.tp_rank + 1) * rows]
        if muse_gfx95_like and rowmajor_gemm_applies(target_hidden, shard):
            y = rowmajor_gemm(target_hidden, shard)
        else:
            y = F.linear(target_hidden, shard)
        return parallel.tp_group.all_gather(y, dim=-1)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        if input_embeds is None:
            if self.embed_tokens is not None:
                input_embeds = self.embed_tokens(input_ids)
            elif hasattr(self, "forward_embed"):
                input_embeds = self.forward_embed(input_ids)
            else:
                raise ValueError(
                    "DFlashDraftModel requires `input_embeds` (use the target "
                    "embedding)."
                )
        dt = self._embed_cast_dtype
        # Cast first: the adapter's weight has the draft's dtype.
        hidden_states = self.input_adapter(
            input_embeds if dt is None else input_embeds.to(dt)
        )
        if self.use_hc:
            hidden_states = hidden_states.repeat(1, self.hc_count)
        residual: Optional[torch.Tensor] = None
        attn_kwargs = {}
        if self.draft_config.is_mla:
            # Two fp8 bmm scales per layer, as in DeepseekV2Model.
            attn_kwargs["zero_allocator"] = BumpAllocator(
                buffer_size=2 * len(self.layers),
                dtype=torch.float32,
                device=hidden_states.device,
            )

        output_conv = None
        for layer in self.layers:
            hidden_states, residual, output_conv = layer(
                positions,
                hidden_states,
                forward_batch,
                residual,
                output_conv,
                **attn_kwargs,
            )

        if hidden_states.numel() != 0:
            if self.use_hc:
                hidden_states, _ = self.hc_mixer.mix(hidden_states)
            elif residual is None:
                hidden_states = self.norm(hidden_states)
            elif output_conv is not None:
                conv, coefficients = output_conv
                hidden_states, _ = conv.finish_add_norm(
                    hidden_states, coefficients, residual, self.norm
                )
            else:
                hidden_states, _ = self.norm(hidden_states, residual)

        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=self.output_adapter(hidden_states),
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, weight_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("fused_qkv_a_proj_with_mqa", "q_a_proj", 0),
            ("fused_qkv_a_proj_with_mqa", "kv_a_proj_with_mqa", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params = set()

        # Alias the native export's "encoder." names.
        _VENDOR_ENCODER_ALIASES = {
            "encoder.fc.weight": "fc.weight",
            "encoder.output_norm_enc.weight": "hidden_norm.weight",
        }

        def resolve_param_name(name: str) -> Optional[str]:
            unprefixed_name = name.removeprefix("model.")
            if unprefixed_name.startswith("lm_head."):
                if self.own_lm_head is not None:
                    name = unprefixed_name.replace("lm_head.", "own_lm_head.", 1)
            if name in params_dict:
                return name
            if name.startswith("model."):
                stripped_name = name[len("model.") :]
                if stripped_name in params_dict:
                    return stripped_name
            else:
                prefixed_name = f"model.{name}"
                if prefixed_name in params_dict:
                    return prefixed_name
            aliased_name = _VENDOR_ENCODER_ALIASES.get(name)
            if aliased_name is not None and aliased_name in params_dict:
                return aliased_name
            return None

        if self._ora_precision in ("fp8", "nvfp4"):
            weights = expand_row_scale_weights(
                weights,
                apply_w8a8_corrections=self._apply_row_fp8_w8a8,
            )
        prepacked_nvfp4: dict[str, dict[str, torch.Tensor]] = {}
        domino_weights = ("prefix_gru.", "corrector.", "embed_proj.")
        for name, loaded_weight in weights:
            matched_prepacked = None
            for suffix in PREPACKED_NVFP4_SUFFIXES:
                if name.endswith(suffix):
                    matched_prepacked = suffix
                    break
            if matched_prepacked is not None:
                prefix_name = name[: -len(matched_prepacked)].removeprefix("model.")
                prepacked_nvfp4.setdefault(prefix_name, {})[matched_prepacked[1:]] = (
                    loaded_weight
                )
                continue
            unprefixed_name = name.removeprefix("model.")
            if self.projector_type != "domino" and unprefixed_name.startswith(
                domino_weights
            ):
                raise ValueError(
                    "DFLASH checkpoint contains Domino projector weights but "
                    f"projector_type={self.projector_type!r}."
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if f".{weight_name}." not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                resolved_name = resolve_param_name(mapped_name)
                if resolved_name is None:
                    continue
                param = params_dict[resolved_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(resolved_name)
                break
            else:
                resolved_name = resolve_param_name(name)
                if resolved_name is None:
                    reject_unexpanded_row_fp8_weight(name)
                    # Ignore unexpected weights (e.g., HF rotary caches).
                    continue
                param = params_dict[resolved_name]
                if resolved_name.endswith("fc.weight"):
                    if self._fc_is_quantized:
                        expected_shape = (
                            int(self.config.hidden_size),
                            int(self.num_context_features * self.target_hidden_size),
                        )
                        loaded_shape = _logical_linear_weight_shape(
                            param,
                            loaded_weight,
                            output_features=expected_shape[0],
                        )
                        shape_matches = loaded_shape == expected_shape or (
                            getattr(param, "pack_factor", None) is None
                            and tuple(loaded_weight.shape) == tuple(param.shape)
                        )
                    elif self.fc_tp_columns is not None:
                        expected_shape = (
                            int(self.config.hidden_size),
                            int(self.num_context_features * self.target_hidden_size),
                        )
                        loaded_shape = tuple(loaded_weight.shape)
                        shape_matches = loaded_shape == expected_shape
                        if shape_matches:
                            start, end = self.fc_tp_columns
                            loaded_weight = loaded_weight[start:end]
                    else:
                        expected_shape = tuple(param.shape)
                        loaded_shape = tuple(loaded_weight.shape)
                        shape_matches = loaded_shape == expected_shape
                    if not shape_matches:
                        raise ValueError(
                            "DFLASH fc.weight shape mismatch. This usually means the draft checkpoint's "
                            "number of context features (K) does not match this config. "
                            f"Expected fc.weight.shape={expected_shape} "
                            f"(num_context_features={self.num_context_features}, target_hidden_size={self.target_hidden_size}), "
                            f"but got {loaded_shape} for weight '{name}'."
                        )
                if resolved_name.startswith(domino_weights) and tuple(
                    loaded_weight.shape
                ) != tuple(param.shape):
                    raise ValueError(
                        "DFLASH Domino projector weight shape mismatch: "
                        f"expected {resolved_name}{tuple(param.shape)}, got "
                        f"{tuple(loaded_weight.shape)} from {name!r}."
                    )
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(resolved_name)

        if not self._checkpoint_loaded and (
            self.use_hc or getattr(self, "mtp_prefix_conditioner", None) is not None
        ):
            missing = {
                name for name in params_dict if not name.startswith("lm_head.")
            } - loaded_params
            if missing:
                raise ValueError(
                    f"DFLASH checkpoint is missing weights: {sorted(missing)}."
                )
        if self.own_lm_head is not None and not self._own_lm_head_loaded:
            required_head = {
                name for name in params_dict if name.startswith("own_lm_head.")
            }
            missing = required_head - loaded_params
            if missing:
                raise ValueError(
                    f"DFLASH checkpoint is missing head weights: {sorted(missing)}"
                )

        if self.projector_type == "domino":
            required = {name for name in params_dict if name.startswith(domino_weights)}
            missing = required - loaded_params
            if missing:
                raise ValueError(
                    "DFLASH Domino checkpoint is missing required projector weights: "
                    f"{sorted(missing)}."
                )
        if prepacked_nvfp4:
            self._bind_prepacked_nvfp4_mlps(prepacked_nvfp4)
        if (
            self.mask_embedding is not None
            and not self._checkpoint_loaded
            and "mask_embedding" not in loaded_params
        ):
            raise ValueError(
                "DFLASH checkpoint declares a learned mask_embedding but "
                "the weights do not contain 'mask_embedding'."
            )
        self._last_loaded_params = loaded_params
        self.post_load_weights()

    def _bind_prepacked_nvfp4_mlps(
        self, prepacked_nvfp4: dict[str, dict[str, torch.Tensor]]
    ) -> None:
        tp_size = int(get_parallel().tp_size)
        if tp_size != 1:
            raise ValueError(
                "Pre-packed NVFP4 DFLASH draft MLPs require single-GPU TP=1, "
                f"got tp_size={tp_size}."
            )
        required_keys = {suffix[1:] for suffix in PREPACKED_NVFP4_SUFFIXES}
        target_device = self.fc.weight.device
        for prefix_name, parts in prepacked_nvfp4.items():
            if set(parts) != required_keys:
                missing = sorted(required_keys - set(parts))
                raise ValueError(
                    f"Incomplete pre-packed NVFP4 tensors for {prefix_name!r}: "
                    f"missing {missing}."
                )
            segments = prefix_name.split(".")
            if (
                len(segments) != 4
                or segments[0] != "layers"
                or segments[2] != "mlp"
                or segments[3] not in ("gate_up_proj", "down_proj")
                or not segments[1].isdigit()
            ):
                raise ValueError(
                    f"Unsupported pre-packed NVFP4 draft projection {prefix_name!r}."
                )
            layer_idx = int(segments[1])
            if not (0 <= layer_idx < len(self.layers)):
                raise ValueError(
                    f"Pre-packed NVFP4 draft layer index out of range: {prefix_name!r}."
                )
            module = PrepackedNvFp4Linear(
                parts["packed_weight"].to(target_device),
                parts["block_scale"].to(target_device),
                parts["input_quant"].to(target_device),
                parts["weight_quant"].to(target_device),
            )
            setattr(self.layers[layer_idx].mlp, segments[3], module)

    def begin_full_weight_load(self) -> None:
        """Start a load that carries the whole checkpoint."""
        self._last_loaded_params = set()

    def validate_loaded_weights(self) -> None:
        """Check that a full checkpoint load provided the width adapters."""
        required = {"input_adapter.weight", "output_adapter.weight"} & dict(
            self.named_parameters()
        ).keys()
        if not required:
            return
        # Without this check, a missing adapter would silently run on random weights.
        missing = required - self._last_loaded_params
        if missing:
            raise ValueError(
                "DFLASH draft narrower than its target (target_hidden_size="
                f"{self.target_hidden_size}) is missing {sorted(missing)}."
            )

    def post_load_weights(self) -> None:
        """Loaders that bypass load_weights call this directly."""
        self._checkpoint_loaded = True
        for layer in self.layers:
            if isinstance(layer.self_attn, DFlashMLAAttention):
                layer.self_attn.absorb_kv_b_proj()
        if self.corrector is not None:
            self.corrector.refresh_derived_weights()
        self.refresh_npu_derived_weights()
        self._own_lm_head_loaded = True


class DFlashLagunaAttention(DFlashAttention):
    """Laguna DFlash attention with the trained Laguna softplus gate."""

    def __init__(
        self, config, layer_id: int, quant_config=None, prefix: str = ""
    ) -> None:
        super().__init__(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
        )
        hidden_size = int(config.hidden_size)
        total_num_heads = self.total_num_heads
        gating = normalize_gating(getattr(config, "gating", True))
        self.gating = gating
        self.gate_per_head = gating == "per-head"
        if self.gating == "disabled":
            self.g_proj = None
        else:
            g_out = (
                total_num_heads
                if self.gate_per_head
                else total_num_heads * self.head_dim
            )
            self.g_proj = ColumnParallelLinear(
                hidden_size,
                g_out,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj" if prefix else "g_proj",
            )

    def apply_attention_output(
        self, attn_output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.g_proj is None:
            return attn_output

        gate, _ = self.g_proj(hidden_states)
        gate = F.softplus(gate.float()).to(attn_output.dtype)
        if self.gate_per_head:
            attn_shape = attn_output.shape
            return (
                attn_output.view(*attn_shape[:-1], self.num_heads, self.head_dim)
                * gate.unsqueeze(-1)
            ).view(attn_shape)
        else:
            return attn_output * gate


class DFlashLagunaDecoderLayer(DFlashDecoderLayer):
    attention_cls = DFlashLagunaAttention


class DFlashLagunaForCausalLM(DFlashDraftModel):
    """Laguna DFlash draft model matching the exported Speculators checkpoint."""

    decoder_layer_cls = DFlashLagunaDecoderLayer
    supports_fused_context_kv = False
    shards_context_fc = False
    # Its own `project_target_hidden` reads the whole `fc` output.
    supports_fc_tp_split = False

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))
        hidden_size = int(config.hidden_size)
        self.aux_hidden_norms = nn.ModuleList(
            [
                RMSNorm(hidden_size, eps=rms_norm_eps)
                for _ in range(self.num_context_features)
            ]
        )

    def prepare_context_hidden_for_kv(
        self, layer: DFlashLagunaDecoderLayer, ctx_hidden: torch.Tensor
    ) -> torch.Tensor:
        return layer.input_layernorm(ctx_hidden)

    @property
    def target_hidden_width(self) -> int:
        return int(
            self.fc.input_size if self.is_nemotron_35_draft else self.fc.in_features
        )

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        expected = self.target_hidden_width
        if target_hidden.ndim != 2 or int(target_hidden.shape[-1]) != expected:
            raise ValueError(
                "Laguna DFLASH target_hidden feature dim mismatch. "
                f"Expected shape [N, {expected}] "
                f"(num_context_features={self.num_context_features}, hidden_size={int(self.config.hidden_size)}), "
                f"but got shape={tuple(target_hidden.shape)}."
            )

        num_slices = int(self.num_context_features)
        slice_size = int(target_hidden.shape[-1]) // num_slices
        slices = target_hidden.view(target_hidden.shape[0], num_slices, slice_size)
        compute_dtype = self.fc.weight.dtype
        if slices.dtype != compute_dtype:
            slices = slices.to(compute_dtype)
        normed = torch.empty_like(slices)
        for i, norm in enumerate(self.aux_hidden_norms):
            normed[:, i, :] = norm(slices[:, i, :])
        fused = normed.reshape(target_hidden.shape[0], -1)
        projected = self.fc(fused)
        if self.is_nemotron_35_draft:
            projected = projected[0]
        return self.hidden_norm(projected)


# The ROCm images set TORCHINDUCTOR_MAX_AUTOTUNE=1, which benchmarks this einsum's
# bmm in every process and keeps whichever Triton template was fastest there. TP
# ranks then run different templates whose K reductions round differently, the
# replicated selector walks a different path on some rank, the ranks verify
# different draft blocks, commit different lengths and finish the request at
# different steps: one rank runs a forward the others never join and the server
# hangs. The scores must be bit-identical on every rank, so keep this one off the
# autotuner (the default lowering is chosen by shape alone).
_RANK_IDENTICAL_COMPILE_OPTIONS = (
    {"max_autotune": False, "max_autotune_gemm": False}
    if is_hip() and get_compiler_backend() == "inductor"
    else None
)


@torch.compile(
    dynamic=True,
    backend=get_compiler_backend(),
    options=_RANK_IDENTICAL_COMPILE_OPTIONS,
    disable=_is_npu,
)
def _score_edges(
    *,
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    keys = successor_table[candidate_ids]
    # Concatenate the ids and look them up once. Concatenating the looked-up rows
    # instead moves a [b, slots, k, rank] float tensor where this moves one id per
    # candidate, and it costs a second gather for the anchor.
    predecessor_ids = torch.cat(
        [anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]],
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], keys
    )


@torch.compile(dynamic=True, backend=get_compiler_backend(), disable=_is_npu)
def _follow_maps(maps, initial_indices, edges: int):
    index = initial_indices
    path = [index]
    for edge in range(edges):
        index = maps[:, edge].gather(-1, index[:, None])[:, 0]
        path.append(index)
    return torch.stack(path, dim=1)


class CandidateSelector(nn.Module):
    """Scores the K x K transitions between adjacent proposal slots, then walks them.

    The [vocab, r] tables are replicated on every TP rank rather than sharded like
    the LM head: candidate ids are gathered globally, so any rank can need any row.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        state_rank: int,
        top_k: int,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if not is_flashinfer_available():
            logger.warning(
                "flashinfer is unavailable; the DFlash2 selector falls back to "
                "torch.topk, which roughly halves end-to-end throughput on a large "
                "vocabulary."
            )
        state_rank = int(state_rank)
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Parameter(
            torch.zeros(int(vocab_size), state_rank), requires_grad=False
        )
        self.successor_codebook = nn.Parameter(
            torch.zeros(int(vocab_size), state_rank), requires_grad=False
        )
        if quant_config is not None:
            self.hidden_projection = ReplicatedLinear(
                hidden_size,
                state_rank,
                bias=False,
                quant_config=quant_config,
                prefix=(
                    f"{prefix}.hidden_projection" if prefix else "hidden_projection"
                ),
            )
            self._quantized_hidden_projection = True
        else:
            self.hidden_projection = nn.Linear(hidden_size, state_rank, bias=False)
            self._quantized_hidden_projection = False

    def build_lattice(
        self,
        *,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """score[b,e,p,c] = unary[b,e,c] + <A[pred[b,e,p]] * project(h[b,e]), B[c]>

        pred is cand[b,e-1], and the verified anchor for slot 0.
        """
        # Everything but the batch is a model constant. Left symbolic, inductor
        # recovers indices with an integer division per element instead of folding.
        if self._quantized_hidden_projection:
            # draft_hidden[:, 1:, :] is a non-contiguous slice; FP8 linears view(-1, dim)
            hidden = self.hidden_projection(hidden_states.contiguous())[0]
        else:
            hidden = self.hidden_projection(hidden_states)
        for tensor in (candidate_ids, unary_logits, hidden):
            torch._dynamo.mark_static(tensor, 1)
            torch._dynamo.mark_static(tensor, 2)
        return _score_edges(
            predecessor_table=self.predecessor_codebook,
            successor_table=self.successor_codebook,
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            hidden=hidden,
            anchor_token_ids=anchor_token_ids,
            top_k=self.top_k,
        )

    def sample_path(
        self,
        *,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        uniforms: torch.Tensor,
        temperatures: torch.Tensor,
        greedy_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Walk one path, with q over the K candidates for the verify. greedy_mask
        rows take the argmax, selected rather than branched, so one captured graph
        serves greedy and sampling batches alike."""
        if scores.is_cuda:
            return selector_walk_triton(
                candidate_ids=candidate_ids,
                scores=scores,
                uniforms=uniforms,
                temperatures=temperatures,
                greedy_mask=greedy_mask,
            )
        top_k = self.top_k
        temps = temperatures.view(-1, 1)
        initial_probs = torch.softmax(scores[:, 0, 0].float() / temps, dim=-1)
        initial_indices = (
            uniforms[:, :1]
            .ge(initial_probs.cumsum(dim=-1))
            .sum(dim=-1)
            .clamp_max(top_k - 1)
        )
        transition_probs = torch.softmax(
            scores[:, 1:].float() / temps[:, :, None, None], dim=-1
        )
        local_maps = (
            uniforms[:, 1:, None, None]
            .ge(transition_probs.cumsum(dim=-1))
            .sum(dim=-1)
            .clamp_max(top_k - 1)
        )
        initial_indices = torch.where(
            greedy_mask, scores[:, 0, 0].argmax(dim=-1), initial_indices
        )
        local_maps = torch.where(
            greedy_mask[:, None, None], scores[:, 1:].argmax(dim=-1), local_maps
        )
        torch._dynamo.mark_static(local_maps, 1)
        torch._dynamo.mark_static(local_maps, 2)
        path_indices = _follow_maps(
            local_maps, initial_indices, int(scores.shape[1]) - 1
        )
        tokens = candidate_ids.gather(-1, path_indices.unsqueeze(-1))[:, :, 0]
        realized_rows = transition_probs.gather(
            2, path_indices[:, :-1, None, None].expand(-1, -1, 1, top_k)
        )[:, :, 0]
        q_rows = torch.cat((initial_probs.unsqueeze(1), realized_rows), dim=1)
        # Greedy rows walk the argmax, so their q is the point mass there, not
        # the temperature-1 softmax above. The triton walk stores the same.
        q_rows = torch.where(
            greedy_mask[:, None, None], F.one_hot(path_indices, top_k).float(), q_rows
        )
        return tokens, q_rows


def _check_hot_token_ids(
    token_ids: torch.Tensor, *, vocab_size: int, top_k: int
) -> None:
    if token_ids.ndim != 1 or token_ids.dtype.is_floating_point:
        raise ValueError("--speculative-token-map must be a 1-D list of token ids.")
    if token_ids.numel() < top_k:
        raise ValueError(
            f"--speculative-token-map has {token_ids.numel()} ids; DFLASH draws "
            f"{top_k} candidates per position and needs at least that many."
        )
    lo, hi = int(token_ids.min()), int(token_ids.max())
    if lo < 0 or hi >= vocab_size:
        raise ValueError(
            f"--speculative-token-map ids must lie in [0, {vocab_size}); "
            f"got [{lo}, {hi}]."
        )
    if torch.unique(token_ids).numel() != token_ids.numel():
        raise ValueError("--speculative-token-map has repeated ids.")


class DFlash2DraftModel(DFlashDraftModel):
    """DFlash backbone + candidate selector. Reuses the DFLASH speculative worker."""

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        # On the ROCm Muse attention path the block attends to its own K/V directly, and the
        # worker rewrites the block's committed cache rows from the target's hidden states
        # after verify; no later step reads the rest. So the block's K/V never need to reach
        # the cache there. Other backends read the block's K/V from the cache.
        if muse_gfx95_like:
            for layer in self.layers:
                layer.self_attn.save_kv_cache = False
        draft_config = self.draft_config
        if not draft_config.selector_rank:
            raise ValueError(
                "DFlash selector draft requires dflash_config.selector_rank."
            )
        selector_prefix = (
            f"{prefix}.candidate_selector" if prefix else "candidate_selector"
        )
        self.candidate_selector = CandidateSelector(
            hidden_size=int(config.hidden_size),
            vocab_size=int(config.vocab_size),
            state_rank=draft_config.selector_rank,
            top_k=draft_config.selector_top_k,
            quant_config=quant_config if self.quantizable else None,
            prefix=selector_prefix if self.quantizable else "",
        )
        self.mtp_prefix_conditioner = None
        dflash_config = getattr(config, "dflash_config", None) or {}
        if dflash_config.get("mtp_t1_residual", False):
            residual_type = dflash_config.get("mtp_t1_residual_type")
            if residual_type != "frozen_t1_lowrank_rmsnorm" or dflash_config.get(
                "mtp_t1_residual_norm_zero_centered_gamma", False
            ):
                raise ValueError(
                    f"Unsupported DMTP T1 residual {residual_type!r}; expected "
                    "frozen_t1_lowrank_rmsnorm with a plain RMSNorm."
                )
            self.mtp_prefix_conditioner = DMTPT1Residual(
                int(config.hidden_size),
                int(dflash_config["mtp_t1_residual_rank"]),
                float(dflash_config.get("mtp_t1_residual_eps", 1e-6)),
            )
        # The draft has no head of its own; the worker points this at the target's
        # before capture.
        self.lm_head: Optional[nn.Module] = None
        # --speculative-token-map: the target head rows of the hot ids, so the
        # draft proposes only hot tokens; the target still verifies over the full vocab.
        self.hot_token_ids: Optional[torch.Tensor] = None
        self.hot_head_weight: Optional[torch.Tensor] = None
        # MI355X (SGLANG_ROCM_MUSE_DFLASH_FUSED_CANDIDATES): under TP the ranks' candidates
        # travel in one all-gather and one kernel merges them and applies the transform.
        # The head's shard count is checked per call: the head is attached later.
        self.merge_candidates_fused = (
            muse_gfx95_like
            and envs.SGLANG_ROCM_MUSE_DFLASH_FUSED_CANDIDATES.get()
            and int(config.vocab_size) < MAX_PACKED_ID
        )
        # gfx950 (SGLANG_ROCM_MUSE_DFLASH_FC_TOKEN_SHARD): a sequence-parallel Muse Spark target projects each rank's
        # token rows of its packed captures with this fc and gathers [N, hidden] rows instead of
        # [N, captures x hidden] (project_context_shard). Only the whole, plain fc that project_target_hidden may
        # split over the TP ranks by output features; a rank's GEMM may round a few elements differently from that
        # split, accepted for the draft's context.
        parallel = get_parallel()
        self.token_shards_context_fc = (
            _is_gfx95
            and envs.SGLANG_ROCM_MUSE_DFLASH_FC_TOKEN_SHARD.get()
            and self.shards_context_fc
            and parallel.tp_size > 1
            and not parallel.attn_dp_enabled
            and not self.quantizable
            and self.fc_tp_columns is None
            and self.fc.in_features != self.fc.out_features
        )
        # Set by the DFlash worker once the target projects its sequence-parallel captures with
        # project_context_shard.
        self.context_projected_by_target = False

    def project_context_shard(self, shard: torch.Tensor) -> Optional[torch.Tensor]:
        """``fc`` over one rank's sequence-parallel token rows of the target's packed captures, or None when this
        draft does not project them (the caller then gathers the captures)."""
        weight = self.fc.weight
        if not (
            self.token_shards_context_fc
            and shard.dim() == 2
            and shard.dtype == weight.dtype
            and shard.shape[1] == weight.shape[1]
        ):
            return None
        return F.linear(shard, weight)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        if (
            self.context_projected_by_target
            and target_hidden.dim() == 2
            and target_hidden.shape[-1] == self.fc.out_features
        ):
            # Already projected by the target (project_context_shard).
            return self.hidden_norm(target_hidden)
        return super().project_target_hidden(target_hidden)

    def _transform_unary_logits(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if self.draft_config.output_multiplier != 1.0:
            logits.mul_(self.draft_config.output_multiplier)
        softcap = self.draft_config.final_logit_softcapping
        if softcap is not None:
            logits.div_(softcap).tanh_().mul_(softcap)
        return logits

    def set_hot_vocab(
        self,
        token_ids: torch.Tensor,
        *,
        memory_saver_adapter: Optional[TorchMemorySaverAdapter] = None,
    ) -> None:
        """Restrict draft candidates to token_ids (a dense, unsharded head only)."""
        head = self.lm_head
        assert head is not None, "draft_model.lm_head unset before set_hot_vocab"
        vocab_size = unsharded_head_vocab_size(head)
        if vocab_size is None or not is_dense_head_weight(head.weight):
            raise ValueError(
                "--speculative-token-map with DFLASH needs a dense, unsharded lm_head."
            )
        _check_hot_token_ids(
            token_ids,
            vocab_size=vocab_size,
            top_k=self.candidate_selector.top_k,
        )
        weight = head.weight
        ids = token_ids.to(device=weight.device, dtype=torch.long)
        self.hot_token_ids = ids
        # A copy of the selected rows; refresh_hot_vocab() re-copies them after
        # online weight updates.
        with derived_weights_region(memory_saver_adapter):
            self.hot_head_weight = weight[ids].contiguous()

    @torch.no_grad()
    def refresh_hot_vocab(self) -> None:
        """Re-copy the hot rows from the current lm_head after a weight update.

        Writes into the existing buffer, so captured CUDA graphs keep reading it.
        """
        if self.hot_head_weight is None:
            return
        self.hot_head_weight.copy_(self.lm_head.weight[self.hot_token_ids])

    def compute_candidates(
        self, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top-k base candidates via the target lm_head: hidden [N, H] -> global
        candidate_ids / unary_logits [N, K]."""
        assert self.lm_head is not None, "draft_model.lm_head unset before capture"
        if self.hot_head_weight is not None:
            w = self.hot_head_weight
            h = hidden.to(w.dtype)
            backend = get_bf16_gemm_backend()
            if (
                (backend.is_cutedsl() or backend.is_gemv())
                and h.is_cuda
                and w.dtype == torch.bfloat16
            ):
                logits = bf16_gemm_dispatch(h, w, None)
            else:
                logits = torch.matmul(h, w.T)
            vals, ids = radix_topk(logits, self.candidate_selector.top_k)
            return self.hot_token_ids[ids.long()], self._transform_unary_logits(vals)
        fused = self.merge_candidates_fused and _is_pow2_above_one(
            getattr(self.lm_head, "tp_size", 1)
        )
        if fused:
            ids, vals, _ = candidate_topk(
                hidden,
                self.lm_head,
                self.candidate_selector.top_k,
                merged_unary_transform=(
                    self.draft_config.output_multiplier,
                    self.draft_config.final_logit_softcapping,
                ),
            )
            return ids, vals
        ids, vals, _ = candidate_topk(
            hidden, self.lm_head, self.candidate_selector.top_k
        )
        return ids, self._transform_unary_logits(vals)


class DFlash2DominoDraftModel(DFlashDraftModel):
    """DFlash backbone with a Domino conditional projection head."""


class MiniMaxDFlash2DraftModel(DFlash2DraftModel):
    """Compatibility alias for existing MiniMax DFlash2 checkpoint configs."""


class MuseGlimmerAssistantModel(DFlashDraftModel):
    """Alias for checkpoints declaring architectures=["MuseGlimmerAssistantModel"]."""


class DFlash2BeamDraftModel(DFlash2DraftModel):
    """Alias for checkpoints declaring architectures=["DFlash2BeamDraftModel"]."""


EntryClass = [
    DFlashDraftModel,
    DFlashLagunaForCausalLM,
    MuseGlimmerAssistantModel,
    DFlash2DraftModel,
    DFlash2DominoDraftModel,
    DFlash2BeamDraftModel,
    MiniMaxDFlash2DraftModel,
]
