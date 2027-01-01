from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, List, Optional

import torch
import torch_npu
from sgl_kernel_npu.operators.attention import (
    attention_sinks,
    attention_sinks_prefill,
    attention_update,
    flash_attention_qlens,
    fused_infer_attention_score,
    fused_infer_attention_score_get_max_workspace,
    fused_infer_attention_score_out,
    fused_infer_attention_score_v2,
    kv_quant_sparse_flash_attention_torch_npu,
    paged_attention,
    paged_attention_mla,
)

from sglang.srt.configs.model_config import (
    AttentionArch,
    get_dsa_index_kpool,
    is_deepseek_dsa,
    is_glm_moe_dsa,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_torch_native_backend import (
    AscendTorchNativeAttnBackend,
    reference_swa_decode_mask,
)
from sglang.srt.hardware_backend.npu.attention.dcp_metadata import (
    build_mla_dcp_mtp_mask,
)
from sglang.srt.hardware_backend.npu.attention.dsa_dcp import (
    forward_dcp_sparse_attention,
)
from sglang.srt.hardware_backend.npu.attention.dsa_index_k import (
    plan_index_k_prefill_gather,
)
from sglang.srt.hardware_backend.npu.attention.mla_cache import (
    build_mla_prefix_token_indices,
    dequantize_mxfp4_kv_cache,
    gather_mla_cache_tokens,
)
from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
    is_fia_nz,
    is_mla_preprocess_enabled,
)
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    NPUDecodeContextParallelMetadata,
    build_dcp_extend_gather_plan,
    dcp_packed_kv_lens,
)
from sglang.srt.hardware_backend.npu.kv_capability import (
    DSA_KV_QUANT_BLOCK_SIZE,
    mxfp4_dsa_row_bytes,
)
from sglang.srt.hardware_backend.npu.ring_swa import (
    ring_regions_of,
    ring_swa_requested,
    ring_write_slots,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
    get_sparse_kv_offload_mode,
    get_sparsity_driven_kv_offload_sparse_context_len,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
    dsa_token_shard_cumulative_key_lens,
    dsa_token_shard_cumulative_query_lens,
    dsa_token_shard_key_lens,
    get_dsa_token_shard_plan,
)
from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import DsaTokenShardPlan
from sglang.srt.layers.attention.dsa.utils import (
    dsa_use_prefill_cp,
    is_dsa_enable_prefill_cp,
)
from sglang.srt.layers.cp.base import CPAttentionBackendKind, get_cp_strategy
from sglang.srt.layers.dcp.comm import all_gather_kv_cache_for_dcp
from sglang.srt.layers.dcp.layout import (
    DcpPackedReadPlan,
    get_dcp_chain_spec_lens,
    get_dcp_lens,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_MXFP4,
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_FP8,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_parallel,
    get_spec,
)
from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.utils import (
    get_bool_env_var,
    next_power_of_2,
)

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_lim import (
        LIMSelection,
    )
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

import logging

import numpy as np

logger = logging.getLogger(__name__)
FULL_ATTENTION_WINDOW = 2147483647


def _is_dflash_verify(spec_info: Optional[SpecInput]) -> bool:
    return (
        spec_info is not None
        and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY
    )


def _is_ngram_verify(spec_info: Optional[SpecInput]) -> bool:
    return (
        spec_info is not None
        and spec_info.spec_input_type == SpecInputType.NGRAM_VERIFY
    )


def _expand_dsa_sparse_indices(topk_indices: torch.Tensor) -> torch.Tensor:
    """Expand [T, K] to [T, 1, K] for NPU sparse attention."""
    if topk_indices.dim() == 2:
        return topk_indices.unsqueeze(-2)
    return topk_indices


def _reshape_kv_for_fia_nz(
    tensor: torch.Tensor, num_heads: int, head_dim: int, page_size: int
) -> torch.Tensor:
    """Reshapes a tensor for FIA NZ format."""
    tile_size = 32 if tensor.dtype == torch.float8_e4m3fn else 16
    return tensor.view(-1, 1, num_heads * head_dim // tile_size, page_size, tile_size)


@dataclass
class ForwardMetadata:
    # Eager fused prefill plan is owned by this forward.
    sparse_kv_fused_prefill_plan: Optional[object] = None
    # Current anchor plan, also consumed by following IndexShare layers. The
    # tensors are owned by the sparse manager and updated inside graph replay.
    sparse_kv_lim_plan: Optional[LIMSelection] = None
    sparse_kv_offload_rows: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None
    # calculated map for kv positions [bs * maxseqlen]
    block_tables: Optional[torch.Tensor] = None

    # mapped block_tables for swa
    block_tables_swa: Optional[torch.Tensor] = None

    # pre-translated full->SWA write target for SWAKVPool.set_kv_buffer
    swa_out_cache_loc: Optional[torch.Tensor] = None

    # seq len inputs
    extend_seq_lens_cpu_int: Optional[torch.Tensor] = None
    seq_lens_cpu_int: Optional[torch.Tensor] = None
    # FIA Host KV lengths: global for ordinary MLA, rank-local for MLA DCP.
    # DCP refreshes this list with the live local Host bounds for replay.
    seq_lens_cpu_list: Optional[List[int]] = None
    seq_lens_list_cumsum: Optional[List[int]] = None
    seq_lens: Optional[torch.Tensor] = None
    cu_seqlens_q: Optional[torch.Tensor] = None  # Query offsets, including leading 0.
    actual_seq_lengths_q: Optional[torch.Tensor] = None
    actual_seq_lengths_q_pa: Optional[torch.Tensor] = None
    # CPU mirror of actual_seq_lengths_q_pa for host-side padding trims.
    actual_seq_lengths_q_pa_cpu: Optional[torch.Tensor] = None
    actual_seq_lengths_kv: Optional[torch.Tensor] = None
    seqused_q: Optional[torch.Tensor] = None  # Valid query counts; padding is 0.
    flash_mla_metadata: Optional[torch.Tensor] = None
    dcp_mtp_attn_mask: Optional[torch.Tensor] = None

    # Per-request Q length for uniform batches; None for variable-length prefill.
    uniform_query_len: Optional[int] = None
    # Flash attention scheduling plan.
    fa_metadata: Optional[torch.Tensor] = None
    # Q-scale layout shared by the scheduling plan and query quantization.
    fa_layout_q_descale: str = "TND"

    # DCP per-request lengths and decode inputs
    dcp_seq_lens_cpu_int: Optional[torch.Tensor] = None
    dcp_seq_lens: Optional[torch.Tensor] = None
    dcp_block_tables: Optional[torch.Tensor] = None
    dcp_origin_out_cache_loc: Optional[torch.Tensor] = None
    # DCP target-verify inputs, expanded to one row per speculative query.
    dcp_spec_seq_lens: Optional[torch.Tensor] = None
    dcp_spec_block_tables: Optional[torch.Tensor] = None
    index_k_prefill_gather_plan: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    # Pre-planned quant_lightning_indexer (v2) inputs, computed once per
    # forward batch in init_forward_metadata and shared by all DSA indexer
    # layers of this batch (None when the quant indexer is not active or the
    # backend did not pre-plan, e.g. cuda-graph capture).
    quant_indexer_cu_seqlens_q: Optional[torch.Tensor] = None
    quant_indexer_seqused_k: Optional[torch.Tensor] = None
    quant_indexer_metadata: Optional[torch.Tensor] = None

    # swa attention mask for graph mode decode
    swa_mask: Optional[torch.Tensor] = None
    # Host-side reference lengths for one decode, computed once per forward.
    reference_lens_decode: Optional[torch.Tensor] = None
    # Eager extend is a re-prefill that appends generated tokens and must use
    # the reference-aware native SDPA path.
    reference_extend_sdpa: bool = False

    ngram_attn_mask: Optional[torch.Tensor] = None

    # prefix cache
    prefix_lens: Optional[torch.Tensor] = None
    # None means the local prefix pages are full and need no token compaction.
    prefix_token_indices: Optional[torch.Tensor] = None
    flatten_prefix_block_tables: Optional[torch.Tensor] = None


class AscendAttnMaskBuilder:
    def __init__(self, model_runner: ModelRunner, device, use_fia, use_mla):
        """
        Initialize the AscendAttnMaskBuilder class.

        :param model_runner: ModelRunner instance for model execution.
        :param device: Device to run the model on (e.g., 'cuda', 'npu').
        :param use_fia: Boolean flag to indicate if environment variable ASCEND_USE_FIA is set to 1.
        """
        self.use_fia = use_fia
        self.model_runner = model_runner
        self.device = device

        # Initialize mask
        mask_len = 128
        self.mask = self.generate_attn_mask(mask_len, "norm", model_runner.dtype).to(
            self.device
        )

        # Initialize FIA mask
        fia_mask_len = 2048
        self.fia_mask = self.generate_mask_flag(fia_mask_len).to(self.device)

        # Initialize MTP mask
        mtp_mask_len = 2048
        self.mtp_mask = self.generate_mask_flag(mtp_mask_len).to(self.device)

        # Initialize mixed chunk mask cache
        mixed_mask_len = 2048
        self.mixed_chunk_attn_mask = self.get_splitfuse_attn_mask(mixed_mask_len)

    @staticmethod
    def generate_mask_flag(max_seq_len):
        """
        Generate a mask flag for attention masks.

        :param max_seq_len: Maximum sequence length for the mask.
        :return: A boolean tensor representing the mask flag.
        """
        # Construct lower triangle matrix.
        mask_flag = torch.ones((max_seq_len, max_seq_len), dtype=torch.bool).tril_()
        # Create upper triangle matrix used to mark mask positions.
        mask_flag = ~mask_flag
        return mask_flag

    @staticmethod
    def generate_attn_mask(max_seq_len, mode, dtype=torch.float16):
        """
        Generate an attention mask.

        :param max_seq_len: Maximum sequence length for the mask.
        :param mode: Mode of the mask ('mix' or 'norm').
        :param dtype: Data type of the mask tensor.
        :return: A tensor representing the attention mask.
        """
        mask_flag = AscendAttnMaskBuilder.generate_mask_flag(max_seq_len)
        if mode == "mix":
            mask_value = (
                float("-inf") if dtype in [torch.float16, torch.bfloat16] else 1
            )
        else:
            mask_value = torch.finfo(torch.float32).min if dtype == torch.float16 else 1
        attn_mask = (
            torch.zeros(size=(max_seq_len, max_seq_len))
            .masked_fill_(mask_flag, mask_value)
            .to(dtype)
        )
        return attn_mask

    @staticmethod
    def get_attention_mask_id(seq_lens, extend_lens):
        """
        Generate attention mask IDs based on sequence lengths and extended lengths.

        :param seq_lens: Sequence lengths.
        :param extend_lens: Extended lengths.
        :return: A tensor containing the attention mask IDs.
        """
        starts = seq_lens - extend_lens
        ends = seq_lens

        # Use torch.stack to stack the start and end indices together
        ranges = torch.stack((starts, ends), dim=-1)

        # Use list comprehension to generate tensors for each range and concatenate them
        attn_mask_id = torch.cat([torch.arange(start, end) for start, end in ranges])
        return attn_mask_id

    def update_attn_cache(
        self,
        seqlen: int,
        mask_cache: torch.Tensor,
        seq_len_cached: int,
        dtype: torch.dtype,
        mode,
    ):
        """
        Update the attention mask cache.

        :param seqlen: Maximum sequence length.
        :param mask_cache: Current attention mask cache.
        :param seq_len_cached: Cached sequence length.
        :param dtype: Data type of the mask tensor.
        :param mode: Mode of the mask ('mix' or 'norm').
        :return: Updated mask cache and sequence length cache.
        """
        if seqlen > seq_len_cached:
            seq_len_cached = seqlen
            mask_cache = self.generate_attn_mask(seqlen, mode, dtype)
        if mask_cache.dtype != dtype:
            mask_cache = mask_cache.to(dtype)
        return mask_cache, seq_len_cached

    def get_splitfuse_attn_mask(
        self,
        seq_lens: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Generate a splitfuse attention mask.

        :param seq_lens: Sequence lengths.
        :return: A tensor representing the splitfuse attention mask.
        """
        attn_mask = (
            torch.triu(torch.ones(seq_lens, seq_lens), diagonal=1)
            .to(torch.int8)
            .to(self.device)
        )
        return attn_mask

    def get_swa_mask(self, seq_lens: torch.Tensor, s2: int, left_context=512):
        if seq_lens.dim() == 1:
            seq_lens = seq_lens.unsqueeze(1)
        b = seq_lens.size(0)
        device = seq_lens.device
        indices = torch.arange(s2, device=device).unsqueeze(0).expand(b, -1)
        start_indices = torch.clamp(seq_lens - left_context, min=0)
        mask = (indices < start_indices) | (indices >= seq_lens)
        return mask.unsqueeze(1).to(self.device, non_blocking=True)


def _cp_allgather_and_save_kv_npu(
    forward_batch, layer, k, v, cp_size, token_to_kv_pool, window_locs=None
):
    """NPU-compatible CP KV all-gather with merged K/V communication.

    Merges K and V along the feature dimension so only one all-gather is
    needed instead of two, halving communication latency.

    k shape: [S_local, tp_k_head_num, qk_head_dim]
    v shape: [S_local, tp_v_head_num, v_head_dim]

    window_locs holds the pre-translated window write targets, by sub-pool, for
    hybrid SWA pools (None for non-SWA pools); set_kv_buffer never translates
    internally.
    """
    cache_loc = (
        forward_batch.out_cache_loc
        if not layer.is_cross_attention
        else forward_batch.encoder_out_cache_loc
    )
    # CP v2: all-gather the rank-local K/V through the active CP strategy and
    # write the full sequence to the KV pool. Same contract as the
    # `cp_active` branch of flashattention_backend.
    cp_strategy = get_cp_strategy()
    if cp_strategy is None or cp_strategy.cp_size <= 1:
        token_to_kv_pool.set_kv_buffer(
            layer,
            KVWriteLoc(cache_loc, window_locs=window_locs),
            k,
            v,
        )
        return

    cp_strategy.materialize_full_kv(
        forward_batch,
        layer,
        k,
        v,
        window_locs=window_locs,
    )


class AscendAttnBackend(AttentionBackend):
    # Set in __init__ from the model; class defaults keep instances built
    # without it (unit tests, non-SWA models) on the plain attention path.
    prefill_aware_swa = False
    ring_swa = False
    use_hif8 = False

    def __init__(self, model_runner: ModelRunner, speculative_step_id: int = 0):
        super().__init__()
        self.forward_metadata = None
        self.device = model_runner.device
        self.is_draft_worker = model_runner.is_draft_worker
        self.speculative_step_id = speculative_step_id
        self.speculative_step_offset_npu = torch.tensor(
            speculative_step_id + 1, device="npu"
        )
        self.page_size = model_runner.page_size
        self._is_dspark_target = (
            not self.is_draft_worker and model_runner.spec_algorithm.is_dspark()
        )
        self._init_dspark_ragged_verify(model_runner)
        self.model_dtype = model_runner.model_config.dtype
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA
        modelslim_cache_layout = model_runner.modelslim_cache_layout
        self.use_quant_flash_attn = (
            modelslim_cache_layout is not None
            and modelslim_cache_layout.layout == "gqa_mxfp8"
        )
        if self.use_quant_flash_attn:
            from sgl_kernel_npu.operators.attention import (
                quant_flash_attn,
                quant_flash_attn_metadata,
            )

            from sglang.srt.layers.quantization.modelslim.schemes.modelslim_qk_mxfp8_dynamic_v_mxfp8_per_channel import (
                init_mxfp8_kv_scales,
            )

            self.needs_cpu_seq_lens = False
            self.quant_flash_attn = quant_flash_attn
            self.quant_flash_attn_metadata = quant_flash_attn_metadata
            self.modelslim_cache_layout = modelslim_cache_layout
            self.fa_num_heads = model_runner.model_config.get_num_attention_heads(
                get_parallel().attn_tp_size
            )
            init_mxfp8_kv_scales(
                model_runner.model,
                model_runner.token_to_kv_pool,
                modelslim_cache_layout,
            )
        parallel = get_parallel()
        self.attn_cp_size = parallel.attn_cp_size
        self.use_flash_attn = self._can_use_flash_attn(model_runner)
        if self.use_flash_attn:
            from sgl_kernel_npu.operators.attention import (
                flash_attn,
                flash_attn_metadata,
            )

            self.flash_attn = flash_attn
            self.flash_attn_metadata = flash_attn_metadata
            self.flash_attn_num_heads = (
                model_runner.model_config.get_num_attention_heads(
                    get_parallel().attn_tp_size
                )
            )
            self.flash_attn_num_kv_heads = model_runner.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size
            )
            self.flash_attn_head_dim = model_runner.model_config.head_dim
        # Only DSA models (GLM-5.2, DeepSeek-V3-DSA, ...) consume the per-token DSA
        # CP metadata built by prepare_dsa_cp_metadata; V4 keeps its own variant.
        self.use_dsa = is_deepseek_dsa(model_runner.model_config.hf_config)
        self.kv_cache_is_mxfp4 = (
            self.use_dsa and model_runner.kv_cache_dtype_str == "mxfp4"
        )
        # Draft KV remains replicated even when the target uses DCP.
        self.dcp_size = 1 if self.is_draft_worker else parallel.attn_dcp_size
        self.dcp_rank = 0 if self.is_draft_worker else parallel.attn_dcp_rank
        dense_mla = self.use_mla and not self.use_dsa
        self.dense_mla_dcp_target = dense_mla and self.dcp_size > 1
        self.dsa_dcp_target = self.use_dsa and self.dcp_size > 1
        self.use_decode_indexer_request_shard = parallel.attn_tp_size > 1
        if self.use_mla:
            self.nope_padding_dtype = self.model_dtype or torch.bfloat16
            if (
                modelslim_cache_layout is not None
                and modelslim_cache_layout.layout == "mla_fp8"
            ):
                self.nope_padding_dtype = torch.float8_e4m3fn
            self.kv_lora_rank = model_runner.model_config.kv_lora_rank
            self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
            if self.kv_cache_is_mxfp4:
                # Budget contiguous data, scales and RoPE plus the BF16 latent.
                row_bytes = mxfp4_dsa_row_bytes(
                    self.kv_lora_rank, self.qk_rope_head_dim
                )
                scratch = row_bytes + 2 * self.kv_lora_rank
                if self.model_dtype != torch.bfloat16:
                    scratch += 2 * self.kv_lora_rank
                # Leave half the dynamic reserve for activations and workspaces.
                slack_gib = model_runner.pre_model_load_memory * (
                    1 - model_runner.mem_fraction_static
                )
                self.mxfp4_prefill_max_rows = int(slack_gib * (1 << 30) / 2) // scratch
            if (
                "MiniCPM3ForCausalLM"
                in model_runner.model_config.hf_config.architectures
            ):
                self.qk_nope_head_dim = (
                    model_runner.model_config.hf_config.qk_nope_head_dim
                )
            else:
                self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
            self.q_head_dim = self.qk_rope_head_dim + self.qk_nope_head_dim
        else:
            self.use_alibi = getattr(model_runner.model_config, "use_alibi", False)
            if (
                "Gemma2ForSequenceClassification"
                in model_runner.model_config.hf_config.architectures
            ):
                self.use_native_sdpa = True
        # DSA quantized indexer (quant_lightning_indexer v2) constants, used
        # to pre-plan the per-batch metadata in init_forward_metadata. The
        # pre-plan only serves the v2 op (quant modes 1/3/5); the INT8 recipe
        # (mode 0) runs the self-contained v1 npu_quant_lightning_indexer op,
        # which reads none of this metadata, so keep it disabled there.
        self.quant_indexer_enabled = (
            self.use_mla
            and getattr(model_runner.token_to_kv_pool, "index_k_scale_buffer", None)
            is not None
            and getattr(model_runner.token_to_kv_pool, "indexer_quant_mode", None)
            in (QUANT_MODE_TOKEN_FP8, QUANT_MODE_MXFP8, QUANT_MODE_MXFP4)
        )
        if self.quant_indexer_enabled:
            from sglang.srt.configs.model_config import (
                get_dsa_index_head_dim,
                get_dsa_index_n_heads,
                get_dsa_index_topk,
            )

            hf_config = model_runner.model_config.hf_config
            self.quant_indexer_n_heads = get_dsa_index_n_heads(hf_config)
            self.quant_indexer_topk = get_dsa_index_topk(hf_config)
            self.quant_indexer_head_dim = get_dsa_index_head_dim(hf_config)
            # quant_lightning_indexer (v2) quant_mode of the indexer cache
            # (1 = token-wise FP8 + FP32 scale, 3 = block-32 MXFP8 + E8M0,
            # 5 = block-32 MXFP4 + E8M0), picked at pool-build time from
            # --indexer-kv-cache-dtype.
            self.quant_indexer_quant_mode = getattr(
                model_runner.token_to_kv_pool, "indexer_quant_mode", QUANT_MODE_MXFP8
            )
        else:
            self.quant_indexer_n_heads = None
            self.quant_indexer_topk = None
            self.quant_indexer_head_dim = None
            self.quant_indexer_quant_mode = QUANT_MODE_MXFP8
        self.native_attn = AscendTorchNativeAttnBackend()
        self.graph_metadata = {}
        # Pool refs — captured at construction so they survive deletion of the
        # corresponding ForwardBatch fields.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.max_kv_len = self.req_to_token_pool.row_width
        self.max_num_pages = (self.max_kv_len + self.page_size - 1) // self.page_size
        self.dcp_fp8_sparse_attention = None
        if self.dsa_dcp_target and self.kv_cache_dtype == torch.float8_e4m3fn:
            if not self.token_to_kv_pool.dsa_kv_cache_store_fp8:
                raise ValueError(
                    "Ascend DSA DCP with FP8 KV requires the A5 packed KV pool."
                )
            from sgl_kernel_npu.operators.attention import (
                kv_quant_sparse_flash_attention,
            )

            # The DCP read (dsa_dcp) passes no tile_size.
            self.dcp_fp8_sparse_attention = kv_quant_sparse_flash_attention
        self.prefill_aware_swa = getattr(model_runner, "prefill_aware_swa", False)
        self.ring_swa = self.prefill_aware_swa and ring_swa_requested()
        # Last block-table fill signature (per bs).
        self._ring_block_key = {}
        if self.prefill_aware_swa:
            if self.use_mla:
                raise ValueError("Ascend reference SWA requires MHA KV storage.")
            self.sliding_window_size = model_runner.sliding_window_size
            # Slot zero is reserved; slot IDs are not batch-row IDs.
            self.reference_lens = torch.zeros(
                model_runner.req_to_token_pool.size + 1, dtype=torch.int32
            )
        self.ring_rows_host = None
        self._ring_rows_src = None
        self.graph_mode = False
        self.use_fa = get_bool_env_var("ASCEND_USE_FA", "False")
        offload_mode = get_sparse_kv_offload_mode(
            model_config=model_runner.model_config,
            use_mla_backend=model_runner.use_mla_backend,
            is_draft_worker=self.is_draft_worker,
        )
        self.enable_sparsity_driven_kv_offload = offload_mode is not None
        self.use_fused_sparse_kv = offload_mode == "fused"
        if self.enable_sparsity_driven_kv_offload:
            sparse_topk = get_sparsity_driven_kv_offload_sparse_context_len(
                model_config=model_runner.model_config
            )
            if self.use_fused_sparse_kv:
                from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_attention import (
                    forward_fused_sparse_kv_offload as sparse_kv_attention,
                )

                self.sparse_kv_manager = (
                    model_runner.get_or_create_fused_sparse_kv_manager(sparse_topk)
                )
            else:
                from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.attention import (
                    forward_sparsity_driven_kv_offload as sparse_kv_attention,
                )
                from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.manager import (
                    SparseKVCacheManager,
                    register_sparse_kv_manager,
                )

                self.sparse_kv_manager = SparseKVCacheManager(
                    model_runner.req_to_token_pool,
                    model_runner.token_to_kv_pool_allocator,
                    sparse_topk,
                )
                register_sparse_kv_manager(self.sparse_kv_manager)
            self.sparse_kv_attention = sparse_kv_attention
            logger.info(
                "Sparsity-driven KV offload is enabled with manager %s.",
                self.sparse_kv_manager,
            )
        else:
            self.sparse_kv_manager = None
        self.use_fia = get_bool_env_var("ASCEND_USE_FIA", "False")
        self.use_fias_v2_bsnd = (
            get_bool_env_var("SGLANG_NPU_USE_FIAS_V2_BSND", "False")
            and model_runner.spec_algorithm.is_dspark()
        )
        self.use_paged_mtp = (
            get_bool_env_var("ASCEND_USE_PAGED_MTP", "False")
            and model_runner.is_draft_worker
            and model_runner.spec_algorithm.is_dspark()
        )
        self.use_flash_mla = (
            self.use_mla
            and not self.is_draft_worker
            and model_runner.spec_algorithm.is_dspark()
            and get_bool_env_var("SGLANG_NPU_USE_FLASH_MLA", "False")
        )
        if self.use_flash_mla:
            from sgl_kernel_npu.operators.attention import flash_mla, flash_mla_metadata

            self.flash_mla = flash_mla
            self.flash_mla_metadata = flash_mla_metadata
        if self.use_paged_mtp:
            from sgl_kernel_npu.operators.attention import (
                paged_mtp_attention_decode,
            )

            self.paged_mtp_attention_decode = paged_mtp_attention_decode
        self.enable_torch_compile = get_flags().capture.enable_torch_compile
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        if (
            self.speculative_num_draft_tokens is not None
            and model_runner.is_draft_worker
        ):
            self.speculative_num_draft_tokens = (
                model_runner.spec_algorithm.get_num_tokens_per_req_for_target_verify(
                    int(self.speculative_num_draft_tokens), is_draft_worker=True
                )
            )
        self.ascend_attn_mask_builder = AscendAttnMaskBuilder(
            model_runner, self.device, self.use_fia, self.use_mla
        )
        self.mask, self.fia_mask, self.mtp_mask, self.mix_mask = (
            self.ascend_attn_mask_builder.mask,
            self.ascend_attn_mask_builder.fia_mask,
            self.ascend_attn_mask_builder.mtp_mask,
            self.ascend_attn_mask_builder.mixed_chunk_attn_mask,
        )
        if self.use_flash_mla:
            self.flash_mla_mask = self.mtp_mask.to(torch.int8)
        self.is_hybrid_swa = model_runner.is_hybrid_swa
        if self.is_hybrid_swa:
            self.full_to_swa_index_mapping = (
                model_runner.token_to_kv_pool.full_to_swa_index_mapping
            )
            self.sliding_window_size = model_runner.sliding_window_size
            self.configured_sliding_window_size = (
                model_runner.model_config.sliding_window_size
            )
        self.use_sliding_window_kv_pool = (
            isinstance(self.token_to_kv_pool, SWAKVPool)
            and self.token_to_kv_pool.swa_layer_nums > 0
        )

        if not envs.SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS.get():
            # FIA host IntArrays consume the CPU mirror; keep it on instead of
            # crashing later. Hybrid SWA is allowed through for dsv4 experiments.
            if model_runner.spec_algorithm.is_ngram() or (
                self.use_fia
                and not (
                    self.use_quant_flash_attn
                    or self.use_flash_mla
                    or self.use_paged_mtp
                )
            ):
                logger.warning(
                    "SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 is ignored: "
                    "host-bound attention paths present; keeping the mirror."
                )
            else:
                self.needs_cpu_seq_lens = False
        if self.use_flash_attn:
            self.needs_cpu_seq_lens = False

        # head num padding
        self.padding_size_list = [1, 2, 4, 8, 16, 32, 64, 128]
        self.q_head_num_padding = None
        if hasattr(model_runner.model_config, "num_attention_heads") and self.use_mla:
            self.tp_q_head_num = (
                model_runner.model_config.num_attention_heads
                // get_parallel().attn_tp_size
            )
            for num in self.padding_size_list:
                if num >= self.tp_q_head_num:
                    self.q_head_num_padding = num
                    break

        # dllm model config
        self.dllm_config = DllmConfig.from_server_args(model_runner.server_args)
        self.is_dllm_model = False
        if self.dllm_config is not None:
            self.is_dllm_model = True
            self.dllm_block_size = self.dllm_config.block_size

    def _can_use_flash_attn(self, model_runner: ModelRunner) -> bool:
        # Keep masks and non-causal DFlash draft attention on FIA.
        return (
            envs.SGLANG_NPU_USE_CANN_FLASH_ATTN.get()
            and self.attn_cp_size <= 1
            and not self.use_mla
            and not self.use_quant_flash_attn
            and not model_runner.spec_algorithm.is_ngram()
            and not model_runner.spec_algorithm.is_dflash_family()
            and not model_runner.is_hybrid_swa
            and not model_runner.model_config.has_attention_sinks
            and not any(
                isinstance(layer, RadixAttention)
                and layer.sliding_window_size is not None
                and layer.sliding_window_size >= 0
                for layer in chain(
                    model_runner.model.modules(),
                    # The Transformers backend stores its attention layers in a dict.
                    getattr(model_runner.model, "attention_instances", {}).values(),
                )
            )
        )

    def _init_dspark_ragged_verify(self, model_runner: ModelRunner) -> None:
        hf_config = model_runner.model_config.hf_config
        self.dspark_dsa_ragged_verify = (
            is_glm_moe_dsa(hf_config)
            and model_runner.spec_algorithm.is_dspark()
            and not model_runner.is_draft_worker
        )
        if not self.dspark_dsa_ragged_verify:
            return
        if ragged_verify_compact_enabled():
            index_kpool = get_dsa_index_kpool(hf_config)
            if index_kpool > 1:
                raise ValueError(
                    f"NPU GLM DSpark compact does not support index_kpool={index_kpool}. "
                    "Use SGLANG_RAGGED_VERIFY_MODE=static."
                )

            unsupported = []
            decode_backend = get_exec().graph.cuda_graph_config.decode.backend
            if decode_backend not in (Backend.DISABLED, Backend.FULL):
                unsupported.append("decode graph backend full or disabled")
            parallel = get_parallel()
            if (
                parallel.attn_dp_size > 1
                and envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
            ):
                unsupported.append(
                    "DP MLP synchronization and scheduler all-gather enabled"
                )
            if parallel.attn_dcp_size != 1:
                unsupported.append("decode context parallel size 1")
            if unsupported:
                raise ValueError(
                    "NPU DSpark compact requires " + ", ".join(unsupported) + "."
                )
        self.supports_ragged_verify_graph = True

    def _is_swa_layer(self, layer: RadixAttention) -> bool:
        return (
            self.is_hybrid_swa
            and layer.sliding_window_size is not None
            and layer.sliding_window_size > -1
        )

    @staticmethod
    def _can_use_tnd(layer: RadixAttention) -> bool:
        """Check if TND layout is supported."""
        d = layer.qk_head_dim
        v = layer.v_head_dim
        return (d == v and d in (128, 192, 256)) or (d == 192 and v == 128)

    def _can_use_fia_paged_bsnd(self, layer: RadixAttention) -> bool:
        """Check if head_dim=256 FIA can use 128-page-aligned BSND tiling."""
        return (
            self.page_size > 0
            and self.page_size % 128 == 0
            and layer.qk_head_dim == 256
            and layer.v_head_dim == 256
            and layer.tp_k_head_num >= 1
            and layer.tp_q_head_num % layer.tp_k_head_num == 0
            and 1 <= (layer.tp_q_head_num // layer.tp_k_head_num) <= 16
        )

    def _can_use_fia_decode_tnd(
        self, layer: RadixAttention, attn_mask: Optional[torch.Tensor]
    ) -> bool:
        """Check if graph-mode FIA decode can use TND layout instead of BSH."""
        return (
            attn_mask is None
            and not self._is_swa_layer(layer)
            and layer.qk_head_dim == 256
            and layer.v_head_dim == 256
            and layer.tp_k_head_num >= 1
            and layer.tp_q_head_num % layer.tp_k_head_num == 0
            and 1 <= (layer.tp_q_head_num // layer.tp_k_head_num) <= 16
        )

    def uses_dcp_partial_attention(self, forward_batch: ForwardBatch) -> bool:
        """Whether this worker returns partial MLA attention for a DCP merge."""
        if self.dcp_size <= 1:
            return False
        mode = forward_batch.forward_mode
        if self.use_dsa:
            dcp_metadata = forward_batch.attn_dcp_metadata
            if (
                isinstance(dcp_metadata, NPUDecodeContextParallelMetadata)
                and dcp_metadata.extend_gather_plan is not None
            ):
                # This extend gathered the prefix KV; not a partial decode.
                return False
            return not dsa_use_prefill_cp(forward_batch) and not mode.is_idle()
        return self.use_mla and (mode.is_decode() or mode.is_target_verify())

    def _get_kv_lens_and_block_tables(
        self,
        kv_lens_cpu: Optional[torch.Tensor],
        req_pool_indices: torch.Tensor,
        verify_prefix: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build rank-local paged KV metadata for NPU DCP."""
        parallel = get_parallel()
        if verify_prefix is not None:
            # The host bound may include reserved slots. Only device tokens are visible.
            local_kv_lens = get_dcp_chain_spec_lens(
                verify_prefix + self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens,
                parallel.attn_dcp_size,
                parallel.attn_dcp_rank,
            )
        else:
            local_kv_lens = get_dcp_lens(
                kv_lens_cpu,
                parallel.attn_dcp_size,
                parallel.attn_dcp_rank,
            ).int()
        page_stride = self.page_size * parallel.attn_dcp_size
        if kv_lens_cpu is None:
            max_len = self.max_kv_len
        else:
            max_len = int(kv_lens_cpu.max().item()) if kv_lens_cpu.numel() else 0
        block_tables = (
            self.req_to_token[req_pool_indices, :max_len:page_stride] // page_stride
        ).to(torch.int32)
        if verify_prefix is not None:
            block_tables = block_tables.repeat_interleave(
                self.speculative_num_draft_tokens, dim=0
            )
        return local_kv_lens, block_tables

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        pass

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        layout = self._get_ragged_verify_layout(forward_batch)
        bs = forward_batch.batch_size
        if layout is not None:
            key = (bs, layout.graph_num_tokens)
            if in_capture and key not in self.graph_metadata:
                self.graph_metadata[key] = self._allocate_padded_verify_metadata(
                    bs, layout.graph_num_tokens
                )
            metadata = self.graph_metadata[key]
            self._update_ragged_verify_metadata(
                metadata, layout, forward_batch.seq_lens, forward_batch.req_pool_indices
            )
            self.forward_metadata = metadata
            self.graph_mode = True
            return
        if in_capture:
            self._init_cuda_graph_metadata(
                bs,
                forward_batch.forward_mode,
                forward_batch.seq_lens,
                forward_batch.out_cache_loc,
            )
        if self.needs_cpu_seq_lens:
            seq_lens_cpu = (
                forward_batch.seq_lens.cpu()
                if in_capture
                else forward_batch.seq_lens_cpu
            )
        else:
            seq_lens_cpu = None
        self._apply_cuda_graph_metadata(
            bs=bs,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            forward_mode=forward_batch.forward_mode,
            spec_info=forward_batch.spec_info,
            out_cache_loc=forward_batch.out_cache_loc,
            origin_out_cache_loc=getattr(forward_batch, "origin_out_cache_loc", None),
            max_seq_len_host=getattr(forward_batch, "max_seq_len_host", None),
            num_padding=getattr(forward_batch, "num_padding", 0),
        )

    def _get_ragged_verify_layout(
        self, forward_batch: ForwardBatch
    ) -> Optional[RaggedVerifyLayout]:
        if (
            forward_batch.forward_mode.is_target_verify()
            and self.dspark_dsa_ragged_verify
        ):
            return forward_batch.ragged_verify_layout
        return None

    def _allocate_padded_verify_metadata(
        self, bs: int, num_tokens: int
    ) -> ForwardMetadata:
        # The last row covers padding queries. Keep a row even when capture's
        # synthetic requests use the entire token tier.
        rows = bs + 1
        table_width = (
            max(self.req_to_token.shape[1], num_tokens) + self.page_size - 1
        ) // self.page_size
        q_ends = torch.empty(rows, dtype=torch.int32, device=self.device)
        kv_lens = torch.empty_like(q_ends)
        return ForwardMetadata(
            seq_lens=kv_lens,
            actual_seq_lengths_kv=kv_lens,
            actual_seq_lengths_q=q_ends,
            block_tables=torch.empty(
                (rows, table_width), dtype=torch.int32, device=self.device
            ),
        )

    def _update_ragged_verify_metadata(
        self,
        metadata: ForwardMetadata,
        layout: RaggedVerifyLayout,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> None:
        bs = layout.bs
        if not 0 < bs <= min(seq_lens.numel(), req_pool_indices.numel()):
            raise ValueError("NPU ragged verify requires metadata for every request")
        verify_lens = layout.verify_lens
        q_ends = layout.qo_indptr_device[1:]
        # Device lengths hold the committed prefix even when the CPU mirror
        # has already been advanced for a speculative step.
        kv_lens = seq_lens[:bs].int() + verify_lens
        # Both graph replay and eager fallback can retain token-tier padding.
        # Assign it to a separate row mapped to the reserved KV page 0.
        metadata.actual_seq_lengths_q[:bs].copy_(q_ends)
        metadata.actual_seq_lengths_q[bs:-1].copy_(q_ends[-1])
        metadata.actual_seq_lengths_q[-1].fill_(layout.graph_num_tokens)
        metadata.seq_lens.zero_()
        metadata.seq_lens[:bs].copy_(torch.where(verify_lens > 0, kv_lens, 0))
        metadata.seq_lens[-1].copy_((layout.graph_num_tokens - q_ends[-1]).clamp(min=1))
        pages = (
            self.req_to_token[req_pool_indices[:bs], :: self.page_size]
            // self.page_size
        )
        page_starts = torch.arange(pages.shape[1], device=pages.device) * self.page_size
        metadata.block_tables.zero_()
        metadata.block_tables[:bs, : pages.shape[1]].copy_(
            torch.where(page_starts < metadata.seq_lens[:bs, None], pages, 0)
        )

    def _plan_quant_indexer_metadata(self, forward_batch: ForwardBatch) -> None:
        # Pre-plan the quant_lightning_indexer (v2) task list once per
        # forward batch; every DSA indexer layer of this step reads it from
        # forward_metadata instead of calling the metadata op per layer.
        # CP prefill takes the legacy op path in the indexer and never calls
        # quant_lightning_indexer, so it is skipped here. getattr: tests may
        # build the backend via __new__ without running __init__.
        if not getattr(self, "quant_indexer_enabled", False):
            return
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.attn_cp_metadata is not None
        ):
            return
        base_q = self.forward_metadata.actual_seq_lengths_q
        if base_q is None:  # plain extend: cumsum of per-seq q lengths
            base_q = forward_batch.extend_seq_lens.int().cumsum(0)
        # NPU cumsum upcasts int32 -> int64; the op requires int32
        # cu_seqlens_q.
        base_q = base_q.to(torch.int32)
        fm = self.forward_metadata
        fm.quant_indexer_cu_seqlens_q = torch.cat([base_q.new_zeros(1), base_q])
        if fm.seq_lens_cpu_int is not None:
            fm.quant_indexer_seqused_k = fm.seq_lens_cpu_int.to(
                self.device, dtype=torch.int32
            )
        elif fm.seq_lens is not None:
            # Mirrorless (seq_lens_cpu not published): the device lengths
            # already carry the draft offset applied above for spec decode
            # (the same adjustment the mirror gets) and are the same source
            # FIA and the indexer's inline fallback consume.
            fm.quant_indexer_seqused_k = fm.seq_lens.to(self.device, dtype=torch.int32)
        else:
            # No length source: leave unplanned so the indexer falls back to
            # per-layer inline metadata planning.
            return
        fm.quant_indexer_metadata = (
            torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
                self.quant_indexer_n_heads,
                1,
                self.quant_indexer_head_dim,
                self.quant_indexer_topk,
                self.quant_indexer_quant_mode,
                cu_seqlens_q=fm.quant_indexer_cu_seqlens_q,
                seqused_k=fm.quant_indexer_seqused_k,
                batch_size=int(fm.quant_indexer_seqused_k.numel()),
                max_seqlen_q=-1,
                max_seqlen_k=-1,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=1,
            )
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init the metadata for a forward pass."""
        prefill_aware_swa = getattr(self, "prefill_aware_swa", False)
        ring_swa = getattr(self, "ring_swa", False)
        prompt_lens = (
            getattr(forward_batch, "reference_lens_cpu", None)
            if prefill_aware_swa and forward_batch.forward_mode.is_extend()
            else None
        )
        if prompt_lens is not None:
            # Prompt lengths remain stable across chunks and retraction; a
            # re-prefill may include generated tokens that are not references.
            rows = forward_batch.req_pool_indices[: len(prompt_lens)].cpu().long()
            self.reference_lens[rows] = torch.tensor(prompt_lens, dtype=torch.int32)
        layout = self._get_ragged_verify_layout(forward_batch)
        if layout is not None:
            # A selected graph tier survives a later graph-admission failure.
            # Use the same sink-row contract in eager, with or without DP.
            self.forward_metadata = self._allocate_padded_verify_metadata(
                forward_batch.batch_size, layout.graph_num_tokens
            )
            self._update_ragged_verify_metadata(
                self.forward_metadata,
                layout,
                forward_batch.seq_lens,
                forward_batch.req_pool_indices,
            )
            self.graph_mode = False
            return
        self.forward_metadata = self._create_forward_metadata()
        dense_mla_dcp_partial = self.dense_mla_dcp_target and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        # MLA DCP prepares its local KV metadata below.
        # Data-driven branch: take the CPU-mirror path whenever the mirror is
        # present, instead of statically gating on needs_cpu_seq_lens. When the
        # mirror is absent (true mirrorless), fall through to the else branch.
        # Paged FlashAttention bounds accesses with device-side seqused_kv, so
        # it can use the full table without reading a device scalar for slicing.
        if (
            forward_batch.seq_lens_cpu is not None
            and not dense_mla_dcp_partial
            and not self.use_quant_flash_attn
            and not self.use_flash_attn
        ):
            if forward_batch.forward_mode.is_target_verify():
                if (
                    forward_batch.spec_algorithm is not None
                    and forward_batch.spec_algorithm.is_dflash()
                ):
                    # dflash_worker_v2 already publishes seq_lens_cpu as prefix +
                    # one verify block, which already covers the draft block.
                    seq_lens_max = forward_batch.seq_lens_cpu.max().item()
                else:
                    # Overlap scheduling can publish the CPU sequence length one
                    # step ahead of the device tensor. FIA consumes seq_lens_cpu
                    # below, so derive the block-table width from the same source.
                    # Otherwise a page-aligned request can expose KV_S=N while
                    # asking FIA for N+1.
                    spec_tokens_per_req = int(forward_batch.spec_info.draft_token_num)
                    seq_lens_max = (
                        forward_batch.seq_lens_cpu.max().item() + spec_tokens_per_req
                    )
            elif forward_batch.forward_mode == ForwardMode.EXTEND:
                # Prefill publishes the sequence lengths on both devices.
                # A device scalar used as a slice bound would synchronize.
                seq_lens_max = forward_batch.seq_lens_cpu.max().item()
            else:
                seq_lens_max = forward_batch.seq_lens.max()
                if (
                    forward_batch.forward_mode.is_decode_or_idle()
                    and forward_batch.spec_info is not None
                ):
                    seq_lens_max += self.speculative_step_id + 1
            self.forward_metadata.block_tables = (
                self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, :seq_lens_max
                ][:, :: self.page_size]
                // self.page_size
            )
            # Encoder replay keeps SWA in the request window, so the paged
            # full-to-SWA mapping does not exist.
            if self.is_hybrid_swa and self.full_to_swa_index_mapping is not None:
                self.forward_metadata.block_tables_swa = (
                    (
                        self.full_to_swa_index_mapping[
                            self.req_to_token_pool.req_to_token[
                                forward_batch.req_pool_indices, :seq_lens_max
                            ]
                        ][:, :: self.page_size]
                        // self.page_size
                    )
                    .to(torch.int32)
                    .contiguous()
                )
        elif not dense_mla_dcp_partial:
            self.forward_metadata.block_tables = (
                self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, :: self.page_size
                ]
                // self.page_size
            )
        if self.use_quant_flash_attn or self.use_flash_attn:
            metadata = self.forward_metadata
            # Match the query extent before DP padding and skip FIA's host metadata.
            seq_lens = forward_batch.seq_lens[: forward_batch._original_batch_size]
            metadata.block_tables = metadata.block_tables[: seq_lens.shape[0]]
            if forward_batch.forward_mode.is_decode_or_idle():
                metadata.uniform_query_len = 1
            elif forward_batch.forward_mode.is_target_verify():
                metadata.uniform_query_len = int(
                    forward_batch.spec_info.draft_token_num
                )
            self.graph_mode = False
            self._prepare_flash_attn_metadata(
                metadata,
                seq_lens,
                forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                extend_seq_lens=forward_batch.extend_seq_lens,
            )
            return
        if (
            _is_ngram_verify(forward_batch.spec_info)
            and forward_batch.forward_mode.is_target_verify()
        ):
            from sgl_kernel_npu.operators.attention import (
                build_ngram_attention_mask,
            )

            self.forward_metadata.ngram_attn_mask = build_ngram_attention_mask(
                forward_batch.spec_info.custom_mask,
                forward_batch.seq_lens,
                int(forward_batch.spec_info.draft_token_num),
                self.forward_metadata.block_tables.shape[1] * self.page_size,
            )
        if forward_batch.extend_seq_lens is not None:
            self.forward_metadata.extend_seq_lens = forward_batch.extend_seq_lens
            extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            self.forward_metadata.extend_seq_lens_cpu_int = (
                torch.tensor(extend_seq_lens_cpu, dtype=torch.int32, device="cpu")
                if extend_seq_lens_cpu is not None
                else forward_batch.extend_seq_lens.cpu().int()
            )
        if not dense_mla_dcp_partial:
            if forward_batch.seq_lens is not None:
                self.forward_metadata.seq_lens = forward_batch.seq_lens.int()
            else:
                self.forward_metadata.seq_lens = forward_batch.seq_lens_cpu.to(
                    self.device
                ).int()

        if forward_batch.seq_lens_cpu is not None:
            self.forward_metadata.seq_lens_cpu_int = forward_batch.seq_lens_cpu.int()

        if prefill_aware_swa and forward_batch.forward_mode.is_decode_or_idle():
            prompt_lens = self.reference_lens[
                forward_batch.req_pool_indices.cpu().long()
            ]
            if ring_swa:
                # Ring layout: attention never reads past prompt + window.
                if self.forward_metadata.seq_lens_cpu_int is not None:
                    self.forward_metadata.seq_lens_cpu_int = torch.minimum(
                        self.forward_metadata.seq_lens_cpu_int,
                        prompt_lens.int() + self.sliding_window_size,
                    )
                if self.forward_metadata.seq_lens is not None:
                    self.forward_metadata.seq_lens = torch.minimum(
                        self.forward_metadata.seq_lens,
                        prompt_lens.to(self.device).int() + self.sliding_window_size,
                    )
            else:
                self.forward_metadata.reference_lens_decode = prompt_lens

        if (
            not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            seq_lens_list_cumsum = np.cumsum(forward_batch.extend_seq_lens_cpu)
            self.forward_metadata.seq_lens_list_cumsum = seq_lens_list_cumsum

        if forward_batch.forward_mode.is_target_verify():
            spec_algorithm = forward_batch.spec_algorithm
            if (
                spec_algorithm is None or not spec_algorithm.is_dflash_family()
            ) and self.forward_metadata.seq_lens_cpu_int is not None:
                self.forward_metadata.seq_lens_cpu_int += int(
                    forward_batch.spec_info.draft_token_num
                )
        elif (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is not None
        ):
            if self.forward_metadata.seq_lens_cpu_int is not None:
                self.forward_metadata.seq_lens_cpu_int += self.speculative_step_id + 1
            else:
                # Mirrorless decode: apply the draft offset to the device
                # lengths consumed by _npu_paged_attention instead.
                self.forward_metadata.seq_lens = (
                    self.forward_metadata.seq_lens + self.speculative_step_id + 1
                )

        # Set actual_seq_lengths_q from the pre-pad batch size so that the DSA
        # indexer reads a value consistent with actual_seq_lengths_kv /
        # block_tables (which are also built from the pre-pad batch here).
        # Without this, eager decode under DP attention pads q to the global
        # max while kv stays local, causing a shape mismatch in
        # npu_lightning_indexer.
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            spec_tokens_per_req = (
                int(forward_batch.spec_info.draft_token_num)
                if forward_batch.forward_mode.is_target_verify()
                else self.speculative_num_draft_tokens
            )
            self.forward_metadata.actual_seq_lengths_q = torch.arange(
                spec_tokens_per_req,
                spec_tokens_per_req
                + forward_batch.seq_lens.shape[0] * spec_tokens_per_req,
                spec_tokens_per_req,
                dtype=torch.int32,
                device=self.device,
            )
        elif forward_batch.forward_mode.is_decode_or_idle():
            self.forward_metadata.actual_seq_lengths_q = torch.tensor(
                [1 + i for i in range(forward_batch.seq_lens.shape[0])],
                dtype=torch.int32,
                device=self.device,
            )

        if dense_mla_dcp_partial:
            metadata = self.forward_metadata
            global_host_kv_lens_cpu = metadata.seq_lens_cpu_int
            local_host_kv_lens_cpu, metadata.block_tables = (
                self._get_kv_lens_and_block_tables(
                    global_host_kv_lens_cpu, forward_batch.req_pool_indices
                )
            )
            metadata.seq_lens_cpu_list = local_host_kv_lens_cpu.tolist()
            if forward_batch.forward_mode.is_target_verify():
                query_len = int(forward_batch.spec_info.draft_token_num)
                # Query visibility follows device prefixes, independently of the
                # Host table bound, which can lead under overlap scheduling.
                device_kv_lens = forward_batch.seq_lens + query_len
                metadata.dcp_spec_seq_lens = get_dcp_chain_spec_lens(
                    device_kv_lens,
                    query_len,
                    self.dcp_size,
                    self.dcp_rank,
                )
                # FIA checks S2 against the full paged capacity, not just valid KV.
                required_mask_width = metadata.block_tables.shape[1] * self.page_size
                metadata.dcp_mtp_attn_mask = build_mla_dcp_mtp_mask(
                    metadata.dcp_spec_seq_lens,
                    query_len,
                    required_mask_width,
                )
        elif (
            self.use_mla
            and not self.use_dsa
            and self.forward_metadata.seq_lens_cpu_int is not None
        ):
            # FIA consumes Host lengths in both eager and graph execution.
            self.forward_metadata.seq_lens_cpu_list = (
                self.forward_metadata.seq_lens_cpu_int.tolist()
            )

        if self.dsa_dcp_target:
            # Draft workers retain allocator-global cache slots and use the non-DCP
            # attention path, so only target workers need DCP-specific metadata.
            self.forward_metadata.dcp_origin_out_cache_loc = (
                forward_batch.origin_out_cache_loc
            )
            if forward_batch.forward_mode.is_target_verify():
                (
                    self.forward_metadata.dcp_spec_seq_lens,
                    self.forward_metadata.dcp_spec_block_tables,
                ) = self._get_kv_lens_and_block_tables(
                    kv_lens_cpu=self.forward_metadata.seq_lens_cpu_int,
                    req_pool_indices=forward_batch.req_pool_indices,
                    verify_prefix=self.forward_metadata.seq_lens,
                )
            else:
                (
                    self.forward_metadata.dcp_seq_lens_cpu_int,
                    self.forward_metadata.dcp_block_tables,
                ) = self._get_kv_lens_and_block_tables(
                    kv_lens_cpu=self.forward_metadata.seq_lens_cpu_int,
                    req_pool_indices=forward_batch.req_pool_indices,
                )
                self.forward_metadata.dcp_seq_lens = (
                    self.forward_metadata.dcp_seq_lens_cpu_int.to(
                        device=self.device, dtype=torch.int32
                    )
                )
                if forward_batch.forward_mode.is_extend_without_speculative():
                    pool = getattr(
                        self.token_to_kv_pool, "full_kv_pool", self.token_to_kv_pool
                    )
                    if getattr(pool, "shard_index_k", False):
                        self.forward_metadata.index_k_prefill_gather_plan = (
                            plan_index_k_prefill_gather(
                                self.forward_metadata.dcp_block_tables,
                                forward_batch.seq_lens_cpu,
                                pool.index_page_size,
                                self.dcp_size,
                            )
                        )
            dcp_metadata = forward_batch.attn_dcp_metadata
            # Here, not in the model's prepare: deciding needs the forward mode
            # and extend_seq_lens_cpu, which prepare is not given. Dense MLA
            # DCP (main) takes no gather; planning for it would plan unread.
            if self.use_dsa and isinstance(
                dcp_metadata, NPUDecodeContextParallelMetadata
            ):
                dcp_metadata.extend_gather_plan = build_dcp_extend_gather_plan(
                    forward_batch,
                    interleave_size=1,
                    device=self.device,
                )
                if isinstance(dcp_metadata.extend_gather_plan, DcpPackedReadPlan):
                    dcp_packed_kv_lens(
                        forward_batch, dcp_metadata.extend_gather_plan, self.device
                    )

        self._plan_quant_indexer_metadata(forward_batch)

        if (
            self.use_mla
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
            and sum(forward_batch.extend_prefix_lens_cpu) > 0
        ):
            self.forward_metadata.prefix_lens = forward_batch.extend_prefix_lens.to(
                "cpu"
            )
            if self.dense_mla_dcp_target:
                local_lens, block_tables = self._get_kv_lens_and_block_tables(
                    self.forward_metadata.prefix_lens, forward_batch.req_pool_indices
                )
                seq_prefix_lens = local_lens.tolist()
                local_page_counts = (
                    (local_lens + self.page_size - 1) // self.page_size
                ).tolist()
                self.forward_metadata.flatten_prefix_block_tables = torch.cat(
                    [row[:count] for row, count in zip(block_tables, local_page_counts)]
                )
            else:
                seq_prefix_lens = self.forward_metadata.prefix_lens.tolist()
                self.forward_metadata.flatten_prefix_block_tables = torch.empty(
                    0, dtype=torch.int32
                ).to(self.device)
                for req_idx, seq_len in zip(
                    forward_batch.req_pool_indices.tolist(), seq_prefix_lens
                ):
                    req_indices = self.req_to_token_pool.req_to_token[req_idx]
                    req_prefix_block_tables = (
                        req_indices[:seq_len][:: self.page_size] // self.page_size
                    )
                    self.forward_metadata.flatten_prefix_block_tables = torch.cat(
                        (
                            self.forward_metadata.flatten_prefix_block_tables,
                            torch.flatten(req_prefix_block_tables),
                        )
                    )
            # Indices address the pages stored by this rank. DCP reconstructs
            # the global prefix only after these local page tails are removed.
            if any(length % self.page_size for length in seq_prefix_lens):
                self.forward_metadata.prefix_token_indices = (
                    build_mla_prefix_token_indices(
                        seq_prefix_lens, self.page_size, device=self.device
                    )
                )

        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            swa_loc = None
            if ring_swa and forward_batch.forward_mode.is_decode_or_idle():
                rows_host = forward_batch.req_pool_indices.cpu().tolist()
                swa_loc = self._ring_write_slots(
                    rows_host,
                    forward_batch.seq_lens_cpu,
                    forward_batch.out_cache_loc.shape[0],
                )
            if swa_loc is None:
                swa_loc = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    forward_batch.out_cache_loc
                )
            self.forward_metadata.swa_out_cache_loc = swa_loc

        if self.use_flash_mla and (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_idle()
        ):
            self._prepare_flash_mla_metadata(
                self.forward_metadata, forward_batch.seq_lens
            )
        elif self.use_paged_mtp:
            self._prepare_paged_mtp_metadata(
                self.forward_metadata, forward_batch.seq_lens
            )
        self.graph_mode = False

        if (
            prefill_aware_swa
            and not ring_swa
            and forward_batch.forward_mode.is_decode_or_idle()
        ):
            references = self.forward_metadata.reference_lens_decode
            if references is None:
                references = self.reference_lens[
                    forward_batch.req_pool_indices.cpu().long()
                ]
            positions = torch.arange(
                self.forward_metadata.block_tables.shape[1] * self.page_size,
                device=self.device,
            )
            self.forward_metadata.swa_mask = reference_swa_decode_mask(
                self.forward_metadata.seq_lens,
                references.to(self.device),
                positions,
                self.sliding_window_size,
            )

        reference_lens_cpu = getattr(forward_batch, "reference_lens_cpu", None)
        if (
            prefill_aware_swa
            and not ring_swa
            and forward_batch.forward_mode.is_extend()
            and reference_lens_cpu is not None
            and forward_batch.seq_lens_cpu is not None
        ):
            self.forward_metadata.reference_extend_sdpa = any(
                seq_len > prompt_len
                for seq_len, prompt_len in zip(
                    forward_batch.seq_lens_cpu.tolist(),
                    reference_lens_cpu,
                )
            )

    def _create_forward_metadata(self) -> ForwardMetadata:
        """Create the metadata object for one forward pass."""
        return ForwardMetadata()

    def _prepare_flash_attn_metadata(
        self,
        metadata: ForwardMetadata,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        spec_info: Optional[SpecInput] = None,
        extend_seq_lens: Optional[torch.Tensor] = None,
    ):
        """Prepare FlashAttention metadata on device and reuse graph-bound buffers."""
        bs = seq_lens.shape[0]
        if metadata.seq_lens is None:
            metadata.seq_lens = torch.empty_like(seq_lens, dtype=torch.int32)
        query_len = metadata.uniform_query_len
        if metadata.cu_seqlens_q is None:
            if self.use_quant_flash_attn:
                groups = self.fa_num_heads // self.modelslim_cache_layout.local_kv_heads
                metadata.fa_layout_q_descale = (
                    "N2TGD"
                    if query_len is not None and groups * query_len <= 80
                    else "TND"
                )
            if query_len is None:
                metadata.cu_seqlens_q = torch.zeros(
                    bs + 1, dtype=torch.int32, device=self.device
                )
            else:
                metadata.cu_seqlens_q = torch.arange(
                    0,
                    (bs + 1) * query_len,
                    query_len,
                    dtype=torch.int32,
                    device=self.device,
                )
        if bs == 0:
            return
        offset = 0
        if forward_mode.is_target_verify():
            offset = query_len
        elif forward_mode.is_decode_or_idle() and spec_info is not None:
            offset = self.speculative_step_id + 1
        # Each step owns its lengths; never offset the shared runner inputs.
        torch.add(seq_lens, offset, out=metadata.seq_lens)
        if self.graph_mode and offset:
            metadata.seq_lens.masked_fill_(seq_lens == 0, 0)
        if query_len is None:
            torch.cumsum(
                extend_seq_lens[:bs],
                dim=0,
                dtype=torch.int32,
                out=metadata.cu_seqlens_q[1:],
            )
        schedule_args = dict(
            cu_seqlens_q=metadata.cu_seqlens_q,
            seqused_kv=metadata.seq_lens,
            max_seqlen_q=query_len or -1,
            mask_mode=0 if forward_mode.is_decode_or_idle() else 3,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_out="TND",
        )
        if self.use_quant_flash_attn:
            schedule = self.quant_flash_attn_metadata(
                self.fa_num_heads,
                self.modelslim_cache_layout.local_kv_heads,
                self.modelslim_cache_layout.key_head_dim,
                1,
                layout_q_descale=metadata.fa_layout_q_descale,
                **schedule_args,
            )
        else:
            schedule = self.flash_attn_metadata(
                self.flash_attn_num_heads,
                self.flash_attn_num_kv_heads,
                self.flash_attn_head_dim,
                win_left=-1,
                win_right=-1,
                **schedule_args,
            )
        if metadata.fa_metadata is None:
            metadata.fa_metadata = torch.empty_like(schedule)
        metadata.fa_metadata.copy_(schedule)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        if self.use_fused_sparse_kv:
            self.sparse_kv_manager.budget.validate_batch_size(max_bs, "graph")
        total_context_len = self.max_kv_len + self.page_size - 1
        if self.speculative_num_draft_tokens is not None:
            total_context_len += self.speculative_num_draft_tokens
        graph_num_pages = total_context_len // self.page_size
        if self.dense_mla_dcp_target:
            max_kv_len = self.max_kv_len
            if self.speculative_num_draft_tokens is not None:
                max_kv_len += self.speculative_num_draft_tokens
            dcp_cycle_size = self.page_size * self.dcp_size
            graph_num_pages = (max_kv_len + dcp_cycle_size - 1) // dcp_cycle_size
        self.graph_metadata = {
            "block_tables": torch.empty(
                (max_bs, graph_num_pages),
                dtype=torch.int32,
                device=self.device,
            ),
        }
        if self.dense_mla_dcp_target and self.speculative_num_draft_tokens is not None:
            self.graph_metadata["dcp_mtp_attn_mask"] = torch.ones(
                (
                    max_bs,
                    self.speculative_num_draft_tokens,
                    graph_num_pages * self.page_size,
                ),
                dtype=torch.bool,
                device=self.device,
            )
        # DCP decode needs its own block_table (different stride: dcp_page_size).
        if self.dsa_dcp_target:
            dcp_page_size = self.page_size * self.dcp_size
            max_dcp_seq_pages = (total_context_len + dcp_page_size - 1) // dcp_page_size
            # The captured DSA indexer cache-write operation reads from this fixed
            # buffer. Replay refreshes its allocator-global slot ids before execution.
            self.graph_metadata["dcp_origin_out_cache_loc"] = torch.zeros(
                max_num_tokens,
                dtype=torch.int64,
                device=self.device,
            )
            if self.speculative_num_draft_tokens is not None:
                self.graph_metadata["dcp_spec_block_tables"] = torch.zeros(
                    (
                        max_bs * self.speculative_num_draft_tokens,
                        max_dcp_seq_pages,
                    ),
                    dtype=torch.int32,
                    device=self.device,
                )
                self.graph_metadata["dcp_spec_seq_lens"] = torch.zeros(
                    max_bs * self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                )
            else:
                self.graph_metadata["dcp_block_tables"] = torch.zeros(
                    (max_bs, max_dcp_seq_pages),
                    dtype=torch.int32,
                    device=self.device,
                )
                self.graph_metadata["dcp_seq_lens"] = torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                )
        if self.is_hybrid_swa:
            self.graph_metadata["block_tables_swa"] = torch.empty(
                (max_bs, total_context_len // self.page_size),
                dtype=torch.int32,
                device=self.device,
            )
        if self.is_hybrid_swa or getattr(self, "prefill_aware_swa", False):
            # SWA mask: True = masked out (don't attend), False = attend.
            # Pre-allocated at max size, sliced per batch size during capture,
            # content updated via copy_() during replay.
            # The width is the page-table capacity FIA reads, for any page size.
            self.graph_metadata["swa_mask"] = torch.ones(
                (max_bs, 1, (total_context_len // self.page_size) * self.page_size),
                dtype=torch.bool,
                device=self.device,
            )
            # Pre-allocated index buffer for mask generation during replay,
            # avoids torch.arange allocation on every replay step.
            self.graph_metadata["swa_indices"] = torch.arange(
                (total_context_len // self.page_size) * self.page_size,
                device=self.device,
                dtype=torch.int32,
            )
        if self.use_sliding_window_kv_pool:
            # refilled in place at replay; the captured graph reads this storage
            self.cuda_graph_swa_out_cache_loc = torch.zeros(
                max_num_tokens,
                dtype=torch.int64,
                device=self.device,
            )
        # V4-specific extra graph buffers. Default no-op on the base class;
        # DeepseekV4AscendAttnBackend overrides.
        self._init_dsv4_graph_buffers(max_bs=max_bs, max_num_tokens=max_num_tokens)

    def _init_dsv4_graph_buffers(self, *, max_bs: int, max_num_tokens: int) -> None:
        """Hook for V4-Flash to preallocate dsv4-specific graph buffers.

        Default no-op. Overridden by DeepseekV4AscendAttnBackend.
        """
        pass

    def _init_cuda_graph_metadata(
        self,
        bs: int,
        forward_mode: ForwardMode,
        seq_lens: torch.Tensor,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> ForwardMetadata:
        """Create and store the per-bs ForwardMetadata for CUDA graph capture."""
        metadata = self._create_forward_metadata()
        if self.enable_sparsity_driven_kv_offload and not self.use_fused_sparse_kv:
            from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_callback import (
                register_npu_host_callback_stream,
            )

            register_npu_host_callback_stream(
                torch.npu.current_stream(self.device), self.device
            )
        metadata.block_tables = self.graph_metadata["block_tables"][:bs, :]
        if get_parallel().dcp_enabled:
            if "dcp_origin_out_cache_loc" in self.graph_metadata:
                metadata.dcp_origin_out_cache_loc = self.graph_metadata[
                    "dcp_origin_out_cache_loc"
                ][: out_cache_loc.shape[0]]
            if not self.is_draft_worker and "dcp_block_tables" in self.graph_metadata:
                metadata.dcp_block_tables = self.graph_metadata["dcp_block_tables"][:bs]
                metadata.dcp_seq_lens = self.graph_metadata["dcp_seq_lens"][:bs]
        if (
            get_parallel().dcp_enabled
            and "dcp_spec_block_tables" in self.graph_metadata
            and forward_mode.is_target_verify()
        ):
            num_spec_rows = bs * self.speculative_num_draft_tokens
            metadata.dcp_spec_block_tables = self.graph_metadata[
                "dcp_spec_block_tables"
            ][:num_spec_rows]
            metadata.dcp_spec_seq_lens = self.graph_metadata["dcp_spec_seq_lens"][
                :num_spec_rows
            ]
        if self.is_hybrid_swa:
            metadata.block_tables_swa = self.graph_metadata["block_tables_swa"][:bs, :]
        if self.is_hybrid_swa or getattr(self, "prefill_aware_swa", False):
            metadata.swa_mask = self.graph_metadata["swa_mask"][:bs, :, :]
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            num_tokens = out_cache_loc.shape[0]
            metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[:num_tokens]
        if self.use_quant_flash_attn or self.use_flash_attn:
            # Fix the query width from capture, not the live replay token count.
            if forward_mode.is_draft_extend_v2():
                metadata.uniform_query_len = out_cache_loc.shape[0] // bs
            elif forward_mode.is_target_verify():
                metadata.uniform_query_len = self.speculative_num_draft_tokens
            else:
                metadata.uniform_query_len = 1
        if self.needs_cpu_seq_lens and not self.dense_mla_dcp_target:
            metadata.seq_lens_cpu_list = seq_lens.cpu().int().tolist()
        if (
            self.use_flash_mla
            or self.use_paged_mtp
            or self.use_quant_flash_attn
            or self.use_flash_attn
        ):
            # These backends update their KV lengths in place before replay.
            metadata.seq_lens = torch.empty_like(seq_lens, dtype=torch.int32)
        elif (
            forward_mode.is_target_verify()
            and self._is_dspark_target
            and not self.dense_mla_dcp_target
        ):
            # DSA DCP target workers need to update their KV lengths in place
            # before replay, so capture a mutable buffer.
            metadata.seq_lens = torch.empty_like(seq_lens)
        else:
            metadata.seq_lens = seq_lens
        if self.dense_mla_dcp_target and forward_mode.is_target_verify():
            metadata.dcp_mtp_attn_mask = self.graph_metadata["dcp_mtp_attn_mask"][:bs]
        # FIA's Host lengths are captured as lists so graph.update can rebind them.
        if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            metadata.actual_seq_lengths_q = torch.arange(
                self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens
                + bs * self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens,
                dtype=torch.int32,
                device=seq_lens.device,
            )
        else:
            metadata.actual_seq_lengths_q = torch.tensor(
                [1 + i for i in range(bs)],
                dtype=torch.int32,
                device=seq_lens.device,
            )
        if forward_mode.is_dllm_extend():
            extend_seq_lens_cpu_int = torch.tensor(
                [self.dllm_block_size for i in range(bs)],
                dtype=torch.int32,
                device=seq_lens.device,
            )
            metadata.seq_lens_list_cumsum = (
                torch.cumsum(extend_seq_lens_cpu_int, dim=0).int().tolist()
            )
        if (
            self.q_head_num_padding is not None
            and self.q_head_num_padding > self.tp_q_head_num
        ):
            dtype = self.model_dtype if self.model_dtype is not None else torch.bfloat16
            metadata.nope_padding = torch.empty(
                [
                    bs,
                    1,
                    self.q_head_num_padding - self.tp_q_head_num,
                    self.kv_lora_rank,
                ],
                dtype=self.nope_padding_dtype,
                device=seq_lens.device,
            )
            metadata.rope_padding = torch.empty(
                [
                    bs,
                    1,
                    self.q_head_num_padding - self.tp_q_head_num,
                    self.qk_rope_head_dim,
                ],
                dtype=dtype,
                device=seq_lens.device,
            )
        self.graph_metadata[bs] = metadata
        return metadata

    def _ring_block_table_valid(self, bs, ring_rows, pages):
        """Ring regions are fixed, so the table only changes with the batch."""
        if ring_rows is None:
            return False
        return self._ring_block_key.get(bs) == self._ring_block_signature(
            ring_rows, pages
        )

    def _ring_block_table_mark(self, bs, ring_rows, pages):
        if ring_rows is not None:
            self._ring_block_key[bs] = self._ring_block_signature(ring_rows, pages)

    def _ring_block_signature(self, ring_rows, pages):
        regions = ring_regions_of(self.token_to_kv_pool)
        bases = (
            tuple(regions.base_by_row.get(int(row), -1) for row in ring_rows)
            if regions is not None
            else ()
        )
        return (tuple(ring_rows), bases, pages)

    def _ring_needed_pages(self, ring_rows, seq_lens_cpu):
        """Per-row visible page count; a table row depends on it, not on the
        batch max. A slower row entering a new page must invalidate the table,
        or its newest entry keeps a slot gathered before that row wrote it."""
        if seq_lens_cpu is None:
            return ()
        lens = seq_lens_cpu.tolist()
        window = self.sliding_window_size
        page = self.page_size
        return tuple(
            (min(int(length), int(self.reference_lens[int(row)]) + window) + page - 1)
            // page
            for row, length in zip(ring_rows, lens)
        )

    def _ring_write_slots(self, rows_host, seq_lens_cpu, n):
        """Ring write slot per decode token; None falls back to the legacy path."""
        regions = ring_regions_of(self.token_to_kv_pool)
        if regions is None or seq_lens_cpu is None:
            return None
        lens = seq_lens_cpu.tolist()
        rows = min(n, len(rows_host), len(lens))
        if rows == 0:
            return None
        device = self.device
        bases, prompts, positions = [], [], []
        for i in range(rows):
            row = int(rows_host[i])
            length = int(lens[i])
            if length == 0:
                # Padded graph row: owns no region and keeps the sentinel slot.
                bases.append(0)
                prompts.append(0)
                positions.append(0)
                continue
            base = regions.base_by_row.get(row)
            if base is None:
                return None
            bases.append(base)
            prompts.append(int(self.reference_lens[row]))
            # Position of this step's token is the length before the increment.
            positions.append(length - 1)
        base_t = torch.tensor(bases, dtype=torch.int64, device=device)
        out = ring_write_slots(
            cache_loc=base_t
            + torch.tensor(positions, dtype=torch.int64, device=device),
            region_base=base_t,
            prompt_lens=torch.tensor(prompts, dtype=torch.int64, device=device),
            window=self.sliding_window_size,
        )
        if n > rows:
            out = torch.cat([out, out.new_zeros(n - rows)])
        return out

    def _apply_cuda_graph_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_loc: Optional[torch.Tensor] = None,
        origin_out_cache_loc: Optional[torch.Tensor] = None,
        max_seq_len_host: Optional[int] = None,
        num_padding: int = 0,
    ):
        """Shared capture+replay body for the cuda-graph init path.

        Public entry: :py:meth:`init_forward_metadata_out_graph`.
        """
        metadata = self.graph_metadata[bs]
        prefill_aware_swa = getattr(self, "prefill_aware_swa", False)
        ring_swa = getattr(self, "ring_swa", False)

        # One host round trip per step; the other ring decisions reuse it.
        ring_rows = None
        if ring_swa and forward_mode.is_decode_or_idle():
            ring_rows = req_pool_indices[:bs].cpu().tolist()
            self.ring_rows_host = ring_rows
            self._ring_rows_src = req_pool_indices.data_ptr()

        # refill the captured SWA write-target buffer in place from the live loc.
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            n = out_cache_loc.shape[0]
            swa_loc = None
            if ring_rows is not None:
                swa_loc = self._ring_write_slots(ring_rows, seq_lens_cpu, n)
            if swa_loc is None:
                swa_loc = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    out_cache_loc
                )
            if n < self.cuda_graph_swa_out_cache_loc.numel():
                self.cuda_graph_swa_out_cache_loc[n:].zero_()
            self.cuda_graph_swa_out_cache_loc[:n].copy_(swa_loc)
        attention_kv_lens_cpu = None
        if seq_lens_cpu is not None:
            # Compute the host-side KV lengths visible to this attention step. Target
            # verify adds the draft block except for DFlash, whose seq_lens_cpu already
            # includes it; speculative decode adds tokens through the current draft step.
            attention_kv_lens_cpu = seq_lens_cpu[:bs].int()
            if forward_mode.is_target_verify() and not _is_dflash_verify(spec_info):
                attention_kv_lens_cpu = (
                    attention_kv_lens_cpu + self.speculative_num_draft_tokens
                )
            elif forward_mode.is_decode_or_idle() and spec_info is not None:
                attention_kv_lens_cpu = (
                    attention_kv_lens_cpu + self.speculative_step_id + 1
                )
            max_len = attention_kv_lens_cpu.max().item()
            max_seq_pages = (max_len + self.page_size - 1) // self.page_size

            if self.is_hybrid_swa and self.full_to_swa_index_mapping is not None:
                full_page_locs = self.req_to_token[
                    req_pool_indices[:bs],
                    0 : max_len : self.page_size,
                ]
                swa_page_table = (
                    self.full_to_swa_index_mapping[full_page_locs] // self.page_size
                )

                metadata.block_tables_swa[:bs, :max_seq_pages].copy_(swa_page_table)
                metadata.block_tables_swa[:bs, max_seq_pages:].fill_(0)
                metadata.block_tables_swa[bs:, :].fill_(0)

                # Update SWA mask: True = masked out (don't attend), False = attend.
                # DFlash verify seq_lens is prefix-only, so use seq_lens_cpu
                # (= prefix + block_size) to keep draft KV inside the mask window.
                if (
                    forward_mode.is_target_verify()
                    and _is_dflash_verify(spec_info)
                    and seq_lens_cpu is not None
                ):
                    # seq_lens_cpu may be a CPU tensor; swa_indices is on-device.
                    seq_lens_int = seq_lens_cpu[:bs].int().to(self.device)
                else:
                    seq_lens_int = seq_lens[:bs].int()
                starts = torch.clamp(seq_lens_int - self.sliding_window_size, min=0)
                indices = self.graph_metadata["swa_indices"]
                start_exp = starts.unsqueeze(1)
                seq_exp = seq_lens_int.unsqueeze(1)
                mask = (indices.unsqueeze(0) < start_exp) | (
                    indices.unsqueeze(0) >= seq_exp
                )
                metadata.swa_mask[:bs, 0, :].copy_(mask)
                metadata.swa_mask[bs:, :, :].fill_(True)

            ring_key = (
                self._ring_needed_pages(ring_rows, seq_lens_cpu)
                if ring_rows is not None
                else ()
            ) or max_seq_pages
            if not self.dense_mla_dcp_target and not self._ring_block_table_valid(
                bs, ring_rows, ring_key
            ):
                metadata.block_tables[:bs, :max_seq_pages].copy_(
                    self.req_to_token[
                        req_pool_indices[:bs], 0 : max_len : self.page_size
                    ]
                    // self.page_size
                )
                metadata.block_tables[:bs, max_seq_pages:].fill_(0)
                self._ring_block_table_mark(bs, ring_rows, ring_key)
        elif max_seq_len_host is not None and not self.dense_mla_dcp_target:
            # Mirrorless replay (e.g. DSA models): the scheduler publishes the
            # host-side max of the page-aligned allocated seq lens (>= committed
            # + alloc reserve, so it upper-bounds every readable length). Apply
            # the same speculative offsets as the mirror branch above.
            if forward_mode.is_target_verify() and not _is_dflash_verify(spec_info):
                max_len = max_seq_len_host + self.speculative_num_draft_tokens
            elif forward_mode.is_decode_or_idle() and spec_info is not None:
                max_len = max_seq_len_host + self.speculative_step_id + 1
            else:
                # draft-extend (and any other spec mode) sees base + draft block
                max_len = max_seq_len_host + self.speculative_num_draft_tokens
            # The hint is already an allocated length, so the offsets can push
            # max_len past the row; the slice below is cut at the row width, so
            # clamp max_len to it or the copy shapes diverge.
            max_len = min(max_len, self.max_kv_len)
            max_seq_pages = (max_len + self.page_size - 1) // self.page_size
            metadata.block_tables[:bs, :max_seq_pages].copy_(
                self.req_to_token[req_pool_indices[:bs], 0 : max_len : self.page_size]
                // self.page_size
            )
            metadata.block_tables[:bs, max_seq_pages:].fill_(0)
        elif not self.dense_mla_dcp_target:
            total_pages = min(
                metadata.block_tables.shape[1],
                self.max_num_pages,
            )
            if not self._ring_block_table_valid(bs, ring_rows, total_pages):
                metadata.block_tables[:bs, :total_pages].copy_(
                    self.req_to_token[
                        req_pool_indices[:bs],
                        0 : total_pages * self.page_size : self.page_size,
                    ]
                    // self.page_size
                )
                metadata.block_tables[:bs, total_pages:].fill_(0)
                self._ring_block_table_mark(bs, ring_rows, total_pages)

        if prefill_aware_swa and not ring_swa:
            references = self.reference_lens[req_pool_indices[:bs].cpu().long()].to(
                self.device
            )
            mask = reference_swa_decode_mask(
                seq_lens[:bs].int(),
                references,
                self.graph_metadata["swa_indices"],
                self.sliding_window_size,
            )
            metadata.swa_mask[:bs].copy_(mask)

        if self.dense_mla_dcp_target:
            assert seq_lens_cpu is not None, "MLA DCP requires seq_lens_cpu"
            # Replay uses the same local Host bounds as its page table.
            local_host_kv_lens_cpu, block_tables = self._get_kv_lens_and_block_tables(
                attention_kv_lens_cpu,
                req_pool_indices[:bs],
            )
            metadata.seq_lens_cpu_list = local_host_kv_lens_cpu.tolist()
            num_pages = block_tables.shape[1]
            metadata.block_tables[:bs, :num_pages].copy_(block_tables)
            metadata.block_tables[:bs, num_pages:].fill_(0)

        if self.dsa_dcp_target:
            if "dcp_origin_out_cache_loc" in self.graph_metadata:
                buffer = self.graph_metadata["dcp_origin_out_cache_loc"]
                if origin_out_cache_loc is None:
                    buffer.zero_()
                else:
                    num_tokens = origin_out_cache_loc.shape[0]
                    assert num_tokens <= buffer.shape[0], (
                        "NPU DSA+DCP origin_out_cache_loc exceeds its graph buffer: "
                        f"{num_tokens} > {buffer.shape[0]}"
                    )
                    buffer[:num_tokens].copy_(origin_out_cache_loc)
                    buffer[num_tokens:].zero_()
            # DCP decode/speculative paths use rank-local KV lengths and a block
            # table whose stride is page_size * dcp_world_size. Draft attention
            # uses the ordinary full-KV metadata above instead.
            if forward_mode.is_target_verify():
                lens, dcp_spec_block_tables = self._get_kv_lens_and_block_tables(
                    kv_lens_cpu=attention_kv_lens_cpu,
                    req_pool_indices=req_pool_indices[:bs],
                    verify_prefix=seq_lens[:bs],
                )
                if num_padding:
                    lens.view(bs, -1)[-num_padding:].zero_()
                metadata.dcp_spec_seq_lens.copy_(lens)
                dcp_pages = dcp_spec_block_tables.shape[1]
                metadata.dcp_spec_block_tables[:, :dcp_pages].copy_(
                    dcp_spec_block_tables
                )
                metadata.dcp_spec_block_tables[:, dcp_pages:].fill_(0)
            else:
                (
                    metadata.dcp_seq_lens_cpu_int,
                    dcp_block_tables,
                ) = self._get_kv_lens_and_block_tables(
                    kv_lens_cpu=attention_kv_lens_cpu,
                    req_pool_indices=req_pool_indices[:bs],
                )
                metadata.dcp_seq_lens.copy_(
                    metadata.dcp_seq_lens_cpu_int.to(
                        device=metadata.dcp_seq_lens.device
                    )
                )
                dcp_pages = dcp_block_tables.shape[1]
                metadata.dcp_block_tables[:bs, :dcp_pages].copy_(dcp_block_tables)
                metadata.dcp_block_tables[:bs, dcp_pages:].fill_(0)
        metadata.block_tables[bs:, :].fill_(0)

        if (
            self.use_flash_mla
            or self.use_paged_mtp
            or self.use_quant_flash_attn
            or self.use_flash_attn
        ):
            self.graph_mode = True
            if self.use_quant_flash_attn or self.use_flash_attn:
                self._prepare_flash_attn_metadata(
                    metadata, seq_lens[:bs], forward_mode, spec_info=spec_info
                )
            elif self.use_flash_mla:
                self._prepare_flash_mla_metadata(metadata, seq_lens[:bs])
            else:
                self._prepare_paged_mtp_metadata(metadata, seq_lens[:bs])
            self.forward_metadata = metadata
            return

        # Device-derived KV lengths drive query visibility independently of the
        # Host table bound, which can lead the device tensor under overlap.
        device_kv_lens = seq_lens
        if forward_mode.is_target_verify():
            device_kv_lens = seq_lens + self.speculative_num_draft_tokens
        elif forward_mode.is_decode_or_idle() and spec_info is not None:
            device_kv_lens = seq_lens + self.speculative_step_offset_npu

        if ring_rows is not None:
            # Ring visibility stops at prompt + window; ring slots past it are older.
            caps = torch.tensor(
                [
                    int(self.reference_lens[int(row)]) + self.sliding_window_size
                    for row in ring_rows
                ],
                dtype=torch.int32,
                device=self.device,
            )
            capped = torch.minimum(device_kv_lens[:bs], caps)
            device_kv_lens = (
                capped
                if device_kv_lens.shape[0] == bs
                else torch.cat([capped, device_kv_lens[bs:]])
            )

        if self.dense_mla_dcp_target:
            if forward_mode.is_target_verify():
                query_len = self.speculative_num_draft_tokens
                local_query_lens = get_dcp_chain_spec_lens(
                    device_kv_lens[:bs],
                    query_len,
                    self.dcp_size,
                    self.dcp_rank,
                )
                active_mask_width = max(1, num_pages) * self.page_size
                dcp_mask = build_mla_dcp_mtp_mask(
                    local_query_lens,
                    query_len,
                    active_mask_width,
                )
                metadata.dcp_mtp_attn_mask[:, :, :active_mask_width].copy_(dcp_mask)
                metadata.dcp_mtp_attn_mask[:, :, active_mask_width:].fill_(True)
        elif forward_mode.is_target_verify():
            # For DFlash, seq_lens_cpu (= prefix + block_size) is the true KV
            # length; refresh the graph-bound list from that CPU tensor.
            # Other spec algorithms keep the capture-time list (graph_runner
            # recomputes it): gathering seq_lens[:bs] here would force a D2H
            # sync for models (e.g. DSA+MTP) whose replay path is otherwise
            # sync-free.
            if _is_dflash_verify(spec_info):
                if seq_lens_cpu is not None:
                    kv_lens = seq_lens_cpu[:bs]
                else:
                    kv_lens = device_kv_lens[:bs]
                metadata.seq_lens_cpu_list = kv_lens.cpu().int().tolist()
        if _is_ngram_verify(spec_info):
            from sgl_kernel_npu.operators.attention import (
                build_ngram_attention_mask,
            )

            d = int(spec_info.draft_token_num)
            kv_len = metadata.block_tables.shape[1] * self.page_size
            if metadata.ngram_attn_mask is None:
                # Allocate once per graph bucket; replay updates this storage.
                metadata.ngram_attn_mask = torch.empty(
                    (bs, 1, d, kv_len), dtype=torch.bool, device=self.device
                )
            # A live batch can have fewer requests than its captured bucket.
            # Block every key for padding rows and expand only the live trees.
            mask_bs = min(bs, spec_info.custom_mask.numel() // (d * d))
            if mask_bs < bs:
                metadata.ngram_attn_mask[mask_bs:].fill_(True)
            if mask_bs:
                build_ngram_attention_mask(
                    spec_info.custom_mask[: mask_bs * d * d],
                    seq_lens[:mask_bs],
                    d,
                    kv_len,
                    out=metadata.ngram_attn_mask[:mask_bs],
                )
            metadata.seq_lens_cpu_list = attention_kv_lens_cpu.tolist()

        # The graph-bound seq_lens may alias the prefix used by the NGRAM mask.
        if not self.dense_mla_dcp_target:
            metadata.seq_lens[:bs].copy_(device_kv_lens[:bs])

        self.forward_metadata = metadata

        self.graph_mode = True

    def _forward_sparse_dcp_gathered(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        topk_indices: Optional[torch.Tensor],
        layer: RadixAttention,
        actual_seq_qlen: torch.Tensor,
        forward_batch: ForwardBatch,
        dcp_metadata: NPUDecodeContextParallelMetadata,
        dsa_token_shard_plan: Optional[DsaTokenShardPlan],
    ) -> torch.Tensor:
        """DCP extend over the context the model gathered, one contiguous run
        per request: TND keys, cumulative lengths, no block table.

        Relative indices, cumulative lengths. Three of the four conventions
        return plausible garbage: re-probe before changing.
        """
        if self.kv_cache_dtype not in (torch.bfloat16, torch.float16):
            raise NotImplementedError(
                f"KV cache dtype {self.kv_cache_dtype} with decode context "
                "parallelism is not supported: the gathered extend path is "
                "bf16/fp16 only."
            )
        key_nope, key_rope = dcp_metadata.extend_kv
        if topk_indices is not None:
            topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])
        seq_lengths_kv = dcp_metadata.dcp_kv_indptr[1:]
        sparse_mode = 3
        # Token sharding slices only the query and its top-k; the gathered KV
        # stays full-width, so a packed read still owns the KV length and causal
        # mode. In particular, plan.rows includes any rank-padding rows that the
        # position-ordered dcp_kv_indptr does not.
        gather_plan = dcp_metadata.extend_gather_plan
        if isinstance(gather_plan, DcpPackedReadPlan):
            # C1: the buffer is the all-gather's own rank-major output, so a
            # row's index no longer says anything about its position -- and
            # both conventions below are about position. The top-k was remapped
            # to rows by the model, the whole buffer is one request, and the
            # operator's causal crop has to go: sparse_mode 3 aligns query i to
            # key K - Q + i, which is meaningless once the keys are permuted.
            # Causality is not lost, it moves upstream to the indexer.
            seq_lengths_kv = dcp_packed_kv_lens(
                forward_batch, gather_plan, q_nope.device
            )
            sparse_mode = 0
        elif dsa_token_shard_plan is not None:
            if dcp_metadata.extend_crop_free:
                # Full per-request KV lengths, no crop: no request's start moves.
                sparse_mode = 0
            else:
                # Lengths double as request boundaries: shortening is safe only
                # for a single request, and the plan refuses more.
                seq_lengths_kv = dsa_token_shard_cumulative_key_lens(
                    forward_batch, dsa_token_shard_plan, q_nope.device
                )
        attn_out, _, _ = torch_npu.npu_sparse_flash_attention(
            query=q_nope,
            key=key_nope,
            value=key_nope,
            query_rope=q_pe,
            key_rope=key_rope,
            sparse_indices=_expand_dsa_sparse_indices(topk_indices),
            scale_value=layer.scaling,
            actual_seq_lengths_query=actual_seq_qlen.to(
                device=q_nope.device, dtype=torch.int32
            ),
            actual_seq_lengths_kv=seq_lengths_kv.to(
                device=q_nope.device, dtype=torch.int32
            ),
            sparse_block_size=1,
            layout_query="TND",
            # layout_kv must equal layout_query unless it is PA_BSND. The block
            # table is omitted, not passed as None: to a tiling function the two
            # are not always the same thing.
            layout_kv="TND",
            sparse_mode=sparse_mode,
            attention_mode=2,
            return_softmax_lse=False,
        )
        return attn_out

    def _prepare_paged_mtp_metadata(
        self,
        metadata: ForwardMetadata,
        prefix_lens: torch.Tensor,
    ):
        width = self.speculative_num_draft_tokens
        # Preserve input prefixes and captured buffer addresses.
        metadata.seq_lens.copy_(torch.where(prefix_lens > 0, prefix_lens + width, 0))
        if metadata.cu_seqlens_q is None:
            metadata.cu_seqlens_q = torch.arange(
                0,
                (prefix_lens.numel() + 1) * width,
                width,
                dtype=torch.int32,
                device=prefix_lens.device,
            )

    def _forward_paged_flash_attn(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        *,
        attn_mask: Optional[torch.Tensor],
        mask_mode: int,
        num_query_tokens: Optional[int] = None,
        pad_to_num_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        metadata = self.forward_metadata
        query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        if num_query_tokens is not None:
            query = query[:num_query_tokens]

        if pad_to_num_tokens is not None and query.shape[0] == 0:
            attn_output = query.new_empty(
                (0, layer.tp_q_head_num, layer.v_head_dim), dtype=torch.bfloat16
            )
        else:
            key = k_cache.view(
                -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
            )
            value = v_cache.view(
                -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
            )
            attn_args = dict(
                block_table=metadata.block_tables,
                cu_seqlens_q=metadata.cu_seqlens_q,
                seqused_kv=metadata.seq_lens,
                metadata=metadata.fa_metadata,
                attn_mask=attn_mask,
                mask_mode=mask_mode,
                softmax_scale=layer.scaling,
                max_seqlen_q=metadata.uniform_query_len or -1,
                layout_q="TND",
                layout_kv="PA_BBND",
                layout_out="TND",
            )
            if self.use_quant_flash_attn:
                query, q_scale = layer.scheme.prepare_query(
                    query, metadata.fa_layout_q_descale
                )
                k_scale, v_scale = self.token_to_kv_pool.get_kv_scale_buffer(
                    layer.layer_id
                )
                attn_output, _ = self.quant_flash_attn(
                    query,
                    key,
                    value,
                    q_scale.view(torch.float8_e8m0fnu),
                    k_scale.view(torch.float8_e8m0fnu),
                    v_scale.view(torch.float8_e8m0fnu),
                    1,
                    p_scale=layer.scheme.p_scale,
                    layout_q_descale=metadata.fa_layout_q_descale,
                    **attn_args,
                )
            else:
                attn_output, _ = self.flash_attn(query, key, value, **attn_args)

        attn_output = attn_output.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        if pad_to_num_tokens is not None and attn_output.shape[0] != pad_to_num_tokens:
            attn_output = torch.cat(
                [
                    attn_output,
                    attn_output.new_zeros(
                        pad_to_num_tokens - attn_output.shape[0], *attn_output.shape[1:]
                    ),
                ],
                dim=0,
            )
        return attn_output

    def _forward_paged_mtp(self, q, layer, forward_batch):
        query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        padded_tokens = query.shape[0]
        if not self.graph_mode:
            query = query[: forward_batch.global_num_token_non_padded_cpu]
        width = self.speculative_num_draft_tokens
        bs = query.shape[0] // width
        output = self.paged_mtp_attention_decode(
            query=query,
            k_cache=self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
            ),
            v_cache=self.token_to_kv_pool.get_value_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
            ),
            seq_lens=self.forward_metadata.seq_lens[:bs],
            cu_q_lens=self.forward_metadata.cu_seqlens_q[: bs + 1],
            block_tables=self.forward_metadata.block_tables[:bs],
            page_size=self.page_size,
            num_q_heads=layer.tp_q_head_num,
            num_kv_heads=layer.tp_k_head_num,
            head_dim=layer.qk_head_dim,
            gamma=width,
            softmax_scale=layer.scaling,
            max_kv_len=self.max_kv_len + width,
            causal=layer.attn_type != AttentionType.ENCODER_ONLY,
        ).view(-1, layer.tp_q_head_num * layer.v_head_dim)
        if output.shape[0] < padded_tokens:
            output = torch.cat(
                (
                    output,
                    output.new_zeros(padded_tokens - output.shape[0], output.shape[1]),
                )
            )
        return output

    def _prepare_flash_mla_metadata(
        self,
        metadata: ForwardMetadata,
        seq_lens: torch.Tensor,
    ):
        query_len = self.speculative_num_draft_tokens
        if metadata.seqused_q is None:
            metadata.seqused_q = torch.empty_like(seq_lens, dtype=torch.int32)
        active = seq_lens > 0
        # Preserve input prefixes and captured buffer addresses.
        metadata.seq_lens.copy_(torch.where(active, seq_lens + query_len, 0))
        metadata.seqused_q.copy_(active.to(torch.int32) * query_len)
        if seq_lens.numel() == 0:
            metadata.flash_mla_metadata = torch.empty_like(seq_lens, dtype=torch.int32)
            return
        bs = seq_lens.shape[0]
        if metadata.cu_seqlens_q is None:
            metadata.cu_seqlens_q = torch.arange(
                0,
                (bs + 1) * query_len,
                query_len,
                dtype=torch.int32,
                device=seq_lens.device,
            )
        schedule = self.flash_mla_metadata(
            cache_seqlens=metadata.seq_lens,
            num_heads_q=self.tp_q_head_num,
            num_heads_kv=1,
            cu_seqlens_q=metadata.cu_seqlens_q,
            seqused_q=metadata.seqused_q,
            max_seqlen_q=-1,
            max_seqlen_kv=-1,
            head_dim_qk=self.kv_lora_rank + self.qk_rope_head_dim,
            head_dim_v=self.kv_lora_rank,
            mask_mode=3,
            layout_q="TND",
        )
        if metadata.flash_mla_metadata is None:
            metadata.flash_mla_metadata = torch.empty_like(schedule)
        metadata.flash_mla_metadata.copy_(schedule)

    def _forward_flash_mla(self, q, q_rope, layer):
        metadata = self.forward_metadata
        batch_size = metadata.seq_lens.shape[0]
        query_len = self.speculative_num_draft_tokens
        num_tokens = batch_size * query_len
        q_nope = q.view(-1, layer.tp_q_head_num, self.kv_lora_rank)
        if batch_size == 0:
            return q.new_zeros(
                (q_nope.shape[0], layer.tp_q_head_num * layer.v_head_dim)
            )
        query = torch.cat(
            (
                q_nope[:num_tokens],
                q_rope.view(-1, layer.tp_q_head_num, self.qk_rope_head_dim)[
                    :num_tokens
                ],
            ),
            dim=-1,
        )
        output, _ = self.flash_mla(
            query,
            self.token_to_kv_pool.get_combined_kv_buffer(layer.layer_id),
            block_table=metadata.block_tables,
            cache_seqlens=metadata.seq_lens,
            cu_seqlens_q=metadata.cu_seqlens_q,
            seqused_q=metadata.seqused_q,
            attn_mask=self.flash_mla_mask,
            metadata=metadata.flash_mla_metadata,
            head_dim_v=self.kv_lora_rank,
            softmax_scale=layer.scaling,
            mask_mode=3,
            max_seqlen_q=-1,
            max_seqlen_kv=-1,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_out="TND",
            return_softmax_lse=False,
        )
        output = output.view(batch_size, query_len, -1)
        # Mask every query row of padded requests.
        inactive = (metadata.seqused_q == 0)[:, None, None]
        output = output.masked_fill(inactive, 0).reshape(num_tokens, -1)
        if q_nope.shape[0] > num_tokens:
            output = torch.cat(
                (
                    output,
                    output.new_zeros(q_nope.shape[0] - num_tokens, output.shape[1]),
                )
            )
        return output

    def _pad_topk_indices(
        self, topk_indices: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        current_tokens = topk_indices.shape[0]
        if current_tokens == num_tokens:
            return topk_indices

        assert current_tokens <= num_tokens, (
            f"topk_indices rows ({current_tokens}) > num_tokens ({num_tokens}); "
            "this indicates a mismatch between indexer output and q layout."
        )

        pad_size = num_tokens - current_tokens
        padding = torch.full(
            (pad_size, topk_indices.shape[1]),
            -1,
            dtype=topk_indices.dtype,
            device=topk_indices.device,
        )
        return torch.cat([topk_indices, padding], dim=0)

    def get_cuda_graph_seq_len_fill_value(self):
        return 0

    def _generate_alibi_bias(
        self,
        seq_len: int,
        slopes: torch.Tensor,
        num_heads: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        position_point = (
            torch.arange(seq_len).view(1, 1, -1).expand(num_heads, -1, -1).to(device)
        )
        alibi = slopes.view(-1, 1, 1) * position_point
        alibi_bias = alibi.view(num_heads, 1, seq_len).to(device).to(dtype)
        return alibi_bias

    def generate_alibi_bias(
        self,
        q_seq_len: int,
        kv_seq_len: int,
        slopes: torch.Tensor,
        num_heads: int,
        device: torch.device,
        is_extend: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        MAX_LEN_ALB = 5000
        max_seq_len = max(kv_seq_len, q_seq_len, MAX_LEN_ALB)
        if getattr(self, "alibi_bias", None) is None:
            self.alibi_bias = self._generate_alibi_bias(
                max_seq_len, slopes, num_heads, device, dtype
            )

        if getattr(self, "super_mask", None) is None:
            super_mask = torch.ones(size=(1, max_seq_len, max_seq_len), dtype=dtype)
            super_mask = super_mask.float().fill_(float("-inf")).type_as(super_mask)
            super_mask = torch.triu(super_mask, 1).to(device)
            self.super_mask = super_mask
        if is_extend:
            return (
                self.alibi_bias[:, :q_seq_len, :kv_seq_len]
                + self.super_mask[:, :q_seq_len, :kv_seq_len]
            )
        else:
            return self.alibi_bias[:, :q_seq_len, :kv_seq_len]

    def attn_alibi(
        self,
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        query_lens,
        scale_value,
        num_heads,
        slopes,
        is_extend,
    ):
        curr = 0
        num_prompts = query_lens.shape[0]
        head_size = k_cache.shape[3]
        head_size_v = v_cache.shape[3]
        block_size = k_cache.shape[1]
        attn_output = []
        for i in range(num_prompts):
            seq_len = seq_lens[i].item()
            block_table = block_tables[i]

            j = torch.arange(seq_len, device=block_table.device)

            block_number = block_table[j // block_size]
            block_offset = j % block_size

            k = k_cache[block_number, block_offset]
            v = v_cache[block_number, block_offset]
            k = k.view(seq_len, num_heads, head_size)
            v = v.view(seq_len, num_heads, head_size_v)

            if is_extend:
                q_len = query_lens[i].item()
                query = q[curr : curr + q_len]
            else:
                q_len = 1
                query = q[curr : curr + 1]

            query = query.to(torch.float32)
            query = query * scale_value
            query = query.permute(1, 0, 2)
            k = k.permute(1, 2, 0)

            score = torch.bmm(query, k)
            score = score.to(torch.float32)
            if slopes is not None:
                alibi_bias = self.generate_alibi_bias(
                    q_seq_len=q_len,
                    kv_seq_len=seq_len,
                    slopes=slopes,
                    num_heads=num_heads,
                    device=q.device,
                    is_extend=is_extend,
                    dtype=query.dtype,
                )
                score = score + alibi_bias
            score = torch.max(score, torch.tensor(torch.finfo(score.dtype).min))
            p = torch.nn.functional.softmax(score, dim=-1)
            v = v.permute(1, 0, 2)
            out = torch.bmm(p, v)
            out = out.permute(1, 0, 2)
            out = out.reshape(-1, num_heads * head_size_v)
            attn_output.append(out)
            curr += q_len
        attn_output = torch.cat(attn_output, dim=0).to(q.dtype).to(q.device)
        attn_output = attn_output.view(-1, num_heads * head_size)
        return attn_output

    def prepare_dsa_cp_metadata(self, forward_batch: ForwardBatch) -> None:
        if getattr(forward_batch, "dsa_cp_metadata_prepared", False):
            return
        if not self.use_dsa:
            return
        if getattr(forward_batch, "attn_cp_metadata", None) is None:
            return
        if not forward_batch.forward_mode.is_context_parallel_extend():
            return

        strategy = get_cp_strategy()
        if strategy is None or strategy.cp_size <= 1:
            return

        fm = self.forward_metadata
        global_positions = forward_batch.positions
        if global_positions is None:
            return

        device = global_positions.device
        num_tokens = int(global_positions.shape[0])
        local_idx = strategy.local_q_indices(num_tokens, forward_batch).to(
            device=device, dtype=torch.long
        )
        if local_idx.numel() > 0:
            shard_bound = int(
                getattr(forward_batch.attn_cp_metadata, "total_seq_lens", num_tokens)
            )
            local_idx = local_idx[local_idx < shard_bound]
        local_positions = global_positions.index_select(0, local_idx)

        from sglang.srt.layers.cp.padding import pad_local_rows

        local_positions = pad_local_rows(
            local_positions, forward_batch.attn_cp_metadata, dim=0
        )

        # Per-token request ids for the local rows: the Ascend paged-attention
        # operators consume per-token block-table rows under CP (same
        # convention as prepare_dsv4_cp_metadata).
        extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if extend_lens is None:
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_lens_cpu is not None:
                extend_lens = seq_lens_cpu.tolist()
            else:
                extend_lens = [num_tokens]
        extend_lens = [int(x) for x in extend_lens]
        real_num_tokens = min(sum(extend_lens), num_tokens)

        batch_ids_parts = []
        for batch_id, length in enumerate(extend_lens):
            if length <= 0:
                continue
            batch_ids_parts.append(
                torch.full((length,), batch_id, dtype=torch.long, device=device)
            )
        if batch_ids_parts:
            batch_ids = torch.cat(batch_ids_parts, dim=0)
        else:
            batch_ids = torch.empty(0, dtype=torch.long, device=device)
        if batch_ids.shape[0] < num_tokens:
            batch_ids = torch.cat(
                [
                    batch_ids,
                    torch.zeros(
                        num_tokens - batch_ids.shape[0],
                        dtype=torch.long,
                        device=device,
                    ),
                ]
            )
        elif batch_ids.shape[0] > num_tokens:
            batch_ids = batch_ids[:num_tokens]

        local_batch_ids = batch_ids.index_select(0, local_idx)
        valid_rows = local_idx < real_num_tokens
        pad_rows = local_positions.shape[0] - local_batch_ids.shape[0]
        if pad_rows > 0:
            local_batch_ids = torch.cat(
                [local_batch_ids, local_batch_ids.new_zeros(pad_rows)]
            )
            valid_rows = torch.cat([valid_rows, valid_rows.new_zeros(pad_rows)])

        def _select_rows(table: Optional[torch.Tensor]):
            if table is None:
                return None
            if local_batch_ids.numel() == 0:
                return table.new_empty((0, *table.shape[1:]))
            return table.index_select(0, local_batch_ids)

        fm.block_tables = _select_rows(fm.block_tables)

        local_t = int(local_positions.shape[0])
        fm.actual_seq_lengths_q = torch.arange(
            1, local_t + 1, dtype=torch.int32, device=device
        )
        # KV length seen by each local token = its global position + 1 (causal
        # DSA); pad rows (position 0) stay at 1 so the sparse kernel sees a
        # valid length for every row.
        fm.actual_seq_lengths_kv = torch.where(
            valid_rows,
            local_positions.to(torch.int32) + 1,
            torch.ones_like(local_positions, dtype=torch.int32),
        ).clamp(min=1)

        forward_batch.dsa_cp_local_positions = local_positions
        # Keep forward_batch.positions aligned with the rank-local shard so any
        # downstream reader sees the local rows (parity with the model hook).
        forward_batch.positions = local_positions
        forward_batch.dsa_cp_metadata_prepared = True

    def do_cp_balance_attn(
        self,
        q_nope,
        k_nope,
        q_pe,
        k_pe,
        topk_indices,
        layer,
        actual_seq_qlen,
        actual_seq_lengths_kv,
    ):
        # V2: Q is already sharded to local by the strategy; single sparse-attn
        # call against the full (gathered) KV, no prev/next balance split.
        topk_indices = _expand_dsa_sparse_indices(topk_indices)
        if self.token_to_kv_pool.dsa_kv_cache_store_fp8:
            return self._forward_fp8_sparse(
                q_nope,
                q_pe,
                k_nope,
                topk_indices,
                layer,
                actual_seq_qlen,
                actual_seq_lengths_kv,
                block_table=self.forward_metadata.block_tables,
            )
        return self._forward_unquantized_sparse(
            q_nope=q_nope,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            topk_indices=topk_indices,
            scaling=layer.scaling,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
        )

    def _forward_unquantized_sparse(
        self,
        *,
        q_nope,
        q_pe,
        k_nope,
        k_pe,
        topk_indices,
        scaling,
        actual_seq_qlen,
        actual_seq_lengths_kv,
    ):
        # Before arch35, sparse attention requires a power-of-two head group.
        # Arch35 supports K3.1's 96 query heads without padding.
        num_q_heads = q_nope.shape[1]
        head_padding = (
            0 if is_npu_arch35() else next_power_of_2(num_q_heads) - num_q_heads
        )
        if head_padding:
            q_nope = torch.nn.functional.pad(q_nope, (0, 0, 0, head_padding))
            q_pe = torch.nn.functional.pad(q_pe, (0, 0, 0, head_padding))
        attn_out, _, _ = torch_npu.npu_sparse_flash_attention(
            query=q_nope,
            key=k_nope,
            value=k_nope,
            query_rope=q_pe,
            key_rope=k_pe,
            sparse_indices=topk_indices,
            scale_value=scaling,
            actual_seq_lengths_query=actual_seq_qlen.to(
                device=q_nope.device, dtype=torch.int32
            ),
            actual_seq_lengths_kv=actual_seq_lengths_kv.to(
                device=q_nope.device, dtype=torch.int32
            ),
            block_table=self.forward_metadata.block_tables,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
        return attn_out[:, :num_q_heads] if head_padding else attn_out

    @staticmethod
    def _forward_mxfp4_sparse(
        q, q_rope, cache, indices, table, q_ends, lengths, scaling
    ):
        """Gather only visible top-k rows, bounding scratch space during prefill."""
        tokens, _, rank = q.shape
        page = cache.shape[1]
        rows = cache.view(-1, cache.shape[-1])
        pos = torch.arange(tokens, device=q.device, dtype=torch.int32)
        ends = q_ends.to(q.device, torch.int32)
        batch = torch.searchsorted(ends, pos, right=True).clamp_max(ends.numel() - 1)
        prefix = lengths.to(q.device, torch.int32) - ends
        limit = prefix.index_select(0, batch) + pos + 1
        # Flatten the page lookup to avoid broadcast Index on AI CPU.
        page_table = table.flatten()
        offsets = batch.int() * table.shape[1]
        output = torch.empty_like(q)
        for start in range(0, tokens, 64):
            chunk = slice(start, start + 64)
            idx = indices[chunk].reshape(-1, indices.shape[-1])
            valid = (idx >= 0) & (idx < limit[chunk, None])
            idx = idx.masked_fill(~valid, 0)
            page_ids = offsets[chunk, None] + idx // page
            blocks = page_table.index_select(0, page_ids.flatten()).view_as(idx)
            slots = (blocks * page + idx % page).masked_fill(~valid, 0)
            records = rows.index_select(0, slots.flatten()).view(*slots.shape, -1)
            kv, rope = dequantize_mxfp4_kv_cache(records, rank)
            kv = kv.to(q.dtype)
            rope = rope.to(q_rope.dtype)
            kv.masked_fill_(~valid[..., None], 0)
            scores = torch.bmm(q[chunk], kv.transpose(1, 2)).float()
            scores += torch.bmm(q_rope[chunk], rope.transpose(1, 2)).float()
            scores.mul_(scaling).masked_fill_(
                ~valid[:, None], torch.finfo(scores.dtype).min
            )
            output[chunk] = torch.bmm(scores.softmax(-1).to(kv.dtype), kv)
        return output

    def _forward_fp8_sparse(
        self,
        q_nope,
        q_pe,
        packed_kv,
        topk_indices,
        layer,
        actual_seq_qlen,
        actual_seq_lengths_kv,
        *,
        block_table,
        tile_size=None,
    ):
        if self.kv_cache_is_mxfp4:
            return self._forward_mxfp4_sparse(
                q_nope,
                q_pe,
                packed_kv,
                topk_indices,
                block_table,
                actual_seq_qlen,
                actual_seq_lengths_kv,
                layer.scaling,
            )

        if self.qk_rope_head_dim == 0 and (
            packed_kv.dtype == torch.int8 or is_npu_arch35()
        ):
            from sgl_kernel_npu.operators.attention import (
                kv_quant_sparse_flash_attention,
            )

            # RoPE0 uses Q512 and packed KV528. The operator fills the
            # missing RoPE lanes without widening the physical KV cache.
            # DSA supplies indices that already encode causal visibility.
            if packed_kv.dtype != torch.int8:
                packed_kv = packed_kv.view(torch.uint8)
            output, _, _ = kv_quant_sparse_flash_attention(
                query=q_nope,
                query_rope=q_pe,
                packed_kv=packed_kv,
                sparse_indices=topk_indices,
                block_table=block_table,
                actual_seq_lengths_query=actual_seq_qlen.to(
                    device=q_nope.device, dtype=torch.int32
                ),
                actual_seq_lengths_kv=actual_seq_lengths_kv.to(
                    device=q_nope.device, dtype=torch.int32
                ),
                scale_value=layer.scaling,
                return_softmax_lse=False,
            )
            return output

        assert q_nope.dtype == q_pe.dtype == torch.bfloat16
        query = torch.cat((q_nope, q_pe), dim=-1).contiguous()
        if tile_size is None:
            tile_size = (
                getattr(self.token_to_kv_pool, "quant_block_size", None)
                or DSA_KV_QUANT_BLOCK_SIZE
            )
        return kv_quant_sparse_flash_attention_torch_npu(
            query=query,
            key=packed_kv,
            value=packed_kv,
            sparse_indices=topk_indices,
            scale_value=layer.scaling,
            key_quant_mode=2,
            value_quant_mode=2,
            key_dequant_scale=None,
            value_dequant_scale=None,
            actual_seq_lengths_query=actual_seq_qlen.to(
                device=q_nope.device, dtype=torch.int32
            ),
            actual_seq_lengths_kv=actual_seq_lengths_kv.to(
                device=q_nope.device, dtype=torch.int32
            ),
            block_table=block_table,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            quant_scale_repo_mode=1,
            tile_size=tile_size,
            rope_head_dim=self.qk_rope_head_dim,
        )

    def do_cp_attn_fia(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """CP-aware attention for standard (non-MLA) models using FIA on Ascend NPU.

        Uses npu_fused_infer_attention_score with paged KV cache (block_table).
        The KV cache must already contain the full gathered sequence
        (written by _cp_allgather_and_save_kv_npu before this call).

        Token slicing into the prev/next zigzag chunks, pad-row trimming and
        pad-row re-appending are owned by the CP-v2 strategy
        (``ZigzagCPStrategy.run_attention``); this backend only supplies the FIA
        computation closure. ``attention_backend`` is borrowed from
        ``CPAttentionBackendKind.FLASH_ATTENTION`` because FIA uses the same
        two-call (prev + next) dispatch convention.
        """

        def _fia_cp_attn(q_chunk, cu_seqlens_q_cp, cache_seqlens_cp, max_seqlen_q_cp):
            # The strategy passes cu_seqlens_q (with a leading 0) and plain KV
            # lengths as int32 tensors; FIA wants cumulative query lengths
            # (no leading 0) and KV lengths as Python lists.
            k_cache_paged = k_cache.view(
                -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
            )
            v_cache_paged = v_cache.view(
                -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
            )
            return fused_infer_attention_score(
                query=q_chunk.contiguous(),
                key=k_cache_paged,
                value=v_cache_paged,
                block_table=self.forward_metadata.block_tables,
                block_size=self.page_size,
                num_heads=layer.tp_q_head_num,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="TND",
                atten_mask=self.fia_mask,
                sparse_mode=3,
                next_tokens=0,
                scale=layer.scaling,
                actual_seq_lengths=cu_seqlens_q_cp[1:].tolist(),
                actual_seq_lengths_kv=cache_seqlens_cp.tolist(),
            )[0]

        cp_strategy = get_cp_strategy()
        assert cp_strategy is not None
        q_cp = q.contiguous().view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        attn_out = cp_strategy.run_attention(
            q_cp,
            forward_batch,
            self.device,
            _fia_cp_attn,
            attention_backend=CPAttentionBackendKind.FLASH_ATTENTION,
        )
        return attn_out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi_head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: torch.Tensor = None,
    ):

        is_prefill = (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
        )

        if save_kv_cache:
            k = k.view(-1, layer.tp_k_head_num, self.kv_lora_rank)
            k_rope = k_rope.reshape(
                k_rope.shape[0], layer.tp_k_head_num, self.qk_rope_head_dim
            )
            kv_view = (
                self.token_to_kv_pool.layer_router.wrapped_view()
                or self.token_to_kv_pool
            )
            if getattr(kv_view, "layer_shard_enabled", False):
                # The split pool caches the CP-gathered full-sequence copy on
                # non-owner ranks, skipping the get-time owner broadcast.
                # Only safe when this write covers the whole read range: a
                # cached prefix leaves earlier scratch rows stale, and those
                # reads must keep the owner broadcast.
                prefix_lens = forward_batch.extend_prefix_lens_cpu
                no_prefix = prefix_lens is not None and all(n == 0 for n in prefix_lens)
                use_cp = dsa_use_prefill_cp(forward_batch)
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    forward_batch.out_cache_loc,
                    k,
                    k_rope,
                    cp_gathered_full=(use_cp and no_prefix),
                    cp_gathered_chunk=(use_cp and not no_prefix),
                )
            else:
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, k_rope
                )
        q_nope, q_pe = q, q_rope
        k_nope, k_pe = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)

        if self.use_hif8:
            return self._forward_hif8_sparse(
                q_nope, k_nope, topk_indices, layer, forward_batch, is_prefill
            )

        # The BF16 MLA interface needs explicit zero RoPE tensors.
        if (
            self.qk_rope_head_dim == 0
            and not self.token_to_kv_pool.dsa_kv_cache_store_fp8
        ):
            if is_npu_arch35():
                k_pe = self._a5_zero_rope(k_nope, (*k_nope.shape[:-1], 64))
                q_pe = self._a5_zero_rope(q_nope, (q.shape[0], layer.tp_q_head_num, 64))
            else:
                k_pe = k_nope.new_zeros((*k_nope.shape[:-1], 64))
                q_pe = q_nope.new_zeros((q.shape[0], layer.tp_q_head_num, 64))

        # The token shard replaces the query lengths, built once per forward.
        dsa_token_shard_plan = get_dsa_token_shard_plan(forward_batch)
        dsa_token_shard_qlen = None
        if dsa_token_shard_plan is not None:
            dsa_token_shard_qlen = dsa_token_shard_cumulative_query_lens(
                forward_batch, dsa_token_shard_plan, q.device
            )

        if is_prefill:
            if dsa_token_shard_qlen is not None:
                actual_seq_qlen = dsa_token_shard_qlen
            elif self.forward_metadata.actual_seq_lengths_q is not None:
                actual_seq_qlen = self.forward_metadata.actual_seq_lengths_q
            else:
                actual_seq_qlen = torch.cumsum(forward_batch.extend_seq_lens, dim=0)
        else:
            if self.forward_metadata.actual_seq_lengths_q is None:
                if (
                    forward_batch.forward_mode.is_draft_extend_v2()
                    or forward_batch.forward_mode.is_target_verify()
                ):
                    actual_seq_qlen = (
                        torch.arange(
                            self.speculative_num_draft_tokens,
                            self.speculative_num_draft_tokens + q.shape[0],
                            self.speculative_num_draft_tokens,
                            dtype=torch.int32,
                        )
                        .to(q.device)
                        .to(torch.int32)
                    )
                else:
                    actual_seq_qlen = (
                        torch.arange(1, q.shape[0] + 1).to(q.device).to(torch.int32)
                    )
            else:
                actual_seq_qlen = self.forward_metadata.actual_seq_lengths_q

        if self.forward_metadata.actual_seq_lengths_kv is not None:
            actual_seq_lengths_kv = self.forward_metadata.actual_seq_lengths_kv
        elif self.forward_metadata.seq_lens_cpu_int is not None:
            actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_int
        else:
            actual_seq_lengths_kv = self.forward_metadata.seq_lens

        # The plan is refused under prefill CP, so this never meets its layout.
        if dsa_token_shard_plan is not None and is_prefill:
            actual_seq_lengths_kv = dsa_token_shard_key_lens(
                forward_batch, dsa_token_shard_plan, q.device
            )

        if (
            is_prefill
            and is_dsa_enable_prefill_cp()
            and forward_batch.attn_cp_metadata is not None
        ):
            attn_out = self.do_cp_balance_attn(
                q_nope,
                k_nope,
                q_pe,
                k_pe,
                topk_indices,
                layer,
                actual_seq_qlen,
                actual_seq_lengths_kv,
            )
            logical_rows = getattr(self.forward_metadata, "cp_query_num_tokens", None)
            if logical_rows is not None:
                # All-masked physical PCP rows can produce NaNs. They must
                # not reach the output projection or subsequent reductions.
                attn_out[logical_rows:].zero_()
        else:
            # extend_kv is set by the model only for a DCP extend that gathered the KV.
            dcp_metadata = forward_batch.attn_dcp_metadata
            if (
                isinstance(dcp_metadata, NPUDecodeContextParallelMetadata)
                and dcp_metadata.extend_kv is not None
            ):
                return self._forward_sparse_dcp_gathered(
                    q_nope,
                    q_pe,
                    topk_indices,
                    layer,
                    actual_seq_qlen,
                    forward_batch,
                    dcp_metadata,
                    dsa_token_shard_plan,
                )

            if topk_indices is not None:
                topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])
            topk_indices = _expand_dsa_sparse_indices(topk_indices)
            if self.dsa_dcp_target:
                if self.kv_cache_dtype not in (torch.bfloat16, torch.float16):
                    raise NotImplementedError(
                        f"KV cache dtype {self.kv_cache_dtype} with decode "
                        "context parallelism is not supported: the DCP sparse "
                        "attention path has no FP8 handling and is validated "
                        "only with bf16/fp16 KV."
                    )
                return forward_dcp_sparse_attention(
                    q_nope=q_nope,
                    q_rope=q_pe,
                    k_nope=k_nope,
                    k_rope=k_pe,
                    topk_indices=topk_indices,
                    actual_seq_lengths_query=actual_seq_qlen,
                    forward_metadata=self.forward_metadata,
                    forward_batch=forward_batch,
                    speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                    scaling=layer.scaling,
                    fp8_attention=self.dcp_fp8_sparse_attention,
                )
            # The pool decides the layout: k_nope is then the packed record.
            packed = self.token_to_kv_pool.dsa_kv_cache_store_fp8
            unpack_mxfp4 = (
                packed
                and is_prefill
                and self.kv_cache_is_mxfp4
                and self.qk_rope_head_dim > 0
                and k_nope.shape[0] * k_nope.shape[1]
                <= min(topk_indices.numel(), self.mxfp4_prefill_max_rows)
            )
            if unpack_mxfp4:
                k_nope, k_pe = dequantize_mxfp4_kv_cache(k_nope, q_nope.shape[-1])
                k_nope = k_nope.to(q_nope.dtype)
                k_pe = k_pe.to(q_pe.dtype).contiguous()
                packed = False
            if packed:
                attn_out = self._forward_fp8_sparse(
                    q_nope,
                    q_pe,
                    k_nope,
                    topk_indices,
                    layer,
                    actual_seq_qlen,
                    actual_seq_lengths_kv,
                    block_table=self.forward_metadata.block_tables,
                )
            else:
                attn_out = self._forward_unquantized_sparse(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    k_nope=k_nope,
                    k_pe=k_pe,
                    topk_indices=topk_indices,
                    scaling=layer.scaling,
                    actual_seq_qlen=actual_seq_qlen,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                )
                if unpack_mxfp4:
                    # Native SFA can return nonzero values for all-padding rows.
                    attn_out.masked_fill_(
                        topk_indices.amax(dim=-1, keepdim=True) < 0, 0
                    )

        return attn_out

    def _a5_zero_rope(self, reference, shape):
        # Cache the large pool-shaped dummy across graph captures/layers.
        if not hasattr(self, "_a5_zero_rope_cache"):
            self._a5_zero_rope_cache = {}
        key = (tuple(shape), reference.dtype, reference.device)
        if key not in self._a5_zero_rope_cache:
            self._a5_zero_rope_cache[key] = reference.new_zeros(shape)
        return self._a5_zero_rope_cache[key]

    def _load_mla_prefix_cache(
        self,
        layer: RadixAttention,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load a full MLA prefix, gathering rank-local DCP shards if needed."""
        k_buffer = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buffer = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        kv_cached = gather_mla_cache_tokens(
            k_buffer,
            self.forward_metadata.flatten_prefix_block_tables,
            self.forward_metadata.prefix_token_indices,
            is_nz=is_fia_nz(),
        )
        modelslim_kv_scheme = getattr(layer, "scheme", None)
        if modelslim_kv_scheme is not None:
            kv_cached = modelslim_kv_scheme.dequantize_cache(kv_cached)[0]
        k_rope_cached = gather_mla_cache_tokens(
            v_buffer,
            self.forward_metadata.flatten_prefix_block_tables,
            self.forward_metadata.prefix_token_indices,
            is_nz=is_fia_nz(),
        )
        if self.dcp_size > 1:
            gathered = all_gather_kv_cache_for_dcp(
                kv_cached,
                k_rope_cached,
                self.forward_metadata.prefix_lens,
            )
            return gathered.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        return kv_cached, k_rope_cached

    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi_head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        slopes: Optional[torch.Tensor] = None,
        q_descale: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if is_mla_preprocess_enabled() and self.use_mla:
            # DSA callers set save_kv_cache based on whether preprocessing was used.
            # Only override it for the existing non-sparse MLA path.
            if topk_indices is None:
                save_kv_cache = False
        if self.is_dllm_model:
            return self.forward_dllm(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
            )
        if topk_indices is not None:
            if self.enable_sparsity_driven_kv_offload:
                return self.sparse_kv_attention(
                    self,
                    q,
                    k,
                    v,
                    layer,
                    forward_batch,
                    save_kv_cache,
                    q_rope,
                    k_rope,
                    topk_indices,
                )
            return self.forward_sparse(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope,
                k_rope,
                topk_indices,
            )
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return self.forward_mtp(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
                sinks=sinks,
                q_descale=q_descale,
            )

        if not self.use_mla:
            # Detect CP mode for prefill (context parallel)
            is_cp_mode = (
                forward_batch.forward_mode.is_context_parallel_extend()
                and forward_batch.attn_cp_metadata is not None
                and self.attn_cp_size > 1
            )

            # In cross attention layer, when there is no vision input,the values of k and v is None
            if save_kv_cache and k is not None and v is not None:
                if is_cp_mode:
                    # All-gather K/V from all CP ranks and write full sequence to KV pool
                    _cp_allgather_and_save_kv_npu(
                        forward_batch,
                        layer,
                        k,
                        v,
                        self.attn_cp_size,
                        self.token_to_kv_pool,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    )
                else:
                    # support cross attention
                    cache_loc = (
                        forward_batch.out_cache_loc
                        if not layer.is_cross_attention
                        else forward_batch.encoder_out_cache_loc
                    )
                    window_locs = (
                        window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        )
                        if not layer.is_cross_attention
                        else None
                    )
                    self.token_to_kv_pool.set_kv_buffer(
                        layer, KVWriteLoc(cache_loc, window_locs=window_locs), k, v
                    )

            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)

            if self.use_quant_flash_attn or self.use_flash_attn:
                return self._forward_paged_flash_attn(
                    q,
                    k_cache,
                    v_cache,
                    layer,
                    attn_mask=self.mix_mask,
                    mask_mode=3,
                    num_query_tokens=forward_batch.global_num_token_non_padded_cpu,
                    pad_to_num_tokens=q.shape[0],
                )

            if (
                self.prefill_aware_swa
                and not self.ring_swa
                and self.forward_metadata.reference_extend_sdpa
            ):
                query = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                output = q.new_empty(
                    (q.shape[0], layer.tp_q_head_num, layer.v_head_dim)
                )
                self.native_attn.run_sdpa_forward_extend(
                    query,
                    output,
                    k_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    v_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens_cpu,
                    forward_batch.extend_prefix_lens,
                    forward_batch.extend_seq_lens,
                    scaling=layer.scaling,
                    enable_gqa=layer.tp_q_head_num != layer.tp_k_head_num,
                    sliding_window_size=self.sliding_window_size,
                    reference_lens=torch.tensor(forward_batch.reference_lens_cpu),
                    logit_cap=layer.logit_cap,
                    logit_capping_method=layer.logit_capping_method,
                )
                return output.view(-1, layer.tp_q_head_num * layer.v_head_dim)

            if sinks is not None or (self._is_swa_layer(layer) and self.use_fia):
                # Use SWA block tables if hybrid SWA is enabled for this layer
                if self._is_swa_layer(layer):
                    block_tables = self.forward_metadata.block_tables_swa
                else:
                    block_tables = self.forward_metadata.block_tables
                if self.use_fia:
                    if self._can_use_tnd(layer):
                        num_token_padding = q.shape[0]
                        if (
                            num_token_padding
                            > forward_batch.global_num_token_non_padded_cpu
                        ):
                            q, k, v = [
                                data[: forward_batch.global_num_token_non_padded_cpu]
                                for data in [q, k, v]
                            ]
                        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                        block_size = self.page_size
                        attn_out, _ = fused_infer_attention_score_v2(
                            query=q,
                            key=k_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_k_head_num * layer.qk_head_dim,
                            ),
                            value=v_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_v_head_num * layer.v_head_dim,
                            ),
                            pre_tokens=(
                                layer.sliding_window_size
                                if layer.sliding_window_size != -1
                                else FULL_ATTENTION_WINDOW
                            ),
                            next_tokens=(
                                0
                                if layer.sliding_window_size != -1
                                else FULL_ATTENTION_WINDOW
                            ),
                            atten_mask=self.fia_mask,
                            block_table=block_tables,
                            input_layout="TND",
                            block_size=block_size,
                            num_query_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            actual_seq_qlen=self.forward_metadata.seq_lens_list_cumsum,
                            actual_seq_kvlen=self.forward_metadata.seq_lens_cpu_int,
                            softmax_scale=layer.scaling,
                            sparse_mode=4 if layer.sliding_window_size != -1 else 3,
                            learnable_sink=sinks,
                        )
                        attn_out = attn_out.view(
                            -1, layer.tp_q_head_num * layer.v_head_dim
                        )
                        if (
                            num_token_padding
                            != forward_batch.global_num_token_non_padded_cpu
                        ):
                            attn_out = torch.cat(
                                [
                                    attn_out,
                                    attn_out.new_zeros(
                                        num_token_padding - attn_out.shape[0],
                                        *attn_out.shape[1:],
                                    ),
                                ],
                                dim=0,
                            )
                    else:
                        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

                        # FIA BSND with paged KV cache (reads prefix tokens from cache)
                        seq_lens_cpu = forward_batch.seq_lens.cpu().tolist()
                        attn_out = torch.empty(
                            (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                            device=q.device,
                            dtype=q.dtype,
                        )
                        q_len_offset = 0
                        for seq_idx, q_len in enumerate(
                            forward_batch.extend_seq_lens_cpu
                        ):
                            if q_len == 0:
                                continue
                            total_kv_len = seq_lens_cpu[seq_idx]
                            result, _ = fused_infer_attention_score_v2(
                                query=q[None, q_len_offset : q_len_offset + q_len],
                                key=k_cache.view(
                                    -1,
                                    self.page_size,
                                    layer.tp_k_head_num * layer.qk_head_dim,
                                ),
                                value=v_cache.view(
                                    -1,
                                    self.page_size,
                                    layer.tp_v_head_num * layer.v_head_dim,
                                ),
                                num_query_heads=layer.tp_q_head_num,
                                num_key_value_heads=layer.tp_k_head_num,
                                input_layout="BSND",
                                block_table=block_tables[seq_idx : seq_idx + 1],
                                block_size=self.page_size,
                                actual_seq_qlen=[q_len],
                                actual_seq_kvlen=[total_kv_len],
                                atten_mask=self.fia_mask.unsqueeze(0),
                                sparse_mode=4,
                                softmax_scale=layer.scaling,
                                pre_tokens=layer.sliding_window_size,
                                next_tokens=0,
                            )
                            attn_out[q_len_offset : q_len_offset + q_len] = result[0]
                            q_len_offset += q_len

                        attn_out = attn_out.view(
                            -1, layer.tp_q_head_num * layer.v_head_dim
                        )

                else:
                    attn_out = attention_sinks_prefill(
                        q,
                        k_cache,
                        v_cache,
                        sinks,
                        self.forward_metadata.extend_seq_lens,
                        block_tables,
                        self.forward_metadata.seq_lens,
                        layer.scaling,
                        layer.sliding_window_size,
                        layer.tp_q_head_num,
                        layer.tp_k_head_num,
                    )
                return attn_out

            if is_cp_mode:
                if self.use_fia:
                    attn_output = self.do_cp_attn_fia(
                        q, k_cache, v_cache, layer, forward_batch
                    )
                else:
                    raise NotImplementedError(
                        "CP attention for non-FIA path on Ascend is not yet implemented. "
                        "Set ASCEND_USE_FIA=1 to use FIA-based CP attention."
                    )
                return attn_output

            if self.use_fia:
                if self._can_use_tnd(layer):
                    """FIA supports multi-bs in the current version of CANN"""
                    q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                    num_token_padding = q.shape[0]
                    if (
                        num_token_padding
                        > forward_batch.global_num_token_non_padded_cpu
                    ):
                        q, k, v = [
                            data[: forward_batch.global_num_token_non_padded_cpu]
                            for data in [q, k, v]
                        ]
                    k_paged = k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
                    )
                    v_paged = v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
                    )
                    use_bsnd_prefill = (
                        self._can_use_fia_paged_bsnd(layer)
                        and num_token_padding
                        == forward_batch.global_num_token_non_padded_cpu
                        and self.forward_metadata.seq_lens_cpu_int is not None
                    )
                    if (
                        use_bsnd_prefill
                        and forward_batch.batch_size == 1
                        and len(self.forward_metadata.seq_lens_list_cumsum) == 1
                        and q.shape[0] > 0
                    ):
                        attn_output, _ = fused_infer_attention_score(
                            query=q.unsqueeze(0),
                            key=k_paged,
                            value=v_paged,
                            block_table=self.forward_metadata.block_tables,
                            block_size=self.page_size,
                            atten_mask=self.fia_mask,
                            input_layout="BSND",
                            actual_seq_lengths=[int(q.shape[0])],
                            actual_seq_lengths_kv=[
                                int(self.forward_metadata.seq_lens_cpu_int[0].item())
                            ],
                            num_key_value_heads=layer.tp_k_head_num,
                            num_heads=layer.tp_q_head_num,
                            scale=layer.scaling,
                            sparse_mode=3,
                            inner_precise=2,
                        )
                    elif (
                        use_bsnd_prefill
                        and 2 <= forward_batch.batch_size <= 16
                        and forward_batch.extend_seq_lens_cpu is not None
                        and len(forward_batch.extend_seq_lens_cpu)
                        == forward_batch.batch_size
                        and self.forward_metadata.seq_lens_cpu_int.numel()
                        >= forward_batch.batch_size
                        and sum(forward_batch.extend_seq_lens_cpu) == int(q.shape[0])
                        and int(q.shape[0]) >= 512 * forward_batch.batch_size
                    ):
                        kv_lens_cpu = self.forward_metadata.seq_lens_cpu_int.tolist()
                        attn_output = torch.empty(
                            (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                            device=q.device,
                            dtype=q.dtype,
                        )
                        q_off = 0
                        for seq_idx, q_len in enumerate(
                            forward_batch.extend_seq_lens_cpu
                        ):
                            q_len = int(q_len)
                            if q_len <= 0:
                                continue
                            res_i, _ = fused_infer_attention_score(
                                query=q[None, q_off : q_off + q_len],
                                key=k_paged,
                                value=v_paged,
                                block_table=self.forward_metadata.block_tables[
                                    seq_idx : seq_idx + 1
                                ],
                                block_size=self.page_size,
                                atten_mask=self.fia_mask,
                                input_layout="BSND",
                                actual_seq_lengths=[q_len],
                                actual_seq_lengths_kv=[int(kv_lens_cpu[seq_idx])],
                                num_key_value_heads=layer.tp_k_head_num,
                                num_heads=layer.tp_q_head_num,
                                scale=layer.scaling,
                                sparse_mode=3,
                                inner_precise=2,
                            )
                            attn_output[q_off : q_off + q_len] = res_i[0]
                            q_off += q_len
                    else:
                        attn_output, _ = fused_infer_attention_score(
                            query=q,
                            key=k_paged,
                            value=v_paged,
                            block_table=self.forward_metadata.block_tables,
                            block_size=self.page_size,
                            atten_mask=self.fia_mask,
                            input_layout="TND",
                            actual_seq_lengths=self.forward_metadata.seq_lens_list_cumsum,
                            actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_int,
                            num_key_value_heads=layer.tp_k_head_num,
                            num_heads=layer.tp_q_head_num,
                            scale=layer.scaling,
                            sparse_mode=3,
                        )
                    attn_output = attn_output.view(
                        -1, layer.tp_q_head_num * layer.v_head_dim
                    )

                    if (
                        num_token_padding
                        != forward_batch.global_num_token_non_padded_cpu
                    ):
                        attn_output = torch.cat(
                            [
                                attn_output,
                                attn_output.new_zeros(
                                    num_token_padding - attn_output.shape[0],
                                    *attn_output.shape[1:],
                                ),
                            ],
                            dim=0,
                        )
                else:
                    q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

                    # FIA BSND with paged KV cache (reads prefix tokens from cache)
                    seq_lens_cpu = forward_batch.seq_lens.cpu().tolist()
                    attn_output = torch.empty(
                        (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                        device=q.device,
                        dtype=q.dtype,
                    )
                    q_len_offset = 0
                    for seq_idx, q_len in enumerate(forward_batch.extend_seq_lens_cpu):
                        if q_len == 0:
                            continue
                        total_kv_len = seq_lens_cpu[seq_idx]
                        result, _ = fused_infer_attention_score_v2(
                            query=q[None, q_len_offset : q_len_offset + q_len],
                            key=k_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_k_head_num * layer.qk_head_dim,
                            ),
                            value=v_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_v_head_num * layer.v_head_dim,
                            ),
                            num_query_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            input_layout="BSND",
                            block_table=self.forward_metadata.block_tables[
                                seq_idx : seq_idx + 1
                            ],
                            block_size=self.page_size,
                            actual_seq_qlen=[q_len],
                            actual_seq_kvlen=[total_kv_len],
                            atten_mask=self.fia_mask.unsqueeze(0),
                            sparse_mode=3,
                            softmax_scale=layer.scaling,
                        )
                        attn_output[q_len_offset : q_len_offset + q_len] = result[0]
                        q_len_offset += q_len

                    attn_output = attn_output.view(
                        -1, layer.tp_q_head_num * layer.v_head_dim
                    )
            elif self.use_fa:
                from flash_attn_npu_3 import flash_attn_with_kvcache

                q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                k = k_cache.view(
                    -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                )
                v = v_cache.view(
                    -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                )
                extend_seq_lens = self.forward_metadata.extend_seq_lens_cpu_int.npu()
                cu_seqlens_q = torch.cat(
                    [
                        torch.zeros(1, dtype=torch.int32).npu(),
                        extend_seq_lens.cumsum(0).to(torch.int32),
                    ]
                )
                max_seqlen_q = extend_seq_lens.max().item()
                attn_output = flash_attn_with_kvcache(
                    q,
                    k,
                    v,
                    cache_seqlens=self.forward_metadata.seq_lens,
                    page_table=self.forward_metadata.block_tables,
                    cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_q=max_seqlen_q,
                    softmax_scale=layer.scaling,
                    causal=True,
                    window_size=[-1, -1],
                    softcap=0.0,
                    rotary_interleaved=False,
                    num_splits=0,
                    sm_margin=0,
                    return_softmax_lse=False,
                )
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
            else:
                causal = True
                if (
                    layer.is_cross_attention
                    or layer.attn_type == AttentionType.ENCODER_ONLY
                ):
                    causal = False
                # there are some accuracy issues in cross attention scene to use torch_npu._npu_flash_attention_qlens
                # forward_batch.encoder_lens is not None in cross attention scend, we add native attn to solve accuracy issues
                # Model skywork-reward-gemma2-2-27B also suffers from precision anomalies, thus the torch native backend becomes beneficial approach.
                if (
                    layer.qk_head_dim <= 128
                    and causal
                    and forward_batch.encoder_lens is None
                    and layer.logit_cap == 0
                    and not getattr(self, "use_native_sdpa", False)
                ):
                    if not self.use_alibi:
                        query = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)
                        attn_output = torch.empty(
                            (query.shape[0], layer.tp_q_head_num * layer.v_head_dim),
                            dtype=query.dtype,
                            device=query.device,
                        )
                        flash_attention_qlens(
                            query=query,
                            key_cache=k_cache,
                            value_cache=v_cache,
                            mask=self.mask,
                            block_table=self.forward_metadata.block_tables,
                            seq_len=self.forward_metadata.extend_seq_lens_cpu_int,
                            context_lens=self.forward_metadata.seq_lens_cpu_int,
                            scale_value=layer.scaling,
                            num_heads=layer.tp_q_head_num,
                            num_kv_heads=layer.tp_k_head_num,
                            out=attn_output,
                        )
                    else:
                        attn_output = self.attn_alibi(
                            q=q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim),
                            k_cache=k_cache,
                            v_cache=v_cache,
                            block_tables=self.forward_metadata.block_tables,
                            seq_lens=self.forward_metadata.seq_lens_cpu_int,
                            query_lens=self.forward_metadata.extend_seq_lens_cpu_int,
                            scale_value=layer.scaling,
                            num_heads=layer.tp_q_head_num,
                            slopes=slopes,
                            is_extend=True,
                        )
                else:
                    if layer.qk_head_dim != layer.v_head_dim:
                        attn_output = q.new_empty(
                            (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                        )
                    else:
                        attn_output = torch.empty_like(
                            q, memory_format=torch.contiguous_format
                        )

                    use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

                    q_ = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                    o_ = attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)

                    # add forward_batch.encoder_lens and is_cross_attention arguments for cross attention scene
                    attn_output = self.native_attn.run_sdpa_forward_extend(
                        q_,
                        o_,
                        k_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                        v_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                        self.req_to_token_pool.req_to_token,
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        forward_batch.extend_prefix_lens,
                        forward_batch.extend_seq_lens,
                        forward_batch.encoder_lens,
                        is_cross_attention=layer.is_cross_attention,
                        scaling=layer.scaling,
                        enable_gqa=use_gqa,
                        causal=causal,
                        sliding_window_size=layer.sliding_window_size,
                        full_to_swa_mapping=(
                            self.full_to_swa_index_mapping
                            if self._is_swa_layer(layer)
                            else None
                        ),
                        logit_cap=layer.logit_cap,
                        logit_capping_method=layer.logit_capping_method,
                    )
                    attn_output = attn_output.view(
                        -1, layer.tp_q_head_num * layer.v_head_dim
                    )
        elif sum(forward_batch.extend_prefix_lens_cpu) > 0:
            # This branch adds support for prefix cache for GLM-4.7-Flash.
            # When using the MLA architecture, if qk head dim equals v head dim and the head count is not a power of 2,
            # we use the FIA kernel for computation.
            if layer.qk_head_dim == layer.v_head_dim:
                q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

                kv_cached, k_rope_cached = self._load_mla_prefix_cache(layer)

                assert layer.kv_b_proj is not None
                kv = layer.kv_b_proj(kv_cached)[0].view(
                    -1, layer.tp_k_head_num, self.qk_nope_head_dim + layer.v_head_dim
                )
                k_nope, v_pre = kv.split(
                    [self.qk_nope_head_dim, layer.v_head_dim], dim=-1
                )

                k_rope = k_rope_cached.expand(-1, layer.tp_k_head_num, -1)
                k_pre = torch.cat([k_nope, k_rope], dim=-1)

                attn_output = torch.empty(
                    (q.size(0), layer.tp_q_head_num, layer.v_head_dim),
                    device=q.device,
                    dtype=q.dtype,
                )
                q_len_offset = 0
                prefix_len_offset = 0
                for q_len, prefix_len in zip(
                    self.forward_metadata.extend_seq_lens_cpu_int,
                    self.forward_metadata.prefix_lens,
                ):
                    k_cur_slice = k[None, q_len_offset : q_len_offset + q_len]
                    v_cur_slice = v[None, q_len_offset : q_len_offset + q_len]
                    k_pre_slice = k_pre[
                        None, prefix_len_offset : prefix_len_offset + prefix_len
                    ]
                    v_pre_slice = v_pre[
                        None, prefix_len_offset : prefix_len_offset + prefix_len
                    ]

                    k_full = torch.cat([k_pre_slice, k_cur_slice], dim=1)
                    v_full = torch.cat([v_pre_slice, v_cur_slice], dim=1)

                    attn_output[q_len_offset : q_len_offset + q_len] = (
                        fused_infer_attention_score(
                            q[None, q_len_offset : q_len_offset + q_len],
                            k_full,
                            v_full,
                            num_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            input_layout="BSND",  # todo, TND not supports q_heads!=k_heads
                            atten_mask=self.fia_mask,
                            sparse_mode=3,
                            scale=layer.scaling,
                            next_tokens=0,
                        )[0]
                    )
                    q_len_offset += q_len
                    prefix_len_offset += prefix_len
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
            else:
                num_token_padding = q.shape[0]
                q, k, v = [
                    data[: forward_batch.global_num_token_non_padded_cpu]
                    for data in [q, k, v]
                ]
                q_nope, q_rope = q.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )
                k_nope, k_rope = k.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )

                query_lens = self.forward_metadata.extend_seq_lens_cpu_int
                cu_query_lens = query_lens.cumsum(0).tolist()
                q_nope, q_rope = q_nope.contiguous(), q_rope.contiguous()

                attn_output, attn_lse = fused_infer_attention_score_v2(
                    query=q_nope,
                    key=k_nope.contiguous(),
                    value=v.contiguous(),
                    query_rope=q_rope,
                    key_rope=k_rope.contiguous(),
                    num_query_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    actual_seq_qlen=cu_query_lens,
                    actual_seq_kvlen=cu_query_lens,
                    atten_mask=self.fia_mask,
                    sparse_mode=3,
                    next_tokens=0,
                    softmax_scale=layer.scaling,
                    return_softmax_lse=True,
                )

                # 2nd, load history kvcache(kv_a and k_pe) and calculate k_nope
                kv_cached, k_rope_cached = self._load_mla_prefix_cache(layer)

                assert layer.kv_b_proj is not None
                kv = layer.kv_b_proj(kv_cached)[0].view(
                    -1,
                    layer.tp_k_head_num,
                    self.qk_nope_head_dim + layer.v_head_dim,
                )
                k_nope, v = kv.split([self.qk_nope_head_dim, layer.v_head_dim], dim=-1)

                k_rope = k_rope_cached.expand(-1, layer.tp_k_head_num, -1)
                prefix_lens = self.forward_metadata.prefix_lens
                prefix_output, prefix_lse = fused_infer_attention_score_v2(
                    query=q_nope,
                    key=k_nope.contiguous(),
                    value=v.contiguous(),
                    query_rope=q_rope,
                    key_rope=k_rope.contiguous(),
                    num_query_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    actual_seq_qlen=cu_query_lens,
                    actual_seq_kvlen=prefix_lens.cumsum(0).tolist(),
                    sparse_mode=0,
                    softmax_scale=layer.scaling,
                    return_softmax_lse=True,
                )

                query_start = 0
                for query_end, prefix_len in zip(cu_query_lens, prefix_lens.tolist()):
                    if prefix_len == 0:
                        prefix_output[query_start:query_end].zero_()
                        prefix_lse[query_start:query_end].fill_(-float("inf"))
                    query_start = query_end

                attn_output, _ = attention_update(
                    (attn_lse.reshape(-1), prefix_lse.reshape(-1)),
                    (
                        attn_output.float().reshape(-1, layer.v_head_dim),
                        prefix_output.float().reshape(-1, layer.v_head_dim),
                    ),
                    0,
                )
                attn_output = attn_output.to(q.dtype)
                attn_output = attn_output.reshape(
                    [-1, layer.tp_q_head_num, layer.v_head_dim]
                )
                if num_token_padding != forward_batch.global_num_token_non_padded_cpu:
                    attn_output = torch.cat(
                        [
                            attn_output,
                            attn_output.new_zeros(
                                num_token_padding - attn_output.shape[0],
                                *attn_output.shape[1:],
                            ),
                        ],
                        dim=0,
                    )
        else:
            if layer.qk_head_dim == layer.v_head_dim:
                """FIA will support multi-bs in the later version of CANN"""
                q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                attn_output = torch.empty(
                    (q.size(0), layer.tp_q_head_num, layer.v_head_dim),
                    device=q.device,
                    dtype=q.dtype,
                )
                q_len_offset = 0
                for q_len in forward_batch.extend_seq_lens_cpu:
                    attn_output[q_len_offset : q_len_offset + q_len] = (
                        fused_infer_attention_score(
                            q[None, q_len_offset : q_len_offset + q_len],
                            k[None, q_len_offset : q_len_offset + q_len],
                            v[None, q_len_offset : q_len_offset + q_len].contiguous(),
                            num_heads=layer.tp_q_head_num,
                            num_key_value_heads=layer.tp_k_head_num,
                            input_layout="BSND",  # todo, TND not supports q_heads!=k_heads
                            atten_mask=self.fia_mask.unsqueeze(0),
                            sparse_mode=3 if q_len != 1 else 0,
                            scale=layer.scaling,
                            next_tokens=0,
                        )[0]
                    )
                    q_len_offset += q_len
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
            elif layer.v_head_dim in [256]:
                """Currently, in NO_QUANT situation, qk_nope_head_dim == v_head_dim, and rope exists, v_head_dim only support 512 and 128"""
                kv_lora_rank = k.shape[-1] - self.qk_rope_head_dim
                kv_c, k_rope = k.split([kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                if save_kv_cache:
                    self.token_to_kv_pool.set_kv_buffer(
                        layer, forward_batch.out_cache_loc, kv_c, k_rope
                    )
                attn_output = q.new_empty(
                    (q.shape[0], layer.tp_q_head_num, kv_lora_rank)
                )
                use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

                k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                kv_cache = torch.cat([k_cache, v_cache], dim=-1)
                attn_output = self.native_attn.run_sdpa_forward_extend(
                    q,
                    attn_output,
                    kv_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    k_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.extend_prefix_lens,
                    forward_batch.extend_seq_lens,
                    scaling=layer.scaling,
                    enable_gqa=use_gqa,
                    causal=True,
                )
            else:
                num_token_padding = q.shape[0]
                q, k, v = [
                    data[: forward_batch.global_num_token_non_padded_cpu]
                    for data in [q, k, v]
                ]

                q_nope, q_rope = q.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )
                k_nope, k_rope = k.split(
                    [layer.v_head_dim, self.qk_rope_head_dim], dim=-1
                )

                attn_output, _ = fused_infer_attention_score(
                    q_nope,
                    k_nope.contiguous(),
                    v.contiguous(),
                    query_rope=q_rope,
                    key_rope=k_rope.contiguous(),
                    num_heads=layer.tp_q_head_num,
                    input_layout="TND",
                    atten_mask=self.fia_mask,
                    sparse_mode=3,
                    actual_seq_lengths=self.forward_metadata.seq_lens_list_cumsum,
                    actual_seq_lengths_kv=self.forward_metadata.seq_lens_list_cumsum,
                    scale=layer.scaling,
                    next_tokens=0,
                )

                attn_output = attn_output.reshape(
                    -1, layer.tp_q_head_num, layer.v_head_dim
                )
                if num_token_padding != forward_batch.global_num_token_non_padded_cpu:
                    attn_output = torch.cat(
                        [
                            attn_output,
                            attn_output.new_zeros(
                                num_token_padding - attn_output.shape[0],
                                *attn_output.shape[1:],
                            ),
                        ],
                        dim=0,
                    )

        return attn_output

    def forward_dllm(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi_head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
    ):
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer,
                KVWriteLoc(
                    forward_batch.out_cache_loc,
                    window_locs=window_write_locs(
                        self.runner_ids, self.forward_metadata.swa_out_cache_loc
                    ),
                ),
                k,
                v,
            )

        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)

        if self.forward_metadata.seq_lens_cpu_int is None:
            # capture
            actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
        else:
            # eagle
            actual_seq_lengths_kv = (
                self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
            )

        if self.forward_metadata.extend_seq_lens_cpu_int is None:
            # capture & replay
            actual_seq_lengths = self.forward_metadata.seq_lens_list_cumsum
        else:
            actual_seq_lengths = (
                torch.cumsum(self.forward_metadata.extend_seq_lens_cpu_int, dim=0)
                .int()
                .tolist()
            )

        attn_output, _ = fused_infer_attention_score(
            query,
            k_cache.view(-1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim),
            v_cache.view(-1, self.page_size, layer.tp_v_head_num * layer.v_head_dim),
            block_table=self.forward_metadata.block_tables,
            block_size=self.page_size,
            num_heads=layer.tp_q_head_num,
            num_key_value_heads=layer.tp_k_head_num,
            input_layout="TND",
            atten_mask=None,
            scale=layer.scaling,
            actual_seq_lengths=actual_seq_lengths,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
        )
        attn_output = attn_output.view(-1, layer.tp_q_head_num * layer.v_head_dim)

        return attn_output

    def _forward_mla_fia(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        k_rope_cache: torch.Tensor,
        layer: RadixAttention,
        *,
        batch_size: int,
        query_len: int,
        block_table: torch.Tensor,
        actual_seq_lengths_kv,
        attn_mask: Optional[torch.Tensor] = None,
        actual_seq_lengths=None,
        return_softmax_lse: bool = False,
        q_descale: Optional[torch.Tensor] = None,
    ):
        """Run MLA FIA and normalize output/LSE to token-major DCP tensors."""
        num_heads = layer.tp_q_head_num
        num_tokens = batch_size * query_len
        q_nope = q_nope.reshape(batch_size, query_len, num_heads, self.kv_lora_rank)
        q_rope = q_rope.reshape(batch_size, query_len, num_heads, self.qk_rope_head_dim)
        modelslim_kv_scheme = getattr(layer, "scheme", None)
        if modelslim_kv_scheme is not None:
            q_descale = q_descale.reshape(batch_size, query_len, num_heads)

        padded_heads = next_power_of_2(num_heads)
        if padded_heads != num_heads:
            q_nope = torch.cat(
                [
                    q_nope,
                    q_nope.new_zeros(
                        batch_size,
                        query_len,
                        padded_heads - num_heads,
                        self.kv_lora_rank,
                    ),
                ],
                dim=2,
            )
            if modelslim_kv_scheme is not None:
                q_descale = torch.cat(
                    (
                        q_descale,
                        q_descale.new_ones(
                            (*q_descale.shape[:-1], padded_heads - num_heads)
                        ),
                    ),
                    dim=-1,
                )
            q_rope = torch.cat(
                [
                    q_rope,
                    q_rope.new_zeros(
                        batch_size,
                        query_len,
                        padded_heads - num_heads,
                        self.qk_rope_head_dim,
                    ),
                ],
                dim=2,
            )

        if modelslim_kv_scheme is not None:
            # The model compensates the BF16 side by sq*sc before FIA
            # applies sq*sc to QK and sc to PV.
            attn_output, softmax_lse = fused_infer_attention_score_v2(
                q_nope.contiguous(),
                kv_cache,
                kv_cache,
                query_rope=q_rope.contiguous(),
                key_rope=k_rope_cache,
                dequant_scale_query=q_descale.contiguous(),
                dequant_scale_key=modelslim_kv_scheme.k_scale.reshape(1),
                dequant_scale_value=modelslim_kv_scheme.k_scale.reshape(1),
                query_quant_mode=3,
                key_quant_mode=0,
                value_quant_mode=0,
                block_table=block_table,
                block_size=self.page_size,
                num_query_heads=padded_heads,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="BSND",
                actual_seq_kvlen=actual_seq_lengths_kv,
                sparse_mode=0,
                softmax_scale=layer.scaling,
                out_dtype=modelslim_kv_scheme.compute_dtype,
            )
        else:
            fia_kwargs = {}
            if actual_seq_lengths is not None:
                fia_kwargs["actual_seq_lengths"] = actual_seq_lengths
            attn_output, softmax_lse = fused_infer_attention_score(
                q_nope.contiguous(),
                kv_cache,
                kv_cache,
                query_rope=q_rope.contiguous(),
                key_rope=k_rope_cache,
                num_heads=padded_heads,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="BSND",
                atten_mask=attn_mask,
                sparse_mode=0,
                scale=layer.scaling,
                antiquant_mode=0,
                antiquant_scale=None,
                block_table=block_table,
                block_size=self.page_size,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                softmax_lse_flag=return_softmax_lse,
                **fia_kwargs,
            )
        attn_output = attn_output[:, :, :num_heads, :].reshape(
            num_tokens, num_heads * self.kv_lora_rank
        )
        if not return_softmax_lse:
            return attn_output

        softmax_lse = softmax_lse.transpose(1, 2)[:, :, :num_heads, :].reshape(
            num_tokens, num_heads
        )
        return attn_output, softmax_lse

    def forward_mtp(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        q_descale: Optional[torch.Tensor] = None,
    ):
        """Share KV preparation and FIA dispatch for MTP and NGRAM verification."""
        is_ngram = _is_ngram_verify(forward_batch.spec_info)
        if save_kv_cache:
            if self.use_mla:
                k = k.view(-1, layer.tp_k_head_num, self.kv_lora_rank)
                k_rope = k_rope.view(-1, layer.tp_k_head_num, self.qk_rope_head_dim)
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, k_rope
                )
            else:
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc(
                        forward_batch.out_cache_loc,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    ),
                    k,
                    v,
                )

        if self.use_flash_mla and forward_batch.forward_mode.is_target_verify():
            return self._forward_flash_mla(q, q_rope, layer)

        if self.use_paged_mtp:
            return self._forward_paged_mtp(q, layer, forward_batch)

        modelslim_kv_scheme = getattr(layer, "scheme", None)
        dense_mla_dcp_verify = (
            self.dense_mla_dcp_target and forward_batch.forward_mode.is_target_verify()
        )

        if not self.use_mla:
            if self.use_quant_flash_attn or self.use_flash_attn:
                k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                return self._forward_paged_flash_attn(
                    q,
                    k_cache,
                    v_cache,
                    layer,
                    attn_mask=self.mix_mask,
                    mask_mode=3,
                    num_query_tokens=(
                        None
                        if self.graph_mode
                        else forward_batch.global_num_token_non_padded_cpu
                    ),
                    pad_to_num_tokens=q.shape[0],
                )

            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
            )
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
            )
            query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()

            if not self.graph_mode:
                num_token_padding = query.shape[0]
                query = query[: forward_batch.global_num_token_non_padded_cpu]
                # Trim DP padding rows so actualSeqLengthsKv matches the
                # operator's batchSize (TND layout); only target_verify has a
                # uniform per-request width.
                if forward_batch.forward_mode.is_target_verify():
                    real_bs = query.shape[0] // self.speculative_num_draft_tokens

            if self.forward_metadata.seq_lens_cpu_int is None:
                # Graph mode: bind the Python list, which graph.update can
                # rebind (a captured CPU tensor would be baked as constant).
                actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
            else:
                actual_seq_lengths_kv = (
                    self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                )
            if (
                not self.graph_mode
                and forward_batch.forward_mode.is_target_verify()
                and len(actual_seq_lengths_kv) > real_bs
            ):
                actual_seq_lengths_kv = actual_seq_lengths_kv[:real_bs]

            if is_ngram:
                actual_seq_lengths = [self.speculative_num_draft_tokens] * (
                    query.shape[0] // self.speculative_num_draft_tokens
                )
            elif forward_batch.forward_mode.is_draft_extend_v2():
                extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
                if not self.graph_mode:
                    extend_seq_lens_cpu = extend_seq_lens_cpu[
                        : forward_batch._original_batch_size
                    ]
                actual_seq_lengths = np.array(extend_seq_lens_cpu).cumsum().tolist()
            else:
                # Static across replays ([spec_draft, 2*spec_draft, ...]).
                actual_seq_lengths = np.arange(
                    self.speculative_num_draft_tokens,
                    self.speculative_num_draft_tokens + query.shape[0],
                    self.speculative_num_draft_tokens,
                )

            if not self.graph_mode:
                actual_bs = len(actual_seq_lengths)
                actual_seq_lengths_kv = actual_seq_lengths_kv[:actual_bs]

            is_swa_layer = layer.sliding_window_size != -1
            if (
                is_swa_layer
                and self.is_hybrid_swa
                and hasattr(self.forward_metadata, "block_tables_swa")
            ):
                block_table = self.forward_metadata.block_tables_swa
            else:
                block_table = self.forward_metadata.block_tables
            if (
                not self.graph_mode
                and forward_batch.forward_mode.is_target_verify()
                and block_table.shape[0] > real_bs
            ):
                # Drop DP padding rows (see real_bs comment above).
                block_table = block_table[:real_bs]

            input_layout = "TND"
            if is_ngram:
                # The paged MHA TND split-fuse path only accepts causal masks.
                input_layout = "BSH"
                query = query.reshape(
                    -1,
                    self.speculative_num_draft_tokens,
                    layer.tp_q_head_num * layer.qk_head_dim,
                )
                mask = self.forward_metadata.ngram_attn_mask
                sparse_mode = 0
            elif layer.attn_type == AttentionType.ENCODER_ONLY:
                mask = None
                sparse_mode = 0
            else:
                mask = self.mtp_mask
                sparse_mode = 4 if is_swa_layer else 3

            if self.is_hybrid_swa or self.use_fias_v2_bsnd:
                attn_output, _ = fused_infer_attention_score_v2(
                    query,
                    k_cache,
                    v_cache,
                    block_table=block_table,
                    block_size=self.page_size,
                    num_query_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout=input_layout,
                    atten_mask=mask,
                    softmax_scale=layer.scaling,
                    actual_seq_qlen=actual_seq_lengths,
                    actual_seq_kvlen=actual_seq_lengths_kv,
                    sparse_mode=sparse_mode,
                    pre_tokens=(
                        layer.sliding_window_size
                        if is_swa_layer
                        else FULL_ATTENTION_WINDOW
                    ),
                    next_tokens=0 if is_swa_layer else FULL_ATTENTION_WINDOW,
                    learnable_sink=sinks,
                )
            else:
                draft_tokens = self.speculative_num_draft_tokens
                use_verify_bsnd = (
                    input_layout == "TND"
                    and self._can_use_fia_paged_bsnd(layer)
                    and forward_batch.forward_mode.is_target_verify()
                    and not forward_batch.forward_mode.is_draft_extend_v2()
                    and mask is not None
                    and sparse_mode == 3
                    and draft_tokens is not None
                    and draft_tokens > 0
                    and query.shape[0] > 0
                    and query.shape[0] % draft_tokens == 0
                    and len(actual_seq_lengths_kv) == query.shape[0] // draft_tokens
                    and block_table.shape[0] == query.shape[0] // draft_tokens
                )
                if use_verify_bsnd:
                    verify_bs = query.shape[0] // draft_tokens
                    attn_output, _ = fused_infer_attention_score(
                        query.view(
                            verify_bs,
                            draft_tokens,
                            layer.tp_q_head_num,
                            layer.qk_head_dim,
                        ),
                        k_cache,
                        v_cache,
                        block_table=block_table,
                        block_size=self.page_size,
                        num_heads=layer.tp_q_head_num,
                        num_key_value_heads=layer.tp_k_head_num,
                        input_layout="BSND",
                        atten_mask=mask,
                        scale=layer.scaling,
                        actual_seq_lengths=[draft_tokens] * verify_bs,
                        actual_seq_lengths_kv=actual_seq_lengths_kv,
                        sparse_mode=sparse_mode,
                        inner_precise=0,
                    )
                else:
                    attn_output, _ = fused_infer_attention_score(
                        query,
                        k_cache,
                        v_cache,
                        block_table=block_table,
                        block_size=self.page_size,
                        num_heads=layer.tp_q_head_num,
                        num_key_value_heads=layer.tp_k_head_num,
                        input_layout=input_layout,
                        atten_mask=mask,
                        scale=layer.scaling,
                        actual_seq_lengths=actual_seq_lengths,
                        actual_seq_lengths_kv=actual_seq_lengths_kv,
                        sparse_mode=sparse_mode,
                    )
            attn_output = attn_output.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            if (
                not self.graph_mode
                and forward_batch.global_num_token_non_padded_cpu is not None
                and forward_batch.global_num_token_non_padded_cpu != num_token_padding
            ):
                attn_output = torch.cat(
                    [
                        attn_output,
                        attn_output.new_zeros(
                            num_token_padding
                            - forward_batch.global_num_token_non_padded_cpu,
                            *attn_output.shape[1:],
                        ),
                    ],
                    dim=0,
                )
            return attn_output
        else:
            # Share KV cache preparation between DCP and ordinary MLA verify.
            c_kv, k_rope = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            if is_fia_nz():
                k_rope_cache = _reshape_kv_for_fia_nz(
                    k_rope, layer.tp_k_head_num, self.qk_rope_head_dim, self.page_size
                )
                c_kv_cache = _reshape_kv_for_fia_nz(
                    c_kv, layer.tp_v_head_num, self.kv_lora_rank, self.page_size
                )
            else:
                k_rope_cache = k_rope.view(
                    -1, layer.tp_k_head_num, self.page_size, self.qk_rope_head_dim
                )
                c_kv_cache = c_kv.view(
                    -1, layer.tp_v_head_num, self.page_size, self.kv_lora_rank
                )

            if dense_mla_dcp_verify:
                if (
                    not self.graph_mode
                    and forward_batch.global_num_token_non_padded_cpu == 0
                ):
                    # Idle DP participants still need padded O/LSE rows for the
                    # DCP merge, but have no real queries to run through FIA.
                    num_tokens = q.shape[0]
                    num_heads = layer.tp_q_head_num
                    attn_output = q.new_zeros(
                        (num_tokens, num_heads * self.kv_lora_rank)
                    )
                    softmax_lse = q.new_full(
                        (num_tokens, num_heads),
                        -float("inf"),
                        dtype=torch.float32,
                    )
                    return attn_output, softmax_lse
                # BSND keeps Q queries per request, including padding rows, so O/LSE
                # retain the token shape consumed by the DCP merge. The explicit
                # mask supplies each query's rank-local KV visibility.
                query_len = forward_batch.spec_info.draft_token_num
                batch_size = q.shape[0] // query_len
                return self._forward_mla_fia(
                    q,
                    q_rope,
                    c_kv_cache,
                    k_rope_cache,
                    layer,
                    batch_size=batch_size,
                    query_len=query_len,
                    block_table=self.forward_metadata.block_tables[:batch_size],
                    actual_seq_lengths=[query_len] * batch_size,
                    actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_list[
                        :batch_size
                    ],
                    attn_mask=self.forward_metadata.dcp_mtp_attn_mask[:batch_size],
                    return_softmax_lse=True,
                )

            # Ordinary MLA retains its layout selection and eager trim/pad handling.
            q_nope = q.view(-1, layer.tp_q_head_num, self.kv_lora_rank).contiguous()
            q_rope = q_rope.view(-1, layer.tp_q_head_num, self.qk_rope_head_dim)
            if modelslim_kv_scheme is not None:
                q_descale = q_descale.reshape(-1, layer.tp_q_head_num)
            if not self.graph_mode:
                num_token_padding = q.shape[0]
                q_nope = q_nope[: forward_batch.global_num_token_non_padded_cpu]
                q_rope = q_rope[: forward_batch.global_num_token_non_padded_cpu]
                if modelslim_kv_scheme is not None:
                    q_descale = q_descale[
                        : forward_batch.global_num_token_non_padded_cpu
                    ]
            actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
            actual_seq_lengths = np.arange(
                self.speculative_num_draft_tokens,
                self.speculative_num_draft_tokens + q_nope.shape[0],
                self.speculative_num_draft_tokens,
            )

            # When not in graph_mode, query is sliced to num_token_non_padded
            # which may drop finished requests. The FIA TND kernel requires
            # block_table.shape[0] == len(actual_seq_lengths); slice to match.
            if not self.graph_mode:
                actual_bs = len(actual_seq_lengths)
                block_table = self.forward_metadata.block_tables[:actual_bs]
                actual_seq_lengths_kv = actual_seq_lengths_kv[:actual_bs]
            else:
                block_table = self.forward_metadata.block_tables

            if (
                self.q_head_num_padding is not None
                and self.q_head_num_padding > self.tp_q_head_num
            ):
                if is_ngram:
                    padding = self.q_head_num_padding - self.tp_q_head_num
                    q_nope = torch.nn.functional.pad(q_nope, (0, 0, 0, padding))
                    q_rope = torch.nn.functional.pad(q_rope, (0, 0, 0, padding))
                else:
                    nope_padding = torch.empty(
                        [
                            q_nope.shape[0],
                            self.q_head_num_padding - self.tp_q_head_num,
                            self.kv_lora_rank,
                        ],
                        dtype=self.nope_padding_dtype,
                        device=q_nope.device,
                    )
                    rope_padding = torch.empty(
                        [
                            q_rope.shape[0],
                            self.q_head_num_padding - self.tp_q_head_num,
                            self.qk_rope_head_dim,
                        ],
                        dtype=(
                            self.model_dtype
                            if self.model_dtype is not None
                            else torch.bfloat16
                        ),
                        device=q_rope.device,
                    )
                    q_nope = torch.cat([q_nope, nope_padding], dim=1).contiguous()
                    q_rope = torch.cat([q_rope, rope_padding], dim=1).contiguous()
                    if modelslim_kv_scheme is not None:
                        q_descale = torch.cat(
                            [
                                q_descale,
                                q_descale.new_ones(
                                    (
                                        q_descale.shape[0],
                                        self.q_head_num_padding - self.tp_q_head_num,
                                    )
                                ),
                            ],
                            dim=1,
                        )

            num_query_heads = q_nope.shape[1]
            if self.use_fias_v2_bsnd:
                # The existing paged MLA cache is [block, KV_N, page, D].
                # V2 consumes it with BNSD queries; keep the cache unchanged.
                batch_size = len(actual_seq_lengths_kv)
                query_seq_len = self.speculative_num_draft_tokens
                assert q_nope.shape[0] == batch_size * query_seq_len, (
                    "FIAS V2 target verify requires one fixed draft block per request"
                )
                if batch_size == 0:
                    attn_output = torch.empty_like(
                        q_nope,
                        dtype=(
                            modelslim_kv_scheme.compute_dtype
                            if modelslim_kv_scheme is not None
                            else q_nope.dtype
                        ),
                    )
                else:
                    q_nope_bnsd = (
                        q_nope.view(
                            batch_size,
                            query_seq_len,
                            num_query_heads,
                            self.kv_lora_rank,
                        )
                        .transpose(1, 2)
                        .contiguous()
                    )
                    q_rope_bnsd = (
                        q_rope.view(
                            batch_size,
                            query_seq_len,
                            num_query_heads,
                            self.qk_rope_head_dim,
                        )
                        .transpose(1, 2)
                        .contiguous()
                    )
                    quant_kwargs = {}
                    if modelslim_kv_scheme is not None:
                        quant_kwargs = dict(
                            dequant_scale_query=q_descale.view(
                                batch_size, query_seq_len, num_query_heads
                            )
                            .transpose(1, 2)
                            .contiguous(),
                            dequant_scale_key=modelslim_kv_scheme.k_scale.reshape(1),
                            dequant_scale_value=modelslim_kv_scheme.k_scale.reshape(1),
                            query_quant_mode=3,
                            key_quant_mode=0,
                            value_quant_mode=0,
                            out_dtype=modelslim_kv_scheme.compute_dtype,
                        )
                    attn_output, _ = fused_infer_attention_score_v2(
                        q_nope_bnsd,
                        c_kv_cache,
                        c_kv_cache,
                        query_rope=q_rope_bnsd,
                        key_rope=k_rope_cache,
                        num_query_heads=num_query_heads,
                        num_key_value_heads=layer.tp_k_head_num,
                        input_layout="BNSD",
                        softmax_scale=layer.scaling,
                        block_table=block_table,
                        block_size=self.page_size,
                        sparse_mode=3,
                        atten_mask=self.mtp_mask,
                        actual_seq_qlen=(
                            None
                            if modelslim_kv_scheme is not None
                            else [query_seq_len] * batch_size
                        ),
                        actual_seq_kvlen=actual_seq_lengths_kv,
                        pre_tokens=FULL_ATTENTION_WINDOW,
                        next_tokens=0,
                        **quant_kwargs,
                    )
                    attn_output = (
                        attn_output.transpose(1, 2)
                        .contiguous()
                        .reshape(-1, num_query_heads, self.kv_lora_rank)
                    )
            elif modelslim_kv_scheme is not None:
                # The model has compensated the BF16 side by sq*sc.
                attn_output, _ = fused_infer_attention_score_v2(
                    q_nope,
                    c_kv_cache,
                    c_kv_cache,
                    query_rope=q_rope,
                    key_rope=k_rope_cache,
                    num_query_heads=num_query_heads,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    softmax_scale=layer.scaling,
                    block_table=block_table,
                    block_size=self.page_size,
                    sparse_mode=3,
                    atten_mask=self.mtp_mask,
                    actual_seq_qlen=actual_seq_lengths,
                    actual_seq_kvlen=actual_seq_lengths_kv,
                    out_dtype=modelslim_kv_scheme.compute_dtype,
                    dequant_scale_query=q_descale.contiguous(),
                    dequant_scale_key=modelslim_kv_scheme.k_scale.reshape(1),
                    dequant_scale_value=modelslim_kv_scheme.k_scale.reshape(1),
                    query_quant_mode=3,
                    key_quant_mode=0,
                    value_quant_mode=0,
                )
            else:
                if is_ngram:
                    verify_sparse_mode = 0
                    verify_mask = self.forward_metadata.ngram_attn_mask
                    verify_pre_tokens = FULL_ATTENTION_WINDOW
                    verify_next_tokens = 0
                # DFLASH draft blocks are ENCODER_ONLY: mutually visible
                # (non-causal) with a per-layer look-back window. sparse_mode=4
                # bands off the tril diagonal in atten_mask and widens by
                # pre/next tokens, so the tril mtp_mask with pre=window /
                # next=FULL yields keys [p - window, end] per row; a maskless
                # sparse_mode=4 is rejected by the kernel.
                elif layer.attn_type == AttentionType.ENCODER_ONLY:
                    is_swa_verify = layer.sliding_window_size != -1
                    verify_sparse_mode = 4 if is_swa_verify else 0
                    verify_mask = self.mtp_mask if is_swa_verify else None
                    verify_pre_tokens = (
                        layer.sliding_window_size if is_swa_verify else 0
                    )
                    verify_next_tokens = FULL_ATTENTION_WINDOW if is_swa_verify else 0
                else:
                    # Causal verify chain (MTP/DSPARK): tril mask, full
                    # look-back; a sliding layer narrows the left edge.
                    verify_sparse_mode = 4 if layer.sliding_window_size != -1 else 3
                    verify_mask = self.mtp_mask
                    verify_pre_tokens = (
                        layer.sliding_window_size
                        if layer.sliding_window_size != -1
                        else FULL_ATTENTION_WINDOW
                    )
                    verify_next_tokens = 0
                workspace = fused_infer_attention_score_get_max_workspace(
                    q_nope,
                    c_kv_cache,
                    c_kv_cache,
                    query_rope=q_rope,
                    key_rope=k_rope_cache,
                    num_heads=num_query_heads,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    scale=layer.scaling,
                    antiquant_mode=0,
                    antiquant_scale=None,
                    block_table=block_table,
                    block_size=self.page_size,
                    sparse_mode=verify_sparse_mode,
                    atten_mask=verify_mask,
                    actual_seq_lengths=actual_seq_lengths,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    pre_tokens=verify_pre_tokens,
                    next_tokens=verify_next_tokens,
                )
                attn_output = torch.empty_like(q_nope, dtype=q.dtype, device=q.device)
                softmax_lse = torch.empty(1, dtype=q.dtype, device=q.device)
                fused_infer_attention_score_out(
                    q_nope,
                    c_kv_cache,
                    c_kv_cache,
                    query_rope=q_rope,
                    key_rope=k_rope_cache,
                    num_heads=num_query_heads,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    scale=layer.scaling,
                    antiquant_mode=0,
                    antiquant_scale=None,
                    block_table=block_table,
                    block_size=self.page_size,
                    sparse_mode=verify_sparse_mode,
                    atten_mask=verify_mask,
                    actual_seq_lengths=actual_seq_lengths,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    pre_tokens=verify_pre_tokens,
                    next_tokens=verify_next_tokens,
                    workspace=workspace,
                    out=[attn_output, softmax_lse],
                )
            attn_output = attn_output[:, : layer.tp_q_head_num, :]
            attn_output = attn_output.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            if (
                not self.graph_mode
                and forward_batch.global_num_token_non_padded_cpu != num_token_padding
            ):
                attn_output = torch.cat(
                    [
                        attn_output,
                        attn_output.new_zeros(
                            num_token_padding - attn_output.shape[0],
                            *attn_output.shape[1:],
                        ),
                    ],
                    dim=0,
                )
            return attn_output

    def forward_decode_graph(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        q_descale: Optional[torch.Tensor] = None,
    ):
        modelslim_kv_scheme = getattr(layer, "scheme", None)

        if save_kv_cache:
            if self.use_mla:
                k = k.view(-1, layer.tp_k_head_num, self.kv_lora_rank)
                k_rope = k_rope.view(-1, layer.tp_k_head_num, self.qk_rope_head_dim)
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, k_rope
                )
            else:
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc(
                        forward_batch.out_cache_loc,
                        window_locs=window_write_locs(
                            self.runner_ids,
                            self.forward_metadata.swa_out_cache_loc,
                        ),
                    ),
                    k,
                    v,
                )

        if self.use_quant_flash_attn or self.use_flash_attn:
            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
            return self._forward_paged_flash_attn(
                q, k_cache, v_cache, layer, attn_mask=None, mask_mode=0
            )

        if (sinks is not None or self.is_hybrid_swa) and not self.prefill_aware_swa:
            # Use SWA block tables if hybrid SWA is enabled for this layer
            if self._is_swa_layer(layer):
                block_tables = self.forward_metadata.block_tables_swa
            else:
                block_tables = self.forward_metadata.block_tables
            if self.use_fia:
                k_cache = (
                    self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                    .view(-1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim)
                    .contiguous()
                )
                v_cache = (
                    self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                    .view(-1, self.page_size, layer.tp_v_head_num * layer.v_head_dim)
                    .contiguous()
                )
                query = q.reshape(
                    -1, layer.tp_q_head_num, layer.qk_head_dim
                ).contiguous()

                if self.forward_metadata.seq_lens_cpu_int is None:
                    actual_seq_lengths_kv = self.forward_metadata.seq_lens_cpu_list
                else:
                    actual_seq_lengths_kv = (
                        self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                    )
                seq_lens_list = (
                    self.forward_metadata.seq_lens_cpu_list
                    if self.forward_metadata.seq_lens_cpu_int is None
                    else self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                )
                actual_seq_lengths = (
                    torch.tensor([1] * len(seq_lens_list), dtype=torch.int32)
                    .cumsum(dim=0)
                    .tolist()
                )
                if layer.sliding_window_size != -1:
                    sparse_mode = 4
                else:
                    sparse_mode = 3

                attn_output, _ = fused_infer_attention_score_v2(
                    query,
                    k_cache,
                    v_cache,
                    num_query_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    pre_tokens=(
                        layer.sliding_window_size
                        if layer.sliding_window_size != -1
                        else FULL_ATTENTION_WINDOW
                    ),
                    next_tokens=(
                        0 if layer.sliding_window_size == -1 else FULL_ATTENTION_WINDOW
                    ),
                    atten_mask=self.fia_mask.to(torch.int8),
                    sparse_mode=sparse_mode,
                    softmax_scale=layer.scaling,
                    block_table=block_tables,
                    block_size=self.page_size,
                    actual_seq_qlen=actual_seq_lengths,
                    actual_seq_kvlen=actual_seq_lengths_kv,
                    learnable_sink=sinks,
                )
                attn_output = attn_output.view(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )
                return attn_output
            else:
                k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
                v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
                attn_out = attention_sinks(
                    q,
                    k_cache,
                    v_cache,
                    sinks,
                    block_tables,
                    self.forward_metadata.seq_lens,
                    layer.scaling,
                    layer.sliding_window_size,
                    layer.tp_q_head_num,
                    layer.tp_k_head_num,
                )
                return attn_out

        if not self.use_mla:
            seq_lens_cpu_int = self.forward_metadata.seq_lens_cpu_int
            seq_lens_cpu_list = self.forward_metadata.seq_lens_cpu_list
            if self.prefill_aware_swa:
                block_tables = self.forward_metadata.block_tables
                attn_mask = None if self.ring_swa else self.forward_metadata.swa_mask
            elif self._is_swa_layer(layer):
                # CUDA/NPU graph capture uses seq_len fill value 0 on Ascend.
                # Avoid dynamic window block-table construction during capture,
                # because it can create a zero-width block table and break tiling.
                block_tables = self.forward_metadata.block_tables_swa
                attn_mask = self.forward_metadata.swa_mask
            else:
                block_tables = self.forward_metadata.block_tables
                attn_mask = None
            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
            )
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id).view(
                -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
            )
            if seq_lens_cpu_int is None:
                actual_seq_len_kv = seq_lens_cpu_list
            else:
                actual_seq_len_kv = seq_lens_cpu_int.cpu().int().tolist()

            if self._can_use_fia_decode_tnd(layer, attn_mask):
                query_tnd = q.reshape(
                    -1, layer.tp_q_head_num, layer.qk_head_dim
                ).contiguous()
                num_tokens = query_tnd.shape[0]
                attn_output, _ = fused_infer_attention_score(
                    query_tnd,
                    k_cache,
                    v_cache,
                    block_table=block_tables,
                    block_size=self.page_size,
                    num_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="TND",
                    scale=layer.scaling,
                    actual_seq_lengths=list(range(1, num_tokens + 1)),
                    actual_seq_lengths_kv=actual_seq_len_kv,
                    sparse_mode=0,
                )
                return attn_output.view(
                    num_tokens, layer.tp_q_head_num * layer.v_head_dim
                )

            query = q.reshape(-1, 1, layer.tp_q_head_num * layer.qk_head_dim)
            num_tokens = query.shape[0]
            workspace = fused_infer_attention_score_get_max_workspace(
                query,
                k_cache,
                v_cache,
                block_table=block_tables,
                block_size=self.page_size,
                num_heads=layer.tp_q_head_num,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="BSH",
                scale=layer.scaling,
                actual_seq_lengths_kv=actual_seq_len_kv,
                atten_mask=attn_mask,
                sparse_mode=0,
            )
            output = torch.empty(
                (num_tokens, 1, layer.tp_q_head_num * layer.v_head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            softmax_lse = torch.empty(1, dtype=q.dtype, device=q.device)
            fused_infer_attention_score_out(
                query,
                k_cache,
                v_cache,
                block_table=block_tables,
                block_size=self.page_size,
                num_heads=layer.tp_q_head_num,
                num_key_value_heads=layer.tp_k_head_num,
                input_layout="BSH",
                scale=layer.scaling,
                actual_seq_lengths_kv=actual_seq_len_kv,
                atten_mask=attn_mask,
                sparse_mode=0,
                workspace=workspace,
                out=[output, softmax_lse],
            )
            return output.view(num_tokens, layer.tp_q_head_num * layer.v_head_dim)
        else:
            c_kv, k_rope = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            if is_fia_nz():
                k_rope_cache = _reshape_kv_for_fia_nz(
                    k_rope, layer.tp_k_head_num, self.qk_rope_head_dim, self.page_size
                )
                c_kv_cache = _reshape_kv_for_fia_nz(
                    c_kv, layer.tp_v_head_num, self.kv_lora_rank, self.page_size
                )
            else:
                k_rope_cache = k_rope.view(
                    -1, self.page_size, layer.tp_k_head_num * self.qk_rope_head_dim
                )
                c_kv_cache = c_kv.view(
                    -1, self.page_size, layer.tp_k_head_num * self.kv_lora_rank
                )

            q_nope = q.view(-1, 1, layer.tp_q_head_num, self.kv_lora_rank).contiguous()
            q_rope = q_rope.view(-1, 1, layer.tp_q_head_num, self.qk_rope_head_dim)

            if modelslim_kv_scheme is not None:
                q_descale = q_descale.reshape(-1, 1, layer.tp_q_head_num)

            assert (
                self.q_head_num_padding is None
                or self.q_head_num_padding >= layer.tp_q_head_num
            )

            if (
                self.q_head_num_padding is not None
                and self.q_head_num_padding > layer.tp_q_head_num
            ):
                # The FIA kernel only supports head counts that are powers of 2.
                # Therefore, we pad the head dimension when it is not a power of 2.
                q_nope = torch.cat(
                    [q_nope, self.forward_metadata.nope_padding], dim=2
                ).contiguous()
                q_rope = torch.cat(
                    [q_rope, self.forward_metadata.rope_padding], dim=2
                ).contiguous()
                if modelslim_kv_scheme is not None:
                    q_descale = torch.cat(
                        [
                            q_descale,
                            q_descale.new_ones(
                                (
                                    *q_descale.shape[:-1],
                                    self.q_head_num_padding - layer.tp_q_head_num,
                                )
                            ),
                        ],
                        dim=-1,
                    )

            if modelslim_kv_scheme is not None:
                num_heads = q_nope.shape[-2]
                output, _ = fused_infer_attention_score_v2(
                    q_nope,
                    c_kv_cache,
                    c_kv_cache,
                    query_rope=q_rope,
                    key_rope=k_rope_cache,
                    dequant_scale_query=q_descale.contiguous(),
                    dequant_scale_key=modelslim_kv_scheme.k_scale.reshape(1),
                    dequant_scale_value=modelslim_kv_scheme.k_scale.reshape(1),
                    query_quant_mode=3,
                    key_quant_mode=0,
                    value_quant_mode=0,
                    block_table=self.forward_metadata.block_tables,
                    block_size=self.page_size,
                    num_query_heads=num_heads,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="BSND",
                    actual_seq_kvlen=self.forward_metadata.seq_lens_cpu_list,
                    sparse_mode=0,
                    softmax_scale=layer.scaling,
                    out_dtype=modelslim_kv_scheme.compute_dtype,
                )
                return output[:, :, : layer.tp_q_head_num].reshape(
                    -1, layer.tp_q_head_num * layer.v_head_dim
                )

            workspace = fused_infer_attention_score_get_max_workspace(
                q_nope,
                c_kv_cache,
                c_kv_cache,
                query_rope=q_rope,
                key_rope=k_rope_cache,
                num_heads=self.q_head_num_padding,
                num_key_value_heads=layer.tp_k_head_num,
                block_table=self.forward_metadata.block_tables,
                block_size=self.page_size,
                input_layout="BSND",
                scale=layer.scaling,
                actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_list,
                antiquant_mode=0,
                antiquant_scale=None,
                sparse_mode=0,
            )
            output = torch.empty_like(q_nope, dtype=q.dtype, device=q.device)
            softmax_lse = torch.empty(1, dtype=q.dtype, device=q.device)

            fused_infer_attention_score_out(
                q_nope,
                c_kv_cache,
                c_kv_cache,
                query_rope=q_rope,
                key_rope=k_rope_cache,
                num_heads=self.q_head_num_padding,
                num_key_value_heads=layer.tp_k_head_num,
                block_table=self.forward_metadata.block_tables,
                block_size=self.page_size,
                input_layout="BSND",
                scale=layer.scaling,
                actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_list,
                antiquant_mode=0,
                antiquant_scale=None,
                sparse_mode=0,
                workspace=workspace,
                out=[output, softmax_lse],
            )

            output = output[:, :, : layer.tp_q_head_num, :]
            return output.view(-1, layer.tp_q_head_num * self.kv_lora_rank)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        slopes: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        return_softmax_lse = kwargs.pop("return_softmax_lse", False)
        if is_mla_preprocess_enabled() and self.use_mla:
            # DSA callers set save_kv_cache based on whether preprocessing was used.
            # Only override it for the existing non-sparse MLA path.
            if topk_indices is None:
                save_kv_cache = False
        if topk_indices is not None:
            if self.enable_sparsity_driven_kv_offload:
                return self.sparse_kv_attention(
                    self,
                    q,
                    k,
                    v,
                    layer,
                    forward_batch,
                    save_kv_cache,
                    q_rope,
                    k_rope,
                    topk_indices,
                )
            return self.forward_sparse(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope,
                k_rope,
                topk_indices,
            )

        if (
            self.graph_mode
            and not self.enable_torch_compile
            and not self.dense_mla_dcp_target
        ):
            return self.forward_decode_graph(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
                sinks=sinks,
                q_descale=kwargs.get("q_descale"),
            )

        if not self.use_mla:
            # In cross attention layer, when there is no vision input,the values of k and v is None
            if save_kv_cache and k is not None and v is not None:
                # support cross attention
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                # swa_out_cache_loc is the full->SWA write target, derived from
                # out_cache_loc; it must not be applied to cross-attention writes
                # (which target encoder_out_cache_loc) and is None for non-SWA pools.
                window_locs = (
                    window_write_locs(
                        self.runner_ids, self.forward_metadata.swa_out_cache_loc
                    )
                    if not layer.is_cross_attention
                    else None
                )
                self.token_to_kv_pool.set_kv_buffer(
                    layer, KVWriteLoc(cache_loc, window_locs=window_locs), k, v
                )
            num_tokens = q.shape[0]
            k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)

            if self.use_quant_flash_attn or self.use_flash_attn:
                return self._forward_paged_flash_attn(
                    q,
                    k_cache,
                    v_cache,
                    layer,
                    attn_mask=None,
                    mask_mode=0,
                    num_query_tokens=self.forward_metadata.block_tables.shape[0],
                    pad_to_num_tokens=q.shape[0],
                )

            if self.prefill_aware_swa and not self.ring_swa:
                query = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                output = q.new_empty(
                    (num_tokens, layer.tp_q_head_num, layer.v_head_dim)
                )
                references = self.forward_metadata.reference_lens_decode
                if references is None:
                    references = self.reference_lens[
                        forward_batch.req_pool_indices.cpu().long()
                    ]
                self.native_attn.run_sdpa_forward_decode(
                    query,
                    output,
                    k_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    v_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens_cpu,
                    scaling=layer.scaling,
                    enable_gqa=layer.tp_q_head_num != layer.tp_k_head_num,
                    sliding_window_size=self.sliding_window_size,
                    reference_lens=references,
                    logit_cap=layer.logit_cap,
                    logit_capping_method=layer.logit_capping_method,
                )
                return output.view(num_tokens, layer.tp_q_head_num * layer.v_head_dim)

            if sinks is not None or (self._is_swa_layer(layer) and self.use_fia):
                # Use SWA block tables if hybrid SWA is enabled for this layer
                if self._is_swa_layer(layer):
                    block_tables = self.forward_metadata.block_tables_swa
                else:
                    block_tables = self.forward_metadata.block_tables
                if self.use_fia:
                    if self.forward_metadata.seq_lens_cpu_int is None:
                        actual_seq_len_kv = self.forward_metadata.seq_lens_cpu_list
                    else:
                        actual_seq_len_kv = (
                            self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                        )
                    block_size = self.page_size

                    pre_tokens = layer.sliding_window_size
                    if sinks is None:
                        if (
                            pre_tokens != self.sliding_window_size
                            or pre_tokens + 1 != self.configured_sliding_window_size
                        ):
                            pre_tokens -= 1

                        use_swa_mask = (
                            block_tables.shape[1] * block_size > pre_tokens + 1
                        )
                        use_tnd = use_swa_mask
                    else:
                        use_swa_mask = pre_tokens != -1
                        use_tnd = False

                    batch_size = len(self.forward_metadata.seq_lens)
                    if use_tnd:
                        query = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                        q_lens = list(range(1, batch_size + 1))
                    else:
                        query = q.view(
                            forward_batch.batch_size,
                            -1,
                            layer.tp_q_head_num,
                            layer.qk_head_dim,
                        )
                        q_lens = [1] * batch_size

                    attn_out, _ = fused_infer_attention_score_v2(
                        query,
                        k_cache.view(
                            -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
                        ),
                        v_cache.view(
                            -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
                        ),
                        num_query_heads=layer.tp_q_head_num,
                        num_key_value_heads=layer.tp_k_head_num,
                        input_layout="TND" if use_tnd else "BSND",
                        block_size=block_size,
                        atten_mask=self.fia_mask if use_swa_mask else None,
                        sparse_mode=4 if use_swa_mask else 0,
                        softmax_scale=layer.scaling,
                        block_table=block_tables,
                        actual_seq_qlen=q_lens,
                        actual_seq_kvlen=actual_seq_len_kv,
                        pre_tokens=pre_tokens,
                        next_tokens=0,
                        learnable_sink=sinks,
                    )
                    attn_out = attn_out.view(-1, layer.tp_q_head_num * layer.v_head_dim)
                else:
                    attn_out = attention_sinks(
                        q,
                        k_cache,
                        v_cache,
                        sinks,
                        block_tables,
                        self.forward_metadata.seq_lens,
                        layer.scaling,
                        layer.sliding_window_size,
                        layer.tp_q_head_num,
                        layer.tp_k_head_num,
                    )
                return attn_out

            if self.use_fia:
                if self.forward_metadata.seq_lens_cpu_int is None:
                    actual_seq_len_kv = self.forward_metadata.seq_lens_cpu_list
                else:
                    actual_seq_len_kv = (
                        self.forward_metadata.seq_lens_cpu_int.cpu().int().tolist()
                    )
                num_token_padding = q.shape[0]
                actual_bs = self.forward_metadata.block_tables.shape[0]
                q = q[:actual_bs]
                attn_output, _ = fused_infer_attention_score(
                    q.view(
                        -1,
                        1,
                        layer.tp_q_head_num,
                        layer.qk_head_dim,
                    ),
                    k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
                    ),
                    v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
                    ),
                    num_heads=layer.tp_q_head_num,
                    num_key_value_heads=layer.tp_k_head_num,
                    input_layout="BSND",
                    atten_mask=None,
                    block_size=self.page_size,
                    block_table=self.forward_metadata.block_tables,
                    actual_seq_lengths_kv=actual_seq_len_kv,
                    scale=layer.scaling,
                )
                if actual_bs != num_token_padding:
                    attn_output = torch.cat(
                        [
                            attn_output,
                            attn_output.new_zeros(
                                num_token_padding - actual_bs,
                                *attn_output.shape[1:],
                            ),
                        ],
                        dim=0,
                    )
            elif self.use_fa:
                from flash_attn_npu_3 import flash_attn_with_kvcache

                q = q.view(
                    forward_batch.batch_size, -1, layer.tp_q_head_num, layer.qk_head_dim
                )
                k = k_cache.view(
                    -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                )
                v = v_cache.view(
                    -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                )
                attn_output = flash_attn_with_kvcache(
                    q,
                    k,
                    v,
                    page_table=self.forward_metadata.block_tables,
                    cache_seqlens=self.forward_metadata.seq_lens,
                    softmax_scale=layer.scaling,
                )
            # there are some accuracy issues in cross attention scene to use torch_npu._npu_flash_attention_qlens
            # forward_batch.encoder_lens is not None in cross attention scend, we add native attn to solve accuracy issues
            elif forward_batch.encoder_lens is None and layer.logit_cap == 0:
                query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
                num_tokens = query.shape[0]
                if not self.use_alibi:
                    attn_output = torch.empty(
                        (num_tokens, layer.tp_q_head_num, layer.v_head_dim),
                        dtype=query.dtype,
                        device=query.device,
                    )

                    paged_attention(
                        query=query,
                        key_cache=k_cache,
                        value_cache=v_cache,
                        num_heads=layer.tp_q_head_num,
                        num_kv_heads=layer.tp_k_head_num,
                        scale_value=layer.scaling,
                        block_table=self.forward_metadata.block_tables,
                        context_lens=(
                            self.forward_metadata.seq_lens_cpu_int
                            if self.forward_metadata.seq_lens_cpu_int is not None
                            # Mirrorless decode: device lengths (draft offset
                            # applied in init_forward_metadata).
                            else self.forward_metadata.seq_lens
                        ),
                        out=attn_output,
                    )
                else:
                    attn_output = self.attn_alibi(
                        q=query,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        block_tables=self.forward_metadata.block_tables,
                        seq_lens=self.forward_metadata.seq_lens_cpu_int,
                        query_lens=torch.ones(num_tokens, dtype=torch.int32),
                        scale_value=layer.scaling,
                        num_heads=layer.tp_q_head_num,
                        slopes=slopes,
                        is_extend=False,
                    )
            else:
                if layer.qk_head_dim != layer.v_head_dim:
                    attn_output = q.new_empty(
                        (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                    )
                else:
                    attn_output = torch.empty_like(
                        q, memory_format=torch.contiguous_format
                    )

                use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

                q_ = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                o_ = attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)

                attn_output = self.native_attn.run_sdpa_forward_decode(
                    q_,
                    o_,
                    k_cache.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    v_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.encoder_lens,
                    is_cross_attention=layer.is_cross_attention,
                    scaling=layer.scaling,
                    enable_gqa=use_gqa,
                    causal=False,
                    sliding_window_size=layer.sliding_window_size,
                    full_to_swa_mapping=(
                        self.full_to_swa_index_mapping
                        if self._is_swa_layer(layer)
                        else None
                    ),
                    logit_cap=layer.logit_cap,
                    logit_capping_method=layer.logit_capping_method,
                )
            return attn_output.view(num_tokens, layer.tp_q_head_num * layer.v_head_dim)
        else:
            if save_kv_cache:
                self.token_to_kv_pool.set_kv_buffer(
                    layer, forward_batch.out_cache_loc, k, k_rope
                )
            num_tokens = q.shape[0]
            kv_c = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            k_pe = self.token_to_kv_pool.get_value_buffer(layer.layer_id)

            if self.use_fia:
                if is_fia_nz():
                    kv_c = _reshape_kv_for_fia_nz(
                        kv_c, layer.tp_k_head_num, self.kv_lora_rank, self.page_size
                    )
                    k_pe = _reshape_kv_for_fia_nz(
                        k_pe, layer.tp_k_head_num, self.qk_rope_head_dim, self.page_size
                    )
                else:
                    kv_c = kv_c.view(
                        -1, self.page_size, layer.tp_k_head_num * self.kv_lora_rank
                    )
                    k_pe = k_pe.view(
                        -1, self.page_size, layer.tp_k_head_num * self.qk_rope_head_dim
                    )
                query_len = num_tokens // forward_batch.batch_size
                return self._forward_mla_fia(
                    q,
                    q_rope,
                    kv_c,
                    k_pe,
                    layer,
                    batch_size=forward_batch.batch_size,
                    query_len=query_len,
                    block_table=self.forward_metadata.block_tables,
                    actual_seq_lengths_kv=self.forward_metadata.seq_lens_cpu_list,
                    return_softmax_lse=return_softmax_lse,
                    q_descale=kwargs.get("q_descale"),
                )
            else:
                if return_softmax_lse:
                    raise NotImplementedError(
                        "MLA DCP requires softmax LSE; the selected non-FIA "
                        "MLA decode operator only returns attention output."
                    )
                assert (
                    not self.graph_mode
                )  # _npu_paged_attention_mla not support graph mode
                if q_rope is not None:
                    q = torch.cat([q, q_rope], dim=-1)
                query = q.view(-1, layer.tp_q_head_num, layer.head_dim)
                kv_c_and_k_pe_cache = torch.cat([kv_c, k_pe], dim=-1)
                kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
                    -1,
                    self.page_size,
                    layer.tp_k_head_num,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                )
                attn_output = torch.empty(
                    [num_tokens, layer.tp_q_head_num, self.kv_lora_rank],
                    dtype=q.dtype,
                    device=q.device,
                )
                paged_attention_mla(
                    query=query,
                    key_cache=kv_c_and_k_pe_cache,
                    num_kv_heads=layer.tp_k_head_num,
                    num_heads=layer.tp_q_head_num,
                    scale_value=layer.scaling,
                    block_table=self.forward_metadata.block_tables,
                    context_lens=self.forward_metadata.seq_lens_cpu_int,
                    mla_vheadsize=self.kv_lora_rank,
                    out=attn_output,
                )
            return attn_output.view(num_tokens, layer.tp_q_head_num * self.kv_lora_rank)

    def forward_mixed(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
    ):
        # A mixed batch is a varlen extend batch (decode rows are 1-token
        # extends), so reuse the extend path
        return self.forward_extend(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache,
            q_rope=q_rope,
            k_rope=k_rope,
            topk_indices=topk_indices,
            sinks=sinks,
        )


class AscendAttnMultiStepDraftBackend:
    """
    Wrap multiple Ascend attention backends as one for multiple consecutive
    draft decoding steps
    """

    backend_cls = AscendAttnBackend

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps

        self.attn_backends = []
        for step_id in range(self.speculative_num_steps):
            self.attn_backends.append(
                self.backend_cls(model_runner, speculative_step_id=step_id)
            )
        self.needs_cpu_seq_lens = any(b.needs_cpu_seq_lens for b in self.attn_backends)

    def common_template(self, forward_batch: ForwardBatch, call_fn: int):
        assert forward_batch.spec_info is not None

        for i in range(self.speculative_num_steps - 1):
            call_fn(i, forward_batch)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
        )

        def call_fn(i, _forward_batch):
            self.attn_backends[i].init_forward_metadata_out_graph(
                inner_fb, in_capture=in_capture
            )

        self.common_template(forward_batch, call_fn)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        def call_fn(i, _forward_batch):
            self.attn_backends[i].init_forward_metadata_in_graph(forward_batch)

        self.common_template(forward_batch, call_fn)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        def call_fn(i, forward_batch):
            assert forward_batch.spec_info is not None
            self.attn_backends[i].init_forward_metadata(forward_batch)

        self.common_template(forward_batch, call_fn)

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        for i in range(self.speculative_num_steps):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)
