from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional

import torch

from sglang.kernels.ops.attention.dcp_kernels import create_mla_kv_page_table_for_dcp
from sglang.kernels.ops.attention.metadata import (
    draft_extend_set_metadata,
    normal_decode_set_metadata,
    prepare_swa_spec_page_table_triton,
    prepare_tree_spec_metadata,
)
from sglang.kernels.ops.attention.pa_page_table import _build_pa_page_table
from sglang.kernels.ops.attention.suffix_attention_merge import (
    can_use_fused_suffix_attention_merge,
    merge_suffix_attention_in_place,
)
from sglang.kernels.ops.attention.trtllm_mha_page_table import (
    build_trtllm_mha_page_table,
)
from sglang.kernels.ops.attention.utils import assert_buffer_fits
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_enabled
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    resolve_window_id_space,
    resolve_window_kv_pool,
)
from sglang.srt.layers.attention.graph_utils import padded_extend_real_tokens
from sglang.srt.layers.attention.graph_variants import (
    VERIFY_UNSPLIT,
    VerifyKVGraphVariants,
)
from sglang.srt.layers.attention.kv_shard_hooks import (
    get_kv_shard_pool,
    prepare_kv_shard_forward,
)
from sglang.srt.layers.attention.local_attention import (
    LocalAttentionMetadata,
    LocalAttentionMetadataBuilder,
)
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.cp.base import (
    CPAttentionBackendKind,
    get_cp_strategy,
    is_cp_sharded_padded,
)
from sglang.srt.layers.cp.utils import (
    get_cp_sharded_padded_cache_transfer_indices,
    is_cp_active,
)
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv_cache_dtype import (
    FA4_SM90_FP8_KV_HEAD_DIMS,
    current_device_index,
    fa4_casts_fp8_kv,
    mxfp8_kv_via_bf16,
)
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view, paged_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_memory,
    get_model,
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
)
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    build_ragged_target_verify_geometry,
    ragged_verify_compact_enabled,
)
from sglang.srt.speculative.spec_info import SpecInput
from sglang.srt.utils import get_compiler_backend
from sglang.srt.utils.device import get_device_capability

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing

from sgl_kernel import merge_state_v2


def _load_fa4_kernels(device_capability):
    """FA4 (varlen, kvcache, runtime policy) for this device."""
    if device_capability[0] == 12:
        from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
            flash_attn_varlen_func,
            flash_attn_with_kvcache,
            get_flash_attention_v4_sm120_runtime_policy,
        )

        policy = get_flash_attention_v4_sm120_runtime_policy
    else:
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            flash_attn_varlen_func,
            flash_attn_with_kvcache,
        )

        policy = None
    if get_exec().deterministic.enable_deterministic_inference:
        # Must precede the first FA4 kernel compile, on the fa4 backend and on
        # the fa3 backend's FA4 layers alike.
        from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
            set_batch_invariant,
        )

        set_batch_invariant(True)
    return flash_attn_varlen_func, flash_attn_with_kvcache, policy


def _should_disable_scheduler_metadata_precompute() -> bool:
    return bool(get_parallel().enable_prefill_cp or get_parallel().attn_dp_enabled)


def _mask_empty_dcp_decode_rows(
    o: torch.Tensor, softmax_lse: torch.Tensor, cache_seqlens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # A rank holding no KV for a request must be neutral in the DCP LSE merge.
    empty = cache_seqlens == 0
    o = torch.where(empty[:, None, None], 0.0, o)
    lse = torch.where(empty[:, None], -torch.inf, softmax_lse.T.contiguous())
    return o, lse


logger = logging.getLogger(__name__)


def _forward_splitkv_policy(
    *,
    forward_mode: ForwardMode,
    prefill_num_splits: int,
    decode_num_splits: int,
    target_verify_uses_decode_policy: bool,
    max_seqlen_k: int,
) -> tuple[int, Optional[int]]:
    """Select the runtime-owned split policy and its planning KV length."""
    if forward_mode.is_target_verify() and target_verify_uses_decode_policy:
        # Keep the full page-table bound so even a stale length hint cannot truncate KV.
        if decode_num_splits == 0 and get_capture_attention_variant() == VERIFY_UNSPLIT:
            return 1, max_seqlen_k
        return decode_num_splits, max_seqlen_k
    return prefill_num_splits, None


class FlashAttentionKernels(NamedTuple):
    """Kernels ``FlashAttentionBackend`` calls in place of an FA build. Each call
    gets the arguments of ``flash_attn_varlen_func`` / ``flash_attn_with_kvcache``
    of the FA version the layer is routed to: ``flash_attention_v3`` for
    version 3, ``flash_attention_v4`` for version 4 (in
    ``sglang.kernels.ops.attention``)."""

    varlen_func: Callable
    with_kvcache_func: Callable


@dataclass
class FlashAttentionMetadata:
    """Metadata to be init once in the model forward pass,
    each layer's forward pass can reuse the metadata.

    For each init metadata function, we will try set up them in below order
    """

    # Sequence lengths for the forward batch
    cache_seqlens_int32: torch.Tensor = None
    # Maximum sequence length for query
    max_seq_len_q: int = 1
    # Maximum sequence length for key
    max_seq_len_k: int = 0
    # Cumulative sequence lengths for query
    cu_seqlens_q: torch.Tensor = None
    # Cumulative sequence lengths for key
    cu_seqlens_k: torch.Tensor = None
    # Dummy-tail varlen metadata for the fa_skip_kv_cache path under a piecewise
    # CUDA graph (built once per forward, reused across layers). See forward_extend.
    fa_skip_cu_seqlens_q: torch.Tensor = None
    fa_skip_max_seqlen_q: int = None
    # Packed absolute image ranges for Gemma4 prefill; None for text/decode.
    image_token_ranges: torch.Tensor = None
    # Gemma 4 image masks apply only to sliding-window layers; DiffusionGemma
    # opts out (False) so full-attention layers also attend bidirectionally.
    image_mask_sliding_layers_only: bool = False
    # Window size (typically used by Gemma)
    window_size: tuple = (-1, -1)
    # Page table, the index of KV Cache Tables/Blocks
    page_table: torch.Tensor = None
    # Page table for Sliding Window Attention
    swa_page_table: torch.Tensor = None

    pa_swa_page_table: torch.Tensor = None
    pa_swa_cache_seqlens: torch.Tensor = None
    # full->SWA translated out_cache_loc (SWA KV-store write target)
    swa_out_cache_loc: torch.Tensor = None
    # Precomputed FA3 scheduler metadata (avoids per-layer prepare_varlen_num_blocks)
    scheduler_metadata: torch.Tensor = None
    # Per-forward-pass cache for the FA4 sheared-bias block schedule.
    # Created lazily by the first rel_bias layer; lives as long as this metadata
    # object, which for CUDA-graph captures keeps the buffers owned by the graph.
    rel_bias_prep_cache: Optional[dict] = None

    # Encoder metadata
    # Cumulative sequence lengths for encoder key
    encoder_cu_seqlens_k: torch.Tensor = None
    # Maximum sequence length for encoder key
    encoder_max_seq_len_k: int = 0
    # Sequence lengths for the forward batch
    encoder_lens_int32: torch.Tensor = None
    # Page table for the encoder
    encoder_page_table: torch.Tensor = None

    local_attn_metadata: Optional[LocalAttentionMetadata] = None

    # For sliding window attention topk>1 spec decoding
    swa_spec_metadata: Optional[FlashAttentionMetadata] = None


class FlashAttentionBackend(AttentionBackend):
    """FlashAttention backend implementation.

    Note about the init:
    - If no spec decoding
        - FlashAttentionBackend will be init once when the server starts.
    - If spec decoding
        - FlashAttentionBackend will be init once for the target worker
        - FlashAttentionMultiStepBackend will be once for the draft worker
            - It will spawn num_steps FlashAttentionBackend for the draft worker

    Note about CUDA Graph:
    - We only support CUDA Graph for Decode (Normal Decode and Draft Decode) and Target Verify.
    - We don't support CUDA Graph for Extend and Draft Extend.
    - When server init, init_cuda_graph_state will be called first and then init_cuda_graph_capture will be called.
    - For each forward batch, init_replay_cuda_graph will be called first and then replay the graph.
    """

    needs_cpu_seq_lens: bool = False
    supports_ragged_verify_graph: bool = True

    # Set from the pool type in __init__; the class default keeps the extend
    # metadata guard readable on instances built with __new__ (test stubs).
    _kv_shard_pool: Optional[PageInterleaveKVPoolMixin] = None
    _draft_kv_ring: Optional[DFlashDraftKVRing] = None
    _ring_page_cols: Optional[torch.Tensor] = None

    # The target's window pool/id space for a frozen-KV MTP draft that has none
    # of its own; same __new__ stub reason as above.
    _swa_kv_pool = None
    _swa_space: Optional[IdSpace] = None

    # Chunked-prefix attention reads the stable ForwardBatch cu-seqlens and
    # KV-index buffers directly, so it needs no backend-private replay state.
    supports_full_cuda_graph_chunked_prefix = True

    def canary_physical_rows_refusal(
        self, forward_mode: ForwardMode, *, sub_pool: str = IdSpaceKind.FULL
    ) -> Optional[str]:
        if (
            self.use_mla
            and self.page_size > 1
            and forward_mode.is_extend_without_speculative()
        ):
            if self.fa_impl_ver == 4 and not get_platform().is_sm100_or_sm110:
                return "paged FA4 MLA prefill requires SM100/SM110"
            if (
                not get_schedule().disable_chunked_prefix_cache
                and self.mla_page_log is None
            ):
                return "paged MLA prefill requires a checked token gather"
        return None

    def gather_mla_pages(self, requests, starts, lengths, indptr, out):
        """Check the actual MHA gather against the same table borrowed by the canary."""
        from sglang.kernels.ops.kv_canary.page_gather import gather_mla_pages

        gather_mla_pages(
            self.req_to_token,
            requests,
            starts,
            lengths,
            indptr,
            out,
            self.forward_metadata.page_table,
            self.page_size,
            self.token_to_kv_pool.size + self.page_size,
            self.mla_page_log,
        )

    def physical_rows(self, batch, *, sub_pool: str = IdSpaceKind.FULL):
        meta = getattr(self, "forward_metadata", None)
        if meta is None:
            return None
        if sub_pool == IdSpaceKind.SLIDING_WINDOW:
            return PhysicalRows.table(
                meta.swa_page_table, self.page_size, meta.swa_out_cache_loc
            )
        if sub_pool != IdSpaceKind.FULL:
            return None
        return PhysicalRows.table(meta.page_table, self.page_size)

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        speculative_step_id=0,
        topk=0,
        speculative_num_steps=0,
        fa_impl_ver=3,
        kernels: Optional[FlashAttentionKernels] = None,
    ):
        super().__init__()

        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"

        self.is_encoder_decoder = model_runner.model_config.is_encoder_decoder
        self.forward_metadata: FlashAttentionMetadata = None
        # extra metadata for handling speculative decoding topk > 1, extended draft decode and verify
        self.forward_metadata_spec_decode_expand: FlashAttentionMetadata = None
        self.device = model_runner.device
        self.decode_cuda_graph_metadata = {}
        self.target_verify_metadata = {}
        # Pool refs — captured at construction so they survive deletion of the
        # corresponding ForwardBatch fields.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.kv_cache_dtype_str = model_runner.kv_cache_dtype_str
        self.kv_cache_is_mxfp8 = self.kv_cache_dtype_str == "mxfp8"
        self.page_size = model_runner.page_size
        self.mxfp8_via_bf16 = self.kv_cache_is_mxfp8 and mxfp8_kv_via_bf16(
            platform=get_platform()
        )
        if self.mxfp8_via_bf16 and self.page_size != 128:
            raise ValueError(
                f"MXFP8 KV cache on SM{get_platform().device_sm} requires "
                f"--page-size 128, got {self.page_size}."
            )
        self.max_kv_len = self.req_to_token_pool.row_width
        # Static page-table width (upper bound). The device-side page-table build
        # sizes to this constant, so no runtime host max is needed.
        self.max_num_pages = (self.max_kv_len + self.page_size - 1) // self.page_size
        # Page table is built on-device (build_trtllm_mha_page_table) and the
        # tree mask is preallocated (see VerifyMask), so no
        # seq_lens_cpu / seq_lens_sum D2H sync is ever needed.
        self.needs_cpu_seq_lens = False
        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA
        canary = getattr(model_runner, "canary_manager", None)
        self.mla_page_log = (
            canary.violation_log
            if self.use_mla and self.page_size > 1 and canary is not None
            else None
        )
        self.runner_ids = model_runner.runner_ids
        self.skip_prefill = skip_prefill
        self.attn_cp_size = get_parallel().attn_cp_size
        self._verify_mask = None
        # The worker fetches the tree-mask scratch from the target backend
        # only; draft-side instances must not allocate it.
        self.is_draft_runner = model_runner.is_draft_worker

        # A frozen-KV MTP draft owns a flat pool but its window layers read the
        # target's SWA sub-pool at forward time (target_kv_pool_view), so its
        # window pool comes from the shared resolver, not from its own pool.
        # Every other runner keeps routing from its own pool.
        self._swa_kv_pool = None
        self._swa_space: Optional[IdSpace] = None
        own_window = self.kv_layers.routes_to(IdSpaceKind.SLIDING_WINDOW)
        if (
            not own_window
            and model_runner.is_draft_worker
            and model_runner.spec_algorithm.is_frozen_kv_mtp()
        ):
            self._swa_kv_pool = resolve_window_kv_pool(model_runner)
            self._swa_space = resolve_window_id_space(model_runner, self._swa_kv_pool)
        self.use_sliding_window_kv_pool = own_window or self._swa_kv_pool is not None
        # Where full_to_swa_index_mapping lives, bound once: the resolved target
        # pool for a frozen-KV MTP draft, else the runner's own pool.
        self._swa_mapping_pool = (
            self._swa_kv_pool
            if self._swa_kv_pool is not None
            else self.token_to_kv_pool
        )
        if (
            model_runner.is_draft_worker
            and model_runner.spec_algorithm.is_frozen_kv_mtp()
        ):
            logger.info(
                "FA frozen-KV MTP draft: use_sliding_window_kv_pool=%s "
                "own_window=%s resolved_swa_pool=%s",
                self.use_sliding_window_kv_pool,
                own_window,
                type(self._swa_kv_pool).__name__,
            )

        self._kv_shard_pool = get_kv_shard_pool(self.token_to_kv_pool)
        # begin_shard_extend builds the owner-major gather plan from host-side
        # prefix/final lengths. Normal FA3 metadata is device-only, so opt the
        # sharded variant back into FutureMap's CPU mirror publication.
        self.needs_cpu_seq_lens = self._kv_shard_pool is not None

        self.topk = get_spec().speculative_eagle_topk or 0
        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        if (
            self.speculative_num_draft_tokens is not None
            and model_runner.is_draft_worker
        ):
            self.speculative_num_draft_tokens = model_runner.decode_num_tokens_per_req(
                num_draft_tokens=int(self.speculative_num_draft_tokens)
            )
        self.speculative_step_id = speculative_step_id

        self.local_attn_builder = self._maybe_init_local_attn_builder(model_runner)
        # Read directly by MusaFlashAttentionBackend's copied forward paths.
        self.has_local_attention = self.local_attn_builder is not None
        self.attention_chunk_size = (
            self.local_attn_builder.attention_chunk_size
            if self.local_attn_builder is not None
            else None
        )

        # For each layer, the sliding_window_size can be different. This is only used for preparing SWA metadata.
        # We use `layer.sliding_window_size` to decide whether to use SWA for each layer.
        self.sliding_window_size = model_runner.sliding_window_size
        self.has_swa = (
            self.sliding_window_size is not None and self.sliding_window_size > -1
        )

        self.is_prefill_aware_swa = getattr(model_runner, "prefill_aware_swa", False)
        if self.is_prefill_aware_swa:
            assert self.page_size == 1, (
                "Prefill-aware SWA requires page_size=1, "
                f"got page_size={self.page_size}"
            )
            # Its page-table builder indexes prefill_lens by POOL SLOT,
            # incompatible with the batch-row canonical source.
            assert not self.runner_ids.is_translating, (
                "--enable-unified-memory does not support the prefill-aware "
                "SWA decode mode; disable it for this model."
            )
            # Indexed by raw req_pool_idx values (see the write below and
            # _build_pa_page_table), which range over [0, size] (row 0 is the
            # reserved padding slot) -- so this needs size+1, not size.
            max_req_pool_idx = model_runner.req_to_token_pool.size
            self._pa_swa_prefill_lens = torch.zeros(
                max_req_pool_idx + 1, dtype=torch.int32, device=model_runner.device
            )
            self._pa_swa_max_prefill_len = 0

        # Select version
        self.fa_impl_ver = fa_impl_ver
        if self._use_mla_dcp():
            self.needs_cpu_seq_lens = True
        # FA3 kernels stop at head_dim 256; wider MHA layers (Gemma-4 full
        # attention, 512) run FA4 while the rest of the model stays on FA3.
        # Absorbed MLA is wider too but is a native FA3 path. _ver_for routes
        # per layer; this attribute covers the model-level init decisions.
        model_head_dim = model_runner.model_config.head_dim
        self.fa3_upgrades_to_fa4 = (
            self.fa_impl_ver == 3 and not self.use_mla and model_head_dim > 256
        )
        self._anchor_window_cache = {}
        self._anchor_first_layer = {}
        device_capability = get_device_capability(current_device_index())
        self.device_capability = device_capability
        if self.fa3_upgrades_to_fa4 and device_capability[0] < 9:
            raise ValueError(
                f"The fa3 backend runs head_dim {model_head_dim} layers on FA4, "
                "which requires SM90 or newer for paged KV cache. "
                "Use --attention-backend triton on SM8x."
            )
        # FA4 on SM90 reads an fp8 e4m3 cache with unquantized Q, casting K/V in-kernel.
        # Shared with the DFLASH draft KV dtype resolution, which must agree with it.
        self.fa4_casts_fp8_kv = fa4_casts_fp8_kv(
            kv_cache_dtype=self.kv_cache_dtype,
            kv_cache_dtype_str=self.kv_cache_dtype_str,
            use_mla=self.use_mla,
            device_capability=device_capability,
        )
        if (
            self.fa_impl_ver == 4
            and self.fa4_casts_fp8_kv
            and model_head_dim not in FA4_SM90_FP8_KV_HEAD_DIMS
        ):
            raise ValueError(
                "FA4 on SM90 reads an fp8_e4m3 KV cache only at head_dim 256 or "
                f"512, and this model has head_dim {model_head_dim}. Use a BF16 "
                "KV cache or the fa3 backend."
            )
        if (
            self.fa3_upgrades_to_fa4
            and self.kv_cache_dtype != torch.bfloat16
            and not self.fa4_casts_fp8_kv
        ):
            raise ValueError(
                f"FA4 has no {self.kv_cache_dtype_str} KV cache path on SM90, and "
                f"the fa3 backend runs head_dim {model_head_dim} layers on FA4. "
                "Use a BF16 or fp8_e4m3 KV cache."
            )
        if kernels is None:
            self._init_flash_attention_functions(device_capability)
        else:
            # The FA3 scheduler metadata and FA4 runtime policy are the FA builds'.
            self._get_scheduler_metadata = None
            self._get_fa_runtime_policy = None
            self._fa_kernels = dict.fromkeys((3, 4), kernels)
        self.supports_output_gate = (
            kernels is None
            and self.fa_impl_ver == 4
            and get_platform().is_sm120
            and not self.use_mla
        )

        # Store head info for precomputing FA3 scheduler metadata
        self.head_dim = model_runner.model_config.head_dim
        attention_tp_size = get_parallel().attn_tp_size
        self.num_attention_heads = (
            model_runner.model_config.hf_text_config.num_attention_heads
            // attention_tp_size
        )
        self.num_kv_heads = model_runner.model_config.get_num_kv_heads(
            attention_tp_size
        )
        _softcapping = getattr(
            model_runner.model_config.hf_text_config, "attn_logit_softcapping", None
        )
        self.has_softcap = _softcapping is not None and _softcapping > 0.0

        # num_splits == 0 delegates SplitKV sizing to the selected FA runtime.
        deterministic = get_exec().deterministic.enable_deterministic_inference
        if self._get_fa_runtime_policy is None:
            self.num_splits = 1 if deterministic else 0
            self.decode_num_splits = self.num_splits
            self._decode_uses_static_max_seqlen_k = False
        else:
            runtime_policy = self._get_fa_runtime_policy(
                device_capability=device_capability,
                deterministic=deterministic,
            )
            self.num_splits = runtime_policy.num_splits
            self.decode_num_splits = runtime_policy.decode_num_splits
            self._decode_uses_static_max_seqlen_k = (
                runtime_policy.decode_uses_static_max_seqlen_k
            )
        # Set (never getattr'd) so forward_extend can identity-check "is this the
        # full-CG prefill metadata?" to disable the pointer-keyed shear-bias
        # block-schedule cache (see forward_extend rel_bias handling).
        self.full_cg_prefill_metadata = None

        # Keep raw-K/V prefill opt-in aligned with the flag that installs the
        # no-op KV pool. Without it, embedding requests use paged attention.
        # Internal auto-enables (e.g. EmbeddingGemma) also set this flag.
        # Restricted to non-MLA backends: the read-skip elif lives inside the
        # `if not self.use_mla:` branch in forward_extend, while the write-skip
        # guard wraps both set_kv_buffer and set_mla_kv_buffer. Without this
        # gate, MLA + is_embedding would skip the write but still read stale
        # cache via get_key_buffer in the absorbed-MLA path.
        self.fa_skip_kv_cache = (
            get_schedule().prefill_only_disable_kv_cache
            and get_model().is_embedding
            and get_schedule().chunked_prefill_size == -1
            and get_memory().disable_radix_cache
            and not self.use_mla
        )
        # FA4 varlen at head_dim 512 is not validated on that path.
        if self.fa3_upgrades_to_fa4 and self.fa_skip_kv_cache:
            raise ValueError(
                f"The fa3 backend runs head_dim {model_head_dim} layers on FA4, "
                "which the embedding no-KV-cache path does not support. Enable "
                "chunked prefill or the radix cache, or use the fa4 backend."
            )

        # Skip the FA3 scheduler_metadata precompute (PR #21104) when distributed
        # attention modes can change live cache_seqlens/num_splits across ranks.
        # A stale precomputed buffer can lead to an OOB read in the split-KV
        # combine kernel (flash_fwd_combine_launch_template.h:52). Leaving
        # scheduler_metadata unset uses the existing per-layer metadata path.
        self._disable_scheduler_metadata_precompute = (
            _should_disable_scheduler_metadata_precompute()
        )

    def get_decode_graph_variants(
        self, capture_forward_mode: ForwardMode, captured_req_width: int
    ) -> VerifyKVGraphVariants | None:
        if (
            capture_forward_mode != ForwardMode.TARGET_VERIFY
            or self.is_draft_runner
            or self.fa_impl_ver != 4
            or not self._decode_uses_static_max_seqlen_k
            or get_platform().device_sm != 120
            or self.decode_num_splits != 0
            # Compact graphs use token tiers and can replay with a different slot count.
            or ragged_verify_compact_enabled()
            or self.topk > 1
            or self.use_mla
            or self.kv_cache_dtype != torch.bfloat16
            or self.attn_cp_size > 1
            or self.is_encoder_decoder
            or megakernel_enabled()
        ):
            return None

        from sglang.kernels.arch import current_arch
        from sglang.kernels.ops.attention.fa4_sm120.policy import (
            LOW_HD_DECODE_MIN_VISIBLE_K,
            LOW_HD_DECODE_SHAPES,
            LOW_HD_DECODE_TILE_N,
            LOW_HD_VERIFY_MAX_SEQLEN_Q,
            low_hd_verify_split_batch_limit,
        )

        if (
            (self.head_dim, self.head_dim) not in LOW_HD_DECODE_SHAPES
            or not 1 < captured_req_width <= LOW_HD_VERIFY_MAX_SEQLEN_Q
            or self.max_kv_len <= LOW_HD_DECODE_MIN_VISIBLE_K
        ):
            return None
        limit = low_hd_verify_split_batch_limit(
            num_sms=current_arch().num_sms,
            num_q_heads=self.num_attention_heads,
            num_kv_heads=self.num_kv_heads,
            query_len=captured_req_width,
        )
        if not limit:
            return None
        # On SM120 the combine costs more than the second KV tile.
        return VerifyKVGraphVariants(
            max_unsplit_kv=2 * LOW_HD_DECODE_TILE_N,
            capture_sizes=frozenset(range(1, limit + 1)),
        )

    def _init_flash_attention_functions(self, device_capability):
        if self.fa_impl_ver == 3:
            from sgl_fa3 import get_scheduler_metadata

            from sglang.kernels.ops.attention.flash_attention_v3 import (
                flash_attn_varlen_func,
                flash_attn_with_kvcache,
            )

            self._get_scheduler_metadata = get_scheduler_metadata
            self._get_fa_runtime_policy = None
            self._fa_kernels = {3: (flash_attn_varlen_func, flash_attn_with_kvcache)}
            if self.fa3_upgrades_to_fa4:
                self._fa_kernels[4] = _load_fa4_kernels(device_capability)[:2]
        elif self.fa_impl_ver == 4:
            flash_attn_varlen_func, flash_attn_with_kvcache, policy = _load_fa4_kernels(
                device_capability
            )
            self._get_fa_runtime_policy = policy
            self._get_scheduler_metadata = None
            self._fa_kernels = {4: (flash_attn_varlen_func, flash_attn_with_kvcache)}
        else:
            raise ValueError(f"Invalid version: {self.fa_impl_ver=}")

    # Every kernel call goes through these two with the layer's version from
    # _ver_for; a subclass swaps the FA build in self._fa_kernels.
    def flash_attn_varlen_func(self, *args, ver: int, **kwargs):
        return self._fa_kernels[ver][0](*args, **kwargs)

    def flash_attn_with_kvcache(self, *args, ver: int, **kwargs):
        # The FP8 k/v descales are one per-layer scalar expanded over the request
        # batch (prepare_paged_mha_query), but the kernel takes one row per
        # sequence of its own call. Calls on another batch layout (the expanded
        # suffix of a topk > 1 target verify, SWA speculative metadata, local
        # attention) get the same scalar at their own row count.
        k_descale = kwargs.get("k_descale")
        cu_seqlens_q = kwargs.get("cu_seqlens_q")
        if k_descale is not None and cu_seqlens_q is not None:
            batch = cu_seqlens_q.shape[0] - 1
            if k_descale.shape[0] != batch:
                kwargs["k_descale"] = k_descale[:1].expand(batch, -1)
                kwargs["v_descale"] = kwargs["v_descale"][:1].expand(batch, -1)
        return self._fa_kernels[ver][1](*args, **kwargs)

    def _ver_for(self, layer: RadixAttention, *, needs_fa4: bool = False) -> int:
        # FA3 kernels stop at head_dim 256; image masks exist only in FA4.
        # Absorbed MLA reports head_dim 576 but runs FA3 at 64 + qv 512.
        if (
            self.fa_impl_ver == 3
            and not self.use_mla
            and (needs_fa4 or max(layer.head_dim, layer.v_head_dim) > 256)
        ):
            return 4
        return self.fa_impl_ver

    def fp8_query_dtype(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> Optional[torch.dtype]:
        # Mirrors prepare_paged_mha_query's quantize_q for an FA3 layer. Decode
        # only: a prefill CUDA graph captured on text is also replayed for image
        # batches, which send every layer to FA4, and FA4 takes an unquantized
        # 16-bit q there.
        if (
            not forward_batch.forward_mode.is_decode()
            or self.kv_cache_dtype_str == "auto"
            or self.kv_cache_is_mxfp8
            # the RoPE q_out path writes e4m3 only; e5m2 keeps the cast here
            or self.kv_cache_dtype != torch.float8_e4m3fn
            or self._ver_for(layer) != 3
            or layer.head_dim > 256
            or layer.is_cross_attention
            or get_spec().speculative_algorithm is not None
        ):
            return None
        return self.kv_cache_dtype

    def _maybe_init_local_attn_builder(
        self, model_runner: ModelRunner
    ) -> Optional[LocalAttentionMetadataBuilder]:
        if not model_runner.model_config.is_local_attention_model:
            return None
        # Local attention re-translates metadata.page_table through the static
        # full->swa map, which is meaningless on the unified pool's physical tables.
        assert not self.runner_ids.is_translating, (
            "--enable-unified-memory does not support local-attention models "
            "on the fa3/fa4 backend."
        )
        assert model_runner.attention_chunk_size is not None, (
            "Attention chunk size is required for local attention"
        )
        return LocalAttentionMetadataBuilder(
            attention_chunk_size=model_runner.attention_chunk_size,
            page_size=self.page_size,
            req_to_token_row_width=self.max_kv_len,
            device=self.device,
            swa_translate=(self._swa_ids if self.use_sliding_window_kv_pool else None),
        )

    def _compute_scheduler_metadata(
        self, batch_size, max_seq_len_k, cache_seqlens, cu_seqlens_q
    ):
        """Compute FA3 scheduler metadata for decode.

        Returns the scheduler_metadata tensor, or None if not applicable.
        """
        if self._get_scheduler_metadata is None or self.use_mla:
            return None
        if self._disable_scheduler_metadata_precompute:
            return None
        # Sized from the model-level head_dim, which FA3 rejects above 256; the
        # only consumers (non-SWA layers) run FA4 then anyway.
        if self.fa3_upgrades_to_fa4:
            return None
        # Always use window_size=(-1, -1) because scheduler_metadata is only
        # consumed by non-SWA layers (SWA layers skip it in forward_decode).
        return self._get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=1,
            max_seqlen_k=max_seq_len_k,
            num_heads=self.num_attention_heads,
            num_heads_k=self.num_kv_heads,
            headdim=self.head_dim,
            cache_seqlens=cache_seqlens,
            qkv_dtype=self.kv_cache_dtype,
            cu_seqlens_q=cu_seqlens_q,
            page_size=self.page_size,
            causal=True,
            has_softcap=self.has_softcap,
            num_splits=self.num_splits,
        )

    def validate_elastic_cuda_graph_recapture(self) -> None:
        if self.use_mla and self.fa_impl_ver != 3:
            raise ValueError(
                "Elastic EP CUDA graph recapture with MLA requires FlashAttention 3."
            )

    def _mxfp8_sf_kwargs(self, layer, forward_batch, q_descale=None):
        """Block-scaled UE8M0 scale factors for the FA4 MXFP8 attention path.

        The pool stores K/V scales interleaved in the FA4 BlockScaledBasicChunk
        layout (page_size==128) as sfk/sfv; the per-token Q scales (q_descale
        from the model layer) ride along as sfq. All three drive the kernel's
        block-scaled QK^T (mxf8f6f4) and in-kernel V dequant."""
        if not self.kv_cache_is_mxfp8:
            return {}
        if self.mxfp8_via_bf16:
            if q_descale is not None:
                raise RuntimeError(
                    "MXFP8 KV cache on SM90 / SM120 attends with a BF16 query; FA4 "
                    "reads a BF16 copy of the cache, so Q must not be quantized."
                )
            return {}
        if self.fa_impl_ver != 4:
            raise RuntimeError("MXFP8 KV cache requires the FA4 backend.")
        if q_descale is None:
            raise RuntimeError(
                "MXFP8 KV cache requires per-token Q scales (q_descale) from "
                "the attention layer for the block-scaled QK^T path."
            )
        # qk_sf_vec_size / v_sf_vec_size default to 32 inside the FA4 interface
        # when sf tensors are given, so they don't need to be passed here (the
        # flash_attn_with_kvcache / varlen wrappers don't forward them anyway).
        k_sf, v_sf = self.kv_layers.read(layer.layer_id).kv_scales()
        return {"sfq": q_descale, "sfk": k_sf, "sfv": v_sf}

    def _mxfp8_kv_scales(self, layer):
        if not self.kv_cache_is_mxfp8:
            return {}
        k_scale, v_scale = self.kv_layers.read(layer.layer_id).kv_scales()
        return {"k_scale": k_scale, "v_scale": v_scale}

    def _mxfp8_bf16_kv_cache(
        self, *, layer, page_table, cache_seqlens, cu_seqlens_q, window_left
    ):
        from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import (
            mxfp8_dequant_paged,
        )

        kv_layer = self.kv_layers.read(layer.layer_id)
        k_out, v_out = kv_layer.dequant_workspace()
        k_cache, v_cache = kv_layer.kv()
        k_scale, v_scale = kv_layer.kv_scales()
        mxfp8_dequant_paged(
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=k_scale,
            v_scale=v_scale,
            k_out=k_out,
            v_out=v_out,
            page_table=page_table,
            seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            window_left=window_left,
        )
        return (
            paged_kv_view(
                buf=k_out,
                page_size=self.page_size,
                head_num=layer.tp_k_head_num,
                head_dim=layer.head_dim,
            ),
            paged_kv_view(
                buf=v_out,
                page_size=self.page_size,
                head_num=layer.tp_v_head_num,
                head_dim=layer.v_head_dim,
            ),
        )

    def _capture_unified_verify_metadata(self, forward_batch: ForwardBatch) -> bool:
        # Fixed-width verify uses only capture-stable request/length buffers.
        # Ragged layouts and encoder offsets still use their eager builders.
        return (
            forward_batch.forward_mode.is_target_verify()
            and self.fa_impl_ver == 4
            and self.runner_ids.reads_are_translated
            and self.topk <= 1
            and forward_batch.encoder_lens is None
            and forward_batch.ragged_verify_layout is None
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        if self._capture_unified_verify_metadata(forward_batch):
            metadata = self.target_verify_metadata[forward_batch.batch_size]
            runner_ids = self.runner_ids
            swa = runner_ids.space(IdSpaceKind.SLIDING_WINDOW)
            normal_decode_set_metadata(
                metadata.cache_seqlens_int32,
                metadata.cu_seqlens_k,
                metadata.page_table,
                self.req_to_token,
                forward_batch.req_pool_indices,
                self.max_num_pages,
                forward_batch.seq_lens,
                self.speculative_num_draft_tokens,
                self.page_size,
                metadata.swa_page_table,
                full_v2p=runner_ids.space(IdSpaceKind.FULL).read_mapping(),
                swa_v2p=None if swa is None else swa.read_mapping(),
                zero_tail=True,
            )
            return
        # Single-CG has no Python between steps, so one capturable kernel updates
        # the persistent metadata.
        if not forward_batch.forward_mode.is_draft_extend_v2():
            return
        if self.runner_ids.is_translating:
            # The draft-extend runners record this call unconditionally; a
            # translating backend rebuilds these tables out of graph, and a
            # captured req_to_token gather would overwrite them with virtual ids.
            return
        bs = forward_batch.batch_size
        metadata = self.draft_extend_metadata[bs]
        mapping = self._in_graph_full_to_swa_index_mapping()
        draft_extend_set_metadata(
            cache_seqlens_int32=metadata.cache_seqlens_int32,
            cu_seqlens_k=metadata.cu_seqlens_k,
            cu_seqlens_q=metadata.cu_seqlens_q,
            page_table=metadata.page_table,
            req_to_token=self.req_to_token,
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            seq_lens=forward_batch.seq_lens[:bs],
            extend_seq_lens=forward_batch.extend_seq_lens[:bs],
            page_size=self.page_size,
            full_to_swa_index_mapping=mapping,
            swa_page_table=metadata.swa_page_table if mapping is not None else None,
            out_cache_loc=(
                forward_batch.out_cache_loc if mapping is not None else None
            ),
            swa_out_cache_loc=(
                metadata.swa_out_cache_loc if mapping is not None else None
            ),
        )

    @property
    def supports_draft_extend_metadata_staging(self) -> bool:
        if self.topk != 1:
            return False
        runner_ids = self.runner_ids
        if runner_ids.is_translating:
            return runner_ids.reads_are_translated
        return self.draft_extend_metadata_captured_in_graph()

    def stage_draft_extend_metadata(self, forward_batch: ForwardBatch):
        self.forward_metadata = self.draft_extend_metadata[forward_batch.batch_size]
        self.forward_metadata.max_seq_len_k = self.max_kv_len
        self.forward_metadata_spec_decode_expand = None
        if self.runner_ids.is_translating:
            self._stage_translated_draft_extend_metadata(forward_batch)
        else:
            self.init_forward_metadata_in_graph(forward_batch)

    def _stage_translated_draft_extend_metadata(self, forward_batch: ForwardBatch):
        """The tables a translating backend's draft-extend graphs read, from the
        cycle's plan. Every step of a draft chain extends the same window, so
        one staging serves all of the cycle's replays."""
        bs = forward_batch.batch_size
        metadata = self.forward_metadata
        draft_extend_set_metadata(
            cache_seqlens_int32=metadata.cache_seqlens_int32,
            cu_seqlens_k=metadata.cu_seqlens_k,
            cu_seqlens_q=metadata.cu_seqlens_q,
            page_table=metadata.page_table[:, :0],
            req_to_token=self.req_to_token,
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            seq_lens=forward_batch.seq_lens[:bs],
            extend_seq_lens=forward_batch.extend_seq_lens[:bs],
            page_size=self.page_size,
        )
        runner_ids = self.runner_ids
        plan = forward_batch.iteration_ids
        runner_ids.copy_page_table(plan, out=metadata.page_table)
        if not self.use_sliding_window_kv_pool:
            return
        if metadata.swa_page_table is not None:
            runner_ids.copy_page_table(
                plan, out=metadata.swa_page_table, kind=IdSpaceKind.SLIDING_WINDOW
            )
        self._refill_swa_write_locations(forward_batch, in_capture=False)

    def _in_graph_full_to_swa_index_mapping(self) -> Optional[torch.Tensor]:
        # The in-graph SWA translation needs a static pool's raw mapping
        # tensor; a translating runner's window ids go through its allocator's
        # tables on the eager rebuild path.
        if not self.use_sliding_window_kv_pool or self.runner_ids.is_translating:
            return None
        return self._swa_full_to_swa_index_mapping()

    def _swa_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids`` as the window sub-pool indexes them. A runner whose own
        pool has no window sub-pool (a frozen-KV MTP draft) maps through the
        resolved target pool's space."""
        if self._swa_space is not None:
            return self._swa_space.ids(ids)
        return self.runner_ids.ids_in(IdSpaceKind.SLIDING_WINDOW, ids)

    def _swa_full_to_swa_index_mapping(self) -> Optional[torch.Tensor]:
        return getattr(self._swa_mapping_pool, "full_to_swa_index_mapping", None)

    def draft_extend_metadata_captured_in_graph(self) -> bool:
        # A translating backend rebuilds out of graph: the captured gather
        # would bake raw req_to_token (virtual) ids into the page table.
        if self.runner_ids.is_translating:
            return False
        return (
            not self.use_sliding_window_kv_pool
            or self._swa_full_to_swa_index_mapping() is not None
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        """Dispatch full-CG metadata: plain EXTEND (prefill) vs decode modes."""
        forward_mode = forward_batch.forward_mode
        if self._use_mla_dcp():
            if not forward_mode.is_decode_or_idle():
                raise NotImplementedError(
                    "FA3 MLA DCP requires eager prefill and does not support speculative decoding."
                )
            self._init_mla_dcp_metadata(forward_batch, in_graph=True)
            return
        if forward_mode.is_extend() and not (
            forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
            or forward_mode.is_dllm_extend()
        ):
            self._init_full_cg_prefill_metadata(forward_batch, in_capture)
        else:
            self._init_full_cg_decode_metadata(forward_batch, in_capture)

    def _get_swa_write_locations(self, forward_batch: ForwardBatch):
        """This step's sliding-window write ids: the plan's, sliced per
        draft step the way `out_cache_loc` is."""
        if self._swa_kv_pool is not None:
            # No window write space (a frozen-KV MTP draft reads, never writes).
            return None
        locations = self.runner_ids.write_ids(forward_batch, IdSpaceKind.SLIDING_WINDOW)
        if (
            locations is not None
            and forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is not None
            and self.topk > 0
            and self.speculative_num_steps > 1
        ):
            locations = per_step_draft_out_cache_loc(
                locations,
                forward_batch.batch_size,
                self.topk,
                self.speculative_num_steps,
            )[self.speculative_step_id]
        return locations

    def _refill_swa_write_locations(
        self, forward_batch: ForwardBatch, *, in_capture: bool
    ) -> None:
        """Refill the SWA write-target buffer (bound as a metadata view in
        _bind_metadata_buffers) from the live out_cache_loc before replay."""
        swa_out_cache_loc = self._get_swa_write_locations(forward_batch)
        if swa_out_cache_loc is None:
            # A frozen-KV MTP draft reads the target's window pool, never writes it.
            return
        n = swa_out_cache_loc.shape[0]
        assert_buffer_fits(
            n,
            self.cuda_graph_swa_out_cache_loc.shape[0],
            "full decode SWA write locations",
        )
        self.cuda_graph_swa_out_cache_loc[n:].zero_()
        if in_capture:
            self.cuda_graph_swa_out_cache_loc[:n].zero_()
        else:
            self.cuda_graph_swa_out_cache_loc[:n].copy_(swa_out_cache_loc)

    def _init_full_cg_decode_metadata(
        self, forward_batch: ForwardBatch, in_capture: bool
    ):
        """Capture/replay metadata for the decode-runner full-CG modes
        (decode / idle / target_verify / draft_extend)."""
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        encoder_lens = forward_batch.encoder_lens
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)

        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            self._refill_swa_write_locations(forward_batch, in_capture=in_capture)

        if self._capture_unified_verify_metadata(forward_batch):
            if in_capture:
                self._bind_metadata_buffers(
                    bs,
                    forward_batch.positions.numel(),
                    encoder_lens,
                    forward_mode,
                    spec_info,
                    seq_lens.device,
                )
            self.forward_metadata = self.target_verify_metadata[bs]
            self.forward_metadata_spec_decode_expand = None
            # The runner records the device-side update at the start of the
            # model graph. Do not populate a live plan's read-table cache with
            # this graph-owned buffer: another bucket can overwrite it later.
            return

        if in_capture:
            num_tokens = forward_batch.positions.numel()
            seq_lens_cpu = seq_lens.cpu()
            self._bind_metadata_buffers(
                bs,
                num_tokens,
                encoder_lens,
                forward_mode,
                spec_info,
                seq_lens.device,
            )

            if (
                forward_mode.is_decode_or_idle()
                and spec_info is not None
                and self.topk > 1
            ):
                # topk>1 draft decode: replay needs out_cache_loc which capture doesn't have;
                # set forward_metadata directly and let actual CUDA graph replay fill data.
                self.forward_metadata = self.draft_decode_metadata_topk_normal[bs]
                self.forward_metadata_spec_decode_expand = (
                    self.draft_decode_metadata_topk_expand[bs]
                )
                return

            if forward_mode.is_target_verify() and self.topk > 1:
                # topk>1 target verify: replay needs spec_info.positions and .custom_mask
                # which are not populated at capture time.
                self.forward_metadata = self.target_verify_metadata_topk_normal[bs]
                self.forward_metadata_spec_decode_expand = (
                    self.target_verify_metadata_topk_expand[bs]
                )
                return

            self._apply_cuda_graph_metadata(
                plan=forward_batch.iteration_ids,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                encoder_lens=encoder_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                ragged_verify_layout=forward_batch.ragged_verify_layout,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=out_cache_loc,
            )

            if forward_mode.is_decode_or_idle() and spec_info is None:
                # Local attention and scheduler metadata require capture-time slice sizing.
                # Both depend on data already filled by replay above.
                metadata = self.decode_cuda_graph_metadata[bs]
                if self._decode_uses_static_max_seqlen_k:
                    # FA4 bakes its N-tile grid and SplitKV specialization into
                    # the graph. Capture against the full replay bound, not the
                    # padded seq-len fill value (1), or a later long-context
                    # replay would leave K/V tiles uncovered.
                    metadata.max_seq_len_k = self.max_kv_len
                if self.local_attn_builder is not None:
                    metadata.local_attn_metadata = (
                        self.local_attn_builder.build_for_capture(
                            metadata,
                            bs,
                            buffers=self.decode_cuda_graph_local_attn_metadata,
                        )
                    )
                if self._sched_meta_buf is not None:
                    sched = self._compute_scheduler_metadata(
                        bs,
                        max(metadata.max_seq_len_k, 1),
                        metadata.cache_seqlens_int32,
                        metadata.cu_seqlens_q,
                    )
                    if sched is not None:
                        n = sched.shape[0]
                        self._sched_meta_buf[:n] = sched
                        self._sched_meta_buf[n:] = 0
                        metadata.scheduler_metadata = self._sched_meta_buf[:n]

            if forward_mode.is_draft_extend_v2():
                # CUDA graph bakes max_seq_len_q as a constant. replay() sets it to
                # max(num_accept_tokens_cpu) which is None/empty at capture time,
                # falling back to 1. Restore the correct upper bound so the kernel
                # sees num_tokens_per_req (not 1) for all replays of this graph.
                self.forward_metadata.max_seq_len_q = num_tokens // bs
        else:
            # A stale non-None seq_lens_cpu buffer would under-size max_seq_pages
            # (stale page-table rows -> OOB); force None under sync-free.
            self._apply_cuda_graph_metadata(
                plan=forward_batch.iteration_ids,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                encoder_lens=encoder_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                ragged_verify_layout=forward_batch.ragged_verify_layout,
                seq_lens_cpu=(
                    forward_batch.seq_lens_cpu if self.needs_cpu_seq_lens else None
                ),
                out_cache_loc=out_cache_loc,
            )

    def _init_full_cg_prefill_metadata(
        self, forward_batch: ForwardBatch, in_capture: bool
    ):
        """Capture/replay metadata for plain EXTEND under full prefill CUDA
        graph. Mirrors the eager extend branch of init_forward_metadata, with
        three capture-contract differences:

        - all tensors live in dedicated preallocated buffers (the captured
          kernels hold their addresses; refilled in place each replay);
        - cu_seqlens_q always gets its own buffer (the eager no-prefix path
          aliases it to cu_seqlens_k — under capture that would permanently
          weld q to the k buffer and break prefix replays);
        - max_seq_len_q / max_seq_len_k are baked at capture as upper bounds
          (the bucket's num_tokens / max_kv_len): the kernel reads real
          work extents from the cu_seqlens / cache_seqlens device buffers.
        """
        bs = forward_batch.batch_size
        if in_capture and getattr(self, "full_cg_prefill_metadata", None) is None:
            device = forward_batch.seq_lens.device
            m = FlashAttentionMetadata()
            m.cache_seqlens_int32 = torch.zeros((bs,), dtype=torch.int32, device=device)
            m.cu_seqlens_q = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
            m.cu_seqlens_k = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
            # Block table sized in PAGES. For page_size == 1 max_num_pages ==
            # max_kv_len, so this reduces to the per-token layout.
            m.page_table = torch.zeros(
                (bs, self.max_num_pages), dtype=torch.int32, device=device
            )
            # Page-start token offsets for the strided block-table gather. For
            # page_size == 1 this is arange(max_kv_len) and the gather + //1
            # below reduces to the plain per-token req_to_token copy.
            self.full_cg_prefill_strided_indices = torch.arange(
                0, self.max_kv_len, self.page_size, device=device
            )
            # SWA (hybrid sliding-window) buffers, mirroring the eager extend
            # path: a page-strided SWA block table + SWA-translated write
            # locations. The out-cache buffer is pointer-stable (sized to an
            # upper bound) so captured graphs keep a valid address; each replay
            # refills a [:num_tokens] view.
            if self.use_sliding_window_kv_pool:
                assert forward_batch.out_cache_loc is not None
                m.swa_page_table = torch.zeros(
                    (bs, self.max_num_pages), dtype=torch.int32, device=device
                )
                self.full_cg_prefill_swa_out_cache_loc = torch.zeros(
                    (forward_batch.out_cache_loc.shape[0],),
                    dtype=torch.int64,
                    device=device,
                )
            self.full_cg_prefill_metadata = m
        m = self.full_cg_prefill_metadata
        assert m is not None and bs == m.cache_seqlens_int32.shape[0], (
            "full-CG prefill metadata must be created at capture with the same "
            "fixed request-slot count used at replay"
        )

        seq_lens = forward_batch.seq_lens[:bs]
        m.cache_seqlens_int32.copy_(seq_lens)
        m.cu_seqlens_k[1:].copy_(torch.cumsum(seq_lens, dim=0))
        m.cu_seqlens_q[1:].copy_(
            torch.cumsum(forward_batch.extend_seq_lens[:bs], dim=0)
        )
        translating = self.runner_ids.is_translating
        max_seq_len_k = int(forward_batch.seq_lens_cpu[:bs].max().item())
        if translating:
            # Unified pool: the plan's page table, physical page ids from this
            # iteration's v2p, copied into these capture-stable buffers.
            self.runner_ids.copy_page_table(
                forward_batch.iteration_ids, out=m.page_table
            )
            if self.use_sliding_window_kv_pool:
                self.runner_ids.copy_page_table(
                    forward_batch.iteration_ids,
                    out=m.swa_page_table,
                    kind=IdSpaceKind.SLIDING_WINDOW,
                )
        elif max_seq_len_k > 0:
            # Build the block table like the eager extend branch: take every
            # page_size-th token slot from req_to_token and divide by page_size.
            # Identity for page_size == 1 (strided is 0..max_seq_len_k-1, //1).
            max_seq_pages = (max_seq_len_k + self.page_size - 1) // self.page_size
            page_indices = self.req_to_token[
                forward_batch.req_pool_indices[:bs, None],
                self.full_cg_prefill_strided_indices[:max_seq_pages],
            ]
            if is_cp_sharded_padded():
                # Project cache rows to this rank's local rows; null rows stay.
                page_indices = get_cp_sharded_padded_cache_transfer_indices(
                    page_indices
                )
            m.page_table[:, :max_seq_pages].copy_(page_indices // self.page_size)
            if self.use_sliding_window_kv_pool:
                # SWA block table: translate the page-start full slots to their
                # SWA cache locations, then reduce to SWA page indices.
                swa_starts = self._swa_ids(page_indices)
                m.swa_page_table[:, :max_seq_pages].copy_(swa_starts // self.page_size)
        if (
            self.use_sliding_window_kv_pool
            and forward_batch.out_cache_loc is not None
            and self._swa_kv_pool is None
        ):
            # SWA write targets for the new tokens (KVWriteLoc.window_locs), refilled
            # into the pointer-stable buffer and bound as a [:num_tokens] view.
            num_out = forward_batch.out_cache_loc.shape[0]
            assert_buffer_fits(
                num_out,
                self.full_cg_prefill_swa_out_cache_loc.shape[0],
                "full-CG prefill SWA write-location buffer",
            )
            if in_capture:
                # The runner-built capture batch writes the page-0 sink.
                self.full_cg_prefill_swa_out_cache_loc[:num_out].zero_()
            else:
                self.full_cg_prefill_swa_out_cache_loc[:num_out].copy_(
                    self.runner_ids.write_ids(forward_batch, IdSpaceKind.SLIDING_WINDOW)
                )
            # Captured kernels read the full bucket. Route its inactive tail to
            # SWA's zero dummy slot to prevent stale writes into live slots.
            self.full_cg_prefill_swa_out_cache_loc[num_out:].zero_()
            m.swa_out_cache_loc = self.full_cg_prefill_swa_out_cache_loc[:num_out]
        if in_capture:
            # Baked into the captured kernel launches; upper bounds only.
            m.max_seq_len_q = forward_batch.positions.numel()
            m.max_seq_len_k = self.max_kv_len
        self.forward_metadata = m

    def set_draft_kv_ring(self, ring: DFlashDraftKVRing) -> None:
        if (
            not ring.paged
            or self.use_mla
            or self.use_sliding_window_kv_pool
            or self.runner_ids.is_translating
            or self._kv_shard_pool is not None
            or self.is_prefill_aware_swa
            or self.topk > 1
        ):
            raise ValueError(
                "FlashAttention reads only a paged ring on a plain MHA pool with topk 1."
            )
        self._draft_kv_ring = ring
        self._ring_page_cols = (
            torch.arange(self.max_num_pages, device=self.device) % ring.pages_per_req
        ).to(torch.int32)

    def _ring_seq_lens(
        self,
        forward_mode: ForwardMode,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        # The draft only runs TARGET_VERIFY; other modes (warmup, idle) just
        # stay inside the ring through its page table.
        ring = self._draft_kv_ring
        if ring is None or not forward_mode.is_target_verify():
            return seq_lens
        return ring.relative_seq_lens(req_pool_indices, seq_lens)

    def _fill_ring_page_table(
        self, req_pool_indices: torch.Tensor, page_table: torch.Tensor
    ) -> None:
        cols = self._ring_page_cols
        width = page_table.shape[1]
        if width > cols.numel():
            # Eager verify tables can run past max_num_pages by the draft block.
            cols = (
                torch.arange(width, device=cols.device)
                % self._draft_kv_ring.pages_per_req
            ).to(torch.int32)
        self._draft_kv_ring.fill_page_table(req_pool_indices, cols[:width], page_table)

    def _spec_read_seq_len_delta(
        self, forward_mode: ForwardMode, spec_info: Optional[SpecInput]
    ) -> int:
        """Columns past ``seq_lens`` this mode's whole-sequence read covers;
        the translated table must reach ``cache_seqlens``.

        Zero for the prefix-only shapes: normal decode/extend, the topk>1
        split (drafts read via the expand metadata), draft-extend (whose lens
        already include the window) and its idle batch. The ragged verify
        layout's per-row lens are bounded by the draft window, so the same
        delta bounds it."""
        if spec_info is None:
            return 0
        if forward_mode.is_target_verify() and self.topk <= 1:
            return self.speculative_num_draft_tokens
        if (
            forward_mode.is_decode_or_idle()
            and self.topk <= 1
            and self.speculative_num_steps > 0
        ):
            return self.speculative_step_id + 1
        return 0

    def _use_mla_dcp(self) -> bool:
        if not (
            getattr(self, "use_mla", False) and getattr(self, "fa_impl_ver", None) == 3
        ):
            return False
        parallel = get_parallel()
        try:
            return bool(parallel.dcp_enabled)
        except (RuntimeError, ValueError):
            return False

    @property
    def requires_eager_metadata(self) -> bool:
        # The DCP fill grid depends on the live host sequence lengths.
        return self._use_mla_dcp()

    def _fill_mla_dcp_decode_page_table(
        self, page_table, req_pool_indices, local_seq_lens
    ):
        parallel = get_parallel()
        pages_per_block = 128
        blocks = max(1, (page_table.shape[1] + pages_per_block - 1) // pages_per_block)
        runner_ids = self.runner_ids
        v2p = (
            runner_ids.space(IdSpaceKind.FULL).read_v2p
            if runner_ids.is_translating
            else None
        )
        create_mla_kv_page_table_for_dcp[(page_table.shape[0], blocks)](
            self.req_to_token,
            req_pool_indices,
            local_seq_lens,
            page_table,
            v2p,
            self.req_to_token.stride(0),
            page_table.stride(0),
            PHYSICAL_PAGE_SIZE=self.page_size,
            DCP_SIZE=parallel.attn_dcp_size,
            DCP_RANK=parallel.attn_dcp_rank,
            PAGES_PER_BLOCK=pages_per_block,
            HAS_V2P=v2p is not None,
        )

    def _mla_dcp_decode_graph_metadata(
        self, bs: int, *, pages: int, max_local: int
    ) -> FlashAttentionMetadata:
        metadata = self.decode_cuda_graph_metadata.get(bs)
        if metadata is None:
            # Views of the max_bs decode buffers; DCP never runs the plain
            # decode graph path that also uses them.
            buffers = self.decode_cuda_graph_metadata
            metadata = FlashAttentionMetadata(
                cache_seqlens_int32=buffers["cache_seqlens"][:bs],
                cu_seqlens_q=buffers["cu_seqlens_q"][: bs + 1],
                cu_seqlens_k=buffers["cu_seqlens_k"][: bs + 1],
                page_table=buffers["page_table"][:bs, :pages],
                max_seq_len_q=1,
                max_seq_len_k=max_local,
            )
            buffers[bs] = metadata
        return metadata

    def _init_mla_dcp_metadata(self, forward_batch: ForwardBatch, *, in_graph=False):
        """FA3 reads local physical pages in decode and gathered token rows in prefill."""
        if forward_batch.spec_info is not None:
            raise NotImplementedError(
                "FA3 MLA DCP does not support speculative decoding."
            )
        if forward_batch.encoder_lens is not None:
            raise NotImplementedError("FA3 MLA DCP does not support cross attention.")
        parallel = get_parallel()
        bs = forward_batch.batch_size
        lengths = forward_batch.seq_lens[:bs]
        device = lengths.device
        metadata = FlashAttentionMetadata()
        if forward_batch.forward_mode.is_decode_or_idle():
            host_lengths = forward_batch.seq_lens_cpu
            active_max_seq_len = (
                (int(host_lengths[:bs].max()) if bs else 0)
                if host_lengths is not None
                else self.max_kv_len
            )
            # Graph readers retain the captured allocation and strides, while the
            # out-of-graph fill only visits columns this batch can read.
            max_seq_len = self.max_kv_len if in_graph else active_max_seq_len
            max_local = max(
                1,
                (max_seq_len + parallel.attn_dcp_size - 1) // parallel.attn_dcp_size,
            )
            pages = (max_local + self.page_size - 1) // self.page_size
            if in_graph:
                metadata = self._mla_dcp_decode_graph_metadata(
                    bs, pages=pages, max_local=max_local
                )
            else:
                workspace = getattr(self, "_mla_dcp_eager_page_table", None)
                if (
                    workspace is None
                    or workspace.shape[0] < bs
                    or workspace.shape[1] < pages
                ):
                    workspace = torch.empty(
                        (
                            max(bs, 1 if workspace is None else workspace.shape[0]),
                            max(pages, 1 if workspace is None else workspace.shape[1]),
                        ),
                        dtype=torch.int32,
                        device=device,
                    )
                    self._mla_dcp_eager_page_table = workspace
                # The fill kernel writes every readable page; tails are masked by lengths.
                metadata = FlashAttentionMetadata(
                    cache_seqlens_int32=torch.empty(
                        bs, dtype=torch.int32, device=device
                    ),
                    cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32, device=device),
                    cu_seqlens_k=torch.zeros(bs + 1, dtype=torch.int32, device=device),
                    page_table=workspace[:bs, :pages],
                    max_seq_len_q=1,
                    max_seq_len_k=max_local,
                )
            metadata.cache_seqlens_int32.copy_(
                get_dcp_lens(
                    lengths, parallel.attn_dcp_size, parallel.attn_dcp_rank
                ).to(torch.int32)
            )
            metadata.cu_seqlens_k[1:].copy_(
                torch.cumsum(metadata.cache_seqlens_int32, dim=0)
            )
            if bs:
                active_local = (
                    active_max_seq_len + parallel.attn_dcp_size - 1
                ) // parallel.attn_dcp_size
                active_pages = max(
                    1, (active_local + self.page_size - 1) // self.page_size
                )
                self._fill_mla_dcp_decode_page_table(
                    metadata.page_table[:, :active_pages],
                    forward_batch.req_pool_indices[:bs],
                    metadata.cache_seqlens_int32,
                )
        elif forward_batch.forward_mode.is_extend():
            dcp = forward_batch.attn_dcp_metadata
            if dcp is None:
                raise RuntimeError(
                    "FA3 MLA DCP prefill requires the model's DCP metadata hook."
                )
            metadata.cache_seqlens_int32 = lengths.to(torch.int32)
            metadata.cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(lengths, dim=0, dtype=torch.int32), (1, 0)
            )
            metadata.cu_seqlens_q = torch.nn.functional.pad(
                torch.cumsum(
                    forward_batch.extend_seq_lens[:bs], dim=0, dtype=torch.int32
                ),
                (1, 0),
            )
            metadata.max_seq_len_q = max(forward_batch.extend_seq_lens_cpu, default=0)
            host_lengths = forward_batch.seq_lens_cpu
            metadata.max_seq_len_k = (
                int(host_lengths[:bs].max().item())
                if bs and host_lengths is not None
                else (self.max_kv_len if bs else 0)
            )

        else:
            raise NotImplementedError(
                f"FA3 MLA DCP does not support {forward_batch.forward_mode}."
            )
        self.forward_metadata = metadata
        self.forward_metadata_spec_decode_expand = None

    def _get_mla_dcp_prefill_page_table(self, forward_batch: ForwardBatch):
        metadata = self.forward_metadata
        if metadata.page_table is None:
            dcp = forward_batch.attn_dcp_metadata
            bs = forward_batch.batch_size
            device = forward_batch.seq_lens.device
            width = metadata.max_seq_len_k
            positions = torch.arange(width, dtype=torch.int32, device=device)[None, :]
            lens = dcp.dcp_kv_indptr[1 : bs + 1] - dcp.dcp_kv_indptr[:bs]
            offsets = dcp.dcp_kv_indptr[:bs, None] + positions
            if dcp.dcp_kv_indices.numel():
                safe = offsets.clamp(max=dcp.dcp_kv_indices.numel() - 1).long()
                metadata.page_table = torch.where(
                    positions < lens[:, None], dcp.dcp_kv_indices[safe], 0
                )
            else:
                metadata.page_table = torch.zeros(
                    (bs, width), dtype=torch.int32, device=device
                )
        return metadata.page_table

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Initialize forward metadata hence all layers in the forward pass can reuse it."""
        if self._use_mla_dcp():
            self._init_mla_dcp_metadata(forward_batch)
            return
        metadata = FlashAttentionMetadata()
        seqlens_in_batch = forward_batch.seq_lens
        batch_size = forward_batch.batch_size
        device = seqlens_in_batch.device
        # Eager (non-cuda-graph) path: max_seq_len_k only feeds Python-side
        # page-table slicing and the scheduler_metadata heuristic -- never the
        # kernel. Use the CPU mirror when published; otherwise the static
        # max_kv_len bound (over-wide page table, slightly suboptimal
        # split heuristic, but no D2H sync).
        seq_lens_cpu = forward_batch.seq_lens_cpu
        eager_max_k = (
            seq_lens_cpu.max().item()
            if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0
            else self.max_kv_len
        )

        if forward_batch.forward_mode.is_decode_or_idle():
            # Draft Decode
            if forward_batch.spec_info is not None:
                if self.topk <= 1:
                    metadata.cache_seqlens_int32 = (
                        seqlens_in_batch + (self.speculative_step_id + 1)
                    ).to(torch.int32)
                    metadata.max_seq_len_k = eager_max_k + (
                        self.speculative_step_id + 1
                    )
                    metadata.cu_seqlens_q = torch.arange(
                        0, batch_size + 1, dtype=torch.int32, device=device
                    )
                    metadata.cu_seqlens_k = torch.nn.functional.pad(
                        torch.cumsum(
                            metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                        ),
                        (1, 0),
                    )
                    metadata.page_table = self.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices, : metadata.max_seq_len_k
                    ]
                elif self.speculative_num_steps == 0:
                    # Draft-extend's idle batch (padded for DP MLP-sync) has no
                    # tree; build plain metadata (padded output is discarded).
                    metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
                    metadata.max_seq_len_k = eager_max_k
                    metadata.cu_seqlens_q = torch.arange(
                        0, batch_size + 1, dtype=torch.int32, device=device
                    )
                    metadata.cu_seqlens_k = torch.nn.functional.pad(
                        torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
                    )
                    metadata.page_table = self.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices, : metadata.max_seq_len_k
                    ]
                else:
                    metadata.cache_seqlens_int32 = (seqlens_in_batch).to(torch.int32)
                    metadata.max_seq_len_q = self.topk
                    metadata.max_seq_len_k = eager_max_k
                    metadata.cu_seqlens_q = torch.arange(
                        0,
                        batch_size * self.topk + 1,
                        step=self.topk,
                        dtype=torch.int32,
                        device=device,
                    )
                    metadata.cu_seqlens_k = torch.nn.functional.pad(
                        torch.cumsum(
                            metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                        ),
                        (1, 0),
                    )
                    metadata.page_table = self.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices, : metadata.max_seq_len_k
                    ]
                    metadata_expand = FlashAttentionMetadata()
                    decode_length = self.speculative_step_id + 1
                    metadata_expand.cache_seqlens_int32 = torch.full(
                        (seqlens_in_batch.numel() * self.topk,),
                        decode_length,
                        device=device,
                        dtype=torch.int32,
                    )
                    metadata_expand.max_seq_len_q = 1
                    metadata_expand.cu_seqlens_q = torch.arange(
                        0,
                        metadata_expand.cache_seqlens_int32.numel() + 1,
                        dtype=torch.int32,
                        device=device,
                    )
                    metadata_expand.cu_seqlens_k = torch.arange(
                        0,
                        metadata_expand.cache_seqlens_int32.numel() * decode_length + 1,
                        step=decode_length,
                        dtype=torch.int32,
                        device=device,
                    )
                    # shape: [bs, num_steps, topk] -> [bs x topk, num_steps]
                    cache_loc = forward_batch.out_cache_loc.view(
                        -1, self.speculative_num_steps
                    )
                    metadata_expand.page_table = (
                        cache_loc[:, :decode_length].contiguous().to(torch.int32)
                    )
                    self.forward_metadata_spec_decode_expand = metadata_expand
            else:
                # Normal Decode
                metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
                metadata.max_seq_len_k = eager_max_k
                metadata.cu_seqlens_q = torch.arange(
                    0, batch_size + 1, dtype=torch.int32, device=device
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
                )
                metadata.page_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, : metadata.max_seq_len_k
                ]

                if self.is_prefill_aware_swa and self.has_swa:
                    pa_max_len = min(
                        self._pa_swa_max_prefill_len + self.sliding_window_size,
                        metadata.max_seq_len_k,
                    )

                    pa_page_table, pa_kv_lens = _build_pa_page_table(
                        self.req_to_token,
                        forward_batch.req_pool_indices[:batch_size],
                        forward_batch.seq_lens,
                        self._pa_swa_prefill_lens,
                        self.sliding_window_size,
                        batch_size,
                        pa_max_len,
                        device,
                    )
                    metadata.pa_swa_page_table = pa_page_table
                    metadata.pa_swa_cache_seqlens = pa_kv_lens
                # Precompute FA3 scheduler metadata to avoid per-layer
                # prepare_varlen_num_blocks kernel calls
                metadata.scheduler_metadata = self._compute_scheduler_metadata(
                    batch_size,
                    metadata.max_seq_len_k,
                    metadata.cache_seqlens_int32,
                    metadata.cu_seqlens_q,
                )
            # TODO: we need to test this part for llama 4 eagle case
            self._maybe_init_local_attn_metadata(metadata, device)
        elif forward_batch.forward_mode.is_target_verify():
            if self.topk <= 1:
                verify_seq_lens = self._ring_seq_lens(
                    forward_batch.forward_mode,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                )
                ragged_layout = forward_batch.ragged_verify_layout
                if ragged_layout is not None:
                    geometry = build_ragged_target_verify_geometry(
                        seq_lens=verify_seq_lens, layout=ragged_layout
                    )
                    metadata.cache_seqlens_int32 = geometry.cache_seqlens_int32
                    # Device-only layouts carry no host lens; the verify
                    # window is a valid varlen upper bound.
                    metadata.max_seq_len_q = (
                        geometry.max_seq_len_q
                        if geometry.max_seq_len_q is not None
                        else self.speculative_num_draft_tokens
                    )
                    metadata.max_seq_len_k = int(
                        metadata.cache_seqlens_int32.max().item()
                    )
                    metadata.cu_seqlens_q = geometry.cu_seqlens_q
                    metadata.cu_seqlens_k = geometry.cu_seqlens_k
                else:
                    metadata.cache_seqlens_int32 = (
                        verify_seq_lens + self.speculative_num_draft_tokens
                    ).to(torch.int32)
                    metadata.max_seq_len_q = self.speculative_num_draft_tokens
                    metadata.max_seq_len_k = (
                        eager_max_k + self.speculative_num_draft_tokens
                    )
                    metadata.cu_seqlens_q = torch.arange(
                        0,
                        batch_size * self.speculative_num_draft_tokens + 1,
                        self.speculative_num_draft_tokens,
                        dtype=torch.int32,
                        device=device,
                    )
                    metadata.cu_seqlens_k = torch.nn.functional.pad(
                        torch.cumsum(
                            metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                        ),
                        (1, 0),
                    )
                metadata.page_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, : metadata.max_seq_len_k
                ]

                self._maybe_init_local_attn_metadata(metadata, device)
            else:
                metadata.cache_seqlens_int32 = forward_batch.seq_lens.to(torch.int32)
                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                metadata.max_seq_len_k = eager_max_k
                metadata.cu_seqlens_q = torch.arange(
                    0,
                    batch_size * self.speculative_num_draft_tokens + 1,
                    step=self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=device,
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(
                        metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                    ),
                    (1, 0),
                )
                metadata.page_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, : metadata.max_seq_len_k
                ]

                metadata_expand = FlashAttentionMetadata()

                metadata_expand.max_seq_len_q = 1
                metadata_expand.cu_seqlens_q = torch.arange(
                    0,
                    forward_batch.seq_lens.numel() * self.speculative_num_draft_tokens
                    + 1,
                    dtype=torch.int32,
                    device=device,
                )

                num_queries = batch_size * self.speculative_num_draft_tokens
                metadata_expand.page_table = torch.empty(
                    (num_queries, self.speculative_num_draft_tokens),
                    dtype=self.req_to_token.dtype,
                    device=device,
                )
                metadata_expand.cache_seqlens_int32 = torch.empty(
                    num_queries, dtype=torch.int32, device=device
                )
                prepare_tree_spec_metadata(
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    metadata.cu_seqlens_k,
                    forward_batch.spec_info.custom_mask,
                    metadata_expand.page_table,
                    metadata_expand.cache_seqlens_int32,
                    num_queries,
                )
                metadata_expand.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(
                        metadata_expand.cache_seqlens_int32, dim=0, dtype=torch.int32
                    ),
                    (1, 0),
                )
                self.forward_metadata_spec_decode_expand = metadata_expand

                if self.has_swa:
                    self._init_sliding_window_attn_spec_metadata(
                        metadata, metadata_expand
                    )

        elif forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed(
            include_draft_extend_v2=True
        ):
            metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
            metadata.max_seq_len_k = eager_max_k
            metadata.cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
            )

            metadata.page_table = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices, : metadata.max_seq_len_k
            ]
            if is_cp_sharded_padded():
                # Project cache rows to this rank's local rows; null rows stay.
                metadata.page_table = get_cp_sharded_padded_cache_transfer_indices(
                    metadata.page_table
                )

            if forward_batch.forward_mode.is_draft_extend_v2():
                # Fixed-q window (num_draft_tokens, widened by num_front_tokens
                # when the CPU mirror is published); extend_seq_lens_cpu may be
                # None on the GPU-only spec path, where the config constant is
                # the exact width.
                extend_seq_lens = forward_batch.extend_seq_lens
                metadata.max_seq_len_q = (
                    max(forward_batch.extend_seq_lens_cpu)
                    if forward_batch.extend_seq_lens_cpu is not None
                    else self.speculative_num_draft_tokens
                )
                metadata.cu_seqlens_q = torch.nn.functional.pad(
                    torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32), (1, 0)
                )
            elif any(forward_batch.extend_prefix_lens_cpu):
                extend_seq_lens = forward_batch.extend_seq_lens
                metadata.max_seq_len_q = max(forward_batch.extend_seq_lens_cpu)
                metadata.cu_seqlens_q = torch.nn.functional.pad(
                    torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32), (1, 0)
                )
            else:
                # max_seq_len_q reaches the kernel -- needs the real host max,
                # not the static max_seq_len_k bound.
                metadata.max_seq_len_q = max(forward_batch.extend_seq_lens_cpu)
                metadata.cu_seqlens_q = metadata.cu_seqlens_k

            # Setup local attention if enabled
            if forward_batch.forward_mode == ForwardMode.EXTEND:
                self._maybe_init_local_attn_metadata(metadata, device)

            if self.is_prefill_aware_swa:
                self._pa_swa_prefill_lens[
                    forward_batch.req_pool_indices[:batch_size]
                ] = forward_batch.seq_lens[:batch_size].to(torch.int32)
                if seq_lens_cpu is not None:
                    max_pf = int(seq_lens_cpu[:batch_size].max().item())
                else:
                    # Ratchet needs a true upper bound; a local D2H beats
                    # poisoning it with max_kv_len forever.
                    max_pf = int(forward_batch.seq_lens[:batch_size].max().item())
                if max_pf > self._pa_swa_max_prefill_len:
                    self._pa_swa_max_prefill_len = max_pf

        # Encoder metadata for cross attention. Supports per-request varlen
        # encoder lengths (e.g. MossVL with different image sizes per request).
        if forward_batch.encoder_lens is not None:
            metadata.encoder_lens_int32 = forward_batch.encoder_lens.to(torch.int32)
            metadata.encoder_cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(metadata.encoder_lens_int32, dim=0, dtype=torch.int32),
                (1, 0),
            )
            metadata.encoder_max_seq_len_k = metadata.encoder_lens_int32.max().item()

            # Cross-attn page_table: per-request rows. cache_seqlens
            # (encoder_lens_int32) caps per-request reads so any garbage past
            # encoder_lens[i] is never consumed.
            metadata.encoder_page_table = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices, : metadata.encoder_max_seq_len_k
            ]

            # Self-attn (text) page_table: text starts at per-request offset
            # encoder_lens[i], NOT at a single max. Use a fancy-index gather.
            text_max = metadata.max_seq_len_k
            arange_text = torch.arange(
                text_max, device=forward_batch.req_pool_indices.device
            )
            text_col = forward_batch.encoder_lens.long().unsqueeze(
                1
            ) + arange_text.unsqueeze(0)  # (bs, max_seq_len_k)
            text_row = forward_batch.req_pool_indices.unsqueeze(1).expand(-1, text_max)
            metadata.page_table = self.req_to_token_pool.req_to_token[
                text_row, text_col
            ]

        # Safe to rebind: every eager branch above produced a fresh tensor.
        _unified_read = (
            self.runner_ids.is_translating and metadata.page_table is not None
        )
        swa_out_cache_loc = (
            self._get_swa_write_locations(forward_batch)
            if self.use_sliding_window_kv_pool
            else None
        )
        if _unified_read:
            # The plan's table covers this forward's reads, a verify's and a
            # draft decode's window included; the kernels bound each row by
            # `cache_seqlens`.
            kv_view = self.runner_ids.read_table(
                forward_batch.iteration_ids, rows=forward_batch.batch_size
            )
            metadata.page_table = kv_view.ids
            if self.use_sliding_window_kv_pool:
                metadata.swa_page_table = self.runner_ids.read_table(
                    forward_batch.iteration_ids,
                    kind=IdSpaceKind.SLIDING_WINDOW,
                    rows=forward_batch.batch_size,
                ).ids
                metadata.swa_out_cache_loc = swa_out_cache_loc
        elif self.use_sliding_window_kv_pool:
            # FA3 requires an int32 page_table.
            metadata.swa_page_table = self._swa_ids(metadata.page_table).to(torch.int32)
            metadata.swa_out_cache_loc = swa_out_cache_loc

        # Logical-page KV sharding: capture the batch's gather plan and swap the
        # page table to scratch rows. During a sharded extend, attention reads
        # the assembled [prefix | chunk] scratch, never the striped pool rows;
        # the plan capture also kicks the first layer's prefix gather.
        #
        # Runs after RunnerIds and before the `// page_size` reduction.
        # The unified-memory arena and page-interleaved pools are
        # alternatives, so at most one translation fires.
        if self._kv_shard_pool is not None and prepare_kv_shard_forward(
            self._kv_shard_pool,
            self.req_to_token,
            forward_batch,
        ):
            metadata.page_table = self._kv_shard_pool.translate_loc_to_scratch(
                metadata.page_table
            ).to(torch.int32)

        # Convert the page table to a strided format which is needed by FA3 API
        if self.page_size > 1 and not _unified_read:
            self.strided_indices = torch.arange(
                0, metadata.page_table.shape[1], self.page_size, device=self.device
            )

            if self.use_sliding_window_kv_pool:
                metadata.swa_page_table = (
                    metadata.swa_page_table[:, self.strided_indices] // self.page_size
                )

            metadata.page_table = (
                metadata.page_table[:, self.strided_indices] // self.page_size
            )

            if (
                self.topk > 1
                and forward_batch.forward_mode.is_decode_or_idle()
                and forward_batch.spec_info is not None
            ):
                # Modifies cache_seqlens_int32 and page_table(B, speculative_num_steps).
                last_page_lens = forward_batch.seq_lens % self.page_size
                # First attention handles prefix - last_page_len part.
                metadata.cache_seqlens_int32 -= last_page_lens  # Both (B, )

                # Second attention handles last_page_len + decode part.
                expanded_last_page_lens = last_page_lens.repeat_interleave(self.topk)
                self.forward_metadata_spec_decode_expand.cache_seqlens_int32 += (
                    expanded_last_page_lens
                )
                # NOTE: the max decode length is speculative_num_steps - 1 (one token always generated by draft extend)
                # and we leave one extra for last_page_len, which -> speculative_num_steps for the page table
                expand_page_table = torch.zeros(
                    forward_batch.batch_size * self.topk,
                    self.speculative_num_steps,
                    dtype=torch.int32,
                    device=self.device,
                )
                # shape: [bs, num_steps, topk] -> [bs x topk, num_steps]
                cache_loc = forward_batch.out_cache_loc.view(
                    -1, self.speculative_num_steps
                )
                draft_decode_set_expand_metadata(
                    cache_seqlens_int32=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                    page_table=expand_page_table,
                    last_page_lens=last_page_lens,
                    decode_length=decode_length,
                    cache_loc=cache_loc,
                    topk=self.topk,
                    page_size=self.page_size,
                )
                self.forward_metadata_spec_decode_expand.page_table = expand_page_table

        if self._draft_kv_ring is not None and metadata.page_table is not None:
            page_table = torch.empty_like(metadata.page_table, dtype=torch.int32)
            self._fill_ring_page_table(forward_batch.req_pool_indices, page_table)
            metadata.page_table = page_table

        self.forward_metadata = metadata

    def get_paged_mha_kv_cache(
        self,
        layer: RadixAttention,
        *,
        head_group_num: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_cache, value_cache = self.kv_layers.read(layer.layer_id).kv()
        key_cache = paged_kv_view(
            key_cache, self.page_size, layer.tp_k_head_num, layer.head_dim
        )
        value_cache = paged_kv_view(
            value_cache, self.page_size, layer.tp_v_head_num, layer.v_head_dim
        )
        if head_group_num != 1:
            # Reinterpret each page's heads as `head_group_num` pseudo-pages.
            assert key_cache.is_contiguous() and value_cache.is_contiguous(), (
                f"head_group_num={head_group_num} needs a contiguous paged KV "
                "view; this one carries the pool's slot stride "
                f"(key {key_cache.stride()}, value {value_cache.stride()}), "
                "which no reshape of the head dimension can express."
            )
            key_cache = key_cache.view(
                -1,
                self.page_size,
                layer.tp_k_head_num // head_group_num,
                layer.head_dim,
            )
            value_cache = value_cache.view(
                -1,
                self.page_size,
                layer.tp_v_head_num // head_group_num,
                layer.v_head_dim,
            )
        return key_cache, value_cache

    def prepare_paged_mha_query(
        self,
        q: torch.Tensor,
        q_rope: Optional[torch.Tensor],
        k_rope: Optional[torch.Tensor],
        layer: RadixAttention,
        *,
        logical_batch_size: int,
        kv_head_num: int,
        is_prefill: bool,
        ver: int,
    ) -> tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        k_descale = v_descale = None
        if self.kv_cache_dtype_str == "auto" or self.kv_cache_is_mxfp8:
            return q, q_rope, k_rope, k_descale, v_descale
        fa4_casts_kv = ver == 4 and self.fa4_casts_fp8_kv
        quantize_q = not fa4_casts_kv and layer.head_dim <= 256
        if quantize_q and is_prefill and ver == 4:
            # FA4 takes Q in the K/V dtype and reads the FP8 cache on SM100 only; the
            # skip-KV-cache and MLA MHA prefills attend the batch's BF16 k/v instead.
            quantize_q = (
                self.device_capability[0] == 10
                and not self.fa_skip_kv_cache
                and not self.use_mla
            )
        if (fa4_casts_kv or quantize_q) and layer.k_scale is not None:
            descale_shape = (logical_batch_size, kv_head_num)
            k_descale = layer.k_scale.expand(descale_shape)
            v_descale = layer.v_scale.expand(descale_shape)
        if quantize_q:
            q = q.to(self.kv_cache_dtype)
            q_rope = q_rope.to(self.kv_cache_dtype) if q_rope is not None else None
            k_rope = k_rope.to(self.kv_cache_dtype) if k_rope is not None else None
        return q, q_rope, k_rope, k_descale, v_descale

    def _resolve_fused_kv_buffers(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if (
            self.kv_cache_dtype != dtype
            or self.use_mla
            or layer.is_cross_attention
            or (self.runner_ids is not None and self.runner_ids.is_translating)
            or self._kv_shard_pool is not None
            or self.fa_skip_kv_cache
            or layer.tp_k_head_num != layer.tp_v_head_num
            or is_cp_active(forward_batch)
            or forward_batch.dcp_kv_mask is not None
            or self.forward_metadata is None
        ):
            return None
        write_loc = KVWriteLoc.for_layer(
            forward_batch,
            layer,
            window_locs=window_write_locs(
                self.runner_ids, self.forward_metadata.swa_out_cache_loc
            ),
        )
        is_swa_layer = (
            layer.sliding_window_size is not None and layer.sliding_window_size >= 0
        )
        locations = (
            (write_loc.window_locs or {}).get(
                self.kv_layers.route(layer.layer_id).sub_pool
            )
            if self.use_sliding_window_kv_pool and is_swa_layer
            else write_loc.loc
        )
        if locations is None:
            return None
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        return k_cache, v_cache, locations

    def get_fused_kv_write_buffers(self, layer, forward_batch):
        resolved = self._resolve_fused_kv_buffers(layer, forward_batch, torch.bfloat16)
        if resolved is None:
            return None
        k_cache, v_cache, locations = resolved
        shapes = (
            (layer.tp_k_head_num, layer.head_dim),
            (layer.tp_v_head_num, layer.v_head_dim),
        )
        for buffer, shape in zip((k_cache, v_cache), shapes):
            if buffer.shape[1:] != shape or buffer.stride()[-2:] != (shape[-1], 1):
                return None
        return k_cache, v_cache, locations

    def get_fused_kv_store_target(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        mode = forward_batch.forward_mode
        if not (mode.is_decode_or_idle() or mode.is_target_verify()):
            return None
        if (
            get_memory().enable_unified_memory
            or is_in_prefill_graph_scope()
            or self.kv_cache_is_mxfp8
            or layer.k_scale is not None
            or layer.v_scale is not None
            or layer.head_dim != layer.v_head_dim
            or forward_batch.out_cache_loc is None
            or padded_extend_real_tokens(
                forward_batch.out_cache_loc.shape[0], forward_batch
            )
            is not None
        ):
            return None
        resolved = self._resolve_fused_kv_buffers(layer, forward_batch, dtype)
        if resolved is None:
            return None
        k_cache, v_cache, cache_loc = resolved
        if (
            not cache_loc.is_contiguous()
            or k_cache.dtype != dtype
            or v_cache.dtype != dtype
            or not k_cache.is_contiguous()
            or not v_cache.is_contiguous()
            or k_cache.shape != v_cache.shape
        ):
            return None
        kv_width = layer.tp_k_head_num * layer.head_dim
        if k_cache.ndim == 3:
            if k_cache.shape[1:] != (layer.tp_k_head_num, layer.head_dim):
                return None
        elif k_cache.ndim == 2:
            if k_cache.shape[1] != kv_width:
                return None
        else:
            return None
        return (
            k_cache.view(k_cache.shape[0], kv_width),
            v_cache.view(v_cache.shape[0], kv_width),
            cache_loc,
        )

    def _forward_suffix_attention(
        self, q, key_cache, value_cache, layer, window_size, kwargs, ver
    ):
        """One query per suffix sequence, with FlashAttention's varlen LSE layout."""
        metadata = self.forward_metadata_spec_decode_expand
        # FA4 can map one-query suffixes directly, without its varlen scheduler.
        # Optional modifiers and scale tensors keep their original query layout.
        fixed_length = ver == 4 and not kwargs
        result = self.flash_attn_with_kvcache(
            q=q.unsqueeze(1) if fixed_length else q,
            k_cache=key_cache,
            v_cache=value_cache,
            page_table=metadata.page_table,
            cache_seqlens=metadata.cache_seqlens_int32,
            cu_seqlens_q=None if fixed_length else metadata.cu_seqlens_q,
            cu_seqlens_k_new=None if fixed_length else metadata.cu_seqlens_k,
            max_seqlen_q=1,
            softmax_scale=layer.scaling,
            causal=False,
            window_size=window_size,
            softcap=layer.logit_cap,
            return_softmax_lse=True,
            num_splits=self.num_splits
            if layer.num_splits is None
            else layer.num_splits,
            **kwargs,
            ver=ver,
        )
        if fixed_length:
            output, lse, *rest = result
            return output.squeeze(1), lse.squeeze(-1).T, *rest
        return result

    def _prepare_fa4_output_gate(
        self,
        output_gate: torch.Tensor | None,
        *,
        q: torch.Tensor,
        layer: RadixAttention,
        ver: int,
        eligible: bool,
    ) -> torch.Tensor | None:
        if output_gate is None or not eligible:
            return None
        if (
            ver != 4
            or not self.supports_output_gate
            or not q.is_cuda
            or q.dtype != torch.bfloat16
            or (layer.out_dtype is not None and layer.out_dtype != torch.bfloat16)
            or q.shape[0] == 0
        ):
            return None
        num_tokens = q.shape[0]
        expected_3d = (num_tokens, layer.tp_q_head_num, layer.v_head_dim)
        if output_gate.ndim == 2:
            if (
                output_gate.shape
                != (num_tokens, layer.tp_q_head_num * layer.v_head_dim)
                or output_gate.stride(1) != 1
            ):
                return None
            gate_3d = output_gate.view(expected_3d)
        elif output_gate.ndim == 3:
            gate_3d = output_gate
        else:
            return None
        from sglang.kernels.ops.attention.fa4_sm120.runtime import is_valid_output_gate

        if not is_valid_output_gate(
            gate_3d,
            expected_shape=expected_3d,
            dtype=torch.bfloat16,
            device=q.device,
        ):
            return None
        return gate_3d

    @staticmethod
    def _apply_fallback_output_gate(
        o: torch.Tensor, output_gate: torch.Tensor
    ) -> torch.Tensor:
        if o.numel() == 0:
            return o
        if o.is_cuda:
            from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

            return fused_sigmoid_mul(o, output_gate, inplace=True)
        gate = (
            output_gate.reshape(o.shape)
            if output_gate.shape != o.shape
            else output_gate
        )
        return o * torch.sigmoid(gate)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        q_descale: Optional[torch.Tensor] = None,
        k_descale: Optional[torch.Tensor] = None,
        v_descale: Optional[torch.Tensor] = None,
        score_mod=None,
        aux_tensors=None,
        rel_bias=None,
        rel_bias_event=None,
        return_lse: bool = False,
        rel_bias_compact_decode: bool = False,
        rel_bias_decode_epilogue=None,
        rel_bias_presheared: bool = False,
        output_gate: torch.Tensor | None = None,
    ):
        output_gate_applied = False
        use_image_mask = self.forward_metadata.image_token_ranges is not None and (
            not self.forward_metadata.image_mask_sliding_layers_only
            or (
                layer.sliding_window_size is not None and layer.sliding_window_size >= 0
            )
        )
        ver = self._ver_for(layer, needs_fa4=use_image_mask)
        if score_mod is not None and ver != 4:
            raise RuntimeError("score_mod is only supported by the FA4 backend.")
        if return_lse and self.use_mla:
            raise NotImplementedError("MLA extend does not return an LSE.")
        num_splits = self.num_splits if layer.num_splits is None else layer.num_splits
        extend_lse = None
        cp_active = is_cp_active(forward_batch)

        if k is not None:
            assert v is not None

            if save_kv_cache and not self.fa_skip_kv_cache:
                if self.use_mla:
                    if cp_active:
                        cp_strategy = get_cp_strategy()
                        assert cp_strategy is not None
                        cp_strategy.materialize_full_mla_kv(
                            forward_batch, layer, k, k_rope
                        )
                    else:
                        self.kv_layers.layer(layer.layer_id).store_mla(
                            layer,
                            KVWriteLoc.for_layer(forward_batch, layer),
                            k,
                            k_rope,
                        )
                elif cp_active:
                    # Dense-MHA CP: k, v are still rank-local; backend
                    # all-gathers and writes to the per-rank pool.
                    window_locs = (
                        window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        )
                        if self.use_sliding_window_kv_pool
                        else None
                    )
                    cp_strategy = get_cp_strategy()
                    assert cp_strategy is not None
                    cp_strategy.materialize_full_kv(
                        forward_batch, layer, k, v, window_locs=window_locs
                    )
                else:
                    k_scale = k_descale if self.kv_cache_is_mxfp8 else layer.k_scale
                    v_scale = v_descale if self.kv_cache_is_mxfp8 else layer.v_scale
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        KVWriteLoc.for_layer(
                            forward_batch,
                            layer,
                            window_locs=window_write_locs(
                                self.runner_ids, self.forward_metadata.swa_out_cache_loc
                            ),
                        ),
                        k,
                        v,
                        k_scale,
                        v_scale,
                    )

        # Use precomputed metadata across all layers
        metadata = self.forward_metadata

        # Calculate window size (can be moved to metadata if layer properties don't change)
        # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
        # here is two side inclusive
        is_swa_layer = (
            layer.sliding_window_size is not None and layer.sliding_window_size > -1
        )
        causal = not (
            layer.is_cross_attention
            or layer.attn_type
            in (AttentionType.ENCODER_ONLY, AttentionType.DECODER_BIDIRECTIONAL)
        )
        # FlashAttention's sliding-window tuple is (left, right). Bidirectional
        # encoder layers must see the same local context on both sides.
        window_size = (
            (layer.sliding_window_size, 0 if causal else layer.sliding_window_size)
            if is_swa_layer
            else (-1, -1)
        )
        q, q_rope, k_rope, fa_k_descale, fa_v_descale = self.prepare_paged_mha_query(
            q,
            q_rope,
            k_rope,
            layer,
            logical_batch_size=forward_batch.batch_size,
            kv_head_num=layer.tp_k_head_num,
            is_prefill=True,
            ver=ver,
        )
        use_local_attn = (
            self.local_attn_builder is not None
            and self.local_attn_builder.applies(layer, metadata)
        )

        # We do cascade attention for Target Verify with topk > 1
        # We don't use cascade attention for Sliding Window Attention:
        # - Different window sizes should be passed in for each q in the first stage of cascade attention, but FA3 interface doesn't support pass in a list of window sizes.
        # - The overhead of duplicated computation of the common prefix part is small for sliding window layers (seq_len <= window_size), so we can just expand it.
        use_cascade_attn = (
            forward_batch.forward_mode.is_target_verify()
            and self.topk > 1
            and not is_swa_layer
        )

        kwargs = {}
        if layer.pack_gqa is not None:
            kwargs["pack_gqa"] = layer.pack_gqa
        if sinks is not None:
            kwargs["sinks"] = sinks
        if score_mod is not None:
            kwargs["score_mod"] = score_mod
            kwargs["aux_tensors"] = aux_tensors
        if use_image_mask:
            if (
                ver != 4
                or cp_active
                or use_local_attn
                or use_cascade_attn
                or self.use_mla
                or self.fa_skip_kv_cache
                or metadata.swa_spec_metadata is not None
                or metadata is self.full_cg_prefill_metadata
                or score_mod is not None
            ):
                raise NotImplementedError(
                    "FA4 image masks require standard paged MHA prefill without "
                    "context parallelism, full prefill graphs, speculative metadata, "
                    "or score modifiers."
                )
            from sglang.kernels.ops.attention.flash_attention_v4 import (
                make_image_mask_mod,
            )

            kwargs["mask_mod"] = make_image_mask_mod(window_size[0])
            kwargs["aux_tensors"] = [metadata.image_token_ranges, metadata.cu_seqlens_q]
            # The callback permits future keys within an image. Built-in
            # causal/window pruning would discard those keys before the mask.
            causal = False
            window_size = (-1, -1)
        kwargs.update(self._mxfp8_sf_kwargs(layer, forward_batch, q_descale))
        if fa_k_descale is not None:
            kwargs["k_descale"] = fa_k_descale
            kwargs["v_descale"] = fa_v_descale
        if rel_bias is not None:
            if ver != 4 and not rel_bias_compact_decode:
                raise RuntimeError(
                    "rel_bias (sheared bias) is only supported by the FA4 backend."
                )
            if rel_bias_event is not None:
                # rel_bias (rel_logits) is produced on InklingAttention's alt stream;
                # join it here -- as late as possible, just before the kernel reads
                # it -- so rel_logits_proj overlaps the KV-write above.
                rel_bias_event.wait()
            kwargs["rel_bias"] = rel_bias
            if rel_bias_presheared:
                kwargs["rel_bias_presheared"] = True
            if metadata is self.full_cg_prefill_metadata:
                # Full-CG reuses the cu_seqlens pointer with new values each replay.
                # Disable its pointer-keyed schedule cache so the graph refreshes it.
                kwargs["rel_bias_prep_cache"] = None
            else:
                if metadata.rel_bias_prep_cache is None:
                    metadata.rel_bias_prep_cache = {}
                kwargs["rel_bias_prep_cache"] = metadata.rel_bias_prep_cache

        _fa_out = (
            forward_batch._attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            if getattr(forward_batch, "_attn_output", None) is not None
            else None
        )
        if layer.out_dtype is not None and not rel_bias_compact_decode:
            if ver != 4:
                raise ValueError("Explicit attention output dtype requires FA4")
            if _fa_out is None:
                _fa_out = torch.empty(
                    (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                    dtype=layer.out_dtype,
                    device=q.device,
                )

        # Get the appropriate page table based on whether we're using local attention
        if use_local_attn:
            local_metadata = metadata.local_attn_metadata
            page_table = local_metadata.local_block_table
            cu_seqlens_q = local_metadata.local_query_start_loc
            cache_seqlens = local_metadata.local_seqused_k
            max_seqlen_q = local_metadata.local_max_query_len
        elif is_swa_layer and metadata.swa_spec_metadata is not None:
            swa_spec_metadata = metadata.swa_spec_metadata
            page_table = swa_spec_metadata.page_table
            cu_seqlens_q = swa_spec_metadata.cu_seqlens_q
            cache_seqlens = swa_spec_metadata.cache_seqlens_int32
            max_seqlen_q = swa_spec_metadata.max_seq_len_q
            cu_seqlens_k = swa_spec_metadata.cu_seqlens_k
        else:
            page_table = metadata.page_table
            if is_swa_layer and self.use_sliding_window_kv_pool:
                if metadata.swa_page_table is not None:
                    page_table = metadata.swa_page_table
                else:
                    # page_table holds page ids; translate their first token slots.
                    page_table = (
                        self._swa_ids(metadata.page_table * self.page_size)
                        // self.page_size
                    ).to(torch.int32)
            cu_seqlens_q = metadata.cu_seqlens_q
            cache_seqlens = metadata.cache_seqlens_int32
            max_seqlen_q = metadata.max_seq_len_q
            cu_seqlens_k = metadata.cu_seqlens_k

        if layer.window_anchor_at_start:
            if (
                ver != 4
                or not is_swa_layer
                or causal
                or use_local_attn
                or use_cascade_attn
                or cp_active
                or self.use_mla
                or self.fa_skip_kv_cache
                or metadata.swa_spec_metadata is not None
            ):
                raise NotImplementedError(
                    "Block-anchored windows require bidirectional FA4 MHA "
                    "with standard paged metadata"
                )
            # Rebuilt by the lowest anchored layer of every forward.
            anchor_key = (layer.sliding_window_size, is_swa_layer)
            anchor_cache = self._anchor_window_cache
            first = self._anchor_first_layer.setdefault(anchor_key, layer.layer_id)
            if layer.layer_id < first:
                first = self._anchor_first_layer[anchor_key] = layer.layer_id
            if layer.layer_id == first or anchor_key not in anchor_cache:
                query_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                start = (
                    cache_seqlens - query_lens - (layer.sliding_window_size + 1)
                ).clamp(min=0)
                width = min(
                    page_table.shape[1] * self.page_size,
                    max_seqlen_q + layer.sliding_window_size + 1,
                )
                offsets = start[:, None].to(torch.int64) + torch.arange(
                    width, device=page_table.device
                )
                offsets = offsets.clamp(max=page_table.shape[1] * self.page_size - 1)
                anchored = cache_seqlens - start
                anchor_cache[anchor_key] = (
                    (
                        page_table.gather(1, offsets // self.page_size) * self.page_size
                        + offsets.remainder(self.page_size)
                    ).to(torch.int32),
                    anchored,
                    torch.cat(
                        [anchored.new_zeros(1), anchored.cumsum(0, dtype=torch.int32)]
                    ),
                )
            page_table, cache_seqlens, cu_seqlens_k = anchor_cache[anchor_key]
            window_size = (-1, -1)

        # Use Flash Attention for prefill
        if not self.use_mla:
            # Do multi-head attention
            key_cache, value_cache = self.get_paged_mha_kv_cache(
                layer,
            )
            if layer.window_anchor_at_start:
                key_cache = paged_view(
                    key_cache.view(-1, layer.tp_k_head_num, layer.head_dim), 1
                )
                value_cache = paged_view(
                    value_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim), 1
                )
            if layer.is_cross_attention:
                page_table = metadata.encoder_page_table
                cache_seqlens = metadata.encoder_lens_int32
                cu_seqlens_k = metadata.encoder_cu_seqlens_k
                window_size = (-1, -1)
            if self.mxfp8_via_bf16 and not rel_bias_compact_decode:
                if (
                    cp_active
                    or self.fa_skip_kv_cache
                    or use_local_attn
                    or use_cascade_attn
                    or layer.window_anchor_at_start
                    or layer.is_cross_attention
                ):
                    raise NotImplementedError(
                        "MXFP8 KV cache on SM90 / SM120 supports paged self-attention "
                        "without context parallelism, chunked local or cascade "
                        "attention, anchored windows or a skipped KV cache."
                    )
                key_cache, value_cache = self._mxfp8_bf16_kv_cache(
                    layer=layer,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    window_left=window_size[0],
                )

            target_verify_uses_decode_policy = (
                ver == 4
                and self.device_capability[0] == 12
                and forward_batch.forward_mode.is_target_verify()
                and not cp_active
                and q.dtype == torch.bfloat16
                and key_cache.dtype == torch.bfloat16
                and value_cache.dtype == torch.bfloat16
                and causal
                and not use_cascade_attn
                and not use_local_attn
                and not (is_swa_layer and metadata.swa_spec_metadata is not None)
                and not self.fa_skip_kv_cache
                and not layer.is_cross_attention
                and score_mod is None
                and sinks is None
                and rel_bias is None
                and layer.logit_cap in (None, 0.0)
            )
            forward_num_splits, forward_max_seqlen_k = _forward_splitkv_policy(
                forward_mode=forward_batch.forward_mode,
                prefill_num_splits=num_splits,
                decode_num_splits=(
                    self.decode_num_splits
                    if layer.num_splits is None
                    else layer.num_splits
                ),
                target_verify_uses_decode_policy=target_verify_uses_decode_policy,
                max_seqlen_k=metadata.max_seq_len_k,
            )

            if cp_active:

                def _fa_cp_attn(
                    q_chunk, cu_seqlens_q_cp, cache_seqlens_cp, max_seqlen_q_cp
                ):
                    return self.flash_attn_with_kvcache(
                        q=q_chunk,
                        k_cache=key_cache,
                        v_cache=value_cache,
                        page_table=page_table,
                        cache_seqlens=cache_seqlens_cp,
                        cu_seqlens_q=cu_seqlens_q_cp,
                        cu_seqlens_k_new=cu_seqlens_k if not use_local_attn else None,
                        max_seqlen_q=max_seqlen_q_cp,
                        softmax_scale=layer.scaling,
                        causal=False if use_cascade_attn else causal,
                        window_size=window_size,
                        softcap=layer.logit_cap,
                        return_softmax_lse=use_cascade_attn,
                        num_splits=num_splits,
                        **kwargs,
                        ver=ver,
                    )

                q = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                cp_strategy = get_cp_strategy()
                assert cp_strategy is not None
                result = cp_strategy.run_attention(
                    q,
                    forward_batch,
                    self.device,
                    _fa_cp_attn,
                    attention_backend=CPAttentionBackendKind.FLASH_ATTENTION,
                )
            elif self.fa_skip_kv_cache:
                # Embedding mode: skip KV cache read and use raw K/V tensors
                # directly via flash_attn_varlen_func. The KV cache write is
                # also skipped (guarded above). This eliminates store_kvcache
                # and prepare_varlen_num_blocks overhead per layer.
                assert k is not None, "fa_skip_kv_cache requires k to be provided"
                assert k_descale is None and v_descale is None, (
                    "fa_skip_kv_cache uses raw K/V tensors, "
                    "FP8 KV cache descaling is not supported in this mode"
                )
                # Piecewise CUDA graph pads the token dimension up to a captured
                # bucket size, so ``q`` has more rows than ``cu_seqlens_q`` covers.
                # ``flash_attn_varlen_func`` requires ``q.shape[0] == cu_seqlens_q[-1]``;
                # otherwise the boundary query block corrupts the last real token's
                # output, producing a NaN embedding (LAST pooling reads that token).
                # Append the padded tail as a dummy, self-attending segment so every
                # row is a valid sequence. Real tokens stay in their own segment and
                # are unaffected. Built once per forward and cached on the metadata
                # (reused across layers). ``extend_num_tokens`` is a python int equal
                # to ``cu_seqlens_q[-1]`` for extend/prefill forwards, so it needs no
                # device sync. With no padding -- or if the count is unavailable (e.g.
                # any non-piecewise path) -- cu_seqlens_q already covers q, so fall
                # through to using it as-is (no dummy segment).
                if metadata.fa_skip_cu_seqlens_q is None:
                    num_real_tokens = forward_batch.extend_num_tokens
                    num_padded_tokens = q.shape[0]
                    if (
                        num_real_tokens is not None
                        and num_real_tokens < num_padded_tokens
                    ):
                        metadata.fa_skip_cu_seqlens_q = torch.cat(
                            [cu_seqlens_q, cu_seqlens_q.new_tensor([num_padded_tokens])]
                        )
                        metadata.fa_skip_max_seqlen_q = max(
                            int(max_seqlen_q), num_padded_tokens - num_real_tokens
                        )
                    else:
                        metadata.fa_skip_cu_seqlens_q = cu_seqlens_q
                        metadata.fa_skip_max_seqlen_q = max_seqlen_q
                q = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                result = self.flash_attn_varlen_func(
                    q=q,
                    k=k.view(-1, layer.tp_k_head_num, layer.head_dim),
                    v=v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    cu_seqlens_q=metadata.fa_skip_cu_seqlens_q,
                    cu_seqlens_k=metadata.fa_skip_cu_seqlens_q,
                    max_seqlen_q=metadata.fa_skip_max_seqlen_q,
                    max_seqlen_k=metadata.fa_skip_max_seqlen_q,
                    softmax_scale=layer.scaling,
                    causal=causal,
                    window_size=window_size,
                    softcap=layer.logit_cap,
                    num_splits=num_splits,
                    out=_fa_out,
                    **kwargs,
                    ver=ver,
                )
            elif rel_bias_compact_decode:
                assert forward_batch.forward_mode.is_target_verify()
                assert not (use_local_attn or use_cascade_attn or return_lse)
                from sglang.kernels.ops.attention.inkling2_attn import rel_bias_partials

                result = rel_bias_decode_epilogue(
                    *rel_bias_partials(
                        q.view(-1, layer.tp_q_head_num, layer.head_dim),
                        key_cache,
                        value_cache,
                        page_table,
                        cache_seqlens,
                        rel_bias,
                        layer.scaling,
                        _fa_out,
                        window_size_left=(
                            window_size[0] if window_size[0] >= 0 else None
                        ),
                        verify=True,
                        **self._mxfp8_kv_scales(layer),
                    )
                )
            else:
                q = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                # Only the SM120 FA4 verify policy plans on max_seqlen_k; the FA3
                # wrapper does not take the argument.
                if forward_max_seqlen_k is not None:
                    kwargs["max_seqlen_k"] = forward_max_seqlen_k
                fused_gate = self._prepare_fa4_output_gate(
                    output_gate,
                    q=q,
                    layer=layer,
                    ver=ver,
                    eligible=(
                        not use_cascade_attn
                        and key_cache.dtype == torch.bfloat16
                        and value_cache.dtype == torch.bfloat16
                    ),
                )
                if fused_gate is not None:
                    kwargs["output_gate"] = fused_gate
                    output_gate_applied = True
                result = self.flash_attn_with_kvcache(
                    q=q,
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k_new=cu_seqlens_k if not use_local_attn else None,
                    max_seqlen_q=max_seqlen_q,
                    softmax_scale=layer.scaling,
                    causal=False if use_cascade_attn else causal,
                    window_size=window_size,
                    softcap=layer.logit_cap,
                    return_softmax_lse=use_cascade_attn or return_lse,
                    num_splits=forward_num_splits,
                    out=_fa_out,
                    **kwargs,
                    ver=ver,
                )

            if return_lse and not use_cascade_attn:
                if not isinstance(result, tuple):
                    raise RuntimeError("This extend path does not return an LSE.")
                o, softmax_lse, *_ = result
                extend_lse = (
                    softmax_lse.T
                    if getattr(layer, "strided_lse", False)
                    else softmax_lse.T.contiguous()
                )
                result = o
            if use_cascade_attn:
                o, softmax_lse, *rest = result
                suffix_metadata = self.forward_metadata_spec_decode_expand
                suffix_page_table = suffix_metadata.page_table
                if forward_batch.spec_algorithm.is_eagle():
                    # Each query sees its ancestors, not the whole tree.
                    suffix_page_table = suffix_page_table[
                        :, : forward_batch.spec_info.max_tree_depth
                    ]
            if (
                use_cascade_attn
                and (
                    forward_batch.spec_algorithm.is_uno()
                    or (
                        forward_batch.spec_algorithm.is_eagle()
                        and suffix_page_table.shape[1] <= 64
                        and layer.head_dim <= 128
                    )
                )
                and can_use_fused_suffix_attention_merge(
                    layer=layer,
                    q=q,
                    key_cache=key_cache,
                    value_cache=value_cache,
                    extra_kwargs=kwargs,
                )
            ):
                o = merge_suffix_attention_in_place(
                    q=q,
                    k_cache=key_cache.view(-1, layer.tp_k_head_num, layer.head_dim),
                    v_cache=value_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    suffix_page_table=suffix_page_table,
                    suffix_cache_seqlens=suffix_metadata.cache_seqlens_int32,
                    prefix=o,
                    prefix_lse=softmax_lse,
                    softmax_scale=layer.scaling,
                )
            elif use_cascade_attn:
                o_expand, softmax_lse_expand, *rest_expand = (
                    self._forward_suffix_attention(
                        q,
                        # The suffix table contains physical token slots.
                        paged_view(
                            key_cache.view(-1, layer.tp_k_head_num, layer.head_dim), 1
                        ),
                        paged_view(
                            value_cache.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                            1,
                        ),
                        layer,
                        window_size,
                        kwargs,
                        ver,
                    )
                )
                o, _ = merge_state_v2_wrapper(
                    o,
                    softmax_lse.T.contiguous(),
                    o_expand,
                    softmax_lse_expand.T.contiguous(),
                )
            else:
                o = result
        else:
            if (
                forward_batch.attn_attend_prefix_cache is not None
                and not forward_batch.forward_mode.is_target_verify()
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                # Do multi-head attention with chunked prefix cache
                if forward_batch.attn_attend_prefix_cache:
                    assert not get_schedule().disable_chunked_prefix_cache
                    # MHA for chunked prefix kv cache when running model with MLA
                    assert forward_batch.prefix_chunk_idx is not None
                    assert forward_batch.prefix_chunk_cu_seq_lens is not None
                    assert forward_batch.prefix_chunk_max_seq_lens is not None

                    chunk_idx = forward_batch.prefix_chunk_idx
                    assert chunk_idx >= 0

                    assert forward_batch.mha_return_lse
                    output = self.flash_attn_varlen_func(
                        q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                        k=k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                        v=v.view(-1, layer.tp_k_head_num, layer.v_head_dim).to(q.dtype),
                        cu_seqlens_q=metadata.cu_seqlens_q,
                        cu_seqlens_k=forward_batch.prefix_chunk_cu_seq_lens[chunk_idx],
                        max_seqlen_q=metadata.max_seq_len_q,
                        max_seqlen_k=forward_batch.prefix_chunk_max_seq_lens[chunk_idx],
                        softmax_scale=layer.scaling,
                        causal=False,
                        return_softmax_lse=True,
                        out=_fa_out,
                        **kwargs,
                        ver=ver,
                    )
                else:
                    # MHA for extend part of sequence without attending prefix kv cache
                    cu_seqlens_k = (
                        metadata.cu_seqlens_q
                        if not forward_batch.mha_one_shot
                        else metadata.cu_seqlens_k
                    )
                    max_seqlen_k = (
                        metadata.max_seq_len_q
                        if not forward_batch.mha_one_shot
                        else metadata.max_seq_len_k
                    )
                    output = self.flash_attn_varlen_func(
                        q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                        k=k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                        v=v.view(-1, layer.tp_k_head_num, layer.v_head_dim).to(q.dtype),
                        cu_seqlens_q=metadata.cu_seqlens_q,
                        cu_seqlens_k=cu_seqlens_k,
                        max_seqlen_q=metadata.max_seq_len_q,
                        max_seqlen_k=max_seqlen_k,
                        softmax_scale=layer.scaling,
                        causal=True,
                        return_softmax_lse=forward_batch.mha_return_lse,
                        out=_fa_out,
                        **kwargs,
                        ver=ver,
                    )
                if forward_batch.mha_return_lse:
                    output, lse, *rest = output
                    lse = torch.transpose(lse, 0, 1).contiguous()
                    if output_gate is not None:
                        output = self._apply_fallback_output_gate(
                            output.view(-1, layer.tp_q_head_num * layer.v_head_dim),
                            output_gate,
                        ).view(output.shape)
                    return output, lse
                if output_gate is not None:
                    output = self._apply_fallback_output_gate(
                        output.view(-1, layer.tp_q_head_num * layer.v_head_dim),
                        output_gate,
                    ).view(output.shape)
                return output
            else:
                # FA4 absorbed MLA is shared by extend and decode: once qv is
                # threaded through the wrappers, decode's flash_attn_with_kvcache
                # call takes the same qv/ver arguments as this extend path.
                assert self.fa_impl_ver in (3, 4), "Only FA3/FA4 support here"
                # Do absorbed multi-latent attention
                dcp = forward_batch.attn_dcp_metadata if self._use_mla_dcp() else None
                if dcp is not None:
                    page_table = self._get_mla_dcp_prefill_page_table(forward_batch)
                kv_cache = (
                    dcp.dcp_kv_buffer
                    if dcp is not None
                    else self.kv_layers.read(layer.layer_id).key()
                ).to(q.dtype)
                k_rope = kv_cache[:, :, layer.v_head_dim :]
                c_kv = kv_cache[:, :, : layer.v_head_dim]
                kv_page_size = 1 if dcp is not None else self.page_size
                k_rope_cache = paged_view(k_rope, kv_page_size)
                c_kv_cache = paged_view(c_kv, kv_page_size)
                if q_rope is not None:
                    q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
                    q_rope = q_rope.view(
                        -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
                    )
                else:
                    q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                    q_nope = q_all[:, :, : layer.v_head_dim]
                    q_rope = q_all[:, :, layer.v_head_dim :]

                if cp_active:
                    # MLA CP: q is rank-local zigzag-split; run the
                    # absorbed-MLA kernel twice (prev/next halves) against
                    # the full latent KV pool through the selected strategy.
                    assert not use_cascade_attn, (
                        "Cascade attention under MLA CP is not supported."
                    )

                    def _mla_cp_attn(
                        q_chunk,
                        cu_seqlens_q_cp,
                        cache_seqlens_cp,
                        max_seqlen_q_cp,
                    ):
                        q_nope_chunk, q_rope_chunk = q_chunk
                        return self.flash_attn_with_kvcache(
                            q=q_rope_chunk,
                            qv=q_nope_chunk,
                            k_cache=k_rope_cache,
                            v_cache=c_kv_cache,
                            page_table=page_table,
                            cache_seqlens=cache_seqlens_cp,
                            cu_seqlens_q=cu_seqlens_q_cp,
                            cu_seqlens_k_new=(
                                cu_seqlens_k if not use_local_attn else None
                            ),
                            max_seqlen_q=max_seqlen_q_cp,
                            softmax_scale=layer.scaling,
                            causal=causal,
                            softcap=layer.logit_cap,
                            k_descale=fa_k_descale,
                            v_descale=fa_v_descale,
                            num_splits=num_splits,
                            ver=ver,
                        )

                    cp_strategy = get_cp_strategy()
                    assert cp_strategy is not None
                    o = cp_strategy.run_attention(
                        (q_nope, q_rope),
                        forward_batch,
                        self.device,
                        _mla_cp_attn,
                        attention_backend=CPAttentionBackendKind.FLASH_ATTENTION,
                    )
                else:
                    result = self.flash_attn_with_kvcache(
                        q=q_rope,
                        k_cache=k_rope_cache,
                        v_cache=c_kv_cache,
                        qv=q_nope,
                        page_table=page_table,
                        cache_seqlens=cache_seqlens,
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_k_new=cu_seqlens_k if not use_local_attn else None,
                        max_seqlen_q=max_seqlen_q,
                        softmax_scale=layer.scaling,
                        causal=False if use_cascade_attn else causal,
                        softcap=layer.logit_cap,
                        k_descale=fa_k_descale,
                        v_descale=fa_v_descale,
                        return_softmax_lse=use_cascade_attn,
                        num_splits=num_splits,
                        ver=ver,
                    )
                    if use_cascade_attn:
                        o, softmax_lse, *rest = result
                        o_expand, softmax_lse_expand, *rest_expand = (
                            self.flash_attn_with_kvcache(
                                q=q_rope,
                                k_cache=k_rope_cache,
                                v_cache=c_kv_cache,
                                qv=q_nope,
                                page_table=self.forward_metadata_spec_decode_expand.page_table,
                                cache_seqlens=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                                cu_seqlens_q=self.forward_metadata_spec_decode_expand.cu_seqlens_q,
                                cu_seqlens_k_new=self.forward_metadata_spec_decode_expand.cu_seqlens_k,
                                max_seqlen_q=self.forward_metadata_spec_decode_expand.max_seq_len_q,
                                softmax_scale=layer.scaling,
                                causal=False,
                                window_size=window_size,
                                softcap=layer.logit_cap,
                                k_descale=fa_k_descale,
                                v_descale=fa_v_descale,
                                return_softmax_lse=True,
                                num_splits=num_splits,
                                ver=ver,
                            )
                        )
                        o, _ = merge_state_v2_wrapper(
                            o,
                            softmax_lse.T.contiguous(),
                            o_expand,
                            softmax_lse_expand.T.contiguous(),
                        )
                    else:
                        o = result

        o = o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        if output_gate is not None and not output_gate_applied:
            o = self._apply_fallback_output_gate(o, output_gate)
        if return_lse:
            if extend_lse is None:
                raise RuntimeError("This extend path does not return an LSE.")
            return o, extend_lse
        return o

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        q_descale: Optional[torch.Tensor] = None,
        k_descale: Optional[torch.Tensor] = None,
        v_descale: Optional[torch.Tensor] = None,
        score_mod=None,
        aux_tensors=None,
        rel_bias=None,
        rel_bias_event=None,
        return_lse: bool = False,
        rel_bias_compact_decode: bool = False,
        rel_bias_decode_epilogue=None,
        output_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_gate_applied = False
        if layer.window_anchor_at_start:
            raise NotImplementedError("Block-anchored windows are extend-only")
        ver = self._ver_for(layer)
        if score_mod is not None and ver != 4:
            raise RuntimeError("score_mod is only supported by the FA4 backend.")
        # The generic MLA DCP caller expects (output, LSE) without an explicit
        # return_lse keyword. FA3 uses this tuple for the ag_rs correction.
        return_lse = return_lse or (
            self._use_mla_dcp() and forward_batch.forward_mode.is_decode_or_idle()
        )
        if return_lse and self.use_mla and not self._use_mla_dcp():
            raise NotImplementedError("MLA decode does not return an LSE.")
        num_splits = self.num_splits if layer.num_splits is None else layer.num_splits
        decode_num_splits = (
            self.decode_num_splits if layer.num_splits is None else layer.num_splits
        )
        decode_lse = None
        if k is not None:
            assert v is not None
            if save_kv_cache:
                if not self.use_mla:
                    k_scale = k_descale if self.kv_cache_is_mxfp8 else layer.k_scale
                    v_scale = v_descale if self.kv_cache_is_mxfp8 else layer.v_scale
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        KVWriteLoc.for_layer(
                            forward_batch,
                            layer,
                            window_locs=window_write_locs(
                                self.runner_ids, self.forward_metadata.swa_out_cache_loc
                            ),
                        ),
                        k,
                        v,
                        k_scale,
                        v_scale,
                    )
                else:
                    self.kv_layers.layer(layer.layer_id).store_mla(
                        layer,
                        KVWriteLoc.for_layer(forward_batch, layer),
                        k,
                        k_rope,
                    )

        # Use precomputed metadata across all layers
        metadata = self.forward_metadata
        local_attn_metadata = metadata.local_attn_metadata
        use_local_attn = (
            self.local_attn_builder is not None
            and self.local_attn_builder.applies(layer, metadata)
        )

        # When Spec Decode enabled, forward_decode would be called with two mode:
        # 1. DRAFT_DECODE: we enable cascade attention when top_k > 1
        # 2. IDLE: we don’t need cascade attention, spec_info will be none in this case
        use_cascade_attn = forward_batch.spec_info is not None and self.topk > 1

        # Calculate window size (can be moved to metadata if layer properties don't change)
        # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
        # here is two side inclusive
        is_swa_layer = (
            layer.sliding_window_size is not None and layer.sliding_window_size > -1
        )
        if is_swa_layer and layer.attn_type == AttentionType.ENCODER_ONLY:
            window_size = (layer.sliding_window_size, layer.sliding_window_size)
        elif is_swa_layer:
            window_size = (layer.sliding_window_size, 0)
        else:
            window_size = (-1, -1)

        causal = True
        if layer.is_cross_attention or layer.attn_type == AttentionType.ENCODER_ONLY:
            causal = False

        kwargs = {}
        if layer.pack_gqa is not None:
            kwargs["pack_gqa"] = layer.pack_gqa
        if sinks is not None:
            kwargs["sinks"] = sinks
        if score_mod is not None:
            kwargs["score_mod"] = score_mod
            kwargs["aux_tensors"] = aux_tensors
        kwargs.update(self._mxfp8_sf_kwargs(layer, forward_batch, q_descale))
        if rel_bias is not None:
            if ver != 4 and not rel_bias_compact_decode:
                raise RuntimeError(
                    "rel_bias (sheared bias) is only supported by the FA4 backend."
                )
            if rel_bias_event is not None:
                # rel_bias (rel_logits) is produced on InklingAttention's alt stream;
                # join it here -- as late as possible, just before the kernel reads
                # it -- so rel_logits_proj overlaps the KV-write above.
                rel_bias_event.wait()
            kwargs["rel_bias"] = rel_bias
            if metadata is self.full_cg_prefill_metadata:
                # Full-CG reuses the cu_seqlens pointer with new values each replay.
                # Disable its pointer-keyed schedule cache so the graph refreshes it.
                kwargs["rel_bias_prep_cache"] = None
            else:
                if metadata.rel_bias_prep_cache is None:
                    metadata.rel_bias_prep_cache = {}
                kwargs["rel_bias_prep_cache"] = metadata.rel_bias_prep_cache

        _fa_out = (
            forward_batch._attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            if getattr(forward_batch, "_attn_output", None) is not None
            else None
        )
        if layer.out_dtype is not None and not rel_bias_compact_decode:
            if ver != 4:
                raise ValueError("Explicit attention output dtype requires FA4")
            if _fa_out is None:
                _fa_out = torch.empty(
                    (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                    dtype=layer.out_dtype,
                    device=q.device,
                )

        q, q_rope, k_rope, fa_k_descale, fa_v_descale = self.prepare_paged_mha_query(
            q,
            q_rope,
            k_rope,
            layer,
            logical_batch_size=forward_batch.batch_size,
            kv_head_num=layer.tp_k_head_num,
            is_prefill=False,
            ver=ver,
        )
        if fa_k_descale is not None:
            kwargs["k_descale"] = fa_k_descale
            kwargs["v_descale"] = fa_v_descale
        if not self.use_mla:
            # Do multi-head attention

            key_cache, value_cache = self.get_paged_mha_kv_cache(
                layer,
            )
            if self.mxfp8_via_bf16 and (layer.is_cross_attention or use_local_attn):
                raise NotImplementedError(
                    "MXFP8 KV cache on SM90 / SM120 does not support cross or chunked "
                    "local attention."
                )

            if layer.is_cross_attention:
                # Always use non-chunked logic for cross-attention
                if self._decode_uses_static_max_seqlen_k:
                    kwargs["max_seqlen_k"] = metadata.encoder_max_seq_len_k
                o = self.flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=metadata.encoder_page_table,
                    cache_seqlens=metadata.encoder_lens_int32,
                    cu_seqlens_q=metadata.cu_seqlens_q,
                    cu_seqlens_k_new=metadata.encoder_cu_seqlens_k,
                    max_seqlen_q=1,
                    softmax_scale=layer.scaling,
                    causal=False,
                    window_size=(-1, -1),
                    softcap=layer.logit_cap,
                    num_splits=num_splits,
                    **kwargs,
                    ver=ver,
                )
            elif use_local_attn:
                # Use chunked (local) attention batching for self-attention
                if self._decode_uses_static_max_seqlen_k:
                    kwargs["max_seqlen_k"] = local_attn_metadata.local_max_seq_len
                o = self.flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=local_attn_metadata.local_block_table,
                    cache_seqlens=local_attn_metadata.local_seqused_k,
                    cu_seqlens_q=local_attn_metadata.local_query_start_loc,
                    cu_seqlens_k_new=None,
                    max_seqlen_q=local_attn_metadata.local_max_query_len,
                    softmax_scale=layer.scaling,
                    causal=True,
                    window_size=(-1, -1),
                    softcap=layer.logit_cap,
                    num_splits=num_splits,
                    **kwargs,
                    ver=ver,
                )
            else:
                page_table = metadata.page_table
                if is_swa_layer and self.use_sliding_window_kv_pool:
                    if metadata.swa_page_table is not None:
                        page_table = metadata.swa_page_table
                    else:
                        page_table = (
                            self._swa_ids(metadata.page_table * self.page_size)
                            // self.page_size
                        ).to(torch.int32)
                cache_seqlens = metadata.cache_seqlens_int32
                max_seqlen_q = metadata.max_seq_len_q

                pa_swa_active = False
                if self.is_prefill_aware_swa and metadata.pa_swa_page_table is not None:
                    page_table = metadata.pa_swa_page_table
                    cache_seqlens = metadata.pa_swa_cache_seqlens
                    window_size = (-1, -1)
                    pa_swa_active = True

                q_reshaped = q.contiguous().view(
                    -1, layer.tp_q_head_num, layer.head_dim
                )

                # Default: single-token self-attention
                # The precomputed FA3 metadata assumes causal, full-context attention.
                sched_meta = None
                if (
                    metadata.scheduler_metadata is not None
                    and causal
                    and not is_swa_layer
                    and not use_cascade_attn
                    and not pa_swa_active
                ):
                    sched_meta = metadata.scheduler_metadata
                if self._decode_uses_static_max_seqlen_k:
                    kwargs["max_seqlen_k"] = metadata.max_seq_len_k
                if rel_bias_compact_decode:
                    assert not (use_cascade_attn or pa_swa_active or return_lse)
                    from sglang.kernels.ops.attention.inkling2_attn import (
                        rel_bias_partials,
                    )

                    result = rel_bias_decode_epilogue(
                        *rel_bias_partials(
                            q_reshaped,
                            key_cache,
                            value_cache,
                            page_table,
                            cache_seqlens,
                            rel_bias,
                            layer.scaling,
                            _fa_out,
                            window_size_left=(
                                window_size[0] if window_size[0] >= 0 else None
                            ),
                            verify=False,
                            **self._mxfp8_kv_scales(layer),
                        )
                    )
                else:
                    if self.mxfp8_via_bf16:
                        # FA4 would dequantize every sequence's whole context
                        # into the workspace on each step.
                        raise NotImplementedError(
                            "MXFP8 KV cache on SM90 / SM120 decodes only through the "
                            "relative-bias decode kernel."
                        )
                    fused_gate = self._prepare_fa4_output_gate(
                        output_gate,
                        q=q_reshaped,
                        layer=layer,
                        ver=ver,
                        eligible=(
                            not use_cascade_attn
                            and key_cache.dtype == torch.bfloat16
                            and value_cache.dtype == torch.bfloat16
                        ),
                    )
                    if fused_gate is not None:
                        kwargs["output_gate"] = fused_gate
                        output_gate_applied = True
                    result = self.flash_attn_with_kvcache(
                        q=q_reshaped,
                        k_cache=key_cache,
                        v_cache=value_cache,
                        page_table=page_table,
                        cache_seqlens=cache_seqlens,
                        cu_seqlens_q=metadata.cu_seqlens_q,
                        max_seqlen_q=max_seqlen_q,
                        softmax_scale=layer.scaling,
                        causal=False if use_cascade_attn else causal,
                        window_size=window_size,
                        softcap=layer.logit_cap,
                        return_softmax_lse=use_cascade_attn or return_lse,
                        num_splits=(
                            decode_num_splits
                            if not is_swa_layer
                            and not use_cascade_attn
                            and not pa_swa_active
                            else num_splits
                        ),
                        out=_fa_out,
                        scheduler_metadata=sched_meta,
                        **kwargs,
                        ver=ver,
                    )
                if return_lse and not use_cascade_attn:
                    o, softmax_lse, *_ = result
                    # Layers flagged strided_lse read the (heads, tokens) LSE
                    # through its transposed view instead of a copy.
                    decode_lse = (
                        softmax_lse.T
                        if getattr(layer, "strided_lse", False)
                        else softmax_lse.T.contiguous()
                    )
                    result = o
                if use_cascade_attn:
                    o, softmax_lse, *rest = result
                    if self._decode_uses_static_max_seqlen_k:
                        kwargs["max_seqlen_k"] = (
                            self.forward_metadata_spec_decode_expand.max_seq_len_k
                        )
                    o_expand, softmax_lse_expand, *rest_expand = (
                        self._forward_suffix_attention(
                            q_reshaped,
                            key_cache,
                            value_cache,
                            layer,
                            window_size,
                            kwargs,
                            ver,
                        )
                    )
                    o, _ = merge_state_v2(
                        o,
                        softmax_lse.T.contiguous(),
                        o_expand,
                        softmax_lse_expand.T.contiguous(),
                    )
                else:
                    o = result
        else:
            # Do absorbed multi-latent attention
            kv_cache = self.kv_layers.read(layer.layer_id).key().to(q.dtype)
            k_rope = kv_cache[:, :, layer.v_head_dim :]
            c_kv = kv_cache[:, :, : layer.v_head_dim]
            k_rope_cache = paged_view(k_rope, self.page_size)
            c_kv_cache = paged_view(c_kv, self.page_size)

            if q_rope is not None:
                q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
                q_rope = q_rope.view(
                    -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
                )
            else:
                q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                q_nope = q_all[:, :, : layer.v_head_dim]
                q_rope = q_all[:, :, layer.v_head_dim :]
            max_seqlen_q = metadata.max_seq_len_q
            result = self.flash_attn_with_kvcache(
                q=q_rope,
                k_cache=k_rope_cache,
                v_cache=c_kv_cache,
                qv=q_nope,
                page_table=metadata.page_table,
                cache_seqlens=metadata.cache_seqlens_int32,
                cu_seqlens_q=metadata.cu_seqlens_q,
                cu_seqlens_k_new=metadata.cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                softmax_scale=layer.scaling,
                causal=False if use_cascade_attn else causal,
                softcap=layer.logit_cap,
                k_descale=fa_k_descale,
                v_descale=fa_v_descale,
                return_softmax_lse=use_cascade_attn or return_lse,
                num_splits=num_splits,
                ver=ver,
            )
            if return_lse and not use_cascade_attn:
                o, softmax_lse, *_ = result
                result, decode_lse = _mask_empty_dcp_decode_rows(
                    o, softmax_lse, metadata.cache_seqlens_int32
                )
            if use_cascade_attn:
                o, softmax_lse, *rest = result
                o_expand, softmax_lse_expand, *rest_expand = (
                    self.flash_attn_with_kvcache(
                        q=q_rope,
                        k_cache=k_rope_cache,
                        v_cache=c_kv_cache,
                        qv=q_nope,
                        page_table=self.forward_metadata_spec_decode_expand.page_table,
                        cache_seqlens=self.forward_metadata_spec_decode_expand.cache_seqlens_int32,
                        cu_seqlens_q=self.forward_metadata_spec_decode_expand.cu_seqlens_q,
                        cu_seqlens_k_new=self.forward_metadata_spec_decode_expand.cu_seqlens_k,
                        max_seqlen_q=self.forward_metadata_spec_decode_expand.max_seq_len_q,
                        softmax_scale=layer.scaling,
                        causal=False,
                        window_size=window_size,
                        softcap=layer.logit_cap,
                        k_descale=fa_k_descale,
                        v_descale=fa_v_descale,
                        return_softmax_lse=True,
                        num_splits=num_splits,
                        ver=ver,
                    )
                )
                o, _ = merge_state_v2(
                    o,
                    softmax_lse.T.contiguous(),
                    o_expand,
                    softmax_lse_expand.T.contiguous(),
                )
            else:
                o = result

        o = o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        if output_gate is not None and not output_gate_applied:
            o = self._apply_fallback_output_gate(o, output_gate)
        if return_lse:
            if decode_lse is None:
                raise RuntimeError("This decode path does not return an LSE.")
            return o, decode_lse
        return o

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Initialize CUDA graph state for the attention backend.

        Args:
            max_bs (int): Maximum batch size to support in CUDA graphs

        This creates fixed-size tensors that will be reused during CUDA graph replay
        to avoid memory allocations.
        """
        # This is being used by normal decode and draft decode when topk == 1
        self.decode_cuda_graph_metadata = {
            "cache_seqlens": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "cu_seqlens_q": torch.arange(
                0, max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "page_table": torch.zeros(
                max_bs,
                self.max_num_pages,
                dtype=torch.int32,
                device=self.device,
            ),
            "strided_indices": torch.arange(
                0, self.max_kv_len, self.page_size, device=self.device
            ),
        }
        # Pre-allocate scheduler_metadata buffer for CUDA graph
        # Size: 1 (semaphore) + round_up(max_bs, 4) * 4 (causal decode vectors)
        if self._get_scheduler_metadata is not None and not self.use_mla:
            b_rounded = ((max_bs + 3) // 4) * 4
            self._sched_meta_buf = torch.zeros(
                1 + b_rounded * 4, dtype=torch.int32, device=self.device
            )
        else:
            self._sched_meta_buf = None

        if self.local_attn_builder is not None:
            self.decode_cuda_graph_local_attn_metadata = (
                self.local_attn_builder.alloc_cuda_graph_buffers(max_bs)
            )

        if self.use_sliding_window_kv_pool:
            self.decode_cuda_graph_metadata["swa_page_table"] = torch.zeros(
                max_bs,
                self.max_num_pages,
                dtype=torch.int32,
                device=self.device,
            )
            # SWA write-target buffer; metadata binds a [:num_tokens] view,
            # refilled from the live out_cache_loc before each replay.
            self.cuda_graph_swa_out_cache_loc = torch.zeros(
                max_num_tokens,
                dtype=torch.int64,
                device=self.device,
            )

        # This is used by draft decode's first half of metadata when topk > 1
        if self.topk > 1:
            self.draft_decode_metadata_topk_normal = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.topk + 1,
                    step=self.topk,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    self.max_kv_len,
                    dtype=torch.int32,
                    device=self.device,
                ),
            }

            # This is used by draft decode's second half of metadata when topk > 1
            decode_length = self.speculative_step_id + 1
            self.draft_decode_metadata_topk_expand = {
                "cache_seqlens": torch.full(
                    (max_bs * self.topk,),
                    decode_length,
                    device=self.device,
                    dtype=torch.int32,
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.topk + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.arange(
                    0,
                    max_bs * self.topk * decode_length + 1,
                    step=decode_length,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "page_table": torch.zeros(
                    max_bs * self.topk,
                    decode_length + 1,  # Additional page for last partial page
                    dtype=torch.int32,
                    device=self.device,
                ),
            }

        if (
            self.speculative_num_draft_tokens is not None
            and self.speculative_num_draft_tokens > 0
        ):
            # "page_table_draft_decode" will be set only when spec decoding enabled to save memory
            self.decode_cuda_graph_metadata["page_table_draft_decode"] = torch.zeros(
                max_bs,
                self.max_num_pages,
                dtype=torch.int32,
                device=self.device,
            )

            self.target_verify_metadata = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.speculative_num_draft_tokens + 1,
                    step=self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    self.max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "strided_indices": torch.arange(
                    0,
                    self.max_kv_len,
                    self.page_size,
                    device=self.device,
                ),
            }

            # topk<=1 never extracts the mask; both metadata paths gate on topk > 1.
            self._verify_mask = maybe_create_verify_mask(
                is_draft_runner=self.is_draft_runner,
                skip_prefill=self.skip_prefill,
                max_bs=max_bs,
                max_kv_len=self.max_kv_len,
                num_draft_tokens=self.speculative_num_draft_tokens,
                device=self.device,
                is_read=self.topk > 1,
            )

            self.draft_extend_metadata = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.zeros(
                    max_bs + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    self.max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "strided_indices": torch.arange(
                    0,
                    self.max_kv_len,
                    self.page_size,
                    device=self.device,
                ),
            }

            if self.use_sliding_window_kv_pool:
                self.target_verify_metadata["swa_page_table"] = torch.zeros(
                    max_bs,
                    self.max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                )
                self.draft_extend_metadata["swa_page_table"] = torch.zeros(
                    max_bs,
                    self.max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                )

        if self.topk > 1:
            self.target_verify_metadata_topk_normal = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.speculative_num_draft_tokens + 1,
                    step=self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    self.max_kv_len,
                    dtype=torch.int32,
                    device=self.device,
                ),
            }

            self.target_verify_metadata_topk_expand = {
                "cache_seqlens": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.speculative_num_draft_tokens + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "page_table": torch.zeros(
                    max_bs * self.speculative_num_draft_tokens,
                    self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
            }

            if self.has_swa:
                self.target_verify_metadata_topk_swa = {
                    "cache_seqlens": torch.zeros(
                        max_bs * self.speculative_num_draft_tokens,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "cu_seqlens_k": torch.zeros(
                        max_bs * self.speculative_num_draft_tokens + 1,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    "cu_seqlens_q": torch.arange(
                        0,
                        max_bs * self.speculative_num_draft_tokens + 1,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    # Width covers the static max_seq_len_k bound + draft
                    # columns (checked by assert_buffer_fits at the merge).
                    "page_table": torch.zeros(
                        max_bs * self.speculative_num_draft_tokens,
                        self.max_kv_len + self.speculative_num_draft_tokens,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                }

        # Only allocate encoder metadata for encoder-decoder models
        if self.is_encoder_decoder:
            self.encoder_metadata = {
                "encoder_page_table": torch.zeros(
                    max_bs,
                    self.max_kv_len,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "encoder_lens_int32": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "encoder_cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
            }
        else:
            # For decoder-only models, skip encoder_metadata allocation
            self.encoder_metadata = {}

    def _bind_metadata_buffers(
        self,
        bs: int,
        num_tokens: int,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        device: torch.device,
    ) -> tuple:
        """Create FlashAttentionMetadata with pre-allocated buffer slice refs.

        Assigns all buffer slice references but does NOT fill data values.
        Stores the new metadata object(s) in the appropriate lookup dicts.
        Returns (metadata, metadata_expand).
        """
        metadata = FlashAttentionMetadata()
        metadata_expand = FlashAttentionMetadata()

        if forward_mode.is_decode_or_idle():
            if spec_info is not None:
                if self.topk <= 1:
                    # Draft Decode topk=1
                    metadata.cache_seqlens_int32 = self.decode_cuda_graph_metadata[
                        "cache_seqlens"
                    ][:bs]
                    metadata.cu_seqlens_q = self.decode_cuda_graph_metadata[
                        "cu_seqlens_q"
                    ][: bs + 1]
                    metadata.cu_seqlens_k = self.decode_cuda_graph_metadata[
                        "cu_seqlens_k"
                    ][: bs + 1]
                    metadata.page_table = self.decode_cuda_graph_metadata[
                        "page_table_draft_decode"
                    ][:bs, :]
                    if self.use_sliding_window_kv_pool:
                        metadata.swa_page_table = self.decode_cuda_graph_metadata[
                            "swa_page_table"
                        ][:bs, :]
                        metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[
                            :num_tokens
                        ]
                    self.decode_cuda_graph_metadata[bs] = metadata
                else:
                    # Draft Decode topk>1: two metadata objects
                    metadata.cache_seqlens_int32 = (
                        self.draft_decode_metadata_topk_normal["cache_seqlens"][:bs]
                    )
                    metadata.max_seq_len_q = self.topk
                    metadata.cu_seqlens_q = self.draft_decode_metadata_topk_normal[
                        "cu_seqlens_q"
                    ][: bs + 1]
                    metadata.cu_seqlens_k = self.draft_decode_metadata_topk_normal[
                        "cu_seqlens_k"
                    ][: bs + 1]
                    metadata.page_table = self.draft_decode_metadata_topk_normal[
                        "page_table"
                    ][:bs, :]

                    metadata_expand.cache_seqlens_int32 = (
                        self.draft_decode_metadata_topk_expand["cache_seqlens"][
                            : bs * self.topk
                        ]
                    )
                    metadata_expand.max_seq_len_q = 1
                    metadata_expand.cu_seqlens_q = (
                        self.draft_decode_metadata_topk_expand["cu_seqlens_q"][
                            : bs * self.topk + 1
                        ]
                    )
                    metadata_expand.cu_seqlens_k = (
                        self.draft_decode_metadata_topk_expand["cu_seqlens_k"][
                            : bs * self.topk + 1
                        ]
                    )
                    metadata_expand.page_table = self.draft_decode_metadata_topk_expand[
                        "page_table"
                    ][: bs * self.topk]
                    self.draft_decode_metadata_topk_normal[bs] = metadata
                    self.draft_decode_metadata_topk_expand[bs] = metadata_expand
            else:
                # Normal Decode
                metadata.cache_seqlens_int32 = self.decode_cuda_graph_metadata[
                    "cache_seqlens"
                ][:bs]
                metadata.cu_seqlens_q = self.decode_cuda_graph_metadata["cu_seqlens_q"][
                    : bs + 1
                ]
                metadata.cu_seqlens_k = self.decode_cuda_graph_metadata["cu_seqlens_k"][
                    : bs + 1
                ]
                metadata.page_table = self.decode_cuda_graph_metadata["page_table"][
                    :bs, :
                ]
                if self.is_prefill_aware_swa:
                    metadata.pa_swa_page_table = metadata.page_table
                    metadata.pa_swa_cache_seqlens = metadata.cache_seqlens_int32
                if self.use_sliding_window_kv_pool:
                    metadata.swa_page_table = self.decode_cuda_graph_metadata[
                        "swa_page_table"
                    ][:bs, :]
                    metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[
                        :num_tokens
                    ]
                self.decode_cuda_graph_metadata[bs] = metadata

        elif forward_mode.is_target_verify():
            if self.topk <= 1:
                metadata.cache_seqlens_int32 = self.target_verify_metadata[
                    "cache_seqlens"
                ][:bs]
                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                if self._decode_uses_static_max_seqlen_k and encoder_lens is None:
                    # A verify takes the decode SplitKV plan on this runtime,
                    # and the graph bakes it: plan on the replay bound, as decode does.
                    metadata.max_seq_len_k = self.max_kv_len
                metadata.cu_seqlens_q = self.target_verify_metadata["cu_seqlens_q"][
                    : bs + 1
                ]
                metadata.cu_seqlens_k = self.target_verify_metadata["cu_seqlens_k"][
                    : (bs + 1)
                ]
                metadata.page_table = self.target_verify_metadata["page_table"][:bs, :]
                if self.use_sliding_window_kv_pool:
                    metadata.swa_page_table = self.target_verify_metadata[
                        "swa_page_table"
                    ][:bs, :]
                    metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[
                        :num_tokens
                    ]
                self.target_verify_metadata[bs] = metadata
            else:
                # Target Verify topk>1: two (or three with SWA) metadata objects
                metadata.cache_seqlens_int32 = self.target_verify_metadata_topk_normal[
                    "cache_seqlens"
                ][:bs]
                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                metadata.cu_seqlens_q = self.target_verify_metadata_topk_normal[
                    "cu_seqlens_q"
                ][: bs + 1]
                metadata.cu_seqlens_k = self.target_verify_metadata_topk_normal[
                    "cu_seqlens_k"
                ][: bs + 1]
                metadata.page_table = self.target_verify_metadata_topk_normal[
                    "page_table"
                ][:bs, :]

                metadata_expand.cache_seqlens_int32 = (
                    self.target_verify_metadata_topk_expand["cache_seqlens"][
                        : bs * self.speculative_num_draft_tokens
                    ]
                )
                metadata_expand.max_seq_len_q = 1
                metadata_expand.cu_seqlens_q = self.target_verify_metadata_topk_expand[
                    "cu_seqlens_q"
                ][: bs * self.speculative_num_draft_tokens + 1]
                metadata_expand.cu_seqlens_k = self.target_verify_metadata_topk_expand[
                    "cu_seqlens_k"
                ][: bs * self.speculative_num_draft_tokens + 1]
                metadata_expand.page_table = self.target_verify_metadata_topk_expand[
                    "page_table"
                ][: bs * self.speculative_num_draft_tokens]

                self.target_verify_metadata_topk_normal[bs] = metadata
                self.target_verify_metadata_topk_expand[bs] = metadata_expand
                # topk>1 target-verify early-returns before _apply; bind the
                # view here (buffer refilled at replay).
                if self.use_sliding_window_kv_pool:
                    metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[
                        :num_tokens
                    ]

                if self.has_swa:
                    metadata_swa = FlashAttentionMetadata()
                    metadata_swa.cache_seqlens_int32 = (
                        self.target_verify_metadata_topk_swa["cache_seqlens"][
                            : bs * self.speculative_num_draft_tokens
                        ]
                    )
                    metadata_swa.max_seq_len_q = 1
                    metadata_swa.cu_seqlens_q = self.target_verify_metadata_topk_swa[
                        "cu_seqlens_q"
                    ][: bs * self.speculative_num_draft_tokens + 1]
                    metadata_swa.cu_seqlens_k = self.target_verify_metadata_topk_swa[
                        "cu_seqlens_k"
                    ][: bs * self.speculative_num_draft_tokens + 1]
                    metadata_swa.page_table = self.target_verify_metadata_topk_swa[
                        "page_table"
                    ][: bs * self.speculative_num_draft_tokens]
                    self.target_verify_metadata_topk_swa[bs] = metadata_swa
                    metadata.swa_spec_metadata = metadata_swa

        elif forward_mode.is_draft_extend_v2():
            num_tokens_per_req = spec_info.num_tokens_per_req
            metadata.cache_seqlens_int32 = self.draft_extend_metadata["cache_seqlens"][
                :bs
            ]
            metadata.max_seq_len_q = num_tokens_per_req
            metadata.cu_seqlens_q = self.draft_extend_metadata["cu_seqlens_q"][: bs + 1]
            metadata.cu_seqlens_k = self.draft_extend_metadata["cu_seqlens_k"][
                : (bs + 1)
            ]
            metadata.page_table = self.draft_extend_metadata["page_table"][:bs, :]
            if self.use_sliding_window_kv_pool:
                metadata.swa_page_table = self.draft_extend_metadata["swa_page_table"][
                    :bs, :
                ]
                metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[
                    :num_tokens
                ]
            self.draft_extend_metadata[bs] = metadata

        if encoder_lens is not None:
            encoder_bs = encoder_lens.numel()
            metadata.encoder_lens_int32 = self.encoder_metadata["encoder_lens_int32"][
                :encoder_bs
            ]
            metadata.encoder_cu_seqlens_k = self.encoder_metadata[
                "encoder_cu_seqlens_k"
            ][: (encoder_bs + 1)]
            metadata.encoder_page_table = self.encoder_metadata["encoder_page_table"][
                :bs, :
            ]

        return metadata, metadata_expand

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    @staticmethod
    def _host_max_seq_len(
        seq_lens_cpu: Optional[torch.Tensor], seq_lens: torch.Tensor
    ) -> int:
        """Host-side max KV length: the CPU mirror when published, else a local
        D2H. Only for paths that accept a host sync (currently prefill-aware
        SWA decode replay)."""
        src = seq_lens_cpu if seq_lens_cpu is not None else seq_lens.cpu()
        return src.max().item()

    def _set_decode_page_metadata(
        self,
        plan: IterationIds,
        metadata,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_len_delta: int,
    ) -> None:
        """Fill `cache_seqlens_int32`, `cu_seqlens_k` and the page table(s).

        Under the unified pool the page tables are the plan's, copied in, so
        the fused kernel is left with the prefix sum alone.
        """
        translated = self.runner_ids.reads_are_translated
        ring = self._draft_kv_ring is not None
        normal_decode_set_metadata(
            metadata.cache_seqlens_int32,
            metadata.cu_seqlens_k,
            metadata.page_table,
            self.req_to_token,
            req_pool_indices,
            self.max_num_pages,
            seq_lens,
            seq_len_delta,
            self.page_size,
            metadata.swa_page_table,
            full_to_swa_index_mapping=(
                self._swa_full_to_swa_index_mapping()
                if self.use_sliding_window_kv_pool
                and not self.runner_ids.is_translating
                else None
            ),
            skip_page_table=translated or ring,
        )
        if ring:
            bs = int(req_pool_indices.numel())
            self._fill_ring_page_table(req_pool_indices, metadata.page_table[:bs])
        if translated:
            # The plan's table reaches `cache_seqlens_int32`, which the kernels
            # bound their reads by: a draft decode reads past `seq_lens`.
            bs = int(req_pool_indices.numel())
            self.runner_ids.copy_page_table(plan, out=metadata.page_table[:bs])
            if metadata.swa_page_table is not None:
                self.runner_ids.copy_page_table(
                    plan,
                    out=metadata.swa_page_table[:bs],
                    kind=IdSpaceKind.SLIDING_WINDOW,
                )

    def _apply_cuda_graph_metadata(
        self,
        plan: IterationIds,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
        out_cache_loc: Optional[torch.Tensor] = None,
        ragged_verify_layout: Optional[RaggedVerifyLayout] = None,
    ):
        """Shared capture+replay body for the cuda-graph init path.

        Public entry: :py:meth:`init_forward_metadata_out_graph`. This helper
        formerly lived as the legacy init_forward_metadata_replay_cuda_graph;
        the capture path used to wrap it. Both legacy method overrides
        are gone.
        """
        seq_lens = seq_lens[:bs]
        # The sync-free path passes seq_lens_cpu=None; branches that still need a
        # host max fall back to the static max_kv_len, so no D2H is forced here.
        seq_lens_cpu = seq_lens_cpu[:bs] if seq_lens_cpu is not None else None
        req_pool_indices = req_pool_indices[:bs]
        device = seq_lens.device
        metadata = None
        metadata_expand = None

        if forward_mode.is_decode_or_idle():
            if spec_info is not None:
                # Draft Decode
                if self.topk <= 1:
                    # When topk = 1, we use the normal decode metadata
                    metadata = self.decode_cuda_graph_metadata[bs]
                    # Page table built on-device (self-guards on cache_seqlens);
                    # max_seq_len_k left unset -- unread here (scheduler_metadata
                    # is normal-decode-only).
                    self._set_decode_page_metadata(
                        plan,
                        metadata,
                        req_pool_indices,
                        seq_lens,
                        self._spec_read_seq_len_delta(forward_mode, spec_info),
                    )

                else:
                    # When top k > 1, we need two specific draft decode metadata, and then merge states
                    # 1. The first half of metadata for prefix tokens
                    metadata = self.draft_decode_metadata_topk_normal[bs]
                    if self.page_size > 1:
                        # First attention handles seq_lens - last_page_lens if page size > 1.
                        last_page_lens = seq_lens % self.page_size
                        seq_lens = seq_lens - last_page_lens
                    metadata.cache_seqlens_int32.copy_(seq_lens)
                    # metadata.max_seq_len_q = self.topk, already set in capture
                    # metadata.cu_seqlens_q already set in capture
                    # metadata.cu_seqlens_k is not needed

                    # Tight page-table bound when the CPU mirror is free.
                    metadata.max_seq_len_k = (
                        seq_lens_cpu.max().item()
                        if seq_lens_cpu is not None
                        else self.max_kv_len
                    )
                    max_seq_pages = (
                        metadata.max_seq_len_k + self.page_size - 1
                    ) // self.page_size
                    strided_indices = self.decode_cuda_graph_metadata["strided_indices"]
                    strided_indices = strided_indices[:max_seq_pages]
                    page_table = (
                        self.req_to_token[
                            req_pool_indices[:, None],  # shape [bs, 1]
                            strided_indices[None, :],  # shape [1, max_seq_pages]
                        ]
                        // self.page_size
                    )
                    metadata.page_table[:, :max_seq_pages].copy_(page_table)
                    # 2. The second half of metadata for draft tokens (per_batch_num_tokens = topk)
                    metadata_expand = self.draft_decode_metadata_topk_expand[bs]
                    decode_length = self.speculative_step_id + 1
                    # shape: [bs, num_steps, topk] -> [bs x topk, num_steps]
                    cache_loc = out_cache_loc.view(-1, self.speculative_num_steps)
                    if self.page_size > 1:
                        # Only the draft tokens produced up to this step are live;
                        # cache_loc arrives num_steps-wide. Slice so the scatter fills at
                        # most decode_length of the (decode_length + 1) expand page_table
                        # columns -- without this the extra distinct pages overflow the row.
                        cache_loc = cache_loc[:, :decode_length]
                        assert_buffer_fits(
                            cache_loc.shape[1],
                            metadata_expand.page_table.shape[1],
                            "draft expand page_table (width decode_length + 1)",
                        )
                        draft_decode_set_expand_metadata(
                            cache_seqlens_int32=metadata_expand.cache_seqlens_int32,
                            page_table=metadata_expand.page_table,
                            last_page_lens=last_page_lens,
                            decode_length=decode_length,
                            cache_loc=cache_loc,
                            topk=self.topk,
                            page_size=self.page_size,
                        )
                    else:
                        num_seqs = cache_loc.shape[0]
                        metadata_expand.page_table[:num_seqs, :decode_length].copy_(
                            cache_loc[:, :decode_length]
                        )
                # TODO: Handle local attention metadata for draft decode when llama4 eagle is supported
            else:
                # Normal Decode
                metadata = self.decode_cuda_graph_metadata[bs]
                if self.is_prefill_aware_swa:
                    # Prefill-aware SWA still needs a host max to bound the
                    # per-batch page table built below.
                    max_len = self._host_max_seq_len(seq_lens_cpu, seq_lens)
                    metadata.max_seq_len_k = max_len
                    pa_max_len = min(
                        self._pa_swa_max_prefill_len + self.sliding_window_size,
                        max_len,
                    )
                    if pa_max_len > 0:
                        _build_pa_page_table(
                            self.req_to_token,
                            req_pool_indices,
                            seq_lens,
                            self._pa_swa_prefill_lens,
                            self.sliding_window_size,
                            bs,
                            pa_max_len,
                            device,
                            dst_page_table=metadata.page_table,
                            dst_kv_lens=metadata.cache_seqlens_int32,
                        )
                else:
                    # Page table uses the static max_num_pages bound (no D2H).
                    # max_seq_len_k only feeds scheduler_metadata below, so use
                    # the free CPU mirror for a tight split heuristic when present.
                    metadata.max_seq_len_k = (
                        seq_lens_cpu.max().item()
                        if seq_lens_cpu is not None
                        else self.max_kv_len
                    )
                    self._set_decode_page_metadata(
                        plan,
                        metadata,
                        req_pool_indices,
                        seq_lens,
                        self._spec_read_seq_len_delta(forward_mode, spec_info),
                    )

                if self.local_attn_builder is not None:
                    self.local_attn_builder.update_for_replay(
                        metadata,
                        bs,
                        buffers=self.decode_cuda_graph_local_attn_metadata,
                    )

                # Recompute scheduler_metadata into pre-allocated buffer
                if (
                    self._sched_meta_buf is not None
                    and metadata.scheduler_metadata is not None
                ):
                    sched = self._compute_scheduler_metadata(
                        bs,
                        metadata.max_seq_len_k,
                        metadata.cache_seqlens_int32,
                        metadata.cu_seqlens_q,
                    )
                    if sched is not None:
                        n = sched.shape[0]
                        self._sched_meta_buf[:n] = sched
                        self._sched_meta_buf[n:] = 0

        elif forward_mode.is_target_verify():
            if self.topk <= 1:
                metadata = self.target_verify_metadata[bs]
                seq_lens = self._ring_seq_lens(forward_mode, req_pool_indices, seq_lens)
                if ragged_verify_layout is not None:
                    padded = ragged_verify_layout.padded_to_bucket(padded_bs=bs)
                    geometry = build_ragged_target_verify_geometry(
                        seq_lens=seq_lens, layout=padded
                    )
                    metadata.cu_seqlens_q.copy_(geometry.cu_seqlens_q)
                    # Per-row verify lens; the builder re-derives
                    # cache_seqlens from them at delta 0.
                    verify_lens = geometry.cache_seqlens_int32
                    verify_delta = 0
                else:
                    verify_lens = seq_lens
                    verify_delta = self.speculative_num_draft_tokens

                # Page table built on-device (self-guards on cache_seqlens);
                # max_seq_len_k keeps the value bound with the buffers.
                self._set_decode_page_metadata(
                    plan, metadata, req_pool_indices, verify_lens, verify_delta
                )
            else:
                # When topk > 1, we need two specific target verify metadata, and then merge states
                # 1. The first half of metadata for prefix tokens
                metadata = self.target_verify_metadata_topk_normal[bs]
                metadata.cache_seqlens_int32.copy_(seq_lens)
                # metadata.max_seq_len_q = self.speculative_num_draft_tokens, already set in capture
                # Page table built on-device (self-guards on cache_seqlens).
                # max_seq_len_k stays the static bound; its only replay reader
                # is the SWA-merge capacity assert, capture-sized to match.
                metadata.max_seq_len_k = self.max_kv_len
                # metadata.cu_seqlens_q already set in capture
                metadata.cu_seqlens_k[1:].copy_(
                    torch.cumsum(metadata.cache_seqlens_int32, dim=0, dtype=torch.int32)
                )
                build_trtllm_mha_page_table(
                    req_to_token=self.req_to_token,
                    req_pool_indices=req_pool_indices,
                    cache_seqlens=metadata.cache_seqlens_int32,
                    page_table=metadata.page_table,
                    page_size=self.page_size,
                )

                # 2. The second half of metadata for draft tokens (per_batch_num_tokens = topk)
                metadata_expand = self.target_verify_metadata_topk_expand[bs]

                # metadata_expand.max_seq_len_q = 1, already set in capture
                # metadata_expand.cu_seqlens_q already set in capture
                prepare_tree_spec_metadata(
                    self.req_to_token,
                    req_pool_indices,
                    seq_lens,
                    metadata.cu_seqlens_k,
                    spec_info.custom_mask,
                    metadata_expand.page_table,
                    metadata_expand.cache_seqlens_int32,
                    spec_info.positions.numel(),
                )
                metadata_expand.cu_seqlens_k[1:].copy_(
                    torch.cumsum(
                        metadata_expand.cache_seqlens_int32,
                        dim=0,
                        dtype=torch.int32,
                    )
                )
                if self.has_swa:
                    metadata_swa = self.target_verify_metadata_topk_swa[bs]
                    self._init_sliding_window_attn_spec_metadata(
                        metadata, metadata_expand, metadata_swa
                    )

        elif forward_mode.is_draft_extend_v2():
            metadata = self.draft_extend_metadata[bs]
            metadata.cache_seqlens_int32.copy_(seq_lens)

            # Tight page-table bound when the CPU mirror is free.
            metadata.max_seq_len_k = (
                seq_lens_cpu.max().item()
                if seq_lens_cpu is not None
                else self.max_kv_len
            )
            metadata.cu_seqlens_k[1:].copy_(
                torch.cumsum(metadata.cache_seqlens_int32, dim=0, dtype=torch.int32)
            )

            extend_seq_lens_tensor = getattr(spec_info, "extend_seq_lens_tensor", None)
            extend_seq_lens_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_seq_lens_tensor is not None:
                extend_seq_lens = extend_seq_lens_tensor.to(torch.int32)
            elif extend_seq_lens_cpu is not None:
                extend_seq_lens = torch.as_tensor(
                    extend_seq_lens_cpu,
                    dtype=torch.int32,
                    device=device,
                )
            else:
                default_extend = spec_info.num_tokens_per_req
                extend_seq_lens = torch.full(
                    (bs,), default_extend, dtype=torch.int32, device=device
                )
                extend_seq_lens_cpu = [default_extend] * bs

            if extend_seq_lens_cpu:
                metadata.max_seq_len_q = int(max(extend_seq_lens_cpu))
            else:
                metadata.max_seq_len_q = spec_info.num_tokens_per_req

            metadata.cu_seqlens_q[1:].copy_(
                torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32)
            )

            max_seq_pages = (
                metadata.max_seq_len_k + self.page_size - 1
            ) // self.page_size
            if self.runner_ids.reads_are_translated:
                rows = int(req_pool_indices.numel())
                self.runner_ids.copy_page_table(plan, out=metadata.page_table[:rows])
                if (
                    self.use_sliding_window_kv_pool
                    and metadata.swa_page_table is not None
                ):
                    self.runner_ids.copy_page_table(
                        plan,
                        out=metadata.swa_page_table[:rows],
                        kind=IdSpaceKind.SLIDING_WINDOW,
                    )
            else:
                page_indices = self.req_to_token[
                    req_pool_indices[:, None],
                    self.draft_extend_metadata["strided_indices"][:max_seq_pages],
                ]
                if (
                    self.use_sliding_window_kv_pool
                    and metadata.swa_page_table is not None
                ):
                    swa_page_indices = self._swa_ids(page_indices)
                    metadata.swa_page_table[:, :max_seq_pages].copy_(
                        swa_page_indices // self.page_size
                    )
                metadata.page_table[:, :max_seq_pages].copy_(
                    page_indices // self.page_size
                )

        else:
            raise ValueError(
                f"FA3 `_apply_cuda_graph_metadata` only supports the modes the "
                f"full cuda-graph runner captures (decode / idle / target_verify "
                f"/ draft_extend / draft_extend_v2). Got {forward_mode=}. "
                f"Piecewise / breakable capture must route through "
                f"`init_forward_metadata(fb)` (the eager entry) instead of "
                f"`init_forward_metadata_out_graph(fb, in_capture=True)`."
            )

        if encoder_lens is not None:
            # Per-request varlen encoder support (e.g. MossVL different images).
            metadata.encoder_max_seq_len_k = int(encoder_lens.max().item())
            metadata.encoder_lens_int32[:bs].copy_(encoder_lens[:bs].to(torch.int32))
            metadata.encoder_cu_seqlens_k[1 : bs + 1].copy_(
                torch.cumsum(metadata.encoder_lens_int32[:bs], dim=0, dtype=torch.int32)
            )

            metadata.encoder_page_table[:bs, : metadata.encoder_max_seq_len_k].copy_(
                self.req_to_token[req_pool_indices, : metadata.encoder_max_seq_len_k]
            )

            # Self-attn (text) page_table: per-request offset = encoder_lens[i].
            text_max = metadata.max_seq_len_k
            arange_text = torch.arange(text_max, device=req_pool_indices.device)
            text_col = encoder_lens[:bs].long().unsqueeze(1) + arange_text.unsqueeze(0)
            text_row = req_pool_indices.unsqueeze(1).expand(-1, text_max)
            metadata.page_table[:bs, :text_max].copy_(
                self.req_to_token[text_row, text_col]
            )

        self.forward_metadata = metadata
        self.forward_metadata_spec_decode_expand = metadata_expand

    def get_cuda_graph_seq_len_fill_value(self):
        """Get the fill value for sequence length in CUDA graph."""
        return 1

    def _maybe_init_local_attn_metadata(
        self, metadata: FlashAttentionMetadata, device
    ) -> None:
        if self.local_attn_builder is None:
            metadata.local_attn_metadata = None
            return
        metadata.local_attn_metadata = self.local_attn_builder.build(
            cu_seqlens_q=metadata.cu_seqlens_q,
            cache_seqlens_int32=metadata.cache_seqlens_int32,
            page_table=metadata.page_table,
            device=device,
        )

    def _init_sliding_window_attn_spec_metadata(
        self,
        metadata: FlashAttentionMetadata,
        metadata_expand: FlashAttentionMetadata,
        metadata_swa: Optional[FlashAttentionMetadata] = None,
    ):
        # TODO: support page_size > 1 for swa spec
        assert self.page_size == 1, (
            "FlashAttention backend doesn't support topk > 1 speculative decoding with page size > 1 sliding window attention"
        )

        cache_seqlens_int32 = (
            metadata.cache_seqlens_int32.repeat_interleave(
                self.speculative_num_draft_tokens
            )
            + metadata_expand.cache_seqlens_int32
        )
        cu_seqlens_k = torch.nn.functional.pad(
            torch.cumsum(cache_seqlens_int32, dim=0, dtype=torch.int32), (1, 0)
        )
        bs = cache_seqlens_int32.shape[0]
        page_table = (
            metadata.page_table.new_zeros(
                (bs, metadata.max_seq_len_k + metadata_expand.page_table.shape[1])
            )
            if metadata_swa is None
            else metadata_swa.page_table
        )
        assert_buffer_fits(
            metadata.max_seq_len_k + metadata_expand.page_table.shape[1],
            page_table.shape[1],
            "FA3 swa-spec page_table",
        )

        page_table_a = metadata.page_table
        page_table_b = metadata_expand.page_table
        if self.use_sliding_window_kv_pool:
            page_table_a = self._swa_ids(page_table_a).to(torch.int32)
            page_table_b = self._swa_ids(page_table_b).to(torch.int32)

        prepare_swa_spec_page_table_triton(
            page_table,
            page_table_a,
            page_table_b,
            metadata.cache_seqlens_int32,
            metadata_expand.cache_seqlens_int32,
            self.speculative_num_draft_tokens,
        )

        if metadata_swa is None:
            metadata_swa = FlashAttentionMetadata()
            metadata_swa.max_seq_len_q = 1
            metadata_swa.cu_seqlens_q = metadata_expand.cu_seqlens_q
            metadata_swa.cache_seqlens_int32 = cache_seqlens_int32
            metadata_swa.cu_seqlens_k = cu_seqlens_k
            metadata_swa.page_table = page_table
        else:
            metadata_swa.cache_seqlens_int32.copy_(cache_seqlens_int32)
            metadata_swa.cu_seqlens_k.copy_(cu_seqlens_k)

        metadata.swa_spec_metadata = metadata_swa


class FlashAttentionMultiStepBackend:
    # Read by decide_needs_cpu_seq_lens (a missing flag defaults to True);
    # the multi-step draft and draft-extend paths are device-side.
    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
        fa_impl_ver: int = 3,
    ):
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.runner_ids = model_runner.runner_ids
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                FlashAttentionBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                    fa_impl_ver=fa_impl_ver,
                )
            )
        self.attn_backend_list = self.attn_backends
        self.forward_metadata = None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
            encoder_lens=forward_batch.encoder_lens,
        )
        for i in range(self.speculative_num_steps - 1):
            # TODO: incrementally update the metadata for the later steps,
            # so that they do not need to recompute everything from scratch.
            self.attn_backends[i].init_forward_metadata_out_graph(
                inner_fb, in_capture=in_capture
            )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata_in_graph(forward_batch)


@torch.compile(dynamic=True, backend=get_compiler_backend())
def draft_decode_set_expand_metadata(
    cache_seqlens_int32: torch.Tensor,  # Modifies
    page_table: torch.Tensor,  # Modifies
    last_page_lens: torch.Tensor,
    decode_length: int,
    cache_loc: torch.Tensor,
    topk: int,
    page_size: int,
):
    expanded_last_page_lens = last_page_lens.repeat_interleave(topk)
    cache_seqlens_int32.copy_(decode_length + expanded_last_page_lens)
    cache_loc = (cache_loc // page_size).to(torch.int32)
    if cache_loc.dim() == 1:
        cache_loc = cache_loc.unsqueeze(0)
    # cache_loc is pre-sliced to decode_length by the caller, so the scatter fills at
    # most decode_length of the (decode_length + 1) page_table columns.
    # Vectorized torch.unique_consecutive: track value change points then scatter
    mask = torch.ones_like(cache_loc, dtype=torch.bool)
    mask[:, 1:] = cache_loc[:, 1:] != cache_loc[:, :-1]
    positions = mask.cumsum(dim=1) - 1
    num_seqs = cache_loc.shape[0]
    page_table[:num_seqs, :].scatter_(1, positions, cache_loc)


# Copied from:
# https://github.com/houseroad/vllm/blob/4e45bfcaf928bdb9bd952b4ac922a3c205589ae8/vllm/v1/attention/backends/flash_attn.py
#
# Take in `query_start_loc_np` and `seq_lens_np` and break the sequences into
# local attention blocks, where each block is passed to the attention kernel
# as an independent local ("virtual") batch item.
#
# For example, if are performing a chunked prefill a batch of 3 sequences:
#   q_seqlens  = [4, 10, 5]
#   kv_seqlens = [6, 17, 9]
# Then normally for regular attention we would compute with an attention mask
#  for batch idx 0 (q_seqlens = 4, kv_seqlens = 6) like:
#   batch idx: 0 (q_seqlens = 4, kv_seqlens = 6)
#        k_toks >   0 1 2 3 4 5
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#               2 | 1 1 1 1 1
#               3 | 1 1 1 1 1 1
#
# for local attention (with attn_chunk_size = 4) we would compute with an
#  attention mask like:
#   batch idx: 0  (q_seqlens = 4, kv_seqlens = 6, attn_chunk_size = 4)
#        k_toks >   0 1 2 3 4 5
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#               2 |         1
#               3 |         1 1
#
# We can simulate this mask using standard flash-attention by breaking the
#  sequences into local ("virtual") batches, where each local batch item is a
#  local attention block, so in this case batch idx 0 would be broken up into:
#
#   local-batch idx: 0 (q_seqlens = 2, kv_seqlens = 4)  (batch 0)
#        k_toks >   0 1 2 3
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#   local-batch idx: 1 (q_seqlens = 2, kv_seqlens = 2) (batch 0)
#        k_toks >   4 5
#        q_toks v  _____________
#               2 | 1
#               3 | 1 1
#
# e.g. if we have:
#   attn_chunk_size = 4
#   query_start_loc_np = [0, 4, 14, 19] (q_seqlens = [4, 10, 5])
# Then this function would return:
#                           __b0__  ______b1______  __b2__ < orig batch indices
#   q_seqlens_local    = [   2,  2,  1,  4,  4,  1,  4,  1]
#   cu_seqlens_q_local = [0, 4,  6, 10, 14, 18, 19, 23, 24]
#   seqlens_k_local    = [   4,  2,  4,  4,  4,  1,  4,  1]
#   block_table_local  : shape[local_virtual_batches, pages_per_local_batch]
# TODO(hebiao064): remove this once we have a better way to handle the merge_state_v2 torch.compile issue
@torch._dynamo.disable()
def merge_state_v2_wrapper(o, s_a, o_exp, s_b):
    return merge_state_v2(o, s_a, o_exp, s_b)
