from __future__ import annotations

from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_parallel,
    get_platform,
)

"""
Support different attention backends.
Now there are two backends: FlashInfer and Triton.
FlashInfer is faster and Triton is easier to customize.
Each backend supports two operators: extend (i.e. prefill with cached prefix) and decode.
"""

import logging
import math
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from typing import TYPE_CHECKING, Callable, List, Optional, Union

import torch

from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.attention.flashinfer_sm120_prims import (
    INVALID_PRIMS_SCALE,
    gather_nhd_kv_to_hnd_pages,
    is_hnd_paged_kv_pool,
    probe_sm120_fp8_prims_capabilities,
    quantize_fp8_e4m3_for_prims,
    resolve_prims_scalar_scale,
)
from sglang.kernels.ops.attention.kv_indices import spec_kv_index_token_blocks
from sglang.kernels.ops.attention.utils import (
    assert_buffer_fits,
)
from sglang.kernels.ops.speculative.cache_locs import generate_draft_decode_kv_indices
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    resolve_window_id_space,
    resolve_window_kv_pool,
)
from sglang.srt.layers.cp.base import (
    CPAttentionBackendKind,
    get_cp_strategy,
)
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import get_cuda_graph_max_batch_size
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    KVCacheAttentionAccessKind,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import (
    IdSpace,
    IdSpaceKind,
    WindowRead,
    window_read,
)
from sglang.srt.mem_cache.kv.memory.views import MHAKVView
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
)
from sglang.srt.speculative.eagle_utils import draft_step_writes
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.speculative.spec_utils import (
    draft_kv_indices_buffer_width,
    draft_kv_indices_used_len,
    fill_draft_window_rail,
    resolve_draft_decode_window,
)
from sglang.srt.utils import is_flashinfer_available, next_power_of_2

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

if envs.SGLANG_ENABLE_TORCH_COMPILE.get():
    torch._logging.set_logs(dynamo=logging.ERROR)
    torch._dynamo.config.suppress_errors = True


if is_flashinfer_available():
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
        fast_decode_plan,
    )
    from flashinfer.cascade import merge_state

    from sglang.kernels.ops.attention.merge_state import merge_state_triton

    # FlashInfer's MergeState CUDA kernel uses blockDim = (head_dim/vec_size, num_heads).
    # When num_heads is large (e.g. with DP attention where attention_tp_size=1), the
    # total threads per block can exceed CUDA's limit of 1024 and the kernel launch fails
    # with `invalid configuration argument`. Fall back to the in-tree Triton implementation,
    # which uses (token, head) as the launch grid and is therefore unaffected.
    _MERGE_STATE_CUDA_MAX_THREADS_PER_BLOCK = 1024

    def _merge_state_max_safe_num_heads(head_dim: int, element_size: int) -> int:
        # Mirrors flashinfer's vec_size selection in include/flashinfer/attention/cascade.cuh.
        vec_size = max(16 // element_size, head_dim // 32)
        bdx = head_dim // vec_size
        if bdx <= 0:
            return _MERGE_STATE_CUDA_MAX_THREADS_PER_BLOCK
        return _MERGE_STATE_CUDA_MAX_THREADS_PER_BLOCK // bdx

    def _safe_merge_state(
        v_a: torch.Tensor,
        s_a: torch.Tensor,
        v_b: torch.Tensor,
        s_b: torch.Tensor,
    ):
        num_heads = v_a.shape[1]
        head_dim = v_a.shape[2]
        max_heads = _merge_state_max_safe_num_heads(head_dim, v_a.element_size())
        if num_heads <= max_heads:
            return merge_state(v_a, s_a, v_b, s_b)
        return merge_state_triton(v_a, s_a, v_b, s_b)


class WrapperDispatch(Enum):
    SLIDING_WINDOW = auto()
    CROSS_ATTENTION = auto()


@dataclass
class MultiItemScoringParams:
    """Parameters for multi-item scoring in attention computation.

    Used when processing sequences with multiple items separated by delimiters,
    where each item needs specific attention patterns that respect item boundaries.

    Attributes:
        prefix_len_ptr: A uint32 1D tensor indicating the prefix length of each prompt.
                       The tensor size is equal to the batch size.
        token_pos_in_items_ptr: A uint16 1D tensor indicating the token position of each item
                               starting from 0 (delimiter) for each item. For batch size > 1,
                               sequences are concatenated with zero padding to ensure same length.
        token_pos_in_items_len: Zero padding length for token_pos_in_items_ptr to handle
                               batch_size > 1 case. Defines the padded length for each sequence.
        max_item_len_ptr: A uint16 tensor containing the max token length of all items
                         for each prompt in the batch.

    """

    prefix_len_ptr: Optional[torch.Tensor] = None
    token_pos_in_items_ptr: Optional[torch.Tensor] = None
    token_pos_in_items_len: int = 0
    max_item_len_ptr: Optional[torch.Tensor] = None

    def is_enabled(self) -> bool:
        """Check if multi-item scoring is enabled."""
        return self.prefix_len_ptr is not None


@dataclass
class DecodeMetadata:
    decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper]
    # full->SWA translated out_cache_loc (SWA KV-store write target)
    swa_out_cache_loc: Optional[torch.Tensor] = None


@dataclass
class PrefillMetadata:
    prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper]
    use_ragged: bool
    extend_no_prefix: bool
    multi_item_params: Optional[MultiItemScoringParams] = None
    swa_out_cache_loc: Optional[torch.Tensor] = None
    cp_wrapper: Optional[BatchPrefillWithPagedKVCacheWrapper] = None
    prims_ragged_wrappers: Optional[
        List[Optional[BatchPrefillWithRaggedKVCacheWrapper]]
    ] = None
    prims_paged_wrappers: Optional[
        List[Optional[BatchPrefillWithPagedKVCacheWrapper]]
    ] = None
    prims_page_tok_start: Optional[torch.Tensor] = None
    prims_page_valid_len: Optional[torch.Tensor] = None
    prims_kv_indices: Optional[torch.Tensor] = None
    prims_total_pages: int = 0
    prims_pool_is_hnd: bool = False
    ragged_wrappers: Optional[List[BatchPrefillWithRaggedKVCacheWrapper]] = None


# Reuse this workspace buffer across all flashinfer wrappers

# Safety margin on the computed split-kv worst case for the dedicated
# full-CG prefill workspace (absorbs allocator alignment and minor
# flashinfer sizing drift across versions). Sizing logic lives in
# FlashInferAttnBackend._full_cg_prefill_workspace_bytes.
FULL_CG_PREFILL_WORKSPACE_MARGIN = 1.25

# Use as a fast path to override the indptr in flashinfer's plan function
# This is used to remove some host-to-device copy overhead.
global_override_indptr_cpu = None
# The same for a multi-step draft step's window read rail.
global_override_window_indptr_cpu = None


def _verify_plan_uniform_q_len(spec_info) -> Optional[int]:
    """EAGLE verify gives every request exactly num_tokens_per_req query rows.
    Every plan through a captured verify wrapper must carry the same
    per-request q length: capture fixes the kernel's query tile from it.
    None keeps plan() unchanged."""
    if spec_info is None or spec_info.spec_input_type != SpecInputType.EAGLE_VERIFY:
        return None
    # SpecInput defaults num_tokens_per_req to -1 ("not set"). EagleVerifyInput
    # sets it to draft_token_num (>= 1), so real verify batches never return here.
    if spec_info.num_tokens_per_req <= 0:
        return None
    return int(spec_info.num_tokens_per_req)


def fast_prefill_plan(
    self,
    qo_indptr: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim_qk: int,
    page_size: int,
    head_dim_vo: Optional[int] = None,
    custom_mask: Optional[torch.Tensor] = None,
    causal: bool = False,
    window_left: int = -1,
    q_data_type: Union[str, torch.dtype] = "float16",
    kv_data_type: Optional[Union[str, torch.dtype]] = None,
    o_data_type: Optional[Union[str, torch.dtype]] = None,
    non_blocking: bool = True,
    fixed_split_size: Optional[int] = None,
    prefix_len_ptr: Optional[torch.Tensor] = None,
    token_pos_in_items_ptr: Optional[torch.Tensor] = None,
    token_pos_in_items_len: int = 0,
    max_item_len_ptr: Optional[torch.Tensor] = None,
    # Required host-known metadata: lets us skip the per-replay device-to-host
    # copies upstream plan() always issues. Keyword-only with no default so a
    # caller that forgets them fails at the call boundary, not with a cryptic
    # None crash deeper in.
    *,
    qo_indptr_host: torch.Tensor,
    kv_indptr_host: torch.Tensor,
    kv_lens_host: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    uniform_verify_width: Optional[int] = None,
    uniform_q_len: int = 0,
) -> None:
    """Sync-free ``BatchPrefillWithPagedKVCacheWrapper.plan`` for the EAGLE
    draft-extend or uniform-width verify CUDA graph (FlashInfer fa2 only).

    Upstream plan() always does qo/paged_kv/last_page_len ``.to("cpu")`` to build
    its host scheduling metadata, a blocking D2H that drains the GPU queue every
    replay. The caller passes host-known qo/kv layout in, so we call the underlying
    ``_cached_module.plan`` directly with no readback; the ``_plan_info`` produced
    is identical to plan()'s.
    """
    assert self.is_cuda_graph_enabled, "fast_prefill_plan is cuda-graph only"
    assert getattr(self, "_backend", None) == "fa2", (
        "fast_prefill_plan supports the fa2 backend only"
    )
    assert getattr(self, "_cached_module", None) is not None, (
        "fast_prefill_plan requires _cached_module from a prior real plan() (capture)"
    )

    if head_dim_vo is None:
        head_dim_vo = head_dim_qk
    batch_size = len(paged_kv_last_page_len)

    total_num_rows = int(qo_indptr_host[-1])
    self._qo_indptr_last = total_num_rows
    self._max_q_len = max_q_len
    self._max_kv_len = max_kv_len
    self._window_left = window_left

    if self._max_total_num_rows is None:
        self._max_total_num_rows = total_num_rows

    self._batch_size = batch_size
    self._num_qo_heads = num_qo_heads
    self._num_kv_heads = num_kv_heads
    self._prefix_len_ptr = prefix_len_ptr
    self._token_pos_in_items_ptr = token_pos_in_items_ptr
    self._token_pos_in_items_len = token_pos_in_items_len
    self._max_item_len_ptr = max_item_len_ptr

    # Refresh the cuda-graph input buffers (device-to-device, non-blocking).
    self._qo_indptr_buf.copy_(qo_indptr, non_blocking=non_blocking)
    self._paged_kv_indptr_buf.copy_(paged_kv_indptr, non_blocking=non_blocking)
    self._paged_kv_last_page_len_buf.copy_(
        paged_kv_last_page_len, non_blocking=non_blocking
    )
    self._paged_kv_indices_buf[: len(paged_kv_indices)].copy_(
        paged_kv_indices,
        non_blocking=(paged_kv_indices.device == self.device) and non_blocking,
    )

    if custom_mask is not None:
        # EAGLE's mask remains data-dependent: pack every actual tree-mask
        # bit, including rejected branches. Only its row lengths are known
        # on the host, so no device scalar read is needed for allocation.
        assert uniform_verify_width is not None and page_size == 1
        from sglang.kernels.ops.speculative.pack_verify_mask import (
            pack_verify_mask_into,
        )

        packed_lengths = (kv_lens_host * uniform_verify_width + 7) // 8
        packed_indptr = torch.zeros(batch_size + 1, dtype=torch.int32, device="cpu")
        packed_indptr[1:] = torch.cumsum(packed_lengths, dim=0)
        # FlashInfer's SM90 fp8-KV verify kernel reads up to 8 bytes past the mask.
        assert int(packed_indptr[-1]) + 8 <= self._custom_mask_buf.numel()
        self._mask_indptr_buf.copy_(packed_indptr, non_blocking=non_blocking)
        pack_verify_mask_into(
            custom_mask,
            paged_kv_indptr,
            self._mask_indptr_buf,
            self._custom_mask_buf,
            batch_size=batch_size,
            query_width=uniform_verify_width,
            max_kv_len=max_kv_len,
        )

    self._cached_q_data_type = q_data_type
    self._cached_kv_data_type = (
        kv_data_type if kv_data_type is not None else q_data_type
    )
    self._cached_o_data_type = o_data_type
    self._block_tables = None
    # The captured graph may hold FlashInfer's SM90 fp8-KV verify kernel, which
    # reads only the buffers refreshed above; this plan does not rebuild its state.
    self._eagle_verify_fp8kv_sm90_state = None

    args = [
        self._float_workspace_buffer,
        self._int_workspace_buffer,
        self._pin_memory_int_workspace_buffer,
        qo_indptr_host,
        kv_indptr_host,
        kv_lens_host,
        self._max_total_num_rows or total_num_rows,
        batch_size,
        num_qo_heads,
        num_kv_heads,
        page_size,
        self.is_cuda_graph_enabled,
        head_dim_qk,
        head_dim_vo,
        causal,
        window_left,
        fixed_split_size if fixed_split_size is not None else -1,
        False,  # disable_split_kv
        0,  # num_colocated_ctas
        uniform_q_len,
        False,  # fixed_uniform_q_len
    ]
    self._plan_info = self._cached_module.plan(*args)


class FlashInferAttnBackend(AttentionBackend):
    """Flashinfer attention kernels."""

    # kv_indptr/qo_indptr are preallocated at (req pool + 1); an extend batch
    # can never carry more seqs than the pool.
    extend_dummy_seqs_capped_by_req_pool: bool = True

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        kv_last_page_len_buf: Optional[torch.Tensor] = None,
        init_new_workspace: bool = False,
        window_kv_indptr_buf: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.prefill_backend = "fa2"
        self.decode_backend = "fa2"

        self.req_to_token_pool = model_runner.req_to_token_pool
        self.max_kv_len = self.req_to_token_pool.row_width
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.runner_ids = model_runner.runner_ids
        self._swa_kv_pool = resolve_window_kv_pool(model_runner)
        # The window id space of that pool, which these reads map through.
        self._swa_space: Optional[IdSpace] = resolve_window_id_space(
            model_runner, self._swa_kv_pool
        )
        self.use_sliding_window_kv_pool = self._swa_kv_pool is not None
        self.enable_mis = get_exec().features.enable_mis

        # FIXME: remove dllm workarounds from flashinfer
        self.dllm_config = DllmConfig.from_server_args(model_runner.server_args)
        self.is_dllm_model = self.dllm_config is not None

        self.kv_cache_quant_method = self.token_to_kv_pool.get_kv_cache_quant_method()
        self.prefill_kv_access = self.kv_cache_quant_method.resolve_attention_access(
            "prefill", "flashinfer"
        )
        self.decode_kv_access = self.kv_cache_quant_method.resolve_attention_access(
            "decode", "flashinfer"
        )
        prefill_backend = model_runner.prefill_attention_backend_str
        decode_backend = model_runner.decode_attention_backend_str
        if self.__class__ is FlashInferAttnBackend:
            if prefill_backend == "flashinfer":
                self._check_kv_attention_access("prefill", self.prefill_kv_access)
            if decode_backend == "flashinfer":
                self._check_kv_attention_access("decode", self.decode_kv_access)

        self.prefill_uses_dequant_workspace = (
            self.prefill_kv_access is not None
            and self.prefill_kv_access.kind
            == KVCacheAttentionAccessKind.DEQUANT_WORKSPACE
        )
        self.decode_uses_dequant_workspace = (
            self.decode_kv_access is not None
            and self.decode_kv_access.kind
            == KVCacheAttentionAccessKind.DEQUANT_WORKSPACE
        )
        self.is_nvfp4_kvcache = any(
            access is not None and access.scale_recipe == "nvfp4"
            for access in (self.prefill_kv_access, self.decode_kv_access)
        )
        self.dq_page_table = None
        self.dq_paged_kernel_lens = None
        self.cpu_req_pool_indices = None
        # FP4 fake-quant prefill/decode exposes an FP8 workspace to FlashInfer.
        self.flashinfer_kv_cache_dtype = (
            torch.float8_e4m3fn
            if (
                self.prefill_uses_dequant_workspace
                or self.decode_uses_dequant_workspace
            )
            else model_runner.kv_cache_dtype
        )

        # Parse constants
        self.decode_use_tensor_cores = should_use_tensor_core(
            kv_cache_dtype=self.flashinfer_kv_cache_dtype,
            num_attention_heads=model_runner.model_config.num_attention_heads
            // get_parallel().attn_tp_size,
            num_kv_heads=model_runner.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
        )
        self.page_size = model_runner.page_size
        self.skip_prefill = skip_prefill
        self.is_multimodal = model_runner.model_config.is_multimodal
        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"

        if model_runner.sliding_window_size is not None:
            self.num_wrappers = 2
            self.dispatch_reason = WrapperDispatch.SLIDING_WINDOW
        elif model_runner.model_config.is_encoder_decoder:
            self.num_wrappers = 2
            self.dispatch_reason = WrapperDispatch.CROSS_ATTENTION
        else:
            self.num_wrappers = 1
            self.dispatch_reason = None

        # Qwen2/Qwen3 models require higher flashinfer workspace size
        if (
            "Qwen2ForCausalLM" in model_runner.model_config.hf_config.architectures
            or "Qwen3ForCausalLM" in model_runner.model_config.hf_config.architectures
            or "MiMoForCausalLM" in model_runner.model_config.hf_config.architectures
            or "Qwen3VLForConditionalGeneration"
            in model_runner.model_config.hf_config.architectures
            or "Qwen3VLMoeForConditionalGeneration"
            in model_runner.model_config.hf_config.architectures
        ):
            envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(512 * 1024 * 1024)

        # When deterministic inference is enabled, tensor cores should be used for decode
        # Also set split tile sizes for prefill and decode from environment variables, and disable kv split for cuda graph
        # More information can be found here: https://github.com/flashinfer-ai/flashinfer/pull/1675
        self.enable_deterministic = (
            get_exec().deterministic.enable_deterministic_inference
        )
        self.prefill_split_tile_size = None
        self.decode_split_tile_size = None
        self.disable_cuda_graph_kv_split = False
        if self.enable_deterministic:
            self.decode_use_tensor_cores = True
            self.prefill_split_tile_size = (
                envs.SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE.get()
            )
            self.decode_split_tile_size = (
                envs.SGLANG_FLASHINFER_DECODE_SPLIT_TILE_SIZE.get()
            )
            self.disable_cuda_graph_kv_split = True
            envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(2048 * 1024 * 1024)

        self.use_paged = envs.SGLANG_FLASHINFER_USE_PAGED.get()
        # Read by prefill_cp_unsupported_reason; the CP strategy owns the check.
        self._model_config = model_runner.model_config

        # Allocate buffers
        # different from flashinfer zero_init_global_workspace_buffer
        global_workspace_buffer = get_buffer(
            "flashinfer_workspace",
            lambda: torch.empty(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                dtype=torch.uint8,
                device=model_runner.device,
            ),
        )
        if init_new_workspace:
            self.workspace_buffer = torch.empty(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                dtype=torch.uint8,
                device=model_runner.device,
            )
        else:
            self.workspace_buffer = global_workspace_buffer
        max_bs = get_cuda_graph_max_batch_size(model_runner.req_to_token_pool.size)
        if kv_indptr_buf is None:
            self.kv_indptr = [
                torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=model_runner.device
                )
                for _ in range(self.num_wrappers)
            ]
        elif window_kv_indptr_buf is not None:
            # A multi-step draft step of a window model: the window wrapper
            # plans the step's window rail, the full wrapper the draft's
            # shared indices.
            assert self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW
            self.kv_indptr = [window_kv_indptr_buf, kv_indptr_buf]
        else:
            assert self.num_wrappers == 1
            self.kv_indptr = [kv_indptr_buf]

        if kv_last_page_len_buf is None:
            self.kv_last_page_len = torch.ones(
                (max_bs,), dtype=torch.int32, device=model_runner.device
            )
        else:
            # One-token pages: every wrapper reads the same last-page lengths.
            assert self.num_wrappers == 1 or window_kv_indptr_buf is not None
            self.kv_last_page_len = kv_last_page_len_buf

        if not self.skip_prefill:
            self.qo_indptr = [
                torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=model_runner.device
                )
                for _ in range(self.num_wrappers)
            ]

        fmha_backend = "auto"
        if get_platform().is_sm100:
            fmha_backend = "fa2"
            # Disable CUTLASS backend when piecewise cuda graph is enabled
            # due to TMA descriptor initialization issues on SM100 GPUs. The
            # current FlashInfer SM100 CUTLASS FMHA dispatch only instantiates
            # 64x64, 128x128, and 192x128 head dimensions. Keep unsupported
            # shapes (for example Qwen3.5's 256x256) on the FA2 fallback.
            cutlass_supported_head_dims = {
                (64, 64),
                (128, 128),
                (192, 128),
            }
            head_dims = (
                model_runner.model_config.head_dim,
                model_runner.model_config.v_head_dim,
            )
            if (
                head_dims in cutlass_supported_head_dims
                and not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
            ):
                fmha_backend = "cutlass"

        # Sliding/full or decoder/cross-attention layers use separate plans.
        self.prefill_wrappers_ragged = []
        self.prefill_wrappers_paged = []
        self.prefill_wrappers_verify = []
        self.decode_wrappers = []
        for wrapper_id in range(self.num_wrappers):
            if not skip_prefill:
                self.prefill_wrappers_ragged.append(
                    BatchPrefillWithRaggedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        # FlashInfer fmha_varlen hardcodes use_sliding_window=False;
                        # use CUTLASS ragged here once it honors window_left.
                        backend=(
                            "fa2"
                            if fmha_backend == "cutlass"
                            and self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW
                            and wrapper_id == 0
                            else fmha_backend
                        ),
                    )
                )
                self.prefill_wrappers_paged.append(
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.prefill_backend,
                    )
                )
                self.prefill_wrappers_verify.append(
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.prefill_backend,
                    )
                )
            self.decode_wrappers.append(
                BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace_buffer,
                    "NHD",
                    backend=self.decode_backend,
                    use_tensor_cores=self.decode_use_tensor_cores,
                )
            )

        self._init_sm120_prims_prefill(model_runner, init_new_workspace)

        # Create indices updater
        self.dllm_graph_ragged_wrappers = self.prefill_wrappers_ragged
        if (
            not skip_prefill
            and fmha_backend == "cutlass"
            and self.is_dllm_model
            and not self.use_paged
            and check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        ):
            # CUTLASS replanning replaces captured buffers; keep it for eager prefill.
            self.dllm_graph_ragged_wrappers = [
                BatchPrefillWithRaggedKVCacheWrapper(
                    self.workspace_buffer, "NHD", backend="fa2"
                )
                for _ in range(self.num_wrappers)
            ]

        if not skip_prefill:
            self.indices_updater_prefill = FlashInferIndicesUpdaterPrefill(
                model_runner, self
            )  # for verify
            self.dllm_graph_indices_updater_prefill = self.indices_updater_prefill
            if self.dllm_graph_ragged_wrappers is not self.prefill_wrappers_ragged:
                self.dllm_graph_indices_updater_prefill = (
                    FlashInferIndicesUpdaterPrefill(
                        model_runner,
                        self,
                        ragged_wrappers=self.dllm_graph_ragged_wrappers,
                    )
                )
        self.indices_updater_decode = FlashInferIndicesUpdaterDecode(model_runner, self)

        # Other metadata
        self.forward_metadata: Union[PrefillMetadata, DecodeMetadata] = None

        self.decode_cuda_graph_metadata = {}
        self.prefill_cuda_graph_metadata = {}  # For verify
        self.draft_extend_cuda_graph_metadata = {}  # For draft extend
        # Plain EXTEND under full prefill CUDA graph: one wrapper set
        # shared across all captured num_tokens buckets (bs fixed at 1).
        # Created lazily on first capture in _prepare_cuda_graph_metadata.
        self.full_cg_prefill_wrappers: Optional[
            List[BatchPrefillWithPagedKVCacheWrapper]
        ] = None
        self.full_cg_prefill_swa_out_cache_loc: Optional[torch.Tensor] = None

    def _init_sm120_prims_prefill(
        self, model_runner: ModelRunner, init_new_workspace: bool
    ) -> None:
        """Initialize optional FlashInfer SM120 cute-dsl-prims FP8 prefill wrappers."""
        self._sm120_prims_enabled = False
        self._sm120_prims_supported_head_dims: frozenset[int] = frozenset()
        self._sm120_prims_supported_page_sizes: frozenset[int] = frozenset()
        self._sm120_prims_num_qo_heads = 0
        self._sm120_prims_num_kv_heads = 0
        self._sm120_prims_head_dim = 0
        self._sm120_prims_o_dtype = model_runner.dtype
        self._sm120_prims_planned_sm_scale = 0.0
        self.prims_workspace_buffer = None
        self.prefill_wrappers_ragged_prims: List[
            Optional[BatchPrefillWithRaggedKVCacheWrapper]
        ] = [None] * self.num_wrappers
        self.prefill_wrappers_paged_prims: List[
            Optional[BatchPrefillWithPagedKVCacheWrapper]
        ] = [None] * self.num_wrappers
        self._prims_gather_k_buf: Optional[torch.Tensor] = None
        self._prims_gather_v_buf: Optional[torch.Tensor] = None

        available, supported_head_dims, supported_page_sizes = (
            probe_sm120_fp8_prims_capabilities(model_runner.device)
        )
        if not available:
            return
        if (
            self.skip_prefill
            or self.prefill_uses_dequant_workspace
            or self.flashinfer_kv_cache_dtype != torch.float8_e4m3fn
            or self.enable_deterministic
            or self.enable_mis
            or self.is_multimodal
            or self.is_dllm_model
            or self.dispatch_reason == WrapperDispatch.CROSS_ATTENTION
            or model_runner.model_config.attention_arch != AttentionArch.MHA
            or model_runner.dtype not in (torch.float16, torch.bfloat16)
        ):
            return

        num_qo_heads = (
            model_runner.model_config.get_max_num_attention_heads()
            // get_parallel().attn_tp_size
        )
        num_kv_heads = model_runner.model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        )
        head_dim = model_runner.model_config.head_dim
        v_head_dim = model_runner.model_config.v_head_dim
        if (
            head_dim != v_head_dim
            or head_dim not in supported_head_dims
            or num_kv_heads <= 0
            or num_qo_heads % num_kv_heads != 0
        ):
            return

        prims_ws_size = min(
            envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(), 128 * 1024 * 1024
        )
        try:
            if init_new_workspace:
                prims_ws = torch.empty(
                    prims_ws_size, dtype=torch.uint8, device=model_runner.device
                )
            else:
                prims_ws = get_buffer(
                    "flashinfer_prims_workspace",
                    lambda: torch.empty(
                        prims_ws_size, dtype=torch.uint8, device=model_runner.device
                    ),
                )
            use_paged_prims = self.page_size in supported_page_sizes
            ragged_wrappers: List[Optional[BatchPrefillWithRaggedKVCacheWrapper]] = [
                None
            ] * self.num_wrappers
            paged_wrappers: List[Optional[BatchPrefillWithPagedKVCacheWrapper]] = [
                None
            ] * self.num_wrappers
            for wrapper_id in range(self.num_wrappers):
                if (
                    self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW
                    and wrapper_id == 0
                ):
                    continue
                ragged_wrappers[wrapper_id] = BatchPrefillWithRaggedKVCacheWrapper(
                    prims_ws, "NHD", backend="cute-dsl-prims"
                )
                if use_paged_prims:
                    paged_wrappers[wrapper_id] = BatchPrefillWithPagedKVCacheWrapper(
                        prims_ws, "HND", backend="cute-dsl-prims"
                    )
        except (ImportError, RuntimeError, NotImplementedError, ValueError) as exc:
            logger.warning(
                "Disabling SM120 cute-dsl-prims prefill wrappers; using FA2 (%s: %s).",
                type(exc).__name__,
                exc,
            )
            return

        self.prims_workspace_buffer = prims_ws
        self.prefill_wrappers_ragged_prims = ragged_wrappers
        self.prefill_wrappers_paged_prims = paged_wrappers
        self._sm120_prims_supported_head_dims = supported_head_dims
        self._sm120_prims_supported_page_sizes = supported_page_sizes
        self._sm120_prims_num_qo_heads = num_qo_heads
        self._sm120_prims_num_kv_heads = num_kv_heads
        self._sm120_prims_head_dim = head_dim
        self._sm120_prims_planned_sm_scale = 1.0 / math.sqrt(head_dim)
        self._sm120_prims_enabled = True

    def prefill_cp_unsupported_reason(self) -> Optional[str]:
        """Why zigzag prefill CP cannot run on this backend, or None if it can.

        Asked by ``ZigzagCPStrategy.can_apply`` only when FlashInfer is the
        prefill backend, so subclasses such as TRTLLM-MHA never reach it.
        """
        model_config = self._model_config
        if self.skip_prefill:
            return "the backend was built without prefill wrappers"
        if model_config.attention_arch != AttentionArch.MHA:
            return "only dense MHA/GQA attention is supported"
        # Set for sliding-window and encoder-decoder models.
        if self.dispatch_reason is not None:
            return "sliding-window and cross attention are not supported"
        if model_config.head_dim != model_config.v_head_dim:
            return "K and V head dims must match"
        if not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
            return "prefill CUDA graphs must be disabled"
        if self.prefill_uses_dequant_workspace:
            return "KV caches read through a dequant workspace are not supported"
        # Unified MHA views label token-major NHD rows as page_major.
        if not all(
            isinstance(view, MHAKVView)
            and view.kv_cache_layout in ("nhd", "page_major")
            for view in (
                self.kv_layers.view(sub_pool.name)
                for sub_pool in self.kv_layers.sub_pools()
            )
        ):
            return "the KV cache must use a direct NHD layout"
        return None

    def _init_forward_metadata_cp(self, forward_batch: ForwardBatch) -> None:
        cp_metadata = forward_batch.attn_cp_metadata
        req_pool_indices = forward_batch.req_pool_indices

        q_lens_cpu = (
            cp_metadata.actual_seq_q_prev_list + cp_metadata.actual_seq_q_next_list
        )
        kv_lens_cpu = cp_metadata.kv_len_prev_list + cp_metadata.kv_len_next_list
        virtual_bs = len(q_lens_cpu)
        device = req_pool_indices.device
        q_lens = torch.tensor(q_lens_cpu, dtype=torch.int32, device=device)
        kv_lens = torch.tensor(kv_lens_cpu, dtype=torch.int32, device=device)

        qo_indptr = torch.empty(virtual_bs + 1, dtype=torch.int32, device=device)
        qo_indptr[0] = 0
        qo_indptr[1:] = torch.cumsum(q_lens, dim=0)
        paged_kv_indptr = torch.empty(virtual_bs + 1, dtype=torch.int32, device=device)
        paged_kv_indptr[0] = 0
        paged_kv_indptr[1:] = torch.cumsum(kv_lens, dim=0)
        paged_kv_indices = torch.empty(
            sum(kv_lens_cpu), dtype=torch.int32, device=device
        )
        kv_start_idx = torch.zeros_like(kv_lens)
        bs = len(req_pool_indices)
        # Keep both halves indexed by the iteration's original request rows.
        for start in (0, bs):
            end = start + bs
            self.runner_ids.pack_read_stream(
                forward_batch.iteration_ids,
                req_pool_indices=req_pool_indices,
                seq_lens=kv_lens[start:end],
                indptr=paged_kv_indptr[start : end + 1],
                out=paged_kv_indices,
                kv_start_idx=kv_start_idx[start:end],
            )
        paged_kv_last_page_len = torch.ones(
            virtual_bs, dtype=torch.int32, device=device
        )

        wrapper = self.prefill_wrappers_paged[0]
        updater = self.indices_updater_prefill
        wrapper.begin_forward(
            qo_indptr,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            updater.num_qo_heads,
            updater.num_kv_heads,
            updater.head_dim,
            1,
            causal=True,
            q_data_type=updater.q_data_type,
            kv_data_type=updater.data_type,
            non_blocking=True,
            fixed_split_size=self.prefill_split_tile_size,
        )
        self.forward_metadata = PrefillMetadata(
            prefill_wrappers=[wrapper],
            use_ragged=False,
            extend_no_prefix=False,
            cp_wrapper=wrapper,
        )

    def _check_kv_attention_access(self, phase: str, access) -> None:
        if access is not None:
            return
        method_name = getattr(self.kv_cache_quant_method, "name", "unknown")
        available = self.kv_cache_quant_method.describe_attention_accesses(phase)
        raise ValueError(
            f"KV cache method {method_name!r} does not support {phase} with "
            f"flashinfer attention backend. Available {phase} accesses: {available}."
        )

    def _process_multi_item_scoring(
        self, forward_batch: ForwardBatch
    ) -> MultiItemScoringParams:
        """Process multi-item scoring tensors for FlashInfer attention.

        This method handles sequences containing multiple "items" separated by delimiter tokens,
        where each item needs specific attention patterns that respect item boundaries.

        The method produces four key tensors for FlashInfer:
        - prefix_len_ptr: uint32 tensor with prefix length for each prompt in batch
        - token_pos_in_items_ptr: uint16 tensor with token positions starting from 0 at delimiters
        - token_pos_in_items_len: padding length for batch processing
        - max_item_len_ptr: uint16 tensor with max item length for each prompt

        Args:
            forward_batch: The forward batch containing input sequences and delimiter info

        Returns:
            MultiItemScoringParams: The processed multi-item scoring parameters

        Examples:
            Following FlashInfer definition: for 3 items of length 3, 2, 4 respectively:
            token_pos_in_items_ptr = [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4, 0]

            Case 1: Single sequence
            Text: "What is the capital of France? <delim> London <delim> Paris <delim> Berlin <delim>"
            Tokens: [What, is, the, capital, of, France, ?, <delim>, London, <delim>, Paris, <delim>, Berlin, <delim>]
            Indices: [ 0,   1,  2,   3,      4,  5,     6,   7,     8,      9,     10,    11,    12,     13]
            - prefix_len_ptr: [7] (query length before first delimiter)
            - token_pos_in_items_ptr: [0, 1, 0, 1, 0, 1, 0] (delim=0, London=1, delim=0, Paris=1, delim=0, Berlin=1, delim=0)
            - token_pos_in_items_len: 7 (actual length)
            - max_item_len_ptr: [1] (max item length is 1 token - all options are single tokens)

            Case 2: Batch processing (batch_size=2)
            Sequence 1: 2 items of length 2, 1 → [0, 1, 2, 0, 1, 0] (6 elements)
            Sequence 2: 3 items of length 1, 3, 2 → [0, 1, 0, 1, 2, 3, 0, 1, 2, 0] (10 elements)
            After padding both to length 10:
            - token_pos_in_items_ptr: [0, 1, 2, 0, 1, 0, 0, 0, 0, 0,    0, 1, 0, 1, 2, 3, 0, 1, 2, 0]
            - token_pos_in_items_len: 10 (padded length for batch processing)
            - max_item_len_ptr: [2, 3] (max lengths per sequence)
        """

        if not self.enable_mis or forward_batch.forward_mode == ForwardMode.DECODE:
            return MultiItemScoringParams()

        precomputed_indices = forward_batch.multi_item_delimiter_indices
        if precomputed_indices is None:
            return MultiItemScoringParams()

        prefix_cache_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        prefix_len_ptr, token_pos_in_items_ptr = [], []
        token_pos_in_items_len = 0
        device = forward_batch.input_ids.device

        # If no extend_seq_lens, treat whole batch as one sequence
        if extend_seq_lens is None or len(extend_seq_lens) <= 1:
            extend_seq_lens = [forward_batch.input_ids.size(0)]

        # The metadata tensors below are tiny (a few thousand elements at most)
        # but get rebuilt every forward. MIS disables CUDA graphs, so doing this
        # arithmetic on the GPU dispatches ~8 eager kernel launches per sequence
        # on the single-threaded scheduler, which is its dominant cost under load.
        # The delimiter indices already live on the host, so we keep the whole
        # computation on the CPU and pay a single host->device copy per result.
        seq_start = 0
        for i, seq_len in enumerate(extend_seq_lens):
            seq_end = seq_start + seq_len
            delimiter_indices_cpu = precomputed_indices[i]
            if len(delimiter_indices_cpu) == 0:
                seq_start = seq_end
                continue

            first_delim = delimiter_indices_cpu[0].item()
            prefix_len = first_delim + (
                int(prefix_cache_lens[i]) if prefix_cache_lens is not None else 0
            )
            prefix_len_ptr.append(prefix_len)

            # Position within each item, restarting at every delimiter:
            #   suffix_range    = [0, 1, 2, ...] over the post-prefix tokens
            #   bucket_idx      = which item each token falls in (searchsorted)
            #   last_delim      = delimiter offset at the start of that item
            #   pos_within_item = suffix_range - last_delim
            suffix_len = seq_len - first_delim
            relative_positions = delimiter_indices_cpu - first_delim

            suffix_range = torch.arange(suffix_len, dtype=torch.int64)
            bucket_idx = torch.searchsorted(
                relative_positions, suffix_range, right=True
            )
            last_delim = relative_positions[torch.clamp(bucket_idx - 1, min=0)]
            pos_within_item = suffix_range - last_delim

            token_pos_in_items_ptr.append(pos_within_item.to(torch.uint16))

            token_slice = slice(seq_start + first_delim, seq_end)
            forward_batch.positions[token_slice] = (
                prefix_len + pos_within_item - 1
            ).to(device, non_blocking=True)
            if forward_batch.mrope_positions is not None and (
                forward_batch.mm_inputs is None or forward_batch.mm_inputs[i] is None
            ):
                # MRoPE text consumes these axes instead of scalar positions.
                # Preserve spatial axes and clamp only rotary-cache indices.
                forward_batch.mrope_positions[:, token_slice] = forward_batch.positions[
                    token_slice
                ].clamp_min(0)

            seq_start = seq_end

        # Pad token_pos_in_items_ptr to a common length for batch processing.
        if token_pos_in_items_ptr:
            token_pos_in_items_len = max(t.numel() for t in token_pos_in_items_ptr)
            token_pos_in_items_ptr = [
                torch.cat(
                    [
                        t,
                        torch.zeros(
                            token_pos_in_items_len - t.numel(), dtype=torch.uint16
                        ),
                    ]
                )
                for t in token_pos_in_items_ptr
            ]

        if not prefix_len_ptr or not token_pos_in_items_ptr:
            return MultiItemScoringParams()

        # Build the result on the host, then move each tensor to the device once.
        max_item_len_ptr = torch.stack(
            [t.to(torch.int32).max().to(torch.uint16) for t in token_pos_in_items_ptr],
            dim=0,
        )
        return MultiItemScoringParams(
            prefix_len_ptr=torch.tensor(prefix_len_ptr, dtype=torch.uint32).to(
                device, non_blocking=True
            ),
            token_pos_in_items_ptr=torch.cat(token_pos_in_items_ptr, dim=0).to(
                device, non_blocking=True
            ),
            token_pos_in_items_len=token_pos_in_items_len & 0xFFFFFFFF,
            max_item_len_ptr=max_item_len_ptr.to(device, non_blocking=True),
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        seq_lens_cpu = forward_batch.seq_lens_cpu
        seq_lens_sum = forward_batch.seq_lens_sum
        encoder_lens = forward_batch.encoder_lens
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info

        if (
            forward_batch.ragged_verify_layout is not None
            and forward_mode.is_target_verify()
        ):
            raise NotImplementedError(
                "FlashInfer does not support ragged verify in cuda graph; "
                "disable SGLANG_RAGGED_VERIFY_MODE for this configuration."
            )

        if in_capture:
            num_tokens = forward_batch.positions.numel()
            self._prepare_cuda_graph_metadata(bs, num_tokens, forward_mode, spec_info)

        if forward_mode.is_decode_or_idle():
            self.indices_updater_decode.update(
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                decode_wrappers=self.decode_cuda_graph_metadata[bs],
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=spec_info,
                fixed_split_size=None,
                disable_split_kv=self.disable_cuda_graph_kv_split,
                req_pool_indices=req_pool_indices,
                plan=forward_batch.iteration_ids,
            )
        elif forward_mode.is_target_verify():
            self.indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=self.prefill_cuda_graph_metadata[bs],
                use_ragged=False,
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=spec_info,
                plan=forward_batch.iteration_ids,
            )
        elif forward_mode.is_dllm_extend():
            self.dllm_graph_indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                prefix_lens=seq_lens - self.dllm_config.block_size,
                prefill_wrappers=self.prefill_cuda_graph_metadata[bs],
                use_ragged=not self.use_paged,
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=None,
                plan=forward_batch.iteration_ids,
            )
        elif forward_mode.is_draft_extend_v2():
            self.indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=self.draft_extend_cuda_graph_metadata[bs],
                use_ragged=False,
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=spec_info,
                plan=forward_batch.iteration_ids,
            )
        elif forward_mode.is_extend():
            # Plain EXTEND under full prefill CUDA graph. plan() runs
            # out-of-graph against capture-stable wrappers; captured kernels
            # read the refreshed state at replay. Must stay below the
            # target-verify / draft-extend / dllm branches (also is_extend()).
            # Split-kv must stay on — its block_valid_mask is the only
            # early-exit for the captured fixed grid's padded/stale tiles.
            self.indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_cpu[:bs] if seq_lens_cpu is not None else None,
                seq_lens_sum,
                prefix_lens=forward_batch.extend_prefix_lens[:bs],
                prefill_wrappers=self.full_cg_prefill_wrappers,
                use_ragged=False,
                encoder_lens=encoder_lens[:bs] if encoder_lens is not None else None,
                spec_info=None,
                plan=forward_batch.iteration_ids,
            )
        else:
            raise ValueError("Invalid forward mode")

        if in_capture and forward_mode.is_decode_or_idle():
            # fast_decode_plan needs _cached_module from the initial begin_forward
            # above, so install it only after that first plan has run.
            for w in self.decode_cuda_graph_metadata[bs]:
                w.begin_forward = partial(fast_decode_plan, w)

        if (
            in_capture
            and forward_mode.is_draft_extend_v2()
            and self.prefill_backend == "fa2"
            # Host-rebuilt layout only matches full attention (single wrapper);
            # SWA/cross-attn keep the plain plan().
            and self.dispatch_reason is None
        ):
            # Like decode: swap in fast_prefill_plan for replay, after the real
            # plan() above set up _cached_module (host metadata supplied per-replay
            # in call_begin_forward).
            for w in self.draft_extend_cuda_graph_metadata[bs]:
                w.begin_forward = partial(fast_prefill_plan, w)

        if (
            in_capture
            and forward_mode.is_target_verify()
            and spec_info is not None
            and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY
            and getattr(spec_info, "custom_mask", None) is None
            and self.prefill_backend == "fa2"
            # Host-rebuilt layout only matches full attention (single wrapper);
            # SWA/cross-attn keep the plain plan().
            and self.dispatch_reason is None
        ):
            # DFLASH target-verify replays are shape-static per
            # (bs, draft_token_num): qo_indptr is a constant arange stride of
            # num_tokens_per_req, and the batch carries seq_lens_cpu =
            # prefix + draft_token_num (dspark_draft._run_forward /
            # dspark_verify.run_non_compact / dflash_worker_v2 all add the
            # verify window host-side), which equals the device kv length
            # generate_attn_arg_prefill produces. The host-kwargs assembly in
            # call_begin_forward therefore applies verbatim; installing the
            # sync-free plan removes three blocking .to("cpu") reads per
            # replay that otherwise stall the CPU behind the in-flight graph.
            # EAGLE uses the separate opt-in branch below because it must
            # also pack its actual tree mask on every replay.
            for w in self.prefill_cuda_graph_metadata[bs]:
                w.begin_forward = partial(fast_prefill_plan, w)

        if (
            in_capture
            and envs.SGLANG_OPT_FLASHINFER_VERIFY_HOST_PLAN.get()
            and forward_mode.is_target_verify()
            and spec_info is not None
            and spec_info.spec_input_type == SpecInputType.EAGLE_VERIFY
            and spec_info.topk == 1
            and seq_lens_cpu is not None
            and self.prefill_backend == "fa2"
            and self.dispatch_reason is None
            and self.flashinfer_kv_cache_dtype
            in (torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2)
        ):
            for w in self.prefill_cuda_graph_metadata[bs]:
                w.begin_forward = partial(fast_prefill_plan, w)

        # Refill the SWA write-target buffer from the live out_cache_loc before
        # replay (bound onto the metadata at capture below).
        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            swa_out_cache_loc = (
                self.full_cg_prefill_swa_out_cache_loc
                if forward_mode.is_extend_or_draft_extend_or_mixed()
                else self.cuda_graph_swa_out_cache_loc
            )
            n = forward_batch.out_cache_loc.shape[0]
            assert_buffer_fits(
                n, swa_out_cache_loc.shape[0], "CUDA graph SWA write-location buffer"
            )
            swa_out_cache_loc[n:].zero_()
            if in_capture:
                swa_out_cache_loc[:n].zero_()
            else:
                swa_out_cache_loc[:n].copy_(
                    self.runner_ids.write_ids(forward_batch, IdSpaceKind.SLIDING_WINDOW)
                )
            if in_capture:
                self.forward_metadata.swa_out_cache_loc = swa_out_cache_loc[:n]

    def _prepare_dequant_workspace_metadata_for_extend(
        self, forward_batch: ForwardBatch, use_ragged: bool = False
    ):
        """Prepare FlashInfer metadata for an FP4 dequant workspace.

        Some FP4 recipes store packed KV but expose an FP8 workspace to
        FlashInfer prefill. This builds the workspace page table, exact paged
        lengths, and CPU request ids needed to populate that workspace before
        the prefill kernel runs.
        """
        self.dq_page_table = None
        self.dq_paged_kernel_lens = None
        self.cpu_req_pool_indices = None
        if not (
            self.prefill_uses_dequant_workspace
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return

        # Ragged prefill handles current-chunk K/V with raw tensors, so the
        # paged side only contains cached prefix lengths. Non-ragged prefill
        # uses the dequant workspace for prefix + current chunk, so it needs
        # full sequence lengths. These CPU length containers may arrive as
        # Python lists or CPU tensors depending on the metadata builder.
        paged_seq_lens_cpu = (
            forward_batch.extend_prefix_lens_cpu
            if use_ragged
            else forward_batch.seq_lens_cpu
        )
        raw_paged_seq_lens = (
            paged_seq_lens_cpu
            if isinstance(paged_seq_lens_cpu, list)
            else paged_seq_lens_cpu.tolist()
        )
        paged_seq_lens = [
            int(seq_len.item()) if isinstance(seq_len, torch.Tensor) else int(seq_len)
            for seq_len in raw_paged_seq_lens
        ]
        if sum(paged_seq_lens) <= 0:
            self.cpu_req_pool_indices = forward_batch.req_pool_indices.to(
                "cpu", non_blocking=True
            )
            return

        # dq_buffer layout is page-aligned: each request occupies
        # ceil(seq_len/page_size)*page_size slots, starting after a page_size
        # dummy prefix. dq_page_table maps only actual token positions and skips
        # padding gaps; dq_paged_kernel_lens stores real lengths so FlashInfer
        # causal offsets use seq_len - q_len, not page_align(seq_len) - q_len.
        seq_lens_with_scratch = paged_seq_lens + [256]
        starts = []
        next_start = self.page_size
        for seq_len in seq_lens_with_scratch:
            starts.append(next_start)
            padded_len = (
                (seq_len + self.page_size - 1) // self.page_size
            ) * self.page_size
            next_start += padded_len

        device = forward_batch.req_pool_indices.device
        indices = [
            torch.arange(start, start + seq_len, device=device, dtype=torch.int32)
            for start, seq_len in zip(starts, seq_lens_with_scratch)
            if seq_len > 0
        ]
        self.dq_page_table = torch.cat(indices) if indices else None
        self.dq_paged_kernel_lens = torch.tensor(
            paged_seq_lens,
            dtype=torch.int32,
            device=device,
        )
        self.cpu_req_pool_indices = forward_batch.req_pool_indices.to(
            "cpu", non_blocking=True
        )

    def _kv_write_scales(self, layer: RadixAttention):
        if self.kv_cache_quant_method.needs_global_scale():
            return None, None
        return layer.k_scale, layer.v_scale

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if is_cp_active(forward_batch):
            self._init_forward_metadata_cp(forward_batch)
            return

        swa_out_cache_loc = None
        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            swa_out_cache_loc = self.runner_ids.write_ids(
                forward_batch, IdSpaceKind.SLIDING_WINDOW
            )

        if forward_batch.forward_mode.is_decode_or_idle():
            self.indices_updater_decode.update(
                forward_batch.seq_lens,
                forward_batch.seq_lens_cpu,
                forward_batch.seq_lens_sum,
                decode_wrappers=self.decode_wrappers,
                encoder_lens=forward_batch.encoder_lens,
                spec_info=forward_batch.spec_info,
                fixed_split_size=self.decode_split_tile_size,
                disable_split_kv=False,
                req_pool_indices=forward_batch.req_pool_indices,
                plan=forward_batch.iteration_ids,
            )
            self.forward_metadata = DecodeMetadata(
                self.decode_wrappers, swa_out_cache_loc=swa_out_cache_loc
            )
        elif forward_batch.forward_mode.is_target_verify():
            self.indices_updater_prefill.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_cpu,
                forward_batch.seq_lens_sum,
                prefix_lens=None,
                prefill_wrappers=self.prefill_wrappers_verify,
                use_ragged=False,
                encoder_lens=forward_batch.encoder_lens,
                spec_info=forward_batch.spec_info,
                plan=forward_batch.iteration_ids,
            )
            self.forward_metadata = PrefillMetadata(
                self.prefill_wrappers_verify,
                False,
                False,
                swa_out_cache_loc=swa_out_cache_loc,
            )
        else:
            prefix_lens = forward_batch.extend_prefix_lens

            # Disable ragged wrapper and ensure prefix handling for multimodal and multi-item scoring
            if self.is_multimodal or self.enable_mis:
                # use_ragged = False: Multi-item scoring requires the paged wrapper because:
                # 1. Ragged wrapper doesn't support the specialized multi-item parameters
                #    (prefix_len_ptr, token_pos_in_items_ptr, etc.)
                # 2. Paged wrapper provides better control over attention masking needed
                #    for respecting item boundaries in multi-item sequences
                # 3. Custom masking logic conflicts with ragged wrapper's assumptions
                use_ragged = False
                extend_no_prefix = False
            else:
                use_ragged = (
                    not self.enable_deterministic
                    and not is_in_tc_piecewise_cuda_graph()
                    and not self.use_paged
                )
                extend_no_prefix = not any(forward_batch.extend_prefix_lens_cpu)

            # Process multi-item scoring in attention backend instead of ForwardBatch
            multi_item_params = MultiItemScoringParams()
            if self.enable_mis:
                # Use new backend-specific implementation
                multi_item_params = self._process_multi_item_scoring(forward_batch)

            self._prepare_dequant_workspace_metadata_for_extend(
                forward_batch, use_ragged
            )

            can_plan_prims = self._can_plan_sm120_prims(
                forward_batch, multi_item_params
            )
            prims_plan_state = {} if can_plan_prims else None

            self.indices_updater_prefill.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_cpu,
                forward_batch.seq_lens_sum,
                prefix_lens,
                prefill_wrappers=self.prefill_wrappers_paged,
                use_ragged=use_ragged,
                encoder_lens=forward_batch.encoder_lens,
                spec_info=None,
                fixed_split_size=self.prefill_split_tile_size,
                multi_item_params=multi_item_params,
                cross_attention_custom_mask=forward_batch.cross_attention_custom_mask,
                extend_prefix_lens_cpu=forward_batch.extend_prefix_lens_cpu,
                custom_kv_indices=self.dq_page_table,
                prims_plan_state=prims_plan_state,
                plan=forward_batch.iteration_ids,
            )
            self.forward_metadata = PrefillMetadata(
                self.prefill_wrappers_paged,
                use_ragged,
                extend_no_prefix,
                multi_item_params,
                swa_out_cache_loc=swa_out_cache_loc,
                prims_ragged_wrappers=(
                    prims_plan_state.get("ragged_wrappers")
                    if prims_plan_state is not None
                    else None
                ),
                prims_paged_wrappers=(
                    prims_plan_state.get("paged_wrappers")
                    if prims_plan_state is not None
                    else None
                ),
                prims_page_tok_start=(
                    prims_plan_state.get("page_tok_start")
                    if prims_plan_state is not None
                    else None
                ),
                prims_page_valid_len=(
                    prims_plan_state.get("page_valid_len")
                    if prims_plan_state is not None
                    else None
                ),
                prims_kv_indices=(
                    prims_plan_state.get("kv_indices")
                    if prims_plan_state is not None
                    else None
                ),
                prims_total_pages=(
                    prims_plan_state.get("total_pages", 0)
                    if prims_plan_state is not None
                    else 0
                ),
                prims_pool_is_hnd=(
                    bool(prims_plan_state.get("pool_is_hnd", False))
                    if prims_plan_state is not None
                    else False
                ),
            )

    def _can_plan_sm120_prims(
        self,
        forward_batch: ForwardBatch,
        multi_item_params: Optional[MultiItemScoringParams],
    ) -> bool:
        if not getattr(self, "_sm120_prims_enabled", False):
            return False
        if not envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.get():
            return False
        if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            return False
        if forward_batch.batch_size <= 0:
            return False
        if forward_batch.cross_attention_custom_mask is not None:
            return False
        if multi_item_params is not None and multi_item_params.is_enabled():
            return False
        if self.dq_page_table is not None:
            return False
        if (
            is_in_tc_piecewise_cuda_graph()
            or is_in_breakable_cuda_graph()
            or is_in_full_prefill_graph()
        ):
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        return True

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf: Optional[torch.Tensor] = None,
        window_kv_indices_buf: Optional[torch.Tensor] = None,
    ):
        # Recapture replaces buffers; wrappers must bind to the new ones.
        self.decode_cuda_graph_metadata = {}
        self.prefill_cuda_graph_metadata = {}
        self.draft_extend_cuda_graph_metadata = {}

        if kv_indices_buf is None:
            cuda_graph_kv_indices = torch.zeros(
                (max_num_tokens * self.max_kv_len,),
                dtype=torch.int32,
                device="cuda",
            )
        else:
            cuda_graph_kv_indices = kv_indices_buf

        if window_kv_indices_buf is not None:
            # A multi-step draft step: the window wrapper plans the step's
            # window rail into its own buffer, the full wrapper the draft's
            # shared indices.
            assert self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW
            self.cuda_graph_kv_indices = [window_kv_indices_buf, cuda_graph_kv_indices]
        else:
            self.cuda_graph_kv_indices = [cuda_graph_kv_indices] + [
                cuda_graph_kv_indices.clone() for _ in range(self.num_wrappers - 1)
            ]

        # SWA write-target buffer; refilled and bound onto forward_metadata in
        # init_forward_metadata_out_graph before each replay.
        self.cuda_graph_swa_out_cache_loc = (
            torch.zeros(max_num_tokens, dtype=torch.int64, device="cuda")
            if self.use_sliding_window_kv_pool
            else None
        )

        # Ensure tensors are properly allocated
        for i in range(self.num_wrappers):
            # Force allocation by performing a small operation
            if len(self.cuda_graph_kv_indices[i]) > 0:
                self.cuda_graph_kv_indices[i][0] = 0

        if not self.skip_prefill:
            self.cuda_graph_custom_mask = torch.zeros(
                (max_num_tokens * self.max_kv_len),
                dtype=torch.uint8,
                device="cuda",
            )
            self.cuda_graph_qk_indptr = [x.clone() for x in self.kv_indptr]
            self.cuda_graph_qo_indptr = [x.clone() for x in self.kv_indptr]

    def _create_decode_wrappers(self, bs: int, num_tokens: int) -> list:
        return [
            BatchDecodeWithPagedKVCacheWrapper(
                self.workspace_buffer,
                "NHD",
                backend=self.decode_backend,
                use_cuda_graph=True,
                use_tensor_cores=self.decode_use_tensor_cores,
                paged_kv_indptr_buffer=self.kv_indptr[i][: num_tokens + 1],
                paged_kv_indices_buffer=self.cuda_graph_kv_indices[i],
                paged_kv_last_page_len_buffer=self.kv_last_page_len[:num_tokens],
            )
            for i in range(self.num_wrappers)
        ]

    def get_cuda_graph_decode_wrappers(
        self,
        *,
        bs: int,
        num_tokens: int,
    ) -> list:
        wrappers = self.decode_cuda_graph_metadata.get(bs)
        if wrappers is None:
            self._prepare_cuda_graph_metadata(
                bs,
                num_tokens,
                ForwardMode.DECODE,
                spec_info=None,
            )
            wrappers = self.decode_cuda_graph_metadata[bs]
        return wrappers

    def _create_prefill_wrappers(self, bs: int, use_custom_mask: bool = False) -> list:
        # FlashInfer's prefill wrapper decides mask mode based on whether
        # `custom_mask_buf` is initialized (not whether a custom mask is provided).
        # For cases like DFLASH draft (ENCODER_ONLY / non-causal) we do NOT use a
        # custom mask, so we must avoid initializing `custom_mask_buf`, otherwise
        # FlashInfer will treat the (zero) buffer as a real mask and block attention.
        wrappers = []
        for i in range(self.num_wrappers):
            extra = (
                {
                    "custom_mask_buf": self.cuda_graph_custom_mask,
                    "mask_indptr_buf": self.cuda_graph_qk_indptr[i][: bs + 1],
                }
                if use_custom_mask
                else {}
            )
            wrappers.append(
                BatchPrefillWithPagedKVCacheWrapper(
                    self.workspace_buffer,
                    "NHD",
                    use_cuda_graph=True,
                    backend=self.prefill_backend,
                    qo_indptr_buf=self.cuda_graph_qo_indptr[i][: bs + 1],
                    paged_kv_indptr_buf=self.kv_indptr[i][: bs + 1],
                    paged_kv_indices_buf=self.cuda_graph_kv_indices[i],
                    paged_kv_last_page_len_buf=self.kv_last_page_len[:bs],
                    **extra,
                )
            )
        return wrappers

    @staticmethod
    def _full_cg_prefill_workspace_bytes(
        num_slots: int,
        max_num_tokens: int,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
    ) -> int:
        """Split-kv worst-case float-workspace demand for the plain-EXTEND
        cudagraph wrappers, mirroring flashinfer's PrefillPlan sizing
        (scheduler.cuh, enable_cuda_graph=True) for the largest captured
        bucket:

          cta_tile_q = FA2DetermineCtaTileQ(max packed qo len, head_dim)
          tiles      = ceil(max_rows * gqa / cta_tile_q) + batch_size - 1
          padded     = max(2 * num_SMs / num_kv_heads, tiles)
          tmp_v      = num_qo_heads * padded * cta_tile_q * head_dim * fp32
          tmp_s      = num_qo_heads * padded * cta_tile_q * fp32

        Split-kv must stay enabled for these wrappers — its
        block_valid_mask is what lets the padded/stale tiles of the fixed
        captured grid exit early at replay; without it every replay
        re-runs capture-sized attention (measured ~6.5 ms/layer). If a
        future flashinfer outgrows the margin, plan() fails loudly at
        startup ("Increase the workspace buffer size").
        """
        gqa_group_size = num_qo_heads // num_kv_heads
        max_qo_len = (max_num_tokens - num_slots + 1) * gqa_group_size
        if max_qo_len > 64 and head_dim < 256:
            cta_tile_q = 128
        elif max_qo_len > 16:
            cta_tile_q = 64
        else:
            cta_tile_q = 16
        tiles = -(-max_num_tokens * gqa_group_size // cta_tile_q) + num_slots - 1
        num_sm = torch.cuda.get_device_properties(device).multi_processor_count
        padded_batch_size = max((2 * num_sm) // num_kv_heads, tiles)
        per_row = num_qo_heads * padded_batch_size * cta_tile_q * 4
        tmp_v = per_row * head_dim
        tmp_s = per_row
        return int((tmp_v + tmp_s) * FULL_CG_PREFILL_WORKSPACE_MARGIN)

    def _create_full_cg_prefill_wrappers(
        self, num_slots: int, max_num_tokens: int
    ) -> list:
        """Wrappers for plain EXTEND captured under a full prefill CUDA
        graph. plan() must keep its internal state at capture-stable
        addresses (use_cuda_graph=True); the decode-side cuda-graph
        wrappers permanently pin the shared workspace via their own
        plans, so these get a dedicated workspace sized from the largest
        captured bucket. The request-slot count is fixed at capture (the
        runner pads real batches up to it with zero-length sentinel
        requests); kv indices cover up to num_slots sequences of
        max_kv_len.
        """
        device = self.workspace_buffer.device
        self.full_cg_prefill_req_slots = num_slots
        upd = self.indices_updater_prefill
        workspace_bytes = self._full_cg_prefill_workspace_bytes(
            num_slots,
            max_num_tokens,
            num_qo_heads=upd.num_qo_heads,
            num_kv_heads=upd.num_kv_heads,
            head_dim=upd.head_dim,
            device=device,
        )
        logger.info(
            "Full-CG prefill workspace: %.0f MB (max bucket %d tokens, "
            "%d request slots)",
            workspace_bytes / (1024 * 1024),
            max_num_tokens,
            num_slots,
        )
        self.full_cg_prefill_workspace_buffer = torch.empty(
            workspace_bytes, dtype=torch.uint8, device=device
        )
        self.full_cg_prefill_swa_out_cache_loc = (
            torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
            if self.use_sliding_window_kv_pool
            else None
        )
        self.full_cg_prefill_qo_indptr = [
            torch.zeros((num_slots + 1,), dtype=torch.int32, device=device)
            for _ in range(self.num_wrappers)
        ]
        self.full_cg_prefill_kv_indptr = [
            torch.zeros((num_slots + 1,), dtype=torch.int32, device=device)
            for _ in range(self.num_wrappers)
        ]
        # call_begin_forward materializes paged_kernel_lens_sum + 256
        # indices; size the fixed buffer for the worst case.
        self.full_cg_prefill_kv_indices = [
            torch.zeros(
                (num_slots * self.max_kv_len + 256,),
                dtype=torch.int32,
                device=device,
            )
            for _ in range(self.num_wrappers)
        ]
        return [
            BatchPrefillWithPagedKVCacheWrapper(
                self.full_cg_prefill_workspace_buffer,
                "NHD",
                use_cuda_graph=True,
                backend=self.prefill_backend,
                qo_indptr_buf=self.full_cg_prefill_qo_indptr[i],
                paged_kv_indptr_buf=self.full_cg_prefill_kv_indptr[i],
                paged_kv_indices_buf=self.full_cg_prefill_kv_indices[i],
                paged_kv_last_page_len_buf=self.kv_last_page_len[:num_slots],
            )
            for i in range(self.num_wrappers)
        ]

    def _prepare_cuda_graph_metadata(
        self,
        bs: int,
        num_tokens: int,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
    ) -> None:
        # Variants share the wrappers replay replans; replacing them leaves
        # earlier graphs with stale or freed workspaces.
        if forward_mode.is_decode_or_idle():
            decode_wrappers = self.decode_cuda_graph_metadata.get(bs)
            if decode_wrappers is None:
                decode_wrappers = self._create_decode_wrappers(bs, num_tokens)
                self.decode_cuda_graph_metadata[bs] = decode_wrappers
            self.forward_metadata = DecodeMetadata(decode_wrappers)
        elif forward_mode.is_target_verify() or forward_mode.is_dllm_extend():
            use_custom_mask = (
                forward_mode.is_target_verify()
                and spec_info is not None
                and getattr(spec_info, "custom_mask", None) is not None
            )
            prefill_wrappers = self.prefill_cuda_graph_metadata.get(bs)
            if prefill_wrappers is None:
                prefill_wrappers = self._create_prefill_wrappers(bs, use_custom_mask)
                self.prefill_cuda_graph_metadata[bs] = prefill_wrappers
            self.forward_metadata = PrefillMetadata(
                prefill_wrappers,
                forward_mode.is_dllm_extend() and not self.use_paged,
                False,
                ragged_wrappers=(
                    self.dllm_graph_ragged_wrappers
                    if forward_mode.is_dllm_extend()
                    else None
                ),
            )
        elif forward_mode.is_draft_extend_v2():
            # Draft-extend: causal paged prefill over the full sequence (no mask).
            prefill_wrappers = self.draft_extend_cuda_graph_metadata.get(bs)
            if prefill_wrappers is None:
                prefill_wrappers = self._create_prefill_wrappers(
                    bs, use_custom_mask=False
                )
                self.draft_extend_cuda_graph_metadata[bs] = prefill_wrappers
            self.forward_metadata = PrefillMetadata(prefill_wrappers, False, False)
        elif forward_mode.is_extend():
            if self.full_cg_prefill_wrappers is None:
                self.full_cg_prefill_wrappers = self._create_full_cg_prefill_wrappers(
                    bs, num_tokens
                )
            self.forward_metadata = PrefillMetadata(
                self.full_cg_prefill_wrappers, False, False
            )
        else:
            raise ValueError(f"Invalid mode: {forward_mode=}")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    @debug_kernel_api
    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
    ):
        cp_wrapper = self.forward_metadata.cp_wrapper
        if cp_wrapper is not None:
            cp_strategy = get_cp_strategy()
            cp_strategy.materialize_full_kv(
                forward_batch=forward_batch, layer=layer, k=k, v=v
            )
            kv_cache = self.kv_layers.read(layer.layer_id).kv()

            def _flashinfer_cp_attn(logical_q: torch.Tensor) -> torch.Tensor:
                return cp_wrapper.forward(
                    logical_q.contiguous().view(
                        -1, layer.tp_q_head_num, layer.head_dim
                    ),
                    kv_cache,
                    causal=True,
                    sm_scale=layer.scaling,
                    window_left=-1,
                    logits_soft_cap=layer.logit_cap,
                    k_scale=layer.k_scale_float,
                    v_scale=layer.v_scale_float,
                )

            output = cp_strategy.run_attention(
                q=q,
                forward_batch=forward_batch,
                device=q.device,
                attn_fn=_flashinfer_cp_attn,
                attention_backend=CPAttentionBackendKind.FLASHINFER,
            )
            return output.view(-1, layer.tp_q_head_num * layer.head_dim)

        wrapper_idx = self._get_wrapper_idx(layer)
        prefill_wrapper_paged = self.forward_metadata.prefill_wrappers[wrapper_idx]
        # Window-read planning may put the window in a custom mask. Other
        # wrappers leave per-layer windows to forward, even when planned with -1.
        paged_window_left = layer.sliding_window_size
        if (
            self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW
            and prefill_wrapper_paged._window_left < 0
        ) or (
            self.forward_metadata.multi_item_params
            and self.forward_metadata.multi_item_params.is_enabled()
        ):
            paged_window_left = -1

        logits_soft_cap = layer.logit_cap

        q = q.contiguous()

        assert not (self.prefill_uses_dequant_workspace and layer.is_cross_attention), (
            "FP4 dequant KV cache is not supported for cross-attention"
        )

        # We perform dequant for chunk prefill/cache reuse.
        pool = self.token_to_kv_pool
        if self.prefill_uses_dequant_workspace:
            kv_cache = pool.get_flashinfer_dequant_workspace_kv_buffer(
                layer,
                self.req_to_token_pool.req_to_token,
                self.cpu_req_pool_indices,
                forward_batch.extend_prefix_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
                self.page_size,
                prepare_workspace=self.dq_page_table is not None,
                use_ragged=self.forward_metadata.use_ragged,
                k_cur=k,
                v_cur=v,
            )
        else:
            kv_cache = self.kv_layers.read(layer.layer_id).kv()

        prims_route = self._resolve_sm120_prims_extend_plan(
            layer=layer,
            forward_batch=forward_batch,
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            wrapper_idx=wrapper_idx,
        )
        if prims_route is not None:
            prims_out = self._run_sm120_prims_extend(
                q=q,
                k=k,
                v=v,
                layer=layer,
                forward_batch=forward_batch,
                kv_cache=kv_cache,
                prefill_wrapper_paged=prefill_wrapper_paged,
                paged_window_left=paged_window_left,
                logits_soft_cap=logits_soft_cap,
                save_kv_cache=save_kv_cache,
                prims_route=prims_route,
            )
            if prims_out is not None:
                return prims_out.view(-1, layer.tp_q_head_num * layer.head_dim)
            # If non-ragged HND preparation fell back after storing k/v, avoid double store.
            if not self.forward_metadata.use_ragged:
                save_kv_cache = False

        # use paged attention
        if not self.forward_metadata.use_ragged:
            if k is not None and save_kv_cache:
                assert v is not None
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
                    *self._kv_write_scales(layer),
                )

            causal = (
                not layer.is_cross_attention
                and layer.attn_type != AttentionType.ENCODER_ONLY
            )
            o = prefill_wrapper_paged.forward(
                q.view(-1, layer.tp_q_head_num, layer.head_dim),
                kv_cache,
                causal=causal,
                sm_scale=layer.scaling,
                window_left=paged_window_left,
                logits_soft_cap=logits_soft_cap,
                # Must use _float to avoid device-to-host copy that breaks cuda graph capture.
                k_scale=layer.k_scale_float,
                v_scale=layer.v_scale_float,
            )
        else:
            # If `k`/`v` are not explicitly provided, fall back to the KV cache stored in
            # `self.token_to_kv_pool` for this layer. This enables attention over
            # previously cached context without re-materializing KV tensors (e.g., the
            # IQuestLoopCoder path uses token_to_kv_pool as the KV source).
            if k is None and v is None:
                assert not self.prefill_uses_dequant_workspace, (
                    "KV cache must be provided for ragged attention when using FP4 dequant KV cache"
                )
                k = self.kv_layers.read(layer.layer_id).kv()[0]
                v = self.kv_layers.read(layer.layer_id).kv()[1]
            causal = True
            if (
                layer.is_cross_attention
                or layer.attn_type == AttentionType.ENCODER_ONLY
            ):
                causal = False
            if not self.is_dllm_model and layer.attn_type == AttentionType.ENCODER_ONLY:
                save_kv_cache = False

            ragged_wrappers = (
                self.forward_metadata.ragged_wrappers or self.prefill_wrappers_ragged
            )
            prefill_wrapper_ragged = ragged_wrappers[wrapper_idx]
            if self.forward_metadata.extend_no_prefix:
                # NOTE: FlashInfer currently has limitations with head_dim = 32 or other dimensions
                # The FlashInfer head_dim limitation itself is tracked here:
                # https://github.com/flashinfer-ai/flashinfer/issues/1048
                o = prefill_wrapper_ragged.forward(
                    q.view(-1, layer.tp_q_head_num, layer.head_dim),
                    k.view(-1, layer.tp_k_head_num, layer.head_dim),
                    v.view(-1, layer.tp_v_head_num, layer.head_dim),
                    causal=causal,
                    sm_scale=layer.scaling,
                    window_left=layer.sliding_window_size,
                    logits_soft_cap=logits_soft_cap,
                )

            else:
                swa_window_left = (
                    layer.sliding_window_size
                    if not (
                        self.forward_metadata.multi_item_params
                        and self.forward_metadata.multi_item_params.is_enabled()
                    )
                    else -1
                )
                o1, s1 = prefill_wrapper_ragged.forward_return_lse(
                    q.view(-1, layer.tp_q_head_num, layer.head_dim),
                    k.view(-1, layer.tp_k_head_num, layer.head_dim),
                    v.view(-1, layer.tp_v_head_num, layer.head_dim),
                    causal=causal,
                    sm_scale=layer.scaling,
                    window_left=swa_window_left,
                    logits_soft_cap=logits_soft_cap,
                )
                o2, s2 = prefill_wrapper_paged.forward_return_lse(
                    q.view(-1, layer.tp_q_head_num, layer.head_dim),
                    kv_cache,
                    causal=False,
                    sm_scale=layer.scaling,
                    window_left=paged_window_left,
                    logits_soft_cap=logits_soft_cap,
                    # Must use _float to avoid device-to-host copy that breaks cuda graph capture.
                    k_scale=layer.k_scale_float,
                    v_scale=layer.v_scale_float,
                )

                o, _ = _safe_merge_state(o1, s1, o2, s2)

            if save_kv_cache:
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
                    *self._kv_write_scales(layer),
                )

        return o.view(-1, layer.tp_q_head_num * layer.head_dim)

    def _resolve_sm120_prims_extend_plan(
        self,
        *,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        kv_cache,
        wrapper_idx: int,
    ):
        if not getattr(self, "_sm120_prims_enabled", False):
            return None
        if not envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.get():
            return None
        if (
            is_in_tc_piecewise_cuda_graph()
            or is_in_breakable_cuda_graph()
            or is_in_full_prefill_graph()
        ):
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            return None
        if self.prefill_uses_dequant_workspace:
            return None
        if layer.is_cross_attention or layer.attn_type != AttentionType.DECODER:
            return None
        if layer.sliding_window_size >= 0:
            return None
        if layer.logit_cap:
            return None
        if getattr(layer, "sinks", None) is not None:
            return None
        if (
            layer.tp_q_head_num != self._sm120_prims_num_qo_heads
            or layer.tp_k_head_num != self._sm120_prims_num_kv_heads
            or layer.tp_v_head_num != self._sm120_prims_num_kv_heads
            or layer.head_dim != self._sm120_prims_head_dim
            or layer.v_head_dim != self._sm120_prims_head_dim
        ):
            return None
        if q.dtype != self._sm120_prims_o_dtype or q.shape[0] <= 0:
            return None
        planned_scale = self._sm120_prims_planned_sm_scale
        if abs(float(layer.scaling) - planned_scale) > 1e-7 * max(
            1.0, abs(planned_scale)
        ):
            return None

        k_scale = resolve_prims_scalar_scale(
            getattr(layer, "k_scale_float", None), getattr(layer, "k_scale", None)
        )
        v_scale = resolve_prims_scalar_scale(
            getattr(layer, "v_scale_float", None), getattr(layer, "v_scale", None)
        )
        q_scale = resolve_prims_scalar_scale(
            getattr(layer, "q_scale_float", None),
            getattr(layer, "q_scale", None),
            allow_none=True,
        )
        if (
            k_scale is INVALID_PRIMS_SCALE
            or v_scale is INVALID_PRIMS_SCALE
            or q_scale is INVALID_PRIMS_SCALE
        ):
            return None

        meta = self.forward_metadata
        if meta is None or not isinstance(meta, PrefillMetadata):
            return None

        def _fp8_kv_pair(pair) -> bool:
            return (
                isinstance(pair, tuple)
                and len(pair) == 2
                and pair[0].dtype == torch.float8_e4m3fn
                and pair[1].dtype == torch.float8_e4m3fn
            )

        if meta.use_ragged:
            if (
                meta.prims_ragged_wrappers is None
                or wrapper_idx >= len(meta.prims_ragged_wrappers)
                or meta.prims_ragged_wrappers[wrapper_idx] is None
            ):
                return None
            if (
                k is None
                or v is None
                or k.shape[0] != q.shape[0]
                or v.shape[0] != q.shape[0]
            ):
                return None
            prims_ragged = meta.prims_ragged_wrappers[wrapper_idx]
            prims_paged = (
                meta.prims_paged_wrappers[wrapper_idx]
                if meta.prims_paged_wrappers is not None
                and wrapper_idx < len(meta.prims_paged_wrappers)
                else None
            )
            if not meta.extend_no_prefix and not _fp8_kv_pair(kv_cache):
                return None
            return prims_ragged, prims_paged, q_scale, float(k_scale), float(v_scale)

        if (
            meta.prims_paged_wrappers is None
            or wrapper_idx >= len(meta.prims_paged_wrappers)
            or meta.prims_paged_wrappers[wrapper_idx] is None
        ):
            return None
        if not _fp8_kv_pair(kv_cache):
            return None
        return (
            None,
            meta.prims_paged_wrappers[wrapper_idx],
            q_scale,
            float(k_scale),
            float(v_scale),
        )

    def _resolve_prims_pool_is_hnd(self) -> bool:
        pool = getattr(self, "token_to_kv_pool", None)
        view = None
        try:
            kv_layers = self.kv_layers
        except AttributeError:
            kv_layers = None
        if kv_layers is not None:
            try:
                view = kv_layers.view(IdSpaceKind.FULL)
            except (AttributeError, KeyError, TypeError):
                view = None
        target = view if view is not None else pool
        return getattr(target, "kv_cache_layout", "nhd") == "hnd"

    def _get_prims_hnd_kv_cache(
        self,
        kv_cache,
        meta: PrefillMetadata,
        layer: RadixAttention,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if not isinstance(kv_cache, tuple) or len(kv_cache) != 2:
            return None
        k_cache, v_cache = kv_cache
        if k_cache is None or v_cache is None:
            return None

        is_hnd_pool = is_hnd_paged_kv_pool(
            k_cache,
            v_cache,
            layer.tp_k_head_num,
            self.page_size,
            layer.head_dim,
        )
        if meta.prims_pool_is_hnd:
            return (k_cache, v_cache) if is_hnd_pool else None

        # Planned with sequential gathered page IDs (0..total_pages-1); never index a physical HND pool directly.
        if is_hnd_pool:
            return None
        if (
            meta.prims_page_tok_start is None
            or meta.prims_page_valid_len is None
            or meta.prims_kv_indices is None
            or meta.prims_total_pages <= 0
        ):
            return None

        if k_cache.ndim == 4:
            if (
                self.page_size == 1
                and k_cache.shape[1] == 1
                and tuple(k_cache.shape[2:]) == (layer.tp_k_head_num, layer.head_dim)
                and v_cache.shape == k_cache.shape
            ):
                k_cache = k_cache.squeeze(1)
                v_cache = v_cache.squeeze(1)
            else:
                return None

        total_pages = meta.prims_total_pages
        num_kv_heads = layer.tp_k_head_num
        head_dim = layer.head_dim
        req_shape = (total_pages, num_kv_heads, self.page_size, head_dim)
        if (
            self._prims_gather_k_buf is None
            or self._prims_gather_k_buf.shape[0] < total_pages
            or self._prims_gather_k_buf.shape[1:] != req_shape[1:]
            or self._prims_gather_k_buf.device != k_cache.device
        ):
            self._prims_gather_k_buf = torch.empty(
                req_shape, dtype=torch.float8_e4m3fn, device=k_cache.device
            )
            self._prims_gather_v_buf = torch.empty(
                req_shape, dtype=torch.float8_e4m3fn, device=v_cache.device
            )

        if not gather_nhd_kv_to_hnd_pages(
            k_cache,
            v_cache,
            meta.prims_kv_indices,
            meta.prims_page_tok_start,
            meta.prims_page_valid_len,
            total_pages,
            self.page_size,
            self._prims_gather_k_buf,
            self._prims_gather_v_buf,
        ):
            return None
        return (
            self._prims_gather_k_buf[:total_pages],
            self._prims_gather_v_buf[:total_pages],
        )

    def _run_sm120_prims_extend(
        self,
        *,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        kv_cache,
        prefill_wrapper_paged: BatchPrefillWithPagedKVCacheWrapper,
        paged_window_left: int,
        logits_soft_cap: float,
        save_kv_cache: bool,
        prims_route,
    ) -> Optional[torch.Tensor]:
        prims_ragged, prims_paged, q_scale, k_scale, v_scale = prims_route
        meta = self.forward_metadata
        q_view = q.view(-1, layer.tp_q_head_num, layer.head_dim)

        if not meta.use_ragged:
            if k is not None and save_kv_cache:
                assert v is not None
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_layer(
                        forward_batch,
                        layer,
                        window_locs=window_write_locs(
                            self.runner_ids, meta.swa_out_cache_loc
                        ),
                    ),
                    k,
                    v,
                    *self._kv_write_scales(layer),
                )
            hnd_kv = self._get_prims_hnd_kv_cache(kv_cache, meta, layer)
            if hnd_kv is None:
                return None
            q_fp8, resolved_q_scale = quantize_fp8_e4m3_for_prims(q_view, q_scale)
            return prims_paged.run(
                q_fp8,
                hnd_kv,
                q_scale=resolved_q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
            )

        k_view = k.view(-1, layer.tp_k_head_num, layer.head_dim)
        v_view = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        k_fp8, resolved_k_scale = quantize_fp8_e4m3_for_prims(k_view, k_scale)
        v_fp8, resolved_v_scale = quantize_fp8_e4m3_for_prims(v_view, v_scale)
        q_fp8, resolved_q_scale = quantize_fp8_e4m3_for_prims(q_view, q_scale)

        if meta.extend_no_prefix:
            o = prims_ragged.run(
                q_fp8,
                k_fp8,
                v_fp8,
                q_scale=resolved_q_scale,
                k_scale=resolved_k_scale,
                v_scale=resolved_v_scale,
            )
        else:
            o1, s1 = prims_ragged.run_return_lse(
                q_fp8,
                k_fp8,
                v_fp8,
                q_scale=resolved_q_scale,
                k_scale=resolved_k_scale,
                v_scale=resolved_v_scale,
            )
            hnd_kv = (
                self._get_prims_hnd_kv_cache(kv_cache, meta, layer)
                if prims_paged is not None
                else None
            )
            if hnd_kv is not None:
                o2, s2 = prims_paged.run_return_lse(
                    q_fp8,
                    hnd_kv,
                    q_scale=resolved_q_scale,
                    k_scale=resolved_k_scale,
                    v_scale=resolved_v_scale,
                )
            else:
                o2, s2 = prefill_wrapper_paged.forward_return_lse(
                    q_view,
                    kv_cache,
                    causal=False,
                    sm_scale=layer.scaling,
                    window_left=paged_window_left,
                    logits_soft_cap=logits_soft_cap,
                    k_scale=resolved_k_scale,
                    v_scale=resolved_v_scale,
                )
            o, _ = _safe_merge_state(o1, s1, o2, s2)

        if save_kv_cache:
            can_reuse_fp8_kv = (
                k.dtype != torch.float8_e4m3fn
                and not self.kv_cache_quant_method.needs_global_scale()
                and getattr(self.token_to_kv_pool, "dtype", None) == torch.float8_e4m3fn
                and getattr(self.token_to_kv_pool, "store_dtype", None)
                == torch.float8_e4m3fn
                and (layer.k_scale is None or layer.k_scale_float is not None)
                and (layer.v_scale is None or layer.v_scale_float is not None)
            )
            store_k, store_v = (k_fp8, v_fp8) if can_reuse_fp8_kv else (k, v)
            self.kv_layers.layer(layer.layer_id).store(
                layer,
                KVWriteLoc.for_layer(
                    forward_batch,
                    layer,
                    window_locs=window_write_locs(
                        self.runner_ids, meta.swa_out_cache_loc
                    ),
                ),
                store_k,
                store_v,
                *self._kv_write_scales(layer),
            )
        return o

    @debug_kernel_api
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
    ):
        decode_wrapper = self.forward_metadata.decode_wrappers[
            self._get_wrapper_idx(layer)
        ]

        if k is not None:
            assert v is not None
            if save_kv_cache:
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
                    *self._kv_write_scales(layer),
                )

        if self.decode_uses_dequant_workspace:
            kv_cache = (
                self.token_to_kv_pool.get_flashinfer_decode_dequant_workspace_kv_buffer(
                    layer,
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices,
                    (
                        forward_batch.seq_lens_cpu
                        if forward_batch.seq_lens_cpu is not None
                        else forward_batch.seq_lens
                    ),
                )
            )
        else:
            kv_cache = self.kv_layers.read(layer.layer_id).kv()

        # Call the wrapped function
        o = decode_wrapper.forward(
            q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
            kv_cache,
            sm_scale=layer.scaling,
            logits_soft_cap=layer.logit_cap,
            # Must use _float to avoid device-to-host copy that breaks cuda graph capture.
            k_scale=layer.k_scale_float,
            v_scale=layer.v_scale_float,
        )

        return o.view(-1, layer.tp_q_head_num * layer.head_dim)

    def _get_wrapper_idx(self, layer: RadixAttention):
        if self.num_wrappers == 1:
            return 0

        if self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:
            return layer.sliding_window_size == -1
        if self.dispatch_reason == WrapperDispatch.CROSS_ATTENTION:
            return layer.is_cross_attention

        raise ValueError(f"Unknown dispatch reason: {self.dispatch_reason}")


class FlashInferIndicesUpdaterDecode:
    def __init__(self, model_runner: ModelRunner, attn_backend: FlashInferAttnBackend):
        # Parse Constants
        # Plan with the max per-layer head count: FlashInfer bakes num_qo_heads
        # into the plan, and layers running more heads than planned are
        # silently corrupted. Over-planning is safe.
        self.num_qo_heads = (
            model_runner.model_config.get_max_num_attention_heads()
            // get_parallel().attn_tp_size
        )
        self.num_kv_heads = model_runner.model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        )
        self.head_dim = model_runner.model_config.head_dim
        self.data_type = attn_backend.flashinfer_kv_cache_dtype
        self.q_data_type = model_runner.dtype
        self.sliding_window_size = model_runner.sliding_window_size
        self.attn_backend = attn_backend

        # Buffers and wrappers
        self.kv_indptr = attn_backend.kv_indptr
        self.kv_last_page_len = attn_backend.kv_last_page_len
        self._swa_kv_pool = attn_backend._swa_kv_pool
        self._swa_space = attn_backend._swa_space

        # Dispatch the update function
        if self.attn_backend.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:
            self.update = self.update_sliding_window
        elif self.attn_backend.dispatch_reason == WrapperDispatch.CROSS_ATTENTION:
            self.update = self.update_cross_attention
        else:
            assert self.attn_backend.num_wrappers == 1
            self.update = self.update_single_wrapper

    def update(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
    ):
        # Keep the signature for type checking. It will be assigned during runtime.
        raise NotImplementedError()

    def update_single_wrapper(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
    ):
        self.call_begin_forward(
            decode_wrappers[0],
            seq_lens,
            seq_lens_sum,
            self.kv_indptr[0],
            None,
            spec_info,
            seq_lens_cpu,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
            plan=plan,
            req_pool_indices=req_pool_indices,
        )

    def update_sliding_window(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
    ):
        assert self.sliding_window_size is not None
        for wrapper_id in range(2):
            if wrapper_id == 0:
                # Sliding window attention
                paged_kernel_lens_tmp = torch.clamp(
                    seq_lens, max=self.sliding_window_size + 1
                )
                if seq_lens_cpu is not None:
                    seq_lens_cpu_tmp = torch.clamp(
                        seq_lens_cpu, max=self.sliding_window_size + 1
                    )
                    paged_kernel_lens_sum_tmp = seq_lens_cpu_tmp.sum().item()
                else:
                    paged_kernel_lens_sum_tmp = paged_kernel_lens_tmp.sum().item()
                kv_start_idx_tmp = seq_lens - paged_kernel_lens_tmp
            else:
                # Full attention
                paged_kernel_lens_tmp = seq_lens
                paged_kernel_lens_sum_tmp = seq_lens_sum
                seq_lens_cpu_tmp = seq_lens_cpu
                kv_start_idx_tmp = None

            use_sliding_window_kv_pool = (
                wrapper_id == 0 and self._swa_kv_pool is not None
            )

            self.call_begin_forward(
                decode_wrappers[wrapper_id],
                paged_kernel_lens_tmp,
                paged_kernel_lens_sum_tmp,
                self.kv_indptr[wrapper_id],
                kv_start_idx_tmp,
                spec_info,
                seq_lens_cpu=seq_lens_cpu_tmp,
                use_sliding_window_kv_pool=use_sliding_window_kv_pool,
                fixed_split_size=fixed_split_size,
                disable_split_kv=disable_split_kv,
                plan=plan,
                req_pool_indices=req_pool_indices,
                window_rail=(
                    wrapper_id == 0
                    and spec_info is not None
                    and spec_info.window_kv_indices is not None
                ),
            )

    def update_cross_attention(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper],
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
    ):
        # Cache encoder_lens on CPU to avoid GPU→CPU transfer per call
        encoder_lens_cpu = encoder_lens.cpu() if encoder_lens is not None else None
        for wrapper_id in range(2):
            if wrapper_id == 0:
                paged_kernel_lens = seq_lens
                kv_start_idx = encoder_lens
                kv_lens_cpu = seq_lens_cpu
            else:
                # Cross-attention: attend to encoder tokens only
                paged_kernel_lens = encoder_lens
                kv_start_idx = torch.zeros_like(encoder_lens)
                seq_lens_sum = encoder_lens.sum().item()
                kv_lens_cpu = encoder_lens_cpu

            self.call_begin_forward(
                decode_wrappers[wrapper_id],
                paged_kernel_lens,
                seq_lens_sum,
                self.kv_indptr[wrapper_id],
                kv_start_idx,
                spec_info,
                seq_lens_cpu=kv_lens_cpu,
                fixed_split_size=fixed_split_size,
                disable_split_kv=disable_split_kv,
                plan=plan,
                req_pool_indices=req_pool_indices,
            )

    def call_begin_forward(
        self,
        wrapper: BatchDecodeWithPagedKVCacheWrapper,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        kv_indptr: torch.Tensor,
        kv_start_idx: torch.Tensor,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
        use_sliding_window_kv_pool: bool = False,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: Optional[bool] = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
        window_rail: bool = False,
    ):
        # Unified SWA wrapper-0: gather from the swa canonical directly -- its
        # entries are already swa-side physical ids, so the in-place
        # full->swa translate below must not run on top of them.
        runner_ids = self.attn_backend.runner_ids
        use_swa_source = use_sliding_window_kv_pool and runner_ids.reads_are_translated
        read_kind = IdSpaceKind.SLIDING_WINDOW if use_swa_source else IdSpaceKind.FULL
        if window_rail:
            # A multi-step draft step's window layers read the step's
            # window-clipped rail, already in the window storage's ids.
            kv_indptr = spec_info.window_kv_indptr
            kv_indices = spec_info.window_kv_indices
            bs = kv_indptr.shape[0] - 1
        elif spec_info is None or getattr(spec_info, "kv_indptr", None) is None:
            bs = len(paged_kernel_lens)
            kv_indptr[1 : bs + 1] = torch.cumsum(paged_kernel_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]

            if wrapper.is_cuda_graph_enabled:
                # Directly write to the cuda graph input buffer
                kv_indices = wrapper._paged_kv_indices_buf
            else:
                kv_indices = torch.empty(
                    paged_kernel_lens_sum, dtype=torch.int32, device="cuda"
                )

            runner_ids.pack_read_stream(
                plan,
                req_pool_indices=req_pool_indices,
                seq_lens=paged_kernel_lens,
                indptr=kv_indptr,
                out=kv_indices,
                kv_start_idx=kv_start_idx,
                kind=read_kind,
            )
        else:
            kv_indptr, kv_indices = spec_info.kv_indptr, spec_info.kv_indices
            bs = kv_indptr.shape[0] - 1

        if use_sliding_window_kv_pool and not use_swa_source and not window_rail:
            assert self._swa_kv_pool is not None
            kv_last_index = kv_indptr[-1]
            kv_indices[:kv_last_index] = self._swa_space.ids(kv_indices[:kv_last_index])

        global global_override_indptr_cpu
        locally_override = False
        if (
            not window_rail
            and seq_lens_cpu is not None
            and global_override_indptr_cpu is None
        ):
            locally_override = True
            global_override_indptr_cpu = torch.empty_like(kv_indptr, device="cpu")
            global_override_indptr_cpu[0] = 0
            global_override_indptr_cpu[1 : bs + 1] = torch.cumsum(seq_lens_cpu, dim=0)

        # Check if this specific wrapper's begin_forward has been replaced with fast_decode_plan
        # by checking if it's a partial function with fast_decode_plan as the func
        wrapper_uses_fast_decode_plan = (
            hasattr(wrapper.begin_forward, "func")
            and wrapper.begin_forward.func == fast_decode_plan
        )

        if wrapper_uses_fast_decode_plan:
            # When begin_forward is replaced with fast_decode_plan, pass global_override_indptr_cpu
            wrapper.begin_forward(
                kv_indptr,
                kv_indices,
                self.kv_last_page_len[:bs],
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                1,
                data_type=self.data_type,
                q_data_type=self.q_data_type,
                non_blocking=True,
                fixed_split_size=fixed_split_size,
                disable_split_kv=(
                    disable_split_kv if disable_split_kv is not None else False
                ),
                global_override_indptr_cpu=(
                    global_override_window_indptr_cpu
                    if window_rail
                    else global_override_indptr_cpu
                ),
            )
        else:
            # When using original begin_forward, don't pass global_override_indptr_cpu
            wrapper.begin_forward(
                kv_indptr,
                kv_indices,
                self.kv_last_page_len[:bs],
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                1,
                data_type=self.data_type,
                q_data_type=self.q_data_type,
                non_blocking=True,
                fixed_split_size=fixed_split_size,
                disable_split_kv=(
                    disable_split_kv if disable_split_kv is not None else False
                ),
            )

        if locally_override:
            global_override_indptr_cpu = None


class FlashInferIndicesUpdaterPrefill:
    def __init__(
        self,
        model_runner: ModelRunner,
        attn_backend: FlashInferAttnBackend,
        *,
        ragged_wrappers: Optional[List[BatchPrefillWithRaggedKVCacheWrapper]] = None,
    ):
        # Parse Constants
        # Plan with the max per-layer head count: FlashInfer bakes num_qo_heads
        # into the plan, and layers running more heads than planned are
        # silently corrupted. Over-planning is safe.
        self.num_qo_heads = (
            model_runner.model_config.get_max_num_attention_heads()
            // get_parallel().attn_tp_size
        )
        self.num_kv_heads = model_runner.model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        )
        self.head_dim = model_runner.model_config.head_dim
        self.data_type = attn_backend.flashinfer_kv_cache_dtype
        self.q_data_type = model_runner.dtype
        self.sliding_window_size = model_runner.sliding_window_size
        self.attn_backend = attn_backend
        # Buffers and wrappers
        self.kv_indptr = attn_backend.kv_indptr
        self.kv_last_page_len = attn_backend.kv_last_page_len
        self.qo_indptr = attn_backend.qo_indptr
        self._swa_kv_pool = attn_backend._swa_kv_pool
        self._swa_space = attn_backend._swa_space
        self.prefill_wrappers_ragged = (
            attn_backend.prefill_wrappers_ragged
            if ragged_wrappers is None
            else ragged_wrappers
        )
        self.prefill_wrappers_ragged_prims = getattr(
            attn_backend, "prefill_wrappers_ragged_prims", None
        )
        self.prefill_wrappers_paged_prims = getattr(
            attn_backend, "prefill_wrappers_paged_prims", None
        )

        # Dispatch the update function
        if self.attn_backend.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:
            self.update = self.update_sliding_window
        elif self.attn_backend.dispatch_reason == WrapperDispatch.CROSS_ATTENTION:
            self.update = self.update_cross_attention
        else:
            assert self.attn_backend.num_wrappers == 1
            self.update = self.update_single_wrapper

    def update(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: Optional[torch.Tensor],
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
        extend_prefix_lens_cpu: Optional[List[int]] = None,
        custom_kv_indices: Optional[torch.Tensor] = None,
        prims_plan_state: Optional[dict] = None,
        *,
        plan: IterationIds,
    ):
        # Keep the signature for type checking. It will be assigned during runtime.
        raise NotImplementedError()

    def update_single_wrapper(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: Optional[torch.Tensor],
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
        extend_prefix_lens_cpu: Optional[List[int]] = None,
        custom_kv_indices: Optional[torch.Tensor] = None,
        prims_plan_state: Optional[dict] = None,
        *,
        plan: IterationIds,
    ):
        if use_ragged:
            assert prefix_lens is not None
            paged_kernel_lens = prefix_lens
            if extend_prefix_lens_cpu is not None:
                # Host-known prefix lens; avoids a per-step D2H sync.
                paged_kernel_lens_sum = sum(extend_prefix_lens_cpu)
            else:
                paged_kernel_lens_sum = paged_kernel_lens.sum().item()
        else:
            paged_kernel_lens = seq_lens
            paged_kernel_lens_sum = seq_lens_sum

        self.call_begin_forward(
            self.prefill_wrappers_ragged[0],
            prefill_wrappers[0],
            req_pool_indices,
            paged_kernel_lens,
            paged_kernel_lens_sum,
            seq_lens,
            prefix_lens,
            None,
            self.kv_indptr[0],
            self.qo_indptr[0],
            use_ragged,
            spec_info,
            fixed_split_size=fixed_split_size,
            multi_item_params=multi_item_params,
            seq_lens_cpu=seq_lens_cpu,
            custom_kv_indices=custom_kv_indices,
            wrapper_id=0,
            prims_plan_state=prims_plan_state,
            plan=plan,
        )

    def update_sliding_window(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: Optional[torch.Tensor],
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
        extend_prefix_lens_cpu: Optional[List[int]] = None,
        custom_kv_indices: Optional[torch.Tensor] = None,
        prims_plan_state: Optional[dict] = None,
        *,
        plan: IterationIds,
    ):
        if custom_kv_indices is not None:
            raise RuntimeError(
                "NVFP4 custom KV indices are only supported by the single-wrapper FlashInfer path."
            )
        if (
            prefix_lens is None
            and spec_info is not None
            and spec_info.spec_input_type == SpecInputType.EAGLE_DRAFT_EXTEND
        ):
            prefix_lens = seq_lens - spec_info.num_tokens_per_req
            prefix_is_full_seq = False
        elif prefix_lens is None:
            num_accept_tokens = getattr(spec_info, "num_accept_tokens", None)
            # Spec verify keeps its query block outside seq_lens, so an unset
            # prefix means the whole sequence is already-cached prefix.
            prefix_is_full_seq = num_accept_tokens is None
            prefix_lens = (
                seq_lens
                if prefix_is_full_seq
                else seq_lens
                - num_accept_tokens[: seq_lens.shape[0]].to(
                    device=seq_lens.device, dtype=seq_lens.dtype
                )
            )
        else:
            prefix_is_full_seq = False
        sliding_window_size = self.sliding_window_size
        assert sliding_window_size is not None
        # One window read for the window wrapper, whatever the mode: extend,
        # target verify or draft extend, planned eagerly or for a graph replay.
        # K for a ragged extend's tokens is written after the paged pass, so
        # that pass reads the prefix alone and masks it itself.
        window = window_read(
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            window=sliding_window_size,
            prefix_only=use_ragged,
        )
        for wrapper_id in range(2):
            swa_paged_custom_mask = None
            if wrapper_id == 0:
                paged_kernel_lens = window.lens
                kv_start_idx = window.start
                if use_ragged:
                    paged_kernel_lens_sum = paged_kernel_lens.sum().item()
                    swa_paged_custom_mask = self._build_swa_prefix_custom_mask(
                        prefix_lens, seq_lens, kv_start_idx
                    )
                else:
                    if prefix_is_full_seq and seq_lens_cpu is not None:
                        # prefix_lens is seq_lens, so the trim is min(seq_lens, window);
                        # summing the host mirror avoids draining the stream.
                        paged_kernel_lens_sum = int(
                            torch.clamp(seq_lens_cpu, max=sliding_window_size).sum()
                        )
                    else:
                        paged_kernel_lens_sum = paged_kernel_lens.sum().item()
            elif use_ragged:
                # Extend K/V lands after the paged pass: plan over the prefix only.
                paged_kernel_lens = prefix_lens
                if extend_prefix_lens_cpu is not None:
                    paged_kernel_lens_sum = sum(extend_prefix_lens_cpu)
                else:
                    paged_kernel_lens_sum = prefix_lens.sum().item()
                kv_start_idx = None
            else:
                # full attention
                paged_kernel_lens = seq_lens
                paged_kernel_lens_sum = seq_lens_sum
                kv_start_idx = seq_lens - paged_kernel_lens
            use_sliding_window_kv_pool = (
                wrapper_id == 0 and self._swa_kv_pool is not None
            )

            self.call_begin_forward(
                self.prefill_wrappers_ragged[wrapper_id],
                prefill_wrappers[wrapper_id],
                req_pool_indices,
                paged_kernel_lens,
                paged_kernel_lens_sum,
                seq_lens,
                prefix_lens,
                kv_start_idx,
                self.kv_indptr[wrapper_id],
                self.qo_indptr[wrapper_id],
                use_ragged,
                spec_info,
                use_sliding_window_kv_pool=use_sliding_window_kv_pool,
                fixed_split_size=fixed_split_size,
                multi_item_params=multi_item_params,
                cross_attention_custom_mask=swa_paged_custom_mask,
                window=window if wrapper_id == 0 else None,
                wrapper_id=wrapper_id,
                prims_plan_state=prims_plan_state if wrapper_id == 1 else None,
                plan=plan,
            )

    def _build_swa_prefix_custom_mask(
        self,
        prefix_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_start_idx: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Custom SWA mask for the paged wrapper in the ragged merge_state EXTEND path.

        Paged KV covers absolute positions [kv_start_idx[i], prefix_lens[i]).
        Returns None when every key is in-window for every extend query.
        """
        window = self.sliding_window_size
        if window is None or window < 0:
            return None

        prefix_lens_cpu = prefix_lens.detach().cpu().tolist()
        extend_lens_cpu = (seq_lens - prefix_lens).detach().cpu().tolist()
        kv_start_cpu = kv_start_idx.detach().cpu().tolist()
        if all(p == 0 for p in prefix_lens_cpu):
            return None

        device = prefix_lens.device
        mask_parts: List[torch.Tensor] = []
        need_mask = False
        for prefix_len, extend_len, kv_start in zip(
            prefix_lens_cpu, extend_lens_cpu, kv_start_cpu
        ):
            paged_len = int(prefix_len - kv_start)  # = min(prefix_len, window)
            if paged_len == 0 or extend_len == 0:
                continue
            q_abs = torch.arange(extend_len, device=device).view(-1, 1) + prefix_len
            k_abs = torch.arange(paged_len, device=device).view(1, -1) + kv_start
            block = (k_abs >= (q_abs - window)).to(torch.uint8)
            if not bool(block.all()):
                need_mask = True
            mask_parts.append(block.view(-1))

        if not need_mask or not mask_parts:
            return None
        return torch.cat(mask_parts)

    def update_cross_attention(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: int,
        prefix_lens: Optional[torch.Tensor],
        prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper],
        use_ragged: bool,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
        extend_prefix_lens_cpu: Optional[List[int]] = None,
        custom_kv_indices: Optional[torch.Tensor] = None,
        prims_plan_state: Optional[dict] = None,
        *,
        plan: IterationIds,
    ):
        if custom_kv_indices is not None:
            raise RuntimeError(
                "NVFP4 custom KV indices are not supported for cross-attention."
            )
        for wrapper_id in range(2):
            if wrapper_id == 0:
                # normal attention
                paged_kernel_lens = seq_lens
                kv_start_idx = encoder_lens
                paged_kernel_lens_sum = seq_lens_sum
            else:
                # cross attention
                paged_kernel_lens = encoder_lens
                kv_start_idx = torch.zeros_like(encoder_lens)
                paged_kernel_lens_sum = paged_kernel_lens.sum().item()

            self.call_begin_forward(
                self.prefill_wrappers_ragged[wrapper_id],
                prefill_wrappers[wrapper_id],
                req_pool_indices,
                paged_kernel_lens,
                paged_kernel_lens_sum,
                seq_lens,
                prefix_lens,
                kv_start_idx,
                self.kv_indptr[wrapper_id],
                self.qo_indptr[wrapper_id],
                use_ragged,
                spec_info,
                fixed_split_size=fixed_split_size,
                multi_item_params=multi_item_params,
                cross_attention_custom_mask=(
                    cross_attention_custom_mask if wrapper_id == 1 else None
                ),
                plan=plan,
            )

    def call_begin_forward(
        self,
        wrapper_ragged: BatchPrefillWithRaggedKVCacheWrapper,
        wrapper_paged: BatchPrefillWithPagedKVCacheWrapper,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        seq_lens: torch.Tensor,
        prefix_lens: Optional[torch.Tensor],
        kv_start_idx: torch.Tensor,
        kv_indptr: torch.Tensor,
        qo_indptr: torch.Tensor,
        use_ragged: bool,
        spec_info: Optional[SpecInput],
        use_sliding_window_kv_pool: bool = False,
        fixed_split_size: Optional[int] = None,
        multi_item_params: Optional[MultiItemScoringParams] = None,
        cross_attention_custom_mask: Optional[torch.Tensor] = None,
        seq_lens_cpu: Optional[torch.Tensor] = None,
        custom_kv_indices: Optional[torch.Tensor] = None,
        window: Optional[WindowRead] = None,
        wrapper_id: int = 0,
        prims_plan_state: Optional[dict] = None,
        *,
        plan: IterationIds,
    ):
        bs = len(seq_lens)
        # Unified SWA wrapper-0: gather from the swa canonical directly -- its
        # entries are already swa-side physical ids, so the in-place
        # full->swa translate below must not run on top of them.
        runner_ids = self.attn_backend.runner_ids
        use_swa_source = use_sliding_window_kv_pool and runner_ids.reads_are_translated
        read_kind = IdSpaceKind.SLIDING_WINDOW if use_swa_source else IdSpaceKind.FULL
        if spec_info is None:
            assert prefix_lens is not None
            assert len(seq_lens) == len(req_pool_indices)
            # Normal extend
            # custom_kv_indices uses exact dq_paged_kernel_lens so FlashInfer causal
            # offsets are based on real token counts, not page-aligned padding.
            if (
                custom_kv_indices is not None
                and self.attn_backend.dq_paged_kernel_lens is not None
            ):
                kv_indptr[1 : bs + 1] = torch.cumsum(
                    self.attn_backend.dq_paged_kernel_lens, dim=0
                )
            else:
                kv_indptr[1 : bs + 1] = torch.cumsum(paged_kernel_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]

            if custom_kv_indices is not None:
                kv_indices = custom_kv_indices
            else:
                kv_indices = torch.empty(
                    paged_kernel_lens_sum + 256,
                    dtype=torch.int32,
                    device=req_pool_indices.device,
                )
                runner_ids.pack_read_stream(
                    plan,
                    req_pool_indices=req_pool_indices,
                    seq_lens=paged_kernel_lens,
                    indptr=kv_indptr,
                    out=kv_indices,
                    kv_start_idx=kv_start_idx,
                    kind=read_kind,
                )
            qo_indptr[1 : bs + 1] = torch.cumsum(seq_lens - prefix_lens, dim=0)
            qo_indptr = qo_indptr[: bs + 1]

            custom_mask = cross_attention_custom_mask
        else:
            assert isinstance(spec_info, SpecInput)
            # Every mode reads from its window read's first token on; a mask
            # it returns carries the window.
            kv_indices, kv_indptr, qo_indptr, custom_mask = (
                spec_info.generate_attn_arg_prefill(
                    req_pool_indices=req_pool_indices,
                    paged_kernel_lens=paged_kernel_lens,
                    paged_kernel_lens_sum=paged_kernel_lens_sum,
                    runner_ids=runner_ids,
                    plan=plan,
                    kind=read_kind,
                    window=window,
                )
            )

        # extend part
        if use_ragged:
            wrapper_ragged.begin_forward(
                qo_indptr,
                qo_indptr,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                q_data_type=self.q_data_type,
                # window.window_left is the paged pass's: -1 on this prefix read,
                # which its custom mask keeps to the window.
                window_left=window.window if window is not None else -1,
            )

        if use_sliding_window_kv_pool and not use_swa_source:
            assert self._swa_kv_pool is not None
            kv_last_index = kv_indptr[-1]
            kv_indices[:kv_last_index] = self._swa_space.ids(kv_indices[:kv_last_index])

        # cached part
        # Conditionally set multi-item parameters
        multi_item_enabled = (
            multi_item_params is not None and multi_item_params.is_enabled()
        )
        if multi_item_enabled:
            # Multi-item scoring is active - use specialized parameters and disable generic custom_mask
            use_custom_mask = None
            prefix_len_ptr = multi_item_params.prefix_len_ptr
            token_pos_in_items_ptr = multi_item_params.token_pos_in_items_ptr
            token_pos_in_items_len = multi_item_params.token_pos_in_items_len
            max_item_len_ptr = multi_item_params.max_item_len_ptr
        else:
            # No multi-item scoring - use standard parameters
            use_custom_mask = custom_mask
            prefix_len_ptr = None
            token_pos_in_items_ptr = None
            token_pos_in_items_len = 0
            max_item_len_ptr = None

        # A cuda-graph wrapper built with custom_mask_buf always runs MaskMode.CUSTOM,
        # but plan(custom_mask=None) skips refilling that buffer, so the kernel would
        # silently read stale capture-time mask bits.
        if (
            spec_info is not None
            and use_custom_mask is None
            and wrapper_paged.is_cuda_graph_enabled
            and wrapper_paged._custom_mask_buf is not None
        ):
            raise RuntimeError(
                f"{spec_info.spec_input_type} verify planned without a custom mask on "
                "a cuda-graph wrapper captured with one; capture and replay must agree "
                "on custom_mask."
            )

        # fast_prefill_plan (installed at capture) is sync-free: it needs the
        # host-known qo/kv layout from the caller. Assert rather than silently
        # fall back to plan()'s blocking D2H on the replay hot-path.
        paged_plan_kwargs = {}
        num_tokens_per_req = (
            spec_info.num_tokens_per_req if spec_info is not None else None
        )
        uses_fast_prefill = (
            hasattr(wrapper_paged.begin_forward, "func")
            and wrapper_paged.begin_forward.func is fast_prefill_plan
        )
        if uses_fast_prefill:
            assert seq_lens_cpu is not None, (
                "fast_prefill_plan replay requires host-known seq_lens_cpu (got None)"
            )
            assert num_tokens_per_req is not None and num_tokens_per_req > 0, (
                f"fast_prefill_plan replay requires num_tokens_per_req > 0 (got {num_tokens_per_req})"
            )
            seq_lens_cpu_i32 = seq_lens_cpu.to(torch.int32)
            eagle_verify = spec_info.spec_input_type == SpecInputType.EAGLE_VERIFY
            assert use_custom_mask is None or eagle_verify
            if eagle_verify:
                # EAGLE carries the committed prefix length; its generated KV
                # layout includes the complete candidate window after it.
                seq_lens_cpu_i32 = seq_lens_cpu_i32 + num_tokens_per_req
            qo_indptr_host = torch.arange(
                0,
                (bs + 1) * num_tokens_per_req,
                step=num_tokens_per_req,
                dtype=torch.int32,
                device="cpu",
            )
            kv_indptr_host = torch.zeros(bs + 1, dtype=torch.int32, device="cpu")
            kv_indptr_host[1:] = torch.cumsum(seq_lens_cpu_i32, dim=0)
            paged_plan_kwargs = dict(
                qo_indptr_host=qo_indptr_host,
                kv_indptr_host=kv_indptr_host,
                kv_lens_host=seq_lens_cpu_i32,
                max_q_len=num_tokens_per_req,
                max_kv_len=int(seq_lens_cpu_i32.max()),
            )
            if eagle_verify:
                paged_plan_kwargs["uniform_verify_width"] = num_tokens_per_req

        # The kernel masks the window itself unless a mask carries it: the
        # window selects the module with the per-element window mask compiled
        # in.
        if (
            window is not None
            and use_custom_mask is None
            and not multi_item_enabled
            and window.window_left >= 0
        ):
            paged_plan_kwargs["window_left"] = window.window_left

        # A captured kernel keeps the tile size FlashInfer picked from this hint,
        # so every replay must pass the same hint, including fast_prefill_plan.
        uniform_q_len = _verify_plan_uniform_q_len(spec_info)
        if uniform_q_len is not None:
            paged_plan_kwargs["uniform_q_len"] = uniform_q_len

        wrapper_paged.begin_forward(
            qo_indptr,
            kv_indptr,
            kv_indices,
            self.kv_last_page_len[:bs],
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            1,
            q_data_type=self.q_data_type,
            kv_data_type=self.data_type,
            custom_mask=use_custom_mask,
            non_blocking=True,
            fixed_split_size=fixed_split_size,
            prefix_len_ptr=prefix_len_ptr,
            token_pos_in_items_ptr=token_pos_in_items_ptr,
            token_pos_in_items_len=token_pos_in_items_len,
            max_item_len_ptr=max_item_len_ptr,
            **paged_plan_kwargs,
        )

        if prims_plan_state is not None:
            self._maybe_plan_sm120_prims(
                wrapper_id=wrapper_id,
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                paged_kernel_lens_sum=paged_kernel_lens_sum,
                kv_start_idx=kv_start_idx,
                use_ragged=use_ragged,
                spec_info=spec_info,
                use_sliding_window_kv_pool=use_sliding_window_kv_pool,
                multi_item_enabled=multi_item_enabled,
                use_custom_mask=use_custom_mask,
                window=window,
                prims_plan_state=prims_plan_state,
            )

    def _maybe_plan_sm120_prims(
        self,
        *,
        wrapper_id: int,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        paged_kernel_lens_sum: int,
        kv_start_idx: Optional[torch.Tensor],
        use_ragged: bool,
        spec_info: Optional[SpecInput],
        use_sliding_window_kv_pool: bool,
        multi_item_enabled: bool,
        use_custom_mask: Optional[torch.Tensor],
        window: Optional[WindowRead],
        prims_plan_state: dict,
    ) -> None:
        if (
            spec_info is not None
            or use_sliding_window_kv_pool
            or window is not None
            or use_custom_mask is not None
            or multi_item_enabled
        ):
            return

        bs = int(qo_indptr.numel()) - 1
        if bs <= 0:
            return
        qo_indptr_cpu = qo_indptr.detach().cpu().tolist()
        if qo_indptr_cpu[-1] <= 0:
            return

        num_wrappers = self.attn_backend.num_wrappers
        wrapper_ragged_prims = (
            self.prefill_wrappers_ragged_prims[wrapper_id]
            if self.prefill_wrappers_ragged_prims is not None
            and wrapper_id < len(self.prefill_wrappers_ragged_prims)
            else None
        )
        wrapper_paged_prims = (
            self.prefill_wrappers_paged_prims[wrapper_id]
            if self.prefill_wrappers_paged_prims is not None
            and wrapper_id < len(self.prefill_wrappers_paged_prims)
            else None
        )
        planned_sm_scale = self.attn_backend._sm120_prims_planned_sm_scale

        if use_ragged and wrapper_ragged_prims is not None:
            try:
                wrapper_ragged_prims.plan(
                    qo_indptr,
                    qo_indptr,
                    self.num_qo_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    causal=True,
                    pos_encoding_mode="NONE",
                    window_left=-1,
                    logits_soft_cap=0.0,
                    sm_scale=planned_sm_scale,
                    q_data_type=torch.float8_e4m3fn,
                    kv_data_type=torch.float8_e4m3fn,
                    o_data_type=self.q_data_type,
                    non_blocking=True,
                )
                ragged_list = prims_plan_state.setdefault(
                    "ragged_wrappers", [None] * num_wrappers
                )
                ragged_list[wrapper_id] = wrapper_ragged_prims
            except (RuntimeError, ValueError, NotImplementedError):
                return

        if (
            wrapper_paged_prims is None
            or paged_kernel_lens_sum <= 0
            or (kv_start_idx is not None and bool(torch.any(kv_start_idx != 0)))
        ):
            return

        kv_indptr_cpu = kv_indptr.detach().cpu().tolist()
        q_lens_cpu = [qo_indptr_cpu[i + 1] - qo_indptr_cpu[i] for i in range(bs)]
        paged_lens_cpu = [kv_indptr_cpu[i + 1] - kv_indptr_cpu[i] for i in range(bs)]
        if not use_ragged and any(
            ql > kl for ql, kl in zip(q_lens_cpu, paged_lens_cpu)
        ):
            return

        page_size = self.attn_backend.page_size
        page_counts = [(kl + page_size - 1) // page_size for kl in paged_lens_cpu]
        total_pages = sum(page_counts)
        if total_pages <= 0:
            return

        page_indptr_cpu = [0]
        tok_starts: List[int] = []
        valid_lens: List[int] = []
        last_page_lens_cpu: List[int] = []
        for req_idx, (kl, n_pages) in enumerate(zip(paged_lens_cpu, page_counts)):
            page_indptr_cpu.append(page_indptr_cpu[-1] + n_pages)
            last_page_lens_cpu.append(((kl - 1) % page_size + 1) if kl > 0 else 0)
            base_tok = kv_indptr_cpu[req_idx]
            for p in range(n_pages):
                tok_starts.append(base_tok + p * page_size)
                valid_lens.append(min(page_size, kl - p * page_size))

        device = kv_indices.device
        page_indptr = torch.tensor(page_indptr_cpu, dtype=torch.int32, device=device)
        last_page_lens = torch.tensor(
            last_page_lens_cpu, dtype=torch.int32, device=device
        )
        pool_is_hnd = self.attn_backend._resolve_prims_pool_is_hnd()
        if pool_is_hnd:
            max_req_idx = max(ts + vl for ts, vl in zip(tok_starts, valid_lens))
            if max_req_idx > int(kv_indices.numel()):
                return
            tok_starts_t = torch.tensor(tok_starts, dtype=torch.int64, device=device)
            valid_lens_t = torch.tensor(valid_lens, dtype=torch.int64, device=device)
            start_slots = kv_indices[tok_starts_t].to(torch.int64)
            offsets = torch.arange(page_size, dtype=torch.int64, device=device)
            valid_mask = offsets.unsqueeze(0) < valid_lens_t.unsqueeze(1)
            gather_idx = tok_starts_t.unsqueeze(1) + offsets.unsqueeze(0)
            safe_idx = torch.where(valid_mask, gather_idx, 0)
            actual_slots = kv_indices[safe_idx].to(torch.int64)
            expected_slots = start_slots.unsqueeze(1) + offsets.unsqueeze(0)
            hnd_ok = bool(
                (
                    torch.all((start_slots >= 0) & ((start_slots % page_size) == 0))
                    & torch.all((actual_slots == expected_slots) | ~valid_mask)
                ).item()
            )
            if not hnd_ok:
                return
            page_indices = (start_slots // page_size).to(torch.int32)
        else:
            page_indices = torch.arange(total_pages, dtype=torch.int32, device=device)

        try:
            wrapper_paged_prims.plan(
                qo_indptr,
                page_indptr,
                page_indices,
                last_page_lens,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                page_size,
                causal=not use_ragged,
                pos_encoding_mode="NONE",
                window_left=-1,
                logits_soft_cap=0.0,
                sm_scale=planned_sm_scale,
                q_data_type=torch.float8_e4m3fn,
                kv_data_type=torch.float8_e4m3fn,
                o_data_type=self.q_data_type,
                non_blocking=True,
            )
        except (RuntimeError, ValueError, NotImplementedError):
            return

        paged_list = prims_plan_state.setdefault(
            "paged_wrappers", [None] * num_wrappers
        )
        paged_list[wrapper_id] = wrapper_paged_prims
        prims_plan_state["pool_is_hnd"] = pool_is_hnd
        if not pool_is_hnd:
            prims_plan_state["page_tok_start"] = torch.tensor(
                tok_starts, dtype=torch.int32, device=device
            )
            prims_plan_state["page_valid_len"] = torch.tensor(
                valid_lens, dtype=torch.int32, device=device
            )
            prims_plan_state["kv_indices"] = kv_indices
            prims_plan_state["total_pages"] = total_pages


def _build_draft_indptr_host(
    seq_lens_cpu: torch.Tensor, topk: int, num_steps: int
) -> torch.Tensor:
    """Mirror the draft kernel's prefix sums from resolved host lengths.

    At draft entry, positions repeat each committed sequence length ``topk``
    times. Step i adds i+1 tokens per branch. Only live entries match the
    device prefix sums: graph padding fills CPU lengths with 1 while device
    positions stay 0, so padded entries differ.
    """
    assert seq_lens_cpu.device.type == "cpu" and seq_lens_cpu.ndim == 1
    offsets = [0]
    for length in seq_lens_cpu.tolist():
        for _ in range(topk):
            offsets.append(offsets[-1] + length)
    return torch.tensor(
        [
            [offset + branch * (step + 1) for branch, offset in enumerate(offsets)]
            for step in range(num_steps)
        ],
        dtype=torch.int32,
        device="cpu",
    )


def _build_draft_window_indptr_host(
    seq_lens_cpu: torch.Tensor, topk: int, num_steps: int, window: int
) -> torch.Tensor:
    """Mirror the draft window rail's prefix sums from resolved host lengths:
    step i of a branch reads ``min(length + i + 1, window)`` tokens. Live
    entries only, as `_build_draft_indptr_host`."""
    assert seq_lens_cpu.device.type == "cpu" and seq_lens_cpu.ndim == 1
    branch_lens = seq_lens_cpu.repeat_interleave(topk)
    rows = []
    for step in range(num_steps):
        lens = torch.clamp(branch_lens + step + 1, max=window)
        rows.append(torch.nn.functional.pad(torch.cumsum(lens, dim=0), (1, 0)))
    return torch.stack(rows).to(torch.int32)


class FlashInferMultiStepDraftBackend:
    """
    Wrap multiple flashinfer attention backends as one for multiple consecutive
    draft decoding steps.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.generate_draft_decode_kv_indices = generate_draft_decode_kv_indices
        self.page_size = model_runner.page_size

        max_bs = get_cuda_graph_max_batch_size(
            model_runner.req_to_token_pool.size * self.topk
        )
        self.kv_indptr = torch.zeros(
            (
                self.speculative_num_steps,
                max_bs + 1,
            ),
            dtype=torch.int32,
            device=model_runner.device,
        )
        self.kv_last_page_len = torch.ones(
            (max_bs,), dtype=torch.int32, device=model_runner.device
        )
        # Window layers read a window-clipped rail of their own per step, in
        # the ids of the storage they live in: the shared draft indices are
        # FULL ids, and the draft's chain is not part of the committed prefix
        # yet. They attend window + 1 tokens, as the decode window wrapper
        # clamps them.
        self.window_rail = model_runner.sliding_window_size is not None
        self.window_tokens = (
            model_runner.sliding_window_size + 1 if self.window_rail else 0
        )
        self.window_kv_indptr = (
            torch.zeros(
                (self.speculative_num_steps, max_bs + 1),
                dtype=torch.int32,
                device=model_runner.device,
            )
            if self.window_rail
            else None
        )
        self.cuda_graph_window_kv_indices = None
        self.attn_backends: List[FlashInferAttnBackend] = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                FlashInferAttnBackend(
                    model_runner,
                    skip_prefill=True,
                    kv_indptr_buf=self.kv_indptr[i],
                    kv_last_page_len_buf=self.kv_last_page_len,
                    window_kv_indptr_buf=(
                        self.window_kv_indptr[i] if self.window_rail else None
                    ),
                )
            )

        # Cached variables for generate_draft_decode_kv_indices
        self.max_kv_len = self.attn_backends[0].max_kv_len
        self.draft_window_size, self.draft_sink_size = resolve_draft_decode_window(
            model_runner
        )
        self.runner_ids = model_runner.runner_ids

    def _step_writes(self, forward_batch, step: int):
        return draft_step_writes(
            forward_batch,
            step,
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            enabled=self.attn_backends[step].use_sliding_window_kv_pool,
        )

    def common_template(
        self,
        forward_batch: ForwardBatch,
        kv_indices_buffer: torch.Tensor,
        call_fn: Callable,
        window_kv_indices_buffer: Optional[torch.Tensor] = None,
    ):
        num_seqs = forward_batch.batch_size
        bs = self.topk * num_seqs
        seq_lens_sum = forward_batch.seq_lens_sum

        required_kv_indices_len = draft_kv_indices_used_len(
            seq_lens_sum, self.topk, bs, self.speculative_num_steps
        )
        assert_buffer_fits(
            required_kv_indices_len,
            kv_indices_buffer.shape[1],
            "EAGLE draft kv_indices row (size max_bs * topk * req_to_token_row_width)",
            bs=bs,
            seq_lens_sum=seq_lens_sum,
        )

        # Blocks from the length sum (upper bound on the longest live row),
        # capped by the draft window, not from the table width.
        num_token_blocks = spec_kv_index_token_blocks(
            table_width=self.max_kv_len,
            kv_lens_sum=seq_lens_sum,
            batch_size=num_seqs,
            base_programs=self.speculative_num_steps * num_seqs * self.topk,
            length_cap=(
                self.draft_window_size + self.draft_sink_size
                if self.draft_window_size > 0
                else None
            ),
        )
        src = self.runner_ids.read_source(
            forward_batch.iteration_ids,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=num_seqs,
        )
        host_lengths = forward_batch.seq_lens_cpu
        use_host_indptr = (
            envs.SGLANG_OPT_FLASHINFER_DRAFT_HOST_INDPTR.get()
            and self.draft_window_size == 0
            and host_lengths is not None
            and host_lengths.device.type == "cpu"
            and host_lengths.numel() == num_seqs
        )
        # The existing token-block kernel copies every index, but distributes
        # long contexts across CTAs instead of serially walking them in 3 CTAs.
        num_blocks = (
            min(32, max(1, (max(host_lengths.tolist(), default=0) + 511) // 512))
            if use_host_indptr
            else 1
        )
        # One launch, the larger of the two tilings: the host-plan path never
        # drops below its 512-token blocks.
        num_token_blocks = max(num_token_blocks, num_blocks)
        self.generate_draft_decode_kv_indices[
            (self.speculative_num_steps * num_token_blocks, num_seqs, self.topk)
        ](
            src.row_ids,
            src.ids,
            forward_batch.seq_lens,
            kv_indices_buffer,
            self.kv_indptr,
            forward_batch.positions,
            src.row_stride,
            kv_indices_buffer.shape[1],
            self.kv_indptr.shape[1],
            next_power_of_2(num_seqs),
            next_power_of_2(self.speculative_num_steps),
            next_power_of_2(bs),
            self.page_size,
            self.draft_window_size,
            self.draft_sink_size,
            ENTRY_PAGE_SIZE=src.entry_page_size,
            v2p=src.v2p,
            TRANSLATE=src.v2p is not None,
            # A single token block without the host plan is the historical
            # launch; NUM_STEPS=0 keeps its 128-wide program instead of the
            # token-block specialization.
            NUM_STEPS=(
                self.speculative_num_steps
                if num_token_blocks > 1 or use_host_indptr
                else 0
            ),
        )

        if self.window_rail:
            fill_draft_window_rail(
                self.runner_ids,
                forward_batch,
                window_kv_indices_buffer,
                self.window_kv_indptr,
                topk=self.topk,
                num_steps=self.speculative_num_steps,
                page_size=self.page_size,
                window=self.window_tokens,
            )

        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        # resolve_seq_lens_cpu already supplies the committed lengths after
        # acceptance/rollback. Do not drain the GPU queue to read them again.
        indptr_cpu_whole = (
            _build_draft_indptr_host(
                host_lengths, self.topk, self.speculative_num_steps
            )
            if use_host_indptr
            else self.kv_indptr[:, : bs + 1].cpu()
        )
        window_indptr_cpu_whole = None
        if self.window_rail:
            window_indptr_cpu_whole = (
                _build_draft_window_indptr_host(
                    host_lengths,
                    self.topk,
                    self.speculative_num_steps,
                    self.window_tokens,
                )
                if use_host_indptr
                else self.window_kv_indptr[:, : bs + 1].cpu()
            )
        global global_override_indptr_cpu, global_override_window_indptr_cpu
        previous_override = global_override_indptr_cpu
        previous_window_override = global_override_window_indptr_cpu
        try:
            for i in range(self.speculative_num_steps - 1):
                forward_batch.spec_info.kv_indptr = self.kv_indptr[i, : bs + 1]
                forward_batch.spec_info.kv_indices = kv_indices_buffer[i][
                    : draft_kv_indices_used_len(seq_lens_sum, self.topk, bs, i + 1)
                ]
                global_override_indptr_cpu = indptr_cpu_whole[i]
                if self.window_rail:
                    forward_batch.spec_info.window_kv_indptr = self.window_kv_indptr[
                        i, : bs + 1
                    ]
                    forward_batch.spec_info.window_kv_indices = (
                        window_kv_indices_buffer[i][: bs * self.window_tokens]
                    )
                    global_override_window_indptr_cpu = window_indptr_cpu_whole[i]
                call_fn(i, forward_batch)
        finally:
            global_override_indptr_cpu = previous_override
            global_override_window_indptr_cpu = previous_window_override

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        kv_indices_width = draft_kv_indices_buffer_width(
            forward_batch.batch_size, self.topk, self.max_kv_len
        )
        kv_indices = torch.empty(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int32,
            device="cuda",
        )
        window_kv_indices = None
        if self.window_rail:
            # zeros, not empty: a static pool translates the whole row.
            window_kv_indices = torch.zeros(
                (
                    self.speculative_num_steps,
                    forward_batch.batch_size * self.topk * self.window_tokens,
                ),
                dtype=torch.int32,
                device="cuda",
            )

        def call_fn(i, forward_batch):
            forward_batch.spec_info.kv_indptr = (
                forward_batch.spec_info.kv_indptr.clone()
            )
            forward_batch.spec_info.kv_indices = (
                forward_batch.spec_info.kv_indices.clone()
            )
            if self.window_rail:
                forward_batch.spec_info.window_kv_indptr = (
                    forward_batch.spec_info.window_kv_indptr.clone()
                )
                forward_batch.spec_info.window_kv_indices = (
                    forward_batch.spec_info.window_kv_indices.clone()
                )
            with self._step_writes(forward_batch, i):
                self.attn_backends[i].init_forward_metadata(forward_batch)

        self.common_template(
            forward_batch,
            kv_indices,
            call_fn,
            window_kv_indices_buffer=window_kv_indices,
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        # generate_draft_decode_kv_indices packs topk per-branch sequences per row,
        # so the row needs the topk factor -- same as the eager init_forward_metadata
        # (batch_size * topk * max_kv_len). Dropping it overflows the buffer.
        kv_indices_width = draft_kv_indices_buffer_width(
            max_bs, self.topk, self.max_kv_len
        )
        self.cuda_graph_kv_indices = torch.zeros(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int32,
            device="cuda",
        )
        if self.window_rail:
            self.cuda_graph_window_kv_indices = torch.zeros(
                (self.speculative_num_steps, max_bs * self.topk * self.window_tokens),
                dtype=torch.int32,
                device="cuda",
            )

        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(
                max_bs,
                max_num_tokens,
                kv_indices_buf=self.cuda_graph_kv_indices[i],
                window_kv_indices_buf=(
                    self.cuda_graph_window_kv_indices[i] if self.window_rail else None
                ),
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        bs = forward_batch.batch_size

        def call_fn(i, fb):
            inner_fb = build_inner_fb_view(fb, bs=bs, forward_mode=ForwardMode.DECODE)
            with self._step_writes(inner_fb, i):
                self.attn_backends[i].init_forward_metadata_out_graph(
                    inner_fb, in_capture=in_capture
                )

        self.common_template(
            forward_batch,
            self.cuda_graph_kv_indices,
            call_fn,
            window_kv_indices_buffer=self.cuda_graph_window_kv_indices,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)


def should_use_tensor_core(
    kv_cache_dtype: torch.dtype,
    num_attention_heads: int,
    num_kv_heads: int,
) -> bool:
    """
    Determine whether to use tensor cores for attention computation.

    Args:
        kv_cache_dtype: Data type of the KV cache
        num_attention_heads: Number of attention heads
        num_kv_heads: Number of key/value heads

    Returns:
        bool: Whether to use tensor cores
    """
    forced = envs.SGLANG_FLASHINFER_USE_TENSOR_CORE.get()
    if forced is not None:
        return forced

    # Try to use _grouped_size_compiled_for_decode_kernels if available
    # This is for flashinfer <=0.1.6. Otherwise, there is an accuracy bug
    try:
        from flashinfer.decode import _grouped_size_compiled_for_decode_kernels

        if not _grouped_size_compiled_for_decode_kernels(
            num_attention_heads,
            num_kv_heads,
        ):
            return True
        else:
            return False
    except (ImportError, AttributeError):
        pass

    # Calculate GQA group size
    gqa_group_size = num_attention_heads // num_kv_heads

    # For Flashinfer, a GQA group size of at least 4 is needed to efficiently
    # use Tensor Cores, as it fuses the head group with the token dimension in MMA.
    if kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return True
    elif kv_cache_dtype in (torch.float16, torch.half, torch.bfloat16):
        return gqa_group_size >= 4
    else:
        return False
