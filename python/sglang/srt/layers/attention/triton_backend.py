from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Tuple

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
from sglang.kernels.ops.attention.metadata_hip import (
    get_num_kv_splits_by_length_triton,
)
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.kernels.ops.speculative.cache_locs import generate_draft_decode_kv_indices
from sglang.srt.configs.attention_execution import (
    attention_dcp_size,
    resolve_triton_max_kv_splits,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_config import (
    AttentionArch,
    is_dspark_draft,
    is_kimi_k3,
    is_qwen3_5,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
)
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.dcp import (
    cp_lse_ag_out_rs_mha,
    create_triton_kv_indices_for_dcp_triton,
    get_dcp_lens,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    cuda_graph_fully_disabled,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule, get_spec
from sglang.srt.speculative.eagle_utils import draft_step_writes
from sglang.srt.speculative.spec_utils import (
    draft_kv_indices_buffer_width,
    draft_kv_indices_used_len,
    fill_draft_window_rail,
    resolve_draft_decode_window,
)
from sglang.srt.utils import (
    get_device_core_count,
    is_cuda,
    is_gfx95_supported,
    is_gfx115_supported,
    is_gfx942_supported,
    is_hip,
    is_xpu,
    next_power_of_2,
)

_is_cuda = is_cuda()
_is_hip = is_hip()
logger = logging.getLogger(__name__)
_is_gfx942 = is_gfx942_supported()
_is_xpu = is_xpu()

if _is_cuda:
    from sgl_kernel.utils import is_arch_support_pdl
if _is_hip:
    from sglang.srt.layers.attention import triton_backend_hip as _hip
    from sglang.srt.layers.attention import triton_draft_hip as _draft_hip

if TYPE_CHECKING:
    from sglang.srt.layers.attention.triton_draft_hip import MlaDcpWindowVerify
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
    from sglang.srt.speculative.spec_info import SpecInput


def _should_use_verify_shared_kv(model_config, topk, use_mla, use_verify_splitkv):
    if not is_gfx95_supported() or topk != 1:
        return False
    if use_mla:
        return is_kimi_k3(model_config.hf_config)
    if is_dspark_draft(model_config.hf_config):
        return use_verify_splitkv
    return (
        use_verify_splitkv
        and is_qwen3_5(model_config.hf_config)
        and model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        )
        == 1
    )


def logit_capping_mod(logit_capping_method, logit_cap):
    # positive logit_cap -> tanh cap
    if logit_capping_method == "tanh":
        return logit_cap
    else:
        raise ValueError()


def rel_bias_score_mod(rel_bias, score_mod, aux_tensors):
    """FA4's rel_bias as the Triton score_mod: logits qk * scale + rel_bias[t, h, d]
    for query-key distance d < rel_bias.shape[-1]. Scale-after-add and GQA packing
    are FA4 kernel choices with the same math, so they need no counterpart here."""
    if rel_bias is None:
        return score_mod, aux_tensors
    if score_mod is not None or aux_tensors is not None:
        raise ValueError("rel_bias cannot be combined with score_mod")
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    return relative_bias_score_mod, [rel_bias]


class WindowRail(msgspec.Struct, kw_only=True):
    """The window-clipped read rail of one window sub-pool's layers, and their
    write ids; windowed layers stored in the full sub-pool get one rail over it."""

    kv_indptr: Optional[torch.Tensor]
    kv_indices: Optional[torch.Tensor]
    # Extend and verify: where each request's window starts in its prefix.
    kv_offsets: Optional[torch.Tensor] = None
    # The window layers' write ids; None when they write through the token ids.
    out_cache_loc: Optional[torch.Tensor] = None
    # Deterministic extend: the rail padded to absolute tile boundaries.
    aligned_kv_indptr: Optional[torch.Tensor] = None
    aligned_kv_indices: Optional[torch.Tensor] = None


@dataclass
class ForwardMetadata:
    attn_logits: torch.Tensor
    attn_lse: torch.Tensor
    max_extend_len: int
    num_kv_splits: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    qo_indptr: torch.Tensor
    custom_mask: torch.Tensor
    mask_indptr: torch.Tensor
    # Gemma 4 image masks apply only to sliding-window layers. Generic masks
    # (including speculative trees and DiffusionGemma) apply to every layer.
    custom_mask_sliding_layers_only: bool = False
    # Every window rail of the forward, keyed by the sub-pool its window layers
    # read (`TritonAttnBackend.window_lengths`).
    windows: Dict[str, WindowRail] = field(default_factory=dict)
    # The attn_logits of every other value width some layer reads, by width
    # (`TritonAttnBackend.extra_v_head_dims`).
    extra_attn_logits: Dict[int, torch.Tensor] = field(default_factory=dict)
    # Lean decode (persistent-grid partial-result buffers)
    lean_Mp: Optional[torch.Tensor] = None
    lean_Lp: Optional[torch.Tensor] = None
    lean_Op: Optional[torch.Tensor] = None
    lean_locks: Optional[torch.Tensor] = None
    # One int32, set by get_num_kv_splits when the decode seq lens are uneven
    uneven_batch: Optional[torch.Tensor] = None
    # Per-sequence block-bidirectional (state end, question end) int32 pairs,
    # (-1, -1) = causal; extend only
    block_boundaries: Optional[torch.Tensor] = None

    @property
    def swa_out_cache_loc(self) -> Optional[torch.Tensor]:
        """The window write ids of a runner with one window rail, for model code
        that stores window layers itself; None without them or with several rails."""
        if len(self.windows) != 1:
            return None
        (rail,) = self.windows.values()
        return rail.out_cache_loc


class TritonAttnBackend(AttentionBackend):
    # CUDA-graph replay rebuilds metadata from preallocated kv_indptr/kv_indices
    # buffers; it never reads seq_lens_cpu / seq_lens_sum.
    needs_cpu_seq_lens: bool = False

    # kv_indptr/qo_indptr are preallocated at (req pool + 1); an extend batch
    # can never carry more seqs than the pool.
    extend_dummy_seqs_capped_by_req_pool: bool = True

    # Set for gfx950 draft workers by triton_draft_hip.init_draft_backend.
    draft_bf16_dot: bool = False
    # Set for the monokernel's DFLASH MLA draft by triton_draft_hip.init_draft_backend.
    verify_mla_draft_fwd: Optional[Callable[..., bool]] = None
    runs_decode: bool = True
    mla_dcp_window_verify: Optional[MlaDcpWindowVerify] = None
    # A ROCm GQA DSpark draft's KV ring; None reads the window from pool slots.
    gqa_draft_kv_ring_hip: Optional[DFlashDraftKVRing] = None
    # Every window rail this backend builds: the sub-pool the window layers
    # read, with the window they attend over; set per instance in __init__.
    window_lengths: Mapping[str, int] = MappingProxyType({})
    page_size: int = 1
    use_mla: bool = False
    _fp4_block16_kv_enabled: bool = False
    _fp4_block16_kv_pool: Optional[object] = None
    _fp4_block16_view_specs: Mapping[int, Tuple[torch.dtype, bool, int]] = (
        MappingProxyType({})
    )
    _fp4_block16_fallback_logged: bool = False
    decode_attention_fp4_block16_fwd: Optional[Callable[..., None]] = None
    gather_dequant_fp4_block16_kv: Optional[
        Callable[..., Tuple[torch.Tensor, torch.Tensor]]
    ] = None

    draft_sink_tokens: int = 0
    draft_suffix_tokens: int = 0

    def physical_rows(self, batch, *, sub_pool: str = IdSpaceKind.FULL):
        meta = getattr(self, "forward_metadata", None)
        if meta is None:
            return None
        if sub_pool != IdSpaceKind.FULL:
            rail = meta.windows.get(sub_pool)
            if rail is None or rail.kv_offsets is None:
                return None
            return PhysicalRows.packed(
                rail.kv_indices,
                rail.kv_indptr,
                origin=rail.kv_offsets,
                stores=rail.out_cache_loc,
            )
        return PhysicalRows.packed(
            meta.kv_indices,
            meta.kv_indptr,
            sink_tokens=self.draft_sink_tokens,
            suffix_tokens=self.draft_suffix_tokens,
        )

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        *,
        dllm_fa4: bool = False,
    ):
        # Lazy import to avoid the initialization of cuda context
        from sglang.kernels.ops.attention.decode_attention import (
            _LEAN_BLOCK_M,
            _lean_decode_launch_params,
            decode_attention_fwd,
            lean_capture_policy,
            lean_decode_seqlen_gate,
        )
        from sglang.kernels.ops.attention.extend_attention import (
            align_window_kv_to_tiles,
            build_unified_kv_indices,
            can_use_dense_prefill_fp8,
            dense_prefill_attention_fwd,
            extend_attention_fwd,
            extend_attention_fwd_unified,
        )
        from sglang.kernels.ops.attention.fp4_block16_attention import (
            decode_attention_fp4_block16_fwd,
            gather_dequant_fp4_block16_kv,
        )
        from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd
        from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd

        super().__init__()

        self.decode_attention_fwd = torch.compiler.disable(decode_attention_fwd)
        self.decode_attention_fp4_block16_fwd = torch.compiler.disable(
            decode_attention_fp4_block16_fwd
        )
        self.gather_dequant_fp4_block16_kv = torch.compiler.disable(
            gather_dequant_fp4_block16_kv
        )
        # Work-Centric (Lean) Attention activation. None => auto-gate from host-side
        # seqlen metadata in forward_decode; True/False => explicit override.
        self.enable_lean_attention = get_exec().kernel.enable_lean_attention
        self._lean_decode_seqlen_gate = lean_decode_seqlen_gate
        self._lean_capture_policy = lean_capture_policy
        self.extend_attention_fwd = torch.compiler.disable(extend_attention_fwd)
        self.extend_attention_fwd_unified = torch.compiler.disable(
            extend_attention_fwd_unified
        )
        self.build_unified_kv_indices = torch.compiler.disable(build_unified_kv_indices)
        self.align_window_kv_to_tiles = torch.compiler.disable(align_window_kv_to_tiles)
        # Dense (non-absorbed) MLA prefill over a materialized prefix; see
        # handle_attention_triton for when the dispatcher selects it.
        self.dense_prefill_attention_fwd = torch.compiler.disable(
            dense_prefill_attention_fwd
        )
        self.can_use_dense_prefill_fp8 = can_use_dense_prefill_fp8
        # Cumulative full sequence lengths addressing the one-shot K/V; built
        # on first use per forward and reset by init_forward_metadata.
        self._dense_one_shot_kv_indptr = None
        # Split-KV EAGLE-verify kernel; enabled below once topk is known (valid only at topk == 1).
        self.verify_splitkv_fwd = torch.compiler.disable(verify_splitkv_fwd)
        # Grouped-head split-KV verify kernel for MLA or one shared local KV head.
        self.verify_shared_kv_fwd = torch.compiler.disable(verify_shared_kv_fwd)

        # Parse args
        self.skip_prefill = skip_prefill
        max_bs = model_runner.req_to_token_pool.size
        self.sliding_window_size = model_runner.sliding_window_size
        self.is_gfx950_m31_draft = self.verify_reads_window_kv_only = False
        if _is_hip:
            _hip.init_m31_draft(self, model_runner.model_config.hf_config)
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.max_kv_len = self.req_to_token_pool.row_width
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool_allocator = model_runner.token_to_kv_pool_allocator
        # Lets the Triton wrappers specialize on PAGE_SIZE; page_size=1 is
        # byte-identical to the slot-based envelope.
        self.page_size = getattr(model_runner, "page_size", 1) or 1
        self.runner_ids = model_runner.runner_ids
        self.num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.dllm_block_size = (
            model_runner.decode_num_tokens_per_req()
            if get_exec().dllm.dllm_algorithm is not None
            else None
        )
        self.target_verify_num_tokens_per_req = model_runner.decode_num_tokens_per_req()
        self.speculative_num_steps = get_spec().speculative_num_steps
        self.topk = get_spec().speculative_eagle_topk or 0
        # Split-KV verify is bit-equivalent only for a pure-causal chain (topk==1)
        # and runs on gfx95 and CUDA (its HIP-only launch kwargs are gated inside
        # verify_splitkv.py); else fall back to extend_attention_fwd. On CUDA that
        # fallback loops the whole prefix serially per (seq, head), so long-context
        # verify degrades linearly with prefix length.
        self.use_verify_splitkv = (_is_cuda or is_gfx95_supported()) and self.topk == 1
        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA
        # The grouped-head verify kernel is tuned for Kimi-K3 MLA and Qwen3.5
        # GQA with exactly one TP-local KV head.
        self.use_verify_shared_kv = _should_use_verify_shared_kv(
            model_runner.model_config,
            self.topk,
            self.use_mla,
            self.use_verify_splitkv,
        )
        # ROCm DFlash draft block (TARGET_VERIFY on the draft runner): split-KV
        # SWA verify kernel + one-launch verify metadata.
        self._use_dflash_draft_verify = (
            _is_hip
            and model_runner.is_draft_worker
            and model_runner.spec_algorithm.is_dflash_family()
        )
        # gfx1151 verify attention reads full-space slot ids straight from req_to_token
        self.use_verify_gfx115 = (
            is_gfx115_supported()
            and self.page_size == 1
            and not self.runner_ids.is_translating
        )
        self.dcp_size = attention_dcp_size(
            backend="triton",
            model_config=model_runner.model_config,
            dcp_size=get_parallel().attn_dcp_size,
            is_draft_worker=model_runner.is_draft_worker,
            is_dspark=model_runner.spec_algorithm.is_dspark(),
            is_hip=_is_hip,
        )
        self.dcp_rank = get_parallel().attn_dcp_rank if self.dcp_size > 1 else 0
        if is_gfx95_supported() and model_runner.is_draft_worker:
            from sglang.srt.layers.attention.triton_draft_hip import init_draft_backend

            init_draft_backend(self, model_runner)
        self.num_head = (
            model_runner.model_config.get_max_num_attention_heads()
            // get_parallel().attn_tp_size
        ) * self.dcp_size
        self.num_kv_head = model_runner.model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        )
        mla_config = model_runner.model_config
        # MLA prefill with a cached prefix runs one dense (non-absorbed) FP8 MHA:
        # the prefix is up-projected out of the latent KV cache instead of running
        # the absorbed 576/512 prefill. It materializes K/V for the whole batch, so
        # it only engages when the batch fits the chunk budget.
        self.use_dense_fp8_chunked_prefill = (
            self.use_mla
            and is_gfx95_supported()
            and envs.SGLANG_TRITON_FP8_PREFILL_ATTN.get()
            and model_runner.kv_cache_dtype == torch.float8_e4m3fn
            and self.num_head == 12
            and mla_config.qk_nope_head_dim + mla_config.qk_rope_head_dim == 192
            and mla_config.v_head_dim == 128
            and mla_config.kv_lora_rank == 512
        )
        # forward_mha discovers these hooks dynamically. Hiding them when the
        # exact Kimi-K3 FP8 configuration is absent keeps all other models on
        # their existing code paths.
        if not self.use_dense_fp8_chunked_prefill:
            self.prepare_chunked_prefill_qkv = None
            self.pack_prefix_chunk_kv = None
        # One read rail per window sub-pool the window layers read.
        self.window_lengths = self._window_lengths(model_runner)
        # The decode kernel's "// Lv" stride trick requires attn_logits.shape[-1]
        # to exactly match the layer's v_head_dim, so each value width gets its
        # own scratch; the LSE scratch has no value dimension and serves all.
        self.v_head_dim, self.extra_v_head_dims = self._value_widths(model_runner)
        # Lean partial outputs are addressed by the layer's width padded to a
        # power of two (BLOCK_DV), not by stride: one buffer that wide serves all.
        self.lean_v_head_dim = triton.next_power_of_2(
            max((self.v_head_dim, *self.extra_v_head_dims))
        )
        self.device = model_runner.device
        self.device_core_count = get_device_core_count(model_runner.gpu_id)
        # Lean decode persistent-grid size (depends only on head architecture).
        kv_group_num = self.num_head // self.num_kv_head
        self.lean_total_programs, _, _ = _lean_decode_launch_params(
            self.num_kv_head, kv_group_num
        )
        # BLOCK_M for Lean partial-result buffers; kept as an attribute so the
        # cuda-graph / eager buffer allocators (separate methods) can size them.
        self.lean_block_m = _LEAN_BLOCK_M
        self.static_kv_splits = envs.SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS.get()
        if _is_cuda:
            self.use_pdl = is_arch_support_pdl()
        else:
            self.use_pdl = False

        self.allow_bidirectional_attention_in_extend = (
            # BCG captures one complete prefill forward. It is therefore safe
            # for encoder-style attention, unlike the other CUDA graph modes
            # that can split or pad requests. Eager prefill remains supported
            # as before.
            (
                cuda_graph_fully_disabled()
                or check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)
            )
            and get_schedule().chunked_prefill_size == -1
        )

        self.enable_deterministic = (
            get_exec().deterministic.enable_deterministic_inference
        )

        if self.enable_deterministic:
            # Fixed split tile size for batch invariance
            self.split_tile_size = envs.SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE.get()
            self.static_kv_splits = False
        else:
            self.split_tile_size = get_exec().kernel.triton_attention_split_tile_size

        self.max_kv_splits = resolve_triton_max_kv_splits(
            base_max_kv_splits=get_exec().kernel.triton_attention_num_kv_splits,
            max_kv_len=self.max_kv_len,
            split_tile_size=self.split_tile_size,
            use_mla=self.use_mla,
            sm_count=self.device_core_count,
            is_xpu=_is_xpu,
            is_gfx942=_is_gfx942,
        )

        # ROCm Inkling2: cdiv(kv_len, N) decode splits per request
        self.decode_split_min_tokens = 0
        if _is_hip:
            _hip.init_inkling2_state(self, model_runner, max_bs)

        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"

        # TODO(Jianan Ji): verify behavior when kv_indptr_buf is provided and sliding window is enabled
        if kv_indptr_buf is None:
            self.kv_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=model_runner.device
            )
        else:
            self.kv_indptr = kv_indptr_buf

        # Each window rail has its own indptr buffer; its layers write the window
        # sub-pool's ids, except on a rail over the full sub-pool.
        self.window_write_sub_pools = tuple(
            name for name in self.window_lengths if name != IdSpaceKind.FULL
        )
        self.use_sliding_window_kv_pool = bool(self.window_write_sub_pools)
        self.window_kv_indptr = {
            name: (
                torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=model_runner.device
                )
                if kv_indptr_buf is None
                else torch.zeros_like(kv_indptr_buf)
            )
            for name in self.window_lengths
        }

        if not self.skip_prefill:
            self.qo_indptr = torch.zeros(
                (max_bs + 1,),
                dtype=torch.int32 if dllm_fa4 else torch.int64,
                device=model_runner.device,
            )

            self.mask_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int64, device=model_runner.device
            )

        self.forward_metadata: ForwardMetadata = None
        self._verify_mask = None
        # Tree-mask scratch is fetched from the target backend only.
        self.is_draft_runner = model_runner.is_draft_worker

        # Auto-detect BLOCK_M that extend_attention kernel will use for this model.
        # This is used by the scheduler's tile-budget admission logic to match
        # the kernel's actual tile size.
        head_dim = model_runner.model_config.head_dim
        from sglang.kernels.ops.attention.extend_attention import (
            _get_block_sizes_for_extend_attention,
        )

        _, _, _, block_m, _, _ = _get_block_sizes_for_extend_attention(
            Lq=head_dim, Lv=head_dim
        )
        self.extend_attention_block_m = block_m
        if dllm_fa4:
            from sglang.srt.dllm.attention import DllmFlashAttention

            self.dllm_attention = DllmFlashAttention(self)
            self.supports_prefill_cuda_graph_max_context_size = True

        if self._builds_rails_per_window(model_runner, kv_indptr_buf):
            self.max_window_sub_pools = sys.maxsize

        self._refresh_fp4_block16_kv_cache()

    def _window_lengths(self, model_runner: ModelRunner) -> Dict[str, int]:
        """Every window rail, by the sub-pool its layers read, with its window; a
        runner owning no window sub-pool builds none over another runner's band."""
        router = model_runner.token_to_kv_pool.layer_router
        model_window = (
            self.sliding_window_size
            if self.sliding_window_size is not None and self.sliding_window_size > 0
            else None
        )
        owned = self.runner_ids.window_sub_pools
        if owned:
            lengths = {name: router.sub_pool(name).window for name in owned}
            unstated = [name for name, window in lengths.items() if window is None]
            if unstated:
                raise ValueError(
                    f"window sub-pools {unstated} state no window: their window "
                    "metadata has no length"
                )
            return lengths
        if self.runner_ids.is_translating:
            if model_window is None:
                return {}  # no windowed layer
            return {IdSpaceKind.FULL.value: model_window}
        name = self.runner_ids.window_storage
        sub_pool = router.sub_pool(name)
        window = None if sub_pool is None else sub_pool.window
        window = model_window if window is None else window
        return {} if window is None else {name: window}

    def _value_widths(self, model_runner: ModelRunner) -> Tuple[int, Tuple[int, ...]]:
        """The value width of the shared decode scratch (the full layers'), and
        every other value width this runner's layers read."""
        model_config = model_runner.model_config
        pool = model_runner.token_to_kv_pool
        if self.runner_ids.window_sub_pools and not self.use_mla:
            router = pool.layer_router
            widths = {}
            for sub_pool in router.sub_pools():
                if not sub_pool.layer_ids:
                    continue
                view = router.view(sub_pool.name)
                if not hasattr(view, "get_v_head_dim"):
                    raise ValueError(
                        f"sub-pool {sub_pool.name!r} states no value width: the "
                        "Triton decode scratch of its layers cannot be sized"
                    )
                widths[sub_pool.name] = view.get_v_head_dim()
            full = [w for name, w in widths.items() if name not in self.window_lengths]
            shared = full[0] if full else next(iter(widths.values()))
            return shared, tuple(sorted(set(widths.values()) - {shared}))
        full_v_head_dim = model_config.v_head_dim
        swa_v_head_dim = model_config.swa_v_head_dim
        if self.sliding_window_size is not None and swa_v_head_dim != full_v_head_dim:
            return full_v_head_dim, (swa_v_head_dim,)
        if mambaish_config(model_config) is not None:
            # For hybrid linear models, layer_id = 0 may not be full attention
            # (e.g. NemotronH's full-attn layers are [5,12,19,...]). mambaish_config
            # unions mamba2 (NemotronH/FalconH1/...), hybrid-GDN, kimi-linear, and
            # linear-attn specs, so we ask get_v_head_dim() instead of indexing
            # layer 0, which is not guaranteed to be a full-attention layer.
            return pool.get_v_head_dim(), ()
        # Use start_layer instead of 0 to handle pipeline parallelism.
        # In PP, start_layer may be > 0, so layer 0 isn't in this stage's buffer.
        return pool.get_value_buffer(pool.start_layer).shape[-1], ()

    def _builds_rails_per_window(
        self, model_runner: ModelRunner, kv_indptr_buf: Optional[torch.Tensor]
    ) -> bool:
        """Whether every mode this backend runs builds a rail per window sub-pool;
        otherwise a runner over several window sub-pools is refused at binding."""
        return not (
            self.use_mla
            or self.dcp_size > 1
            or self.enable_deterministic
            or self.dllm_attention is not None
            or self.dllm_block_size is not None
            or self.skip_prefill
            or kv_indptr_buf is not None
            or model_runner.is_draft_worker
            or not model_runner.spec_algorithm.is_none()
        )

    def get_num_kv_splits(
        self,
        num_kv_splits: torch.Tensor,
        seq_lens: torch.Tensor,
        uneven_batch: Optional[torch.Tensor] = None,
    ):
        num_token, num_seq = num_kv_splits.shape[0], seq_lens.shape[0]
        # NOTE(alcanderian): Considering speculative_decodeing,
        # num_kv_splits.shape[0] will be topk * real_num_token.
        # And the real_num_token is num_seq in decoding phase.
        num_group = num_token // num_seq

        assert num_group * num_seq == num_token, (
            f"num_seq({num_seq}), num_token({num_token}), something goes wrong!"
        )

        if (
            self.static_kv_splits or self.device_core_count <= 0
        ) and not self.enable_deterministic:
            num_kv_splits.fill_(self.max_kv_splits)
            return

        if self.split_tile_size is not None and self.enable_deterministic:
            if num_group > 1:
                expanded_seq_lens = seq_lens.repeat_interleave(num_group)
            else:
                expanded_seq_lens = seq_lens

            num_kv_splits[:] = (
                expanded_seq_lens + self.split_tile_size - 1
            ) // self.split_tile_size
            return

        if num_seq < 256:
            SCHEDULE_SEQ = 256
        else:
            SCHEDULE_SEQ = triton.next_power_of_2(num_seq)

        if self.decode_split_min_tokens:
            get_num_kv_splits_by_length_triton[(1,)](
                num_kv_splits,
                seq_lens,
                num_seq,
                num_group,
                _hip.decode_split_bound(self, num_token),
                MIN_TOKENS=self.decode_split_min_tokens,
                MAX_NUM_SEQ=SCHEDULE_SEQ,
            )
            return

        get_num_kv_splits_triton[(1,)](
            num_kv_splits,
            seq_lens,
            num_seq,
            num_group,
            self.num_head,
            self.num_kv_head,
            self.max_kv_splits,
            self.device_core_count,
            MAX_NUM_SEQ=SCHEDULE_SEQ,
            uneven_batch_ptr=uneven_batch,
        )

    def _dcp_lens(self, lens: torch.Tensor, start: Optional[torch.Tensor] = None):
        return get_dcp_lens(lens, self.dcp_size, self.dcp_rank, start)

    def _dcp_kv_indices(
        self,
        req_pool_indices: torch.Tensor,
        lens: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: Optional[torch.Tensor] = None,
        kv_start_idx: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Build per-DCP-rank sharded KV indptr/indices. eager passes kv_indices=None
        # (fresh tensor); cuda-graph passes an address-stable buffer to fill in place.
        dcp_lens = self._dcp_lens(lens, kv_start_idx)
        kv_indptr[1 : len(req_pool_indices) + 1] = torch.cumsum(dcp_lens, dim=0)
        kv_indptr = kv_indptr[: len(req_pool_indices) + 1]
        if kv_indices is None:
            kv_indices = torch.empty(
                int(dcp_lens.sum().item()), dtype=torch.int64, device=self.device
            )
        create_triton_kv_indices_for_dcp_triton[(len(req_pool_indices),)](
            self.req_to_token,
            req_pool_indices,
            dcp_lens,
            kv_indptr,
            kv_start_idx,
            kv_indices,
            self.req_to_token.stride(0),
            self.dcp_size,
            self.dcp_rank,
        )
        return kv_indptr, kv_indices, dcp_lens

    def _fill_kv_indptr_and_indices(
        self,
        plan: IterationIds,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        kv_indices: Optional[torch.Tensor],
        kv_indptr: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.mla_dcp_window_verify is not None:  # it reads its owner rows itself
            return None
        if kv_indptr is None:
            kv_indptr = self.kv_indptr[: bs + 1]
        kv_indptr[1:] = torch.cumsum(seq_lens, dim=0)
        if kv_indices is None:
            return kv_indptr
        # gfx950: one program per request crawls its whole row, so tile the gather
        tiling = {"num_token_blocks": None} if is_gfx95_supported() else {}
        self.runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens[:bs],
            indptr=kv_indptr,
            out=kv_indices,
            **tiling,
        )
        return kv_indptr

    def _window_rails(
        self,
        plan: IterationIds,
        bs: int,
        lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        *,
        with_offsets: bool,
        graph: bool = False,
        aligned: bool = False,
    ) -> Dict[str, WindowRail]:
        """Every window rail over the last ``lens`` tokens of each request, in the
        CUDA-graph buffers when ``graph``; ``aligned`` adds the tile-aligned rail."""
        ring_rails = (
            _draft_hip.ring_window_rails(
                self,
                req_pool_indices,
                lens,
                bs,
                with_offsets=with_offsets,
                graph=graph,
                aligned=aligned,
            )
            if _is_hip
            else None
        )
        if ring_rails is not None:
            return ring_rails
        rails = {}
        for name, window in self.window_lengths.items():
            kv_indptr, kv_indices, kv_lens, kv_offsets = update_sliding_window_buffer(
                self.window_kv_indptr[name],
                self.runner_ids,
                plan,
                req_pool_indices,
                window,
                lens,
                bs,
                self.device,
                self.token_to_kv_pool,
                window_kv_indices=(
                    self.cuda_graph_window_kv_indices[name] if graph else None
                ),
                kind=name,
            )
            if not with_offsets:
                kv_offsets = None
            elif graph:
                self.cuda_graph_window_kv_offsets[name][:bs] = kv_offsets
                kv_offsets = self.cuda_graph_window_kv_offsets[name]
            rail = WindowRail(
                kv_indptr=kv_indptr, kv_indices=kv_indices, kv_offsets=kv_offsets
            )
            if aligned:
                rail.aligned_kv_indptr, rail.aligned_kv_indices = (
                    self.align_window_kv_to_tiles(
                        kv_indptr, kv_indices, lens[:bs] - kv_lens, bs
                    )
                )
            rails[name] = rail
        return rails

    def _set_window_write_ids(
        self, forward_batch: ForwardBatch, rails: Dict[str, WindowRail]
    ) -> None:
        """Each rail's write ids for ``forward_batch``, where its layers write
        a window sub-pool's ids."""
        if forward_batch.out_cache_loc is None:
            return
        for name in self.window_write_sub_pools:
            if name in rails:
                rails[name].out_cache_loc = self.runner_ids.write_ids(
                    forward_batch, name
                )

    def _window_rail_of(self, layer: RadixAttention) -> Optional[WindowRail]:
        """The rail of the window sub-pool ``layer`` attends through; on a
        runner with one rail, that rail."""
        windows = self.forward_metadata.windows
        rail = windows.get(self.kv_layers.route(layer.layer_id).sub_pool)
        if rail is None and len(windows) == 1:
            (rail,) = windows.values()
        return rail

    def _window_rail(self, layer: RadixAttention):
        """``(kv_indptr, kv_indices, kv_offsets)`` of the window sub-pool
        ``layer`` attends through."""
        rail = self._window_rail_of(layer)
        if rail is None:
            return None, None, None
        return rail.kv_indptr, rail.kv_indices, rail.kv_offsets

    def _window_write_locs(self) -> Optional[Dict[str, torch.Tensor]]:
        """Every window sub-pool's write ids for this forward, by name."""
        locs = {
            name: rail.out_cache_loc
            for name, rail in self.forward_metadata.windows.items()
            if rail.out_cache_loc is not None
        }
        return locs or None

    def _update_decode_kv_buffers(
        self,
        plan: IterationIds,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ):
        """Fill KV (and window) cuda-graph buffers for decode/idle mode.

        Returns ``(kv_indptr, num_kv_splits_lens)``, where
        ``num_kv_splits_lens`` is the per-request length used to size kv splits
        (per-DCP-rank length clamped to >=1 when DCP is enabled, full seq_lens
        otherwise).
        """
        seq_lens = seq_lens[:bs]
        req_pool_indices = req_pool_indices[:bs]
        if self.dcp_size > 1:
            # DCP: per-rank sharded; write into the same cuda-graph buffers
            # _build_cuda_graph_forward_metadata reads back.
            _, _, dcp_seq_lens = self._dcp_kv_indices(
                req_pool_indices,
                seq_lens,
                self.kv_indptr,
                self.cuda_graph_kv_indices,
                None,
            )
            kv_indptr = self.kv_indptr[: bs + 1]
            num_kv_splits_lens = dcp_seq_lens.clamp_min(1)
        else:
            kv_indptr = self._fill_kv_indptr_and_indices(
                plan, bs, seq_lens, req_pool_indices, self.cuda_graph_kv_indices
            )
            num_kv_splits_lens = seq_lens
        self._window_rails(
            plan, bs, seq_lens, req_pool_indices, with_offsets=False, graph=True
        )
        return kv_indptr, num_kv_splits_lens

    def _target_verify_num_tokens_per_req(self, spec_info: Optional[SpecInput]) -> int:
        # Runtime metadata may vary by step; nonpositive means use capture width.
        if spec_info is None or spec_info.num_tokens_per_req <= 0:
            return self.target_verify_num_tokens_per_req
        return spec_info.num_tokens_per_req

    def _draft_extend_num_tokens_per_req(
        self, forward_mode: ForwardMode, spec_info: Optional[SpecInput]
    ) -> int:
        # The runner stamps its width (draft tokens plus any front rows); unset
        # falls back to V2's num_draft_tokens (num_steps+1 only equals it at topk 1).
        if spec_info is None or spec_info.num_tokens_per_req <= 0:
            return (
                self.num_draft_tokens
                if forward_mode.is_draft_extend_v2()
                else self.speculative_num_steps + 1
            )
        return spec_info.num_tokens_per_req

    def _update_target_verify_buffers(
        self,
        plan: IterationIds,
        bs: int,
        seq_lens: torch.Tensor,
        spec_info,
        req_pool_indices: torch.Tensor,
    ):
        """Fill all cuda-graph buffers for target_verify mode."""
        num_tokens_per_req = self._target_verify_num_tokens_per_req(spec_info)
        windows = self.window_lengths
        if (
            self._use_dflash_draft_verify
            and not self.use_mla
            and not self.verify_reads_window_kv_only
            and (spec_info is None or spec_info.custom_mask is None)
            and not self.runner_ids.reads_are_translated
            and not isinstance(self.token_to_kv_pool, BaseSWAKVPool)
            and set(windows) <= {IdSpaceKind.FULL.value}
            and self.dcp_size == 1
            and seq_lens.shape[0] == bs
            and bs <= 1024
        ):
            from sglang.kernels.ops.attention.dflash_draft_verify_metadata import (
                fill_draft_verify_metadata,
            )

            name = IdSpaceKind.FULL.value
            swa = name in windows
            fill_draft_verify_metadata(
                bs=bs,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
                req_to_token=self.req_to_token,
                num_tokens_per_req=num_tokens_per_req,
                qo_indptr=self.qo_indptr,
                kv_indptr=self.kv_indptr,
                kv_indices=self.cuda_graph_kv_indices,
                mask_indptr=self.mask_indptr,
                window_size=windows[name] if swa else None,
                window_kv_indptr=self.window_kv_indptr[name] if swa else None,
                window_kv_indices=(
                    self.cuda_graph_window_kv_indices[name] if swa else None
                ),
                window_kv_offsets=(
                    self.cuda_graph_window_kv_offsets[name] if swa else None
                ),
            )
            return (
                self.qo_indptr[: bs + 1],
                self.kv_indptr[: bs + 1],
                None,
                self.mask_indptr[: bs + 1],
            )
        qo_indptr = self.qo_indptr[: bs + 1]
        custom_mask = (
            self._verify_mask.buffer if self._verify_mask is not None else None
        )
        if spec_info is not None and spec_info.custom_mask is not None:
            custom_mask[: spec_info.custom_mask.shape[0]] = spec_info.custom_mask
        else:
            custom_mask = None

        # Fast fused path for single-window all-sliding-window draft verify (e.g. Muse Spark DFlash):
        # replaces arange + copy + 2x cumsum + minimum + sub + 3x copy with 1 tiny CTA kernel,
        # and skips dead mask_indptr when custom_mask is None.
        if (
            self.verify_reads_window_kv_only
            and self.mla_dcp_window_verify is None
            and self.gqa_draft_kv_ring_hip is None
            and len(self.window_lengths) == 1
            and 0 < bs <= 128
            and seq_lens.is_cuda
        ):
            ((win_name, win_size),) = self.window_lengths.items()
            kv_indptr = self.kv_indptr[: bs + 1]
            win_indptr = self.window_kv_indptr[win_name][: bs + 1]
            win_offsets = self.cuda_graph_window_kv_offsets[win_name][:bs]
            if (
                not hasattr(self, "_fused_win_kv_lens_buf")
                or self._fused_win_kv_lens_buf.shape[0] < bs
            ):
                self._fused_win_kv_lens_buf = torch.empty(
                    (max(128, bs),), dtype=torch.int32, device=self.device
                )
            win_lens = self._fused_win_kv_lens_buf[:bs]
            block_bs = triton.next_power_of_2(max(bs + 1, 16))
            _fill_target_verify_window_meta_kernel[(1,)](
                seq_lens,
                qo_indptr,
                kv_indptr,
                win_lens,
                win_indptr,
                win_offsets,
                bs,
                int(num_tokens_per_req),
                int(win_size),
                BLOCK_BS=block_bs,
                num_warps=4,
            )
            win_indices = self.cuda_graph_window_kv_indices[win_name]
            token_mapping = (
                self.token_to_kv_pool.full_to_swa_index_mapping
                if self.token_to_kv_pool is not None
                and not self.runner_ids.is_translating
                and self.token_to_kv_pool.layer_router.sub_pool(
                    IdSpaceKind.SLIDING_WINDOW
                )
                is not None
                else None
            )
            translated = self.runner_ids.pack_read_stream(
                plan,
                req_pool_indices=req_pool_indices,
                seq_lens=win_lens,
                indptr=win_indptr,
                out=win_indices,
                kv_start_idx=win_offsets,
                kind=win_name,
                token_mapping=token_mapping,
            )
            if (
                not translated
                and win_name != IdSpaceKind.FULL
                and self.runner_ids.space(win_name) is not None
            ):
                kv_last_index = win_indptr[-1]
                win_indices[:kv_last_index] = self.runner_ids.ids_in(
                    win_name, win_indices[:kv_last_index]
                )
            mask_indptr = self.mask_indptr[: bs + 1]
            if custom_mask is not None:
                seq_mask_len = num_tokens_per_req * (seq_lens + num_tokens_per_req)
                mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len, dim=0)
            return qo_indptr, kv_indptr, custom_mask, mask_indptr

        qo_indptr[: bs + 1] = torch.arange(
            0,
            (1 + bs) * num_tokens_per_req,
            step=num_tokens_per_req,
            dtype=torch.int32,
            device=self.device,
        )
        kv_indptr = self._fill_kv_indptr_and_indices(
            plan,
            bs,
            seq_lens,
            req_pool_indices,
            None if self.verify_reads_window_kv_only else self.cuda_graph_kv_indices,
        )
        self._window_rails(
            plan, bs, seq_lens[:bs], req_pool_indices, with_offsets=True, graph=True
        )
        mask_indptr = self.mask_indptr[: bs + 1]
        if custom_mask is not None:
            seq_mask_len = num_tokens_per_req * (seq_lens + num_tokens_per_req)
            mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len, dim=0)
        return qo_indptr, kv_indptr, custom_mask, mask_indptr

    def _update_dllm_buffers(
        self,
        plan: IterationIds,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ):
        # The current canvas is passed as dense K/V to extend attention. The
        # paged read stream must contain only the already encoded context.
        block_size = self.dllm_block_size
        prefix_lens = (seq_lens[:bs] - block_size).clamp_min(0)
        self.qo_indptr[: bs + 1] = torch.arange(
            0,
            (bs + 1) * block_size,
            block_size,
            dtype=torch.int32,
            device=self.device,
        )
        self._fill_kv_indptr_and_indices(
            plan, bs, prefix_lens, req_pool_indices, self.cuda_graph_kv_indices
        )
        self._window_rails(
            plan, bs, prefix_lens, req_pool_indices, with_offsets=False, graph=True
        )

    def _update_draft_extend_buffers(
        self,
        plan: IterationIds,
        bs: int,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        req_pool_indices: torch.Tensor,
    ):
        """Fill QO + KV cuda-graph buffers for draft_extend mode."""
        seq_lens = seq_lens[:bs]
        num_tokens_per_req = self._draft_extend_num_tokens_per_req(
            forward_mode, spec_info
        )
        qo_indptr = self.qo_indptr[: bs + 1]
        qo_indptr[: bs + 1] = torch.arange(
            0,
            bs * num_tokens_per_req + 1,
            step=num_tokens_per_req,
            dtype=torch.int32,
            device=self.device,
        )
        # DRAFT_EXTEND_V2: kv_indptr/kv_indices cover only the prefix (extend K/V go
        # separately). Capture warmup lacks extend_seq_lens_tensor -> fall back to
        # zeros; clamp at 0 so padded rows (seq_lens==fill 1) don't go negative.
        if (
            spec_info is not None
            and getattr(spec_info, "extend_seq_lens_tensor", None) is not None
        ):
            extend_seq_lens = spec_info.extend_seq_lens_tensor[:bs].to(torch.int32)
        else:
            extend_seq_lens = torch.zeros(bs, dtype=torch.int32, device=seq_lens.device)
        kv_lens = torch.clamp(seq_lens - extend_seq_lens, min=0).to(torch.int32)
        kv_indptr = self._fill_kv_indptr_and_indices(
            plan, bs, kv_lens, req_pool_indices, self.cuda_graph_kv_indices
        )
        # A window layer reads the window-clipped prefix, as the eager
        # draft-extend path builds it.
        self._window_rails(
            plan, bs, kv_lens, req_pool_indices, with_offsets=True, graph=True
        )
        return qo_indptr, kv_indptr, num_tokens_per_req

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        self._anchor_window_fill = None
        if self.dllm_attention is not None:
            return self.dllm_attention.init_forward_metadata_out_graph(
                forward_batch, in_capture
            )
        self._init_forward_metadata_out_graph(forward_batch, in_capture)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        # A captured forward starts: its first anchored layer records the window.
        self._anchor_window_fill = None

    def _init_forward_metadata_out_graph(self, forward_batch, in_capture):
        if _is_hip and forward_batch.forward_mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            _hip.init_full_cg_extend_metadata(self, forward_batch, in_capture)
            return
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info

        if in_capture:
            assert forward_batch.encoder_lens is None, "Not supported"
            # Multi-step spec decode: kv buffers come from spec_info, not the
            # cuda-graph pool, so replay is not involved.
            if forward_mode.is_decode_or_idle() and spec_info is not None:
                # This step's window write ids, in the buffers the multi-step
                # backend refills from the step's columns before replay.
                out_cache_locs = self._fill_cuda_graph_window_out_cache_locs(
                    forward_batch, in_capture=True
                )
                assert len(out_cache_locs) == len(self.window_write_sub_pools), (
                    "multi-step spec decode on a sliding-window KV pool could "
                    "not derive the window write ids; the window layers' writes "
                    "have no target. The per-step out_cache_loc must fit "
                    "cuda_graph_window_out_cache_loc."
                )
                self.forward_metadata = ForwardMetadata(
                    attn_logits=self.cuda_graph_attn_logits,
                    attn_lse=self.cuda_graph_attn_lse,
                    max_extend_len=None,
                    num_kv_splits=self.cuda_graph_num_kv_splits,
                    kv_indptr=spec_info.kv_indptr,
                    kv_indices=spec_info.kv_indices,
                    qo_indptr=None,
                    custom_mask=None,
                    mask_indptr=None,
                    # The per-step window rail lives in the multi-step
                    # backend's persistent buffers, refilled before replay.
                    windows=self._spec_step_window_rails(spec_info, out_cache_locs),
                    extra_attn_logits=self.cuda_graph_extra_attn_logits,
                    lean_Mp=self.cuda_graph_lean_Mp,
                    lean_Lp=self.cuda_graph_lean_Lp,
                    lean_Op=self.cuda_graph_lean_Op,
                    lean_locks=self.cuda_graph_lean_locks,
                )
                return

            self._apply_cuda_graph_metadata(
                plan=forward_batch.iteration_ids,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
            )
            self.forward_metadata = self._build_cuda_graph_forward_metadata(
                bs,
                forward_mode,
                spec_info,
                self._fill_cuda_graph_window_out_cache_locs(
                    forward_batch, in_capture=True
                ),
            )
        else:
            self._apply_cuda_graph_metadata(
                plan=forward_batch.iteration_ids,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
            )
            # Metadata view is reused from capture; the write loc is the
            # runner's slot, so only the window write ids need refilling.
            self._fill_cuda_graph_window_out_cache_locs(forward_batch)

    def _fill_cuda_graph_window_out_cache_locs(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Refill each rail's write-target buffer with the batch's write ids in
        its window sub-pool, returning the [:n] views by sub-pool (none for a
        rail writing the token ids, or when the batch's writes do not fit) so
        the captured store reads fresh slots on replay. A multi-step draft step
        hands in a batch bound to its own columns of the window.
        """
        out_cache_loc = forward_batch.out_cache_loc
        views = {}
        if out_cache_loc is None:
            return views
        n = out_cache_loc.shape[0]
        for name in self.window_write_sub_pools:
            buffer = self.cuda_graph_window_out_cache_loc[name]
            if n > buffer.shape[0]:
                continue
            buffer[n:].zero_()
            if in_capture:
                buffer[:n].zero_()
            else:
                buffer[:n].copy_(self.runner_ids.write_ids(forward_batch, name))
            views[name] = buffer[:n]
        return views

    def _spec_step_window_rails(
        self, spec_info, out_cache_locs: Dict[str, torch.Tensor]
    ) -> Dict[str, WindowRail]:
        """A multi-step draft step's window rail, as the multi-step backend built
        it in ``spec_info``, with its write ids."""
        rails = {}
        for name in self.window_lengths:
            rails[name] = WindowRail(
                kv_indptr=(
                    spec_info.window_kv_indptr
                    if spec_info.window_kv_indices is not None
                    else self.window_kv_indptr[name]
                ),
                kv_indices=spec_info.window_kv_indices,
                out_cache_loc=out_cache_locs.get(name),
            )
        return rails

    def set_draft_kv_ring(self, ring: DFlashDraftKVRing) -> None:
        """Read the draft's window keys from its per-request KV ring, on ROCm only;
        a GQA DSpark draft reads it in window rails, a DFLASH MLA draft in DCP verify."""
        if _is_hip and not self.use_mla:
            self.gqa_draft_kv_ring_hip = ring
            self.verify_reads_window_kv_only = True
            return
        assert self.mla_dcp_window_verify is not None, "no reader for the draft KV ring"
        self.mla_dcp_window_verify.draft_kv_ring = ring

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init auxiliary variables for triton attention backend."""

        if self.dllm_attention is not None:
            self.dllm_attention.graph_mode = False
        self._dense_one_shot_kv_indptr = None
        self._anchor_window_fill = None
        bs = forward_batch.batch_size
        windows: Dict[str, WindowRail] = {}
        extra_attn_logits: Dict[int, torch.Tensor] = {}
        spec_info = forward_batch.spec_info
        # Lean decode buffers are only allocated on the decode path below; default
        # to None so the shared ForwardMetadata constructor works for extend/verify.
        lean_Mp = lean_Lp = lean_Op = lean_locks = None
        uneven_batch = None

        if forward_batch.forward_mode.is_decode_or_idle():
            if spec_info is None or spec_info.kv_indptr is None:
                # kv_indptr is None for draft-extend's idle batch; build from seq_lens.
                if self.dcp_size > 1:
                    # DCP: per-rank sharded KV indices, else each rank reads the
                    # whole KV instead of its owner shard.
                    kv_indptr, kv_indices, _ = self._dcp_kv_indices(
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        self.kv_indptr,
                    )
                else:
                    # gpu_only: seq_lens_sum may be None; over-allocate is safe (ragged write).
                    seq_lens_sum = forward_batch.seq_lens_sum
                    if seq_lens_sum is None:
                        seq_lens_sum = bs * self.max_kv_len
                    kv_indices = torch.empty(
                        seq_lens_sum, dtype=torch.int64, device=self.device
                    )
                    kv_indptr = self._fill_kv_indptr_and_indices(
                        forward_batch.iteration_ids,
                        bs,
                        forward_batch.seq_lens,
                        forward_batch.req_pool_indices,
                        kv_indices,
                    )
                windows = self._window_rails(
                    forward_batch.iteration_ids,
                    bs,
                    forward_batch.seq_lens,
                    forward_batch.req_pool_indices,
                    with_offsets=False,
                )
            else:
                kv_indptr, kv_indices = spec_info.kv_indptr, spec_info.kv_indices
                bs = kv_indptr.shape[0] - 1
                # The multi-step draft backend built the per-step window rail
                # (the draft's own chain, window-clipped).
                windows = self._spec_step_window_rails(spec_info, {})

            attn_logits = torch.empty(
                (bs, self.num_head, self.max_kv_splits, self.v_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            extra_attn_logits = {
                width: torch.empty(
                    (bs, self.num_head, self.max_kv_splits, width),
                    dtype=torch.float32,
                    device=self.device,
                )
                for width in self.extra_v_head_dims
            }
            attn_lse = torch.empty(
                (bs, self.num_head, self.max_kv_splits),
                dtype=torch.float32,
                device=self.device,
            )
            num_kv_splits = torch.empty((bs,), dtype=torch.int32, device=self.device)
            uneven_batch = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.get_num_kv_splits(
                num_kv_splits,
                (
                    self._dcp_lens(forward_batch.seq_lens).clamp_min(1)
                    if self.dcp_size > 1
                    else forward_batch.seq_lens
                ),
                uneven_batch,
            )

            # Lean decode persistent-grid partial-result buffers.
            lean_Mp = torch.empty(
                (self.lean_total_programs, self.lean_block_m),
                dtype=torch.float32,
                device=self.device,
            )
            lean_Lp = torch.empty(
                (self.lean_total_programs, self.lean_block_m),
                dtype=torch.float32,
                device=self.device,
            )
            lean_Op = torch.empty(
                (self.lean_total_programs, self.lean_block_m, self.lean_v_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            lean_locks = torch.zeros(
                (self.lean_total_programs,), dtype=torch.int32, device=self.device
            )

            qo_indptr = None
            custom_mask = None
            mask_indptr = None
            max_extend_len = None
        elif forward_batch.forward_mode.is_target_verify():
            bs = len(forward_batch.req_pool_indices)
            num_tokens_per_req = self._target_verify_num_tokens_per_req(spec_info)
            qo_indptr = torch.arange(
                0,
                (1 + bs) * num_tokens_per_req,
                step=num_tokens_per_req,
                dtype=torch.int32,
                device=self.device,
            )
            # gpu_only: seq_lens_sum may be None; over-allocate is safe (ragged write).
            seq_lens_sum = forward_batch.seq_lens_sum
            if seq_lens_sum is None:
                seq_lens_sum = bs * self.max_kv_len
            kv_indices = (
                None
                if self.verify_reads_window_kv_only
                else torch.empty(seq_lens_sum, dtype=torch.int64, device=self.device)
            )
            kv_indptr = self._fill_kv_indptr_and_indices(
                forward_batch.iteration_ids,
                bs,
                forward_batch.seq_lens,
                forward_batch.req_pool_indices,
                kv_indices,
            )

            # A rail's offsets give its window's start position in the custom mask.
            windows = self._window_rails(
                forward_batch.iteration_ids,
                bs,
                forward_batch.seq_lens,
                forward_batch.req_pool_indices,
                with_offsets=True,
            )

            custom_mask = spec_info.custom_mask
            seq_mask_len = num_tokens_per_req * (
                forward_batch.seq_lens + num_tokens_per_req
            )
            mask_indptr = self.mask_indptr
            mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len[:bs], dim=0)
            mask_indptr = mask_indptr[: bs + 1]
            max_extend_len = num_tokens_per_req
            num_kv_splits = None
            attn_logits = None
            attn_lse = None

        else:
            if self.dcp_size > 1:
                kv_indptr, kv_indices, _ = self._dcp_kv_indices(
                    forward_batch.req_pool_indices,
                    forward_batch.extend_prefix_lens,
                    self.kv_indptr,
                )
            else:
                # gpu_only leaves _cpu unset; over-allocate is safe (ragged write).
                if forward_batch.extend_prefix_lens_cpu is not None:
                    kv_indices_len = sum(forward_batch.extend_prefix_lens_cpu)
                else:
                    kv_indices_len = bs * self.max_kv_len
                kv_indices = torch.empty(
                    kv_indices_len,
                    dtype=torch.int64,
                    device=self.device,
                )
                kv_indptr = self._fill_kv_indptr_and_indices(
                    forward_batch.iteration_ids,
                    bs,
                    forward_batch.extend_prefix_lens,
                    forward_batch.req_pool_indices,
                    kv_indices,
                )
            windows = self._window_rails(
                forward_batch.iteration_ids,
                bs,
                forward_batch.extend_prefix_lens,
                forward_batch.req_pool_indices,
                with_offsets=True,
                aligned=self.enable_deterministic,
            )

            qo_indptr = self.qo_indptr
            qo_indptr[1 : bs + 1] = torch.cumsum(forward_batch.extend_seq_lens, dim=0)
            qo_indptr = qo_indptr[: bs + 1]
            custom_mask = None
            mask_indptr = None
            attn_logits = None
            attn_lse = None
            # Defensive GPU-max fallback when extend_seq_lens_cpu is absent.
            if forward_batch.extend_seq_lens_cpu is not None:
                max_extend_len = max(forward_batch.extend_seq_lens_cpu)
            else:
                max_extend_len = int(forward_batch.extend_seq_lens.max())
            num_kv_splits = None

        self._set_window_write_ids(forward_batch, windows)

        block_boundaries = None
        if (
            forward_batch.forward_mode.is_extend_without_speculative()
            and forward_batch.bidir_blocks is not None
        ):
            block_boundaries = torch.tensor(
                forward_batch.bidir_blocks, dtype=torch.int32, device=self.device
            )

        self.forward_metadata = ForwardMetadata(
            attn_logits,
            attn_lse,
            max_extend_len,
            num_kv_splits,
            kv_indptr,
            kv_indices,
            qo_indptr,
            custom_mask,
            mask_indptr,
            windows=windows,
            extra_attn_logits=extra_attn_logits,
            lean_Mp=lean_Mp,
            lean_Lp=lean_Lp,
            lean_Op=lean_Op,
            lean_locks=lean_locks,
            uneven_batch=uneven_batch,
            block_boundaries=block_boundaries,
        )

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf: Optional[torch.Tensor] = None,
        cuda_graph_num_kv_splits_buf: Optional[torch.Tensor] = None,
        attn_logits_buf: Optional[torch.Tensor] = None,
        extra_attn_logits_buf: Optional[Dict[int, torch.Tensor]] = None,
        attn_lse_buf: Optional[torch.Tensor] = None,
        lean_bufs: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
    ):
        if self.dllm_attention is not None:
            self.dllm_attention.init_graph_state(max_bs, max_num_tokens)
        # forward_decode's split-KV partials; a backend that never decodes keeps none.
        decode_tokens = max_num_tokens if self.runs_decode else 0
        if attn_logits_buf is None:
            self.cuda_graph_attn_logits = torch.zeros(
                (decode_tokens, self.num_head, self.max_kv_splits, self.v_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.cuda_graph_attn_logits = attn_logits_buf
        if extra_attn_logits_buf is None:
            self.cuda_graph_extra_attn_logits = {
                width: torch.zeros(
                    (decode_tokens, self.num_head, self.max_kv_splits, width),
                    dtype=torch.float32,
                    device=self.device,
                )
                for width in self.extra_v_head_dims
            }
        else:
            self.cuda_graph_extra_attn_logits = extra_attn_logits_buf
        if attn_lse_buf is None:
            self.cuda_graph_attn_lse = torch.zeros(
                (decode_tokens, self.num_head, self.max_kv_splits),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.cuda_graph_attn_lse = attn_lse_buf

        # Lean decode persistent-grid partial-result buffers (shared across all layers).
        if lean_bufs is None:
            lean_programs = self.lean_total_programs if decode_tokens > 0 else 0
            self.cuda_graph_lean_Mp = torch.zeros(
                (lean_programs, self.lean_block_m),
                dtype=torch.float32,
                device=self.device,
            )
            self.cuda_graph_lean_Lp = torch.zeros(
                (lean_programs, self.lean_block_m),
                dtype=torch.float32,
                device=self.device,
            )
            self.cuda_graph_lean_Op = torch.zeros(
                (lean_programs, self.lean_block_m, self.lean_v_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            self.cuda_graph_lean_locks = torch.zeros(
                (lean_programs,), dtype=torch.int32, device=self.device
            )
        else:
            (
                self.cuda_graph_lean_Mp,
                self.cuda_graph_lean_Lp,
                self.cuda_graph_lean_Op,
                self.cuda_graph_lean_locks,
            ) = lean_bufs

        if cuda_graph_num_kv_splits_buf is None:
            self.cuda_graph_num_kv_splits = torch.full(
                (max_num_tokens,),
                self.max_kv_splits,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            self.cuda_graph_num_kv_splits = cuda_graph_num_kv_splits_buf
        self.cuda_graph_uneven_batch = torch.zeros(
            (1,), dtype=torch.int32, device=self.device
        )

        if kv_indices_buf is None:
            # The DCP window verify packs no rail (2.25 GiB a rank for K3.1's draft).
            # Every non-multistep mode packs one prefix per request (<= max_bs),
            # not one per query token.
            rail_reqs = 0 if self.mla_dcp_window_verify is not None else max_bs
            self.cuda_graph_kv_indices = torch.zeros(
                (rail_reqs * self.max_kv_len),
                dtype=torch.int64,
                device=self.device,
            )
        else:
            self.cuda_graph_kv_indices = kv_indices_buf

        # Layout is draft * (seq_len + draft) per request (seq_mask_len cumsum
        # below) -- the same bound the shared sizing covers. Read as uint8.
        self._verify_mask = maybe_create_verify_mask(
            is_draft_runner=self.is_draft_runner,
            skip_prefill=self.skip_prefill,
            max_bs=max_bs,
            max_kv_len=self.max_kv_len,
            num_draft_tokens=self.num_draft_tokens,
            device=self.device,
            is_read=True,
            dtype=torch.uint8,
        )

        # Each window rail's read buffer, window starts and write-target
        # buffer (refilled at replay from out_cache_loc).
        self.cuda_graph_window_kv_indices = {
            name: (
                torch.zeros((max_bs * window,), dtype=torch.int64, device=self.device)
                if kv_indices_buf is None
                else torch.zeros_like(kv_indices_buf)
            )
            for name, window in self.window_lengths.items()
        }
        self.cuda_graph_window_kv_offsets = {
            name: torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
            for name in self.window_lengths
        }
        self.cuda_graph_window_out_cache_loc = {
            name: torch.zeros((max_num_tokens,), dtype=torch.int64, device=self.device)
            for name in self.window_write_sub_pools
        }

    def _graph_window_rails(
        self,
        bs: int,
        out_cache_locs: Dict[str, torch.Tensor],
        *,
        with_offsets: bool,
    ) -> Dict[str, WindowRail]:
        """Every window rail over its CUDA-graph buffers, with its write-target
        buffer view from ``out_cache_locs``."""
        return {
            name: WindowRail(
                kv_indptr=self.window_kv_indptr[name][: bs + 1],
                kv_indices=self.cuda_graph_window_kv_indices[name],
                kv_offsets=(
                    self.cuda_graph_window_kv_offsets[name] if with_offsets else None
                ),
                out_cache_loc=out_cache_locs.get(name),
            )
            for name in self.window_lengths
        }

    def _build_cuda_graph_forward_metadata(
        self,
        bs: int,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_locs: Dict[str, torch.Tensor],
    ) -> ForwardMetadata:
        """Construct ForwardMetadata from the current cuda-graph buffer state.

        Called by capture after the buffer-update helpers have already run
        (either via replay or directly).  All fields reference the same
        self.cuda_graph_* tensors that the captured graph kernels will
        read — the Python object is rebuilt each capture, but the underlying
        GPU memory addresses are stable. ``out_cache_locs`` are the rails'
        pre-allocated write-target buffer views, by sub-pool.
        """
        if forward_mode.is_decode_or_idle():
            assert self.runs_decode, (
                "TritonAttnBackend captured a decode CUDA graph after runs_decode was disabled."
            )
            return ForwardMetadata(
                attn_logits=self.cuda_graph_attn_logits,
                attn_lse=self.cuda_graph_attn_lse,
                max_extend_len=None,
                num_kv_splits=self.cuda_graph_num_kv_splits,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=None,
                custom_mask=None,
                mask_indptr=None,
                windows=self._graph_window_rails(
                    bs, out_cache_locs, with_offsets=False
                ),
                extra_attn_logits=self.cuda_graph_extra_attn_logits,
                lean_Mp=self.cuda_graph_lean_Mp,
                lean_Lp=self.cuda_graph_lean_Lp,
                lean_Op=self.cuda_graph_lean_Op,
                lean_locks=self.cuda_graph_lean_locks,
                uneven_batch=self.cuda_graph_uneven_batch,
            )
        elif forward_mode.is_target_verify():
            custom_mask = (
                self._verify_mask.buffer
                if self._verify_mask is not None
                and spec_info is not None
                and spec_info.custom_mask is not None
                else None
            )
            max_extend_len = self._target_verify_num_tokens_per_req(spec_info)
            return ForwardMetadata(
                attn_logits=None,
                attn_lse=None,
                max_extend_len=max_extend_len,
                num_kv_splits=None,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=self.qo_indptr[: bs + 1],
                custom_mask=custom_mask,
                mask_indptr=self.mask_indptr[: bs + 1],
                windows=self._graph_window_rails(bs, out_cache_locs, with_offsets=True),
            )
        elif forward_mode.is_dllm_extend():
            return ForwardMetadata(
                attn_logits=None,
                attn_lse=None,
                max_extend_len=self.dllm_block_size,
                num_kv_splits=None,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=self.qo_indptr[: bs + 1],
                custom_mask=None,
                mask_indptr=None,
                windows=self._graph_window_rails(
                    bs, out_cache_locs, with_offsets=False
                ),
            )
        elif forward_mode.is_draft_extend_v2():
            return ForwardMetadata(
                attn_logits=None,
                attn_lse=None,
                # Must match the per-req query count (num_tokens_per_req) used to
                # build qo_indptr above, else the extend kernel grid is too small
                # for topk > 1 (num_draft_tokens > num_steps+1) and drops query
                # blocks.
                max_extend_len=self._draft_extend_num_tokens_per_req(
                    forward_mode, spec_info
                ),
                num_kv_splits=None,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=self.qo_indptr[: bs + 1],
                custom_mask=None,
                mask_indptr=None,
                windows=self._graph_window_rails(bs, out_cache_locs, with_offsets=True),
            )
        else:
            raise ValueError(f"Invalid forward mode: {forward_mode=} for CUDA Graph.")

    def _apply_cuda_graph_metadata(
        self,
        plan: IterationIds,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
    ) -> None:
        """Shared capture+replay body for the cuda-graph init path.

        Public entry: :py:meth:`init_forward_metadata_out_graph`.
        """
        # NOTE: encoder_lens expected to be zeros or None
        if forward_mode.is_decode_or_idle():
            assert spec_info is None, "Multi-step cuda graph init is not done here."
            _, num_kv_splits_lens = self._update_decode_kv_buffers(
                plan, bs, seq_lens, req_pool_indices
            )
            self.get_num_kv_splits(
                self.cuda_graph_num_kv_splits[:bs],
                num_kv_splits_lens[:bs],
                self.cuda_graph_uneven_batch,
            )
        elif forward_mode.is_target_verify():
            bs = len(req_pool_indices)
            self._update_target_verify_buffers(
                plan, bs, seq_lens, spec_info, req_pool_indices
            )
        elif forward_mode.is_dllm_extend():
            self._update_dllm_buffers(plan, bs, seq_lens, req_pool_indices)
        elif forward_mode.is_draft_extend_v2():
            self._update_draft_extend_buffers(
                plan, bs, seq_lens, forward_mode, spec_info, req_pool_indices
            )
        else:
            raise ValueError(
                f"Invalid forward mode: {forward_mode=} for CUDA Graph replay."
            )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        pass

    @property
    def pack_all_prefix_chunks(self) -> bool:
        """Pack every prefix chunk into one FP8 buffer when capacity allows."""
        return self.use_dense_fp8_chunked_prefill

    @property
    def fuse_prefix_into_extend(self) -> bool:
        """Attend the packed prefix and current chunk in one launch."""
        return self.use_dense_fp8_chunked_prefill

    def prepare_chunked_prefill_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert the current dense MHA chunk once and reuse Q for prefix passes."""
        fp8_dtype = torch.float8_e4m3fn
        output_dtype = q.dtype
        if output_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            output_dtype = torch.bfloat16
        forward_batch._triton_dense_fp8_output_dtype = output_dtype

        if q.dtype != fp8_dtype:
            q = q.to(fp8_dtype)
        if k.dtype != fp8_dtype:
            k = k.to(fp8_dtype)
        if v.dtype != fp8_dtype:
            v = v.to(fp8_dtype)
        return q.contiguous(), k.contiguous(), v.contiguous()

    def pack_prefix_chunk_kv(
        self,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack a materialized dense prefix directly into unit-scale FP8 K/V."""
        from sglang.kernels.ops.attention.mla_kv_pack_quantize_fp8 import (
            mla_kv_pack_quantize_fp8,
        )

        return mla_kv_pack_quantize_fp8(
            k_nope,
            k_pe,
            v,
            fp8_dtype=torch.float8_e4m3fn,
            enable_pdl=False,
        )

    def _can_run_dense_fp8_chunked_mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> bool:
        return (
            self.use_dense_fp8_chunked_prefill
            and forward_batch.attn_attend_prefix_cache is not None
            and self.forward_metadata.custom_mask is None
            and self.forward_metadata.block_boundaries is None
            and q.dtype == torch.float8_e4m3fn
            and k.dtype == torch.float8_e4m3fn
            and v.dtype == torch.float8_e4m3fn
            and layer.tp_q_head_num == 12
            and layer.tp_k_head_num == 12
            and layer.qk_head_dim == 192
            and layer.v_head_dim == 128
            and (layer.sliding_window_size is None or layer.sliding_window_size <= -1)
            and layer.logit_cap <= 0
        )

    def _forward_dense_fp8_chunked_mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """Run current or cached dense FP8 K/V through Triton extend attention."""
        output_dtype = getattr(
            forward_batch, "_triton_dense_fp8_output_dtype", torch.bfloat16
        )
        output = torch.empty(
            (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
            dtype=output_dtype,
            device=q.device,
        )

        prefix_k = getattr(forward_batch, "fused_prefix_k", None)
        if prefix_k is not None:
            # Prefix is non-causal while the current chunk is causal. The
            # extend kernel already implements precisely that two-stage mask.
            prefix_v = forward_batch.fused_prefix_v
            self.extend_attention_fwd(
                q,
                k,
                v,
                output,
                prefix_k,
                prefix_v,
                self.forward_metadata.qo_indptr,
                forward_batch.prefix_chunk_cu_seq_lens[0],
                forward_batch.prefix_dense_kv_indices[: prefix_k.shape[0]],
                None,
                True,
                None,
                self.forward_metadata.max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                page_size=1,
                extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                identity_kv_indices=True,
            )
            return output

        lse = torch.empty(
            (q.shape[0], layer.tp_q_head_num),
            dtype=torch.float32,
            device=q.device,
        )

        if forward_batch.attn_attend_prefix_cache:
            chunk_idx = forward_batch.prefix_chunk_idx
            assert chunk_idx is not None and chunk_idx >= 0
            kv_indptr = forward_batch.prefix_chunk_cu_seq_lens[chunk_idx]
            kv_indices = forward_batch.prefix_dense_kv_indices[: k.shape[0]]
            self.extend_attention_fwd(
                q,
                k[:0],
                v[:0],
                output,
                k,
                v,
                self.forward_metadata.qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                False,
                None,
                self.forward_metadata.max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                lse_extend=lse,
                skip_extend=True,
                page_size=1,
                extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                identity_kv_indices=True,
            )
            # Empty ragged rows are returned as output=0, LSE=-inf, so the
            # portable merge_state operation ignores them exactly.
        else:
            self.extend_attention_fwd(
                q,
                k,
                v,
                output,
                k[:0],
                v[:0],
                self.forward_metadata.qo_indptr,
                forward_batch.mha_empty_kv_indptr,
                self.forward_metadata.kv_indices[:0],
                None,
                True,
                None,
                self.forward_metadata.max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                lse_extend=lse,
                skip_prefix=True,
                page_size=1,
                extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            )

        if forward_batch.mha_return_lse:
            return output, lse
        return output

    def get_fused_kv_write_buffers(self, layer, forward_batch):
        """Where save_kv_cache would store this layer's K/V rows, for a prologue that
        stores them itself (ROCm); None on CUDA, as the base backend."""
        if not _is_hip:
            return None
        return _hip.fused_kv_write_buffers(self, layer, forward_batch)

    def _set_kv_buffer(
        self,
        forward_batch: ForwardBatch,
        layer: RadixAttention,
        loc_info,
        k: torch.Tensor,
        v: torch.Tensor,
        k_scale=None,
        v_scale=None,
    ) -> None:
        # DCP writes to the local physical shard (loc = out_cache_loc //
        # dcp_size) through the masked path so each rank only stores the tokens
        # it owns. Non-DCP keeps the original write loc and plain set_kv_buffer.
        if self.dcp_size > 1:
            # The rank-local slot of a physical loc is physical.
            loc = KVWriteLoc(
                forward_batch.out_cache_loc // self.dcp_size,
                physical=forward_batch.out_cache_loc_is_physical,
            )
            if (
                forward_batch.positions is not None
                and forward_batch.positions.numel() == loc.loc.numel()
            ):
                dcp_kv_mask = forward_batch.positions % self.dcp_size == self.dcp_rank
            else:
                dcp_kv_mask = forward_batch.dcp_kv_mask
            kwargs = {"dcp_kv_mask": dcp_kv_mask}
        else:
            loc = loc_info
            kwargs = {}
        if k_scale is None and v_scale is None:
            self.kv_layers.layer(layer.layer_id).store(layer, loc, k, v, **kwargs)
        else:
            self.kv_layers.layer(layer.layer_id).store(
                layer, loc, k, v, k_scale, v_scale, **kwargs
            )

    def _gfx115_verify_attention(self, q, o, layer, forward_batch) -> bool:
        """Target-verify attention on gfx115x that reads the cached prefix once for the
        whole draft block (the block's K/V are already in the cache). Returns whether it
        ran."""
        from sglang.kernels.ops.attention import verify_attention_gfx1151 as va

        # the token count qo_indptr is built from
        num_tokens_per_req = self._target_verify_num_tokens_per_req(
            forward_batch.spec_info
        )
        k_buffer, v_buffer = self.kv_layers.read(layer.layer_id).kv()
        qv = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        ov = o.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        if not (
            num_tokens_per_req > 0
            and qv.shape[0] % num_tokens_per_req == 0
            and layer.qk_head_dim == layer.v_head_dim
            and va.covered(
                qv,
                ov,
                k_buffer,
                v_buffer,
                num_tokens_per_req,
                layer.tp_q_head_num,
                layer.tp_k_head_num,
                layer.qk_head_dim,
            )
        ):
            return False
        va.verify_attention_gfx1151(
            qv,
            ov,
            k_buffer,
            v_buffer,
            self.req_to_token,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            num_tokens_per_req,
            layer.scaling,
        )
        return True

    def _custom_mask_for_layer(self, layer):
        metadata = self.forward_metadata
        if metadata.custom_mask_sliding_layers_only and (
            layer.sliding_window_size is None or layer.sliding_window_size < 0
        ):
            return None, None
        return metadata.custom_mask, metadata.mask_indptr

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
        score_mod=None,
        aux_tensors=None,
        rel_bias=None,
        return_lse=False,
        rel_bias_scale_after_add=False,
        pack_gqa=None,
        gate_sink=None,
    ):
        """gate_sink=(gate, sinks): Inkling2's o * sigmoid(gate) * sigmoid(lse - sink),
        applied in the relative-bias split-KV reduction; the output is then in q's
        dtype."""
        if _is_hip:
            _hip.check_extend(self, rel_bias, sinks, layer, gate_sink)
        score_mod, aux_tensors = rel_bias_score_mod(rel_bias, score_mod, aux_tensors)
        if (
            k is not None
            and v is not None
            and sinks is None
            and score_mod is None
            and aux_tensors is None
            and self._can_run_dense_fp8_chunked_mha(q, k, v, layer, forward_batch)
        ):
            return self._forward_dense_fp8_chunked_mha(q, k, v, layer, forward_batch)

        # TODO: reuse the buffer across layers
        attn_out = getattr(forward_batch, "_attn_output", None)
        if attn_out is not None:
            o = attn_out
        elif layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q, dtype=getattr(layer, "out_dtype", None) or q.dtype)
        lse = (
            q.new_empty((q.shape[0], layer.tp_q_head_num), dtype=torch.float32)
            if return_lse
            else None
        )

        if k is None and v is None:
            cache_loc = forward_batch.out_cache_loc
            sub_pool = self.kv_layers.route(layer.layer_id).sub_pool
            window_locs = self._window_write_locs()
            if window_locs is not None and sub_pool in window_locs:
                cache_loc = window_locs[sub_pool]
            raw_fp4 = self._get_fp4_block16_raw_kv(layer.layer_id)
            if (
                raw_fp4 is not None
                and forward_batch.forward_mode.is_extend()
                and cache_loc.numel() < raw_fp4[0].shape[0]
            ):
                k_fp4, v_fp4, k_scale, v_scale, out_dtype = raw_fp4
                k, v = self.gather_dequant_fp4_block16_kv(
                    k_fp4,
                    k_scale,
                    v_fp4,
                    v_scale,
                    cache_loc,
                    out_dtype=out_dtype,
                )
            else:
                k_buffer, v_buffer = self.kv_layers.read(layer.layer_id).kv()
                k = k_buffer[cache_loc]
                v = v_buffer[cache_loc]
        elif k is None or v is None:
            raise ValueError("Both k and v should be None or not None")
        else:
            # Save KV cache first (must do this before unified kernel)
            if save_kv_cache:
                loc_info = KVWriteLoc.for_batch(
                    forward_batch,
                    window_locs=self._window_write_locs(),
                )
                if layer.k_scale is None:
                    self._set_kv_buffer(forward_batch, layer, loc_info, k, v)
                elif self.use_mla:
                    # For MLA, scale K manually before storing since MLATokenToKVPool
                    # doesn't accept scale parameters. Clone to protect k from mutation
                    # since it's used later in the attention kernel.
                    k_scaled = (
                        k
                        if layer.k_scale_float == 1.0
                        else k.clone().div_(layer.k_scale)
                    )
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        loc_info,
                        k_scaled,
                        v,
                    )
                else:
                    keep = self.is_gfx950_m31_draft and _hip.stores_kv_as_given(self, k)
                    self._set_kv_buffer(
                        forward_batch,
                        layer,
                        loc_info,
                        # cloned to protect k,v from in-place mutation in set_kv_buffer
                        k if keep else k.clone(),
                        v if keep else v.clone(),
                        layer.k_scale,
                        layer.v_scale,
                    )

        logits_soft_cap = logit_capping_mod(layer.logit_capping_method, layer.logit_cap)

        causal = True
        if (
            layer.is_cross_attention
            or layer.attn_type == AttentionType.ENCODER_ONLY
            or (
                layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL
                and (
                    self.allow_bidirectional_attention_in_extend
                    # A DLLM graph contains complete, fixed-width canvases;
                    # padding adds requests, never tokens inside a canvas.
                    or forward_batch.forward_mode.is_dllm_extend()
                )
            )
        ):
            causal = False

        # Dense one-shot MLA prefill (AttnForwardMethod.MHA_ONE_SHOT): k/v were
        # up-projected out of the latent cache and span prefix + current chunk,
        # so they no longer line up row-for-row with q the way
        # extend_attention_fwd requires. Route to the single-loop dense kernel.
        # A prefix-chunk phase (attn_attend_prefix_cache) also carries a longer
        # k/v, but the dispatcher never hands Triton MHA_CHUNKED_KV.
        if (
            forward_batch.mha_one_shot
            and not forward_batch.attn_attend_prefix_cache
            and k is not None
            and k.shape[0] != q.shape[0]
        ):
            return self._forward_extend_dense_one_shot(
                q,
                k,
                v,
                o,
                layer,
                forward_batch,
                causal,
                logits_soft_cap,
                sinks=sinks,
                score_mod=score_mod,
            )

        if self.dcp_size > 1:
            if score_mod is not None:
                raise NotImplementedError(
                    "DCP Triton extend does not support score_mod"
                )
            return self._forward_extend_dcp(
                q, k, v, layer, forward_batch, causal, logits_soft_cap, sinks
            )

        # Deterministic mode: use unified 1-stage kernel
        if self.enable_deterministic:
            self._forward_extend_unified(
                q,
                o,
                layer,
                forward_batch,
                causal,
                logits_soft_cap,
                sinks,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
                lse=lse,
            )
            return (o, lse) if return_lse else o

        custom_mask, mask_indptr = self._custom_mask_for_layer(layer)

        # Normal mode: use original 2-stage kernel
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            bidirectional_extend = (
                layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL
            )
            sliding_window_size = (
                -1 if bidirectional_extend else layer.sliding_window_size
            )
            kv_indptr, kv_indices, window_kv_offsets = self._window_rail(layer)
            # A null read rail reaches Triton as `None + offsets` and fails as
            # an unreadable IR-build error; say what is actually missing.
            assert kv_indices is not None, (
                f"layer {layer.layer_id} is a sliding-window layer but this "
                "extend forward built no window_kv_indices; every mode that "
                "reaches forward_extend must fill the window rail."
            )
        else:
            sliding_window_size = -1
            kv_indptr = self.forward_metadata.kv_indptr
            kv_indices = self.forward_metadata.kv_indices
            window_kv_offsets = None
        if _is_hip and layer.window_anchor_at_start:
            kv_indptr, kv_indices = _hip.anchored_window_kv(self, layer, forward_batch)
            sliding_window_size, window_kv_offsets = -1, None
        if self.forward_metadata.block_boundaries is not None and (
            not causal
            or sliding_window_size > 0
            or (_is_hip and layer.window_anchor_at_start)
        ):
            raise NotImplementedError(
                "Block-bidirectional attention requires causal full-attention layers."
            )

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        # ROCm DFlash draft block (TARGET_VERIFY on the draft runner): split-KV
        # GQA-packed sliding-window kernel; reads the strided q/k/v directly.
        if (
            self._use_dflash_draft_verify
            and self.verify_mla_draft_fwd is None
            and k is not None
            and v is not None
            and score_mod is None
            and aux_tensors is None
            and self.forward_metadata.custom_mask is None
            and forward_batch.forward_mode.is_target_verify()
            and q.numel() == q.shape[0] * layer.tp_q_head_num * layer.qk_head_dim
        ):
            from sglang.kernels.ops.attention import dflash_draft_swa_verify as _dsv

            q3 = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
            k3 = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
            v3 = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
            k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
            v_buf = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
            if _dsv.can_handle(
                q3,
                k3,
                v3,
                k_buf,
                v_buf,
                self.forward_metadata.qo_indptr,
                self.forward_metadata.max_extend_len,
                causal=causal,
                sinks=sinks,
                logit_cap=logits_soft_cap,
                xai_temperature_len=layer.xai_temperature_len,
                score_mod=score_mod,
                k_scale=k_descale,
                v_scale=v_descale,
            ):
                _dsv.draft_swa_verify_fwd(
                    q3,
                    k3,
                    v3,
                    o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                    k_buf,
                    v_buf,
                    self.forward_metadata.qo_indptr,
                    kv_indptr,
                    kv_indices,
                    self.forward_metadata.max_extend_len,
                    layer.scaling,
                    sliding_window_size,
                    k_scale=k_descale,
                    v_scale=v_descale,
                )
                return o

        if (
            self.use_verify_gfx115
            and forward_batch.forward_mode.is_target_verify()
            and save_kv_cache
            and k is not None
            and causal
            and score_mod is None
            and sinks is None
            and sliding_window_size == -1
            # bf16 KV checkpoints may still load unit k/v scales
            and k_descale == 1.0
            and v_descale == 1.0
            and not logits_soft_cap
            and custom_mask is None
            and not (
                self.use_sliding_window_kv_pool
                and self.kv_layers.route(layer.layer_id).sub_pool
                == IdSpaceKind.SLIDING_WINDOW
            )
            and self._gfx115_verify_attention(q, o, layer, forward_batch)
        ):
            return o

        # Split-KV EAGLE-verify fast path (Triton, gfx95 and CUDA). On target-verify
        # (topk=1 causal chain), run the bandwidth-efficient split-KV kernel
        # instead of the serial-prefix extend kernel. verify_splitkv_fwd()
        # returns True if it ran (o written), or False for any case it cannot
        # serve bit-equivalently (its can_handle() gates on non-causal /
        # sliding-window / ragged / topk>1), so we fall through to
        # extend_attention_fwd below. Correctness is never at risk.
        # Route target-verify to the grouped-head kernel when eligible, else the
        # per-head split-KV kernel.
        verify_options = {}
        if self.verify_mla_draft_fwd is not None:
            verify_fwd = self.verify_mla_draft_fwd
            verify_options = {"bf16_dot": self.draft_bf16_dot}
        elif self.use_verify_shared_kv:
            verify_fwd = self.verify_shared_kv_fwd
        elif self.use_verify_splitkv:
            verify_fwd = self.verify_splitkv_fwd
        else:
            verify_fwd = None
        if (
            verify_fwd is not None
            and score_mod is None
            and forward_batch.forward_mode.is_target_verify()
            and verify_fwd(
                q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                # the grouped-head kernel reads the draft rows through their strides
                k if self.use_verify_shared_kv else k.contiguous(),
                v if self.use_verify_shared_kv else v.contiguous(),
                o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                self.kv_layers.read(layer.layer_id).key(),
                self.kv_layers.read(layer.layer_id).value(),
                self.forward_metadata.qo_indptr,
                kv_indptr,
                kv_indices,
                custom_mask,
                causal,
                mask_indptr,
                self.forward_metadata.max_extend_len,
                k_descale,
                v_descale,
                layer.scaling,
                logit_cap=logits_soft_cap,
                sliding_window_size=sliding_window_size,
                sinks=sinks,
                window_kv_offsets=window_kv_offsets,
                xai_temperature_len=layer.xai_temperature_len,
                max_bs=self.req_to_token_pool.size,
                **verify_options,
            )
        ):
            return o

        if _is_hip and _hip.takes_rel_extend(self, rel_bias, sinks, layer):
            o = _hip.forward_rel_extend(
                self,
                q,
                k,
                v,
                o,
                lse,
                rel_bias,
                layer,
                kv_indptr,
                kv_indices,
                sliding_window_size,
                causal,
                gate_sink=gate_sink,
            )
            return (o, lse) if return_lse else o

        if _is_hip and _hip.takes_draft_block(
            self,
            layer,
            rel_bias,
            score_mod,
            sinks,
            logits_soft_cap,
            sliding_window_size,
        ):
            _hip.forward_draft_block(
                self, q, k, v, o, lse, layer, kv_indptr, kv_indices, causal
            )
            return (o, lse) if return_lse else o

        (
            k_buffer,
            v_buffer,
            extend_kv_indices,
            extend_page_size,
            extend_identity_kv_indices,
        ) = self._read_extend_kv_for_indices(
            layer.layer_id,
            kv_indices,
            forward_batch.forward_mode,
            kv_indptr=kv_indptr,
            allow_identity_indices=self.dllm_attention is None,
        )
        self._forward_extend_kernel(
            layer,
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            k.contiguous() if self.dllm_attention is None else k,
            v.contiguous() if self.dllm_attention is None else v,
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            k_buffer,
            v_buffer,
            self.forward_metadata.qo_indptr,
            kv_indptr,
            extend_kv_indices,
            custom_mask,
            causal,
            mask_indptr,
            self.forward_metadata.max_extend_len,
            k_descale,
            v_descale,
            layer.scaling,
            logit_cap=logits_soft_cap,
            sliding_window_size=sliding_window_size,
            sinks=sinks,
            window_kv_offsets=window_kv_offsets,
            xai_temperature_len=layer.xai_temperature_len,
            page_size=extend_page_size,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            bf16_dot=self.draft_bf16_dot,
            **({"identity_kv_indices": True} if extend_identity_kv_indices else {}),
            **({"lse_extend": lse} if lse is not None else {}),
        )
        return (o, lse) if return_lse else o

    @staticmethod
    def _extract_fp4_block16_view_spec(
        view: object,
    ) -> Optional[Tuple[torch.dtype, bool, int]]:
        if not getattr(view, "is_quantized_kv_cache", False):
            return None
        quant_method = getattr(view, "quant_method", None)
        if (
            not isinstance(quant_method, FP4MXBlock16KVCacheMethod)
            or not quant_method.needs_plain_kv_dequant_read()
            or not hasattr(view, "get_raw_kv_buffer")
        ):
            return None
        out_dtype = quant_method.plain_attention_kv_dtype() or torch.bfloat16
        has_transfer_counter = hasattr(view, "layer_transfer_counter")
        start_layer = getattr(view, "start_layer", 0)
        return out_dtype, has_transfer_counter, start_layer

    @staticmethod
    def _is_flat_fp4_block16_layout(
        k_fp4: torch.Tensor,
        v_fp4: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> bool:
        if (
            not (
                k_fp4.is_cuda and v_fp4.is_cuda and k_scale.is_cuda and v_scale.is_cuda
            )
            or k_fp4.ndim != 3
            or v_fp4.ndim != 3
            or k_fp4.shape[0] != v_fp4.shape[0]
            or k_fp4.shape[1] != v_fp4.shape[1]
            or k_fp4.stride(2) != 1
            or v_fp4.stride(2) != 1
        ):
            return False
        pool_size, head_num, half_dk = k_fp4.shape
        half_dv = v_fp4.shape[2]
        if half_dk % 8 != 0 or half_dv % 8 != 0:
            return False
        for scale, half_d in ((k_scale, half_dk), (v_scale, half_dv)):
            groups = half_d // 8
            if scale.ndim == 3:
                if scale.shape != (pool_size, head_num, groups) or scale.stride(2) != 1:
                    return False
            elif scale.ndim == 2:
                if (
                    scale.shape != (pool_size, head_num * groups)
                    or scale.stride(1) != 1
                ):
                    return False
            else:
                return False
        return True

    def _refresh_fp4_block16_kv_cache(self) -> None:
        pool = self.token_to_kv_pool
        self._fp4_block16_kv_pool = pool
        self._fp4_block16_fallback_logged = False
        if pool is None or self.use_mla:
            self._fp4_block16_kv_enabled = False
            self._fp4_block16_view_specs = MappingProxyType({})
            return
        router = getattr(pool, "layer_router", None)
        views = getattr(router, "_views", None)
        candidate_views = (
            tuple(views.values()) if isinstance(views, Mapping) else (pool,)
        )
        specs: Dict[int, Tuple[torch.dtype, bool, int]] = {}
        for view in candidate_views:
            spec = self._extract_fp4_block16_view_spec(view)
            if spec is not None:
                specs[id(view)] = spec
        self._fp4_block16_view_specs = specs
        self._fp4_block16_kv_enabled = bool(specs)

    def _get_fp4_block16_raw_kv(self, layer_id: int):
        """Return raw packed FP4-MX block-16 KV buffers when plain reads would
        otherwise dequantize the entire KV pool.

        Gated on the actual flat 3D CUDA token-row layout (works for both
        ``page_size == 1`` and ``page_size > 1`` because ``FP4MXBlock16KVCacheMethod``
        stores flat token rows and ``pack_read_stream`` emits flat token IDs).
        """
        if self.token_to_kv_pool is not self._fp4_block16_kv_pool:
            self._refresh_fp4_block16_kv_cache()
        if not self._fp4_block16_kv_enabled:
            return None
        kv_layer = self.kv_layers.read(layer_id)
        view = kv_layer.view
        spec = self._fp4_block16_view_specs.get(id(view))
        if spec is None:
            return None
        out_dtype, has_transfer_counter, start_layer = spec
        if has_transfer_counter:
            counter = view.layer_transfer_counter
            if counter is not None:
                counter.wait_until(kv_layer.view_layer_id - start_layer)
        k_fp4, v_fp4, k_scale, v_scale = view.get_raw_kv_buffer(kv_layer.view_layer_id)
        if not self._is_flat_fp4_block16_layout(k_fp4, v_fp4, k_scale, v_scale):
            if not self._fp4_block16_fallback_logged:
                self._fp4_block16_fallback_logged = True
                logger.warning(
                    "Falling back to full-pool FP4-MX KV dequantization due to "
                    "unsupported raw KV layout (k_fp4=%s, v_fp4=%s, "
                    "k_scale=%s, v_scale=%s).",
                    tuple(k_fp4.shape),
                    tuple(v_fp4.shape),
                    tuple(k_scale.shape),
                    tuple(v_scale.shape),
                )
            return None
        return k_fp4, v_fp4, k_scale, v_scale, out_dtype

    def _read_extend_kv_for_indices(
        self,
        layer_id: int,
        kv_indices: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        kv_indptr: Optional[torch.Tensor] = None,
        allow_identity_indices: bool = False,
    ):
        raw_fp4 = self._get_fp4_block16_raw_kv(layer_id)
        if (
            raw_fp4 is not None
            and forward_mode.is_extend()
            and kv_indices.numel() < raw_fp4[0].shape[0]
        ):
            k_fp4, v_fp4, k_scale, v_scale, out_dtype = raw_fp4
            compact_k, compact_v = self.gather_dequant_fp4_block16_kv(
                k_fp4,
                k_scale,
                v_fp4,
                v_scale,
                kv_indices,
                kv_indptr=kv_indptr,
                out_dtype=out_dtype,
            )
            if allow_identity_indices:
                return compact_k, compact_v, kv_indices, 1, True
            compact_indices = torch.arange(
                kv_indices.numel(), dtype=kv_indices.dtype, device=kv_indices.device
            )
            return compact_k, compact_v, compact_indices, 1, False
        kv_layer = self.kv_layers.read(layer_id)
        return kv_layer.key(), kv_layer.value(), kv_indices, self.page_size, False

    def _forward_extend_kernel(self, layer, *args, **kwargs):
        if self.dllm_attention is not None:
            return self.dllm_attention.forward_extend(layer, *args, **kwargs)
        if self.forward_metadata.block_boundaries is not None:
            kwargs["block_boundaries"] = self.forward_metadata.block_boundaries
        return self.extend_attention_fwd(*args, **kwargs)

    def _dense_one_shot_kv_indptr_for(self, forward_batch: ForwardBatch):
        """Cumulative full sequence lengths addressing the one-shot K/V rows.

        The MHA one-shot K/V is gathered with fetch_mha_one_shot_kv_indices(),
        which lays sequences out back to back at their full seq_len -- so the
        row offsets are cumsum(seq_lens), not the prefix-only kv_indptr that
        forward_metadata carries for the paged extend path.
        """
        if self._dense_one_shot_kv_indptr is None:
            bs = forward_batch.batch_size
            kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=self.device)
            kv_indptr[1:] = torch.cumsum(forward_batch.seq_lens[:bs], dim=0)
            self._dense_one_shot_kv_indptr = kv_indptr
        return self._dense_one_shot_kv_indptr

    def _forward_extend_dense_one_shot(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
        logits_soft_cap: float,
        sinks: Optional[torch.Tensor] = None,
        score_mod=None,
    ):
        # Guarded rather than silently fallen back on: dropping to
        # extend_attention_fwd with a longer-than-q k/v would read the wrong
        # rows and quietly return wrong numbers.
        if self.forward_metadata.block_boundaries is not None:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support block-bidirectional masks"
            )
        if sinks is not None or score_mod is not None:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support sinks/score_mod"
            )
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support sliding windows"
            )
        if layer.k_scale is not None or layer.v_scale is not None:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support KV descales"
            )
        if layer.xai_temperature_len is not None and layer.xai_temperature_len > 0:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support xai temperature"
            )

        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view(-1, layer.tp_k_head_num, layer.v_head_dim)

        if self.can_use_dense_prefill_fp8(
            q, k, v, is_causal=causal, logit_cap=logits_soft_cap
        ):
            # Cast Q, K and V separately, matching the zero-prefix FP8 gate in
            # extend_attention_fwd (and Aiter's opt-in behavior).
            q = q.to(torch.float8_e4m3fn)
            k = k.to(torch.float8_e4m3fn)
            v = v.to(torch.float8_e4m3fn)

        self.dense_prefill_attention_fwd(
            q,
            k.contiguous(),
            v.contiguous(),
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            self.forward_metadata.qo_indptr,
            self._dense_one_shot_kv_indptr_for(forward_batch),
            self.forward_metadata.max_extend_len,
            sm_scale=layer.scaling,
            logit_cap=logits_soft_cap,
            is_causal=causal,
        )
        return o

    def _forward_extend_dcp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
        logits_soft_cap: float,
        sinks: Optional[torch.Tensor],
    ):
        if sinks is not None:
            raise NotImplementedError("DCP Triton extend does not support sinks")
        if self.forward_metadata.custom_mask is not None:
            raise NotImplementedError("DCP Triton extend does not support custom masks")
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            if self.mla_dcp_window_verify is not None:
                return self.mla_dcp_window_verify.forward(
                    q, layer, forward_batch, causal
                )
            raise NotImplementedError(
                "DCP Triton extend does not support sliding window"
            )

        group = get_parallel().dcp_group
        q_local = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        total_tokens, local_heads, _ = q_local.shape

        kv_indptr = self.forward_metadata.kv_indptr
        kv_indices = self.forward_metadata.kv_indices
        max_extend_len = self.forward_metadata.max_extend_len

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        k_buffer = self.kv_layers.read(layer.layer_id).key()
        v_buffer = self.kv_layers.read(layer.layer_id).value()

        current_out = torch.zeros(
            (total_tokens, local_heads, layer.v_head_dim),
            device=q.device,
            dtype=torch.float32,
        )
        current_lse = torch.full(
            (total_tokens, local_heads),
            -float("inf"),
            device=q.device,
            dtype=torch.float32,
        )

        # Select the replicated K/V heads matching this rank's Q shard into
        # separate locals so `k`/`v` keep the full `layer.tp_k_head_num` head
        # count for `empty_k`/`empty_v` in the prefix attention pass below.
        if k.numel() > 0:
            if layer.tp_k_head_num > 1:
                kv_head_start = (
                    group.rank_in_group * layer.tp_k_head_num // group.world_size
                )
                kv_head_end = max(
                    (group.rank_in_group + 1) * layer.tp_k_head_num // group.world_size,
                    kv_head_start + 1,
                )
                k_local = k[:, kv_head_start:kv_head_end]
                v_local = v[:, kv_head_start:kv_head_end]
            else:
                k_local = k
                v_local = v

            empty_kv_indptr = torch.zeros_like(kv_indptr)
            self.extend_attention_fwd(
                q_local,
                k_local.contiguous(),
                v_local.contiguous(),
                current_out,
                k_buffer,
                v_buffer,
                self.forward_metadata.qo_indptr,
                empty_kv_indptr,
                kv_indices[:0],
                None,
                causal,
                None,
                max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                logit_cap=logits_soft_cap,
                xai_temperature_len=layer.xai_temperature_len,
                lse_extend=current_lse,
                skip_prefix=True,
            )

        if kv_indices.numel() == 0:
            return current_out.reshape(-1, layer.tp_q_head_num * layer.v_head_dim).to(
                q.dtype
            )

        # Prefix KV is sharded across DCP ranks, so compute each rank's
        # partial attention with all gathered query heads and merge by LSE.
        q_all = group.all_gather(q_local, dim=1).contiguous()
        total_heads = q_all.shape[1]
        prefix_out = torch.zeros(
            (total_tokens, total_heads, layer.v_head_dim),
            device=q.device,
            dtype=torch.float32,
        )
        prefix_lse = torch.full(
            (total_tokens, total_heads),
            -float("inf"),
            device=q.device,
            dtype=torch.float32,
        )
        empty_k = k[:0].contiguous()
        empty_v = v[:0].contiguous()
        self.extend_attention_fwd(
            q_all,
            empty_k,
            empty_v,
            prefix_out,
            k_buffer,
            v_buffer,
            self.forward_metadata.qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            False,
            None,
            max_extend_len,
            k_descale,
            v_descale,
            sm_scale=layer.scaling,
            logit_cap=logits_soft_cap,
            xai_temperature_len=layer.xai_temperature_len,
            lse_extend=prefix_lse,
            skip_extend=True,
        )

        prefix_out, prefix_lse = cp_lse_ag_out_rs_mha(
            prefix_out, prefix_lse, group, return_lse=True
        )
        final_lse = torch.logaddexp(prefix_lse, current_lse)
        prefix_scale = torch.exp(prefix_lse - final_lse).unsqueeze(-1)
        current_scale = torch.exp(current_lse - final_lse).unsqueeze(-1)
        prefix_scale = torch.nan_to_num(prefix_scale, nan=0.0, posinf=0.0, neginf=0.0)
        current_scale = torch.nan_to_num(current_scale, nan=0.0, posinf=0.0, neginf=0.0)
        out = prefix_out * prefix_scale + current_out * current_scale
        return out.reshape(-1, layer.tp_q_head_num * layer.v_head_dim).to(q.dtype)

    def _forward_extend_unified(
        self,
        q: torch.Tensor,
        o: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
        logits_soft_cap: float,
        sinks: Optional[torch.Tensor],
        score_mod=None,
        aux_tensors=None,
        lse=None,
    ):
        """
        Unified 1-stage extend attention for deterministic inference.
        Both prefix and extend KV are accessed through unified kv_indices;
        lse, when given, receives each query row's log-sum-exp.
        """
        bs = forward_batch.batch_size

        # Determine sliding window settings
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            bidirectional_extend = (
                layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL
            )
            sliding_window_size = (
                -1 if bidirectional_extend else layer.sliding_window_size
            )
            # Note: for unified kernel, we use full kv_indptr (not window)
            rail = self._window_rail_of(layer)
            prefix_kv_indptr = None if rail is None else rail.kv_indptr
            prefix_kv_indices = None if rail is None else rail.kv_indices
            # Compute window start positions (absolute position of first key in window)
            # window_start_pos = seq_len - window_len
            window_kv_lens = prefix_kv_indptr[1 : bs + 1] - prefix_kv_indptr[:bs]
            if forward_batch.extend_prefix_lens is not None:
                window_start_pos = (
                    forward_batch.extend_prefix_lens[:bs] - window_kv_lens
                )
            elif forward_batch.forward_mode.is_target_verify():
                window_start_pos = forward_batch.seq_lens[:bs] - window_kv_lens
            else:
                window_start_pos = None
            # The padding is masked only by the sliding-window mask, so a layer
            # that attends bidirectionally keeps the unpadded list.
            if (
                sliding_window_size > 0
                and rail is not None
                and rail.aligned_kv_indptr is not None
            ):
                prefix_kv_indptr = rail.aligned_kv_indptr
                prefix_kv_indices = rail.aligned_kv_indices
                window_start_pos = forward_batch.extend_prefix_lens[:bs] - (
                    prefix_kv_indptr[1 : bs + 1] - prefix_kv_indptr[:bs]
                )
        else:
            sliding_window_size = -1
            prefix_kv_indptr = self.forward_metadata.kv_indptr
            prefix_kv_indices = self.forward_metadata.kv_indices
            window_start_pos = None

        extend_kv_indices = forward_batch.out_cache_loc
        window_locs = self._window_write_locs() or {}
        sub_pool = self.kv_layers.route(layer.layer_id).sub_pool
        if (
            layer.sliding_window_size is not None
            and layer.sliding_window_size > -1
            and sub_pool in self.window_write_sub_pools
        ):
            extend_kv_indices = window_locs.get(sub_pool)
            assert extend_kv_indices is not None, (
                "window-layer extend before the metadata carried a "
                "sliding-window write loc"
            )

        # Capture batches may not have a spec_info, so use the attention
        # metadata's resolved uniform verify width when extend lengths are absent.
        if forward_batch.extend_seq_lens is None:
            if not forward_batch.forward_mode.is_target_verify():
                raise RuntimeError(
                    "extend_seq_lens is None outside TARGET_VERIFY mode."
                )
            extend_seq_lens = torch.full(
                (bs,),
                self.forward_metadata.max_extend_len,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            extend_seq_lens = forward_batch.extend_seq_lens

        if forward_batch.extend_start_loc is None:
            extend_start_loc = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=self.device),
                    torch.cumsum(extend_seq_lens[:-1], dim=0),
                ]
            )
        else:
            extend_start_loc = forward_batch.extend_start_loc

        unified_kv_indptr, unified_kv_indices, prefix_lens = (
            self.build_unified_kv_indices(
                prefix_kv_indptr,
                prefix_kv_indices,
                extend_start_loc,
                extend_seq_lens,
                extend_kv_indices,
                bs,
            )
        )

        # Convert prefix_lens to int32 for the kernel
        prefix_lens = prefix_lens.to(torch.int32)

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        custom_mask, mask_indptr = self._custom_mask_for_layer(layer)
        if _is_hip:
            aux_tensors = _hip.unified_window_aux(aux_tensors, sliding_window_size)

        # Call unified kernel
        k_buffer, v_buffer, unified_kv_indices, unified_page_size, _ = (
            self._read_extend_kv_for_indices(
                layer.layer_id,
                unified_kv_indices,
                forward_batch.forward_mode,
                kv_indptr=unified_kv_indptr,
                allow_identity_indices=False,
            )
        )
        self.extend_attention_fwd_unified(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            k_buffer,
            v_buffer,
            k_descale,
            v_descale,
            self.forward_metadata.qo_indptr,
            unified_kv_indptr,
            unified_kv_indices,
            prefix_lens,
            self.forward_metadata.max_extend_len,
            custom_mask=custom_mask,
            mask_indptr=mask_indptr,
            sm_scale=layer.scaling,
            logit_cap=logits_soft_cap,
            is_causal=causal,
            sliding_window_size=sliding_window_size,
            sinks=sinks,
            window_start_pos=window_start_pos,
            xai_temperature_len=layer.xai_temperature_len,
            page_size=unified_page_size,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            lse=lse,
        )

        return o

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
        score_mod=None,
        aux_tensors=None,
        rel_bias=None,
        return_lse=False,
        rel_bias_scale_after_add=False,
        pack_gqa=None,
        gate_sink=None,
    ):
        """gate_sink=(gate, sinks): Inkling2's o * sigmoid(gate) * sigmoid(lse - sink),
        applied in the split reduction; the output is then in q's dtype."""
        score_mod, aux_tensors = rel_bias_score_mod(rel_bias, score_mod, aux_tensors)
        # During torch.compile, there is a bug in rotary_emb that causes the
        # output value to have a 3D tensor shape. This reshapes the output correctly.
        q = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)

        # TODO: reuse the buffer across layers
        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(
                q,
                dtype=q.dtype
                if gate_sink
                else getattr(layer, "out_dtype", None) or q.dtype,
            )

        logits_soft_cap = logit_capping_mod(layer.logit_capping_method, layer.logit_cap)

        if save_kv_cache:
            if self.is_draft_runner and forward_batch.spec_info is not None:
                # KVWriteLoc keeps a longer window loc's prefix, but a draft step's
                # slice of the window is not a prefix of it.
                for name, loc in (self._window_write_locs() or {}).items():
                    assert loc.shape[0] == forward_batch.out_cache_loc.shape[0], (
                        f"draft step window write ids of {name} have "
                        f"{loc.shape[0]} entries for "
                        f"{forward_batch.out_cache_loc.shape[0]} tokens"
                    )
            if self.use_mla:
                if layer.k_scale is not None and layer.k_scale_float != 1.0:
                    # MLATokenToKVPool doesn't accept scale parameters; k is unused
                    # after this point in decode, so scale in place.
                    k.div_(layer.k_scale)
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_batch(
                        forward_batch,
                        window_locs=self._window_write_locs(),
                    ),
                    k,
                    v,
                )
            else:
                self._set_kv_buffer(
                    forward_batch,
                    layer,
                    KVWriteLoc.for_batch(
                        forward_batch,
                        window_locs=self._window_write_locs(),
                    ),
                    k,
                    v,
                    layer.k_scale,
                    layer.v_scale,
                )

        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            kv_indptr, kv_indices, _ = self._window_rail(layer)
            # A null read rail reaches Triton as `None + offsets` and fails as
            # an unreadable IR-build error; say what is actually missing.
            assert kv_indices is not None, (
                f"layer {layer.layer_id} is a sliding-window layer but this "
                "forward built no window_kv_indices; a multi-step draft gets the "
                "per-step window rail whenever its model has a window "
                "(TritonMultiStepDraftBackend.window_rail)."
            )
        else:
            kv_indptr = self.forward_metadata.kv_indptr
            kv_indices = self.forward_metadata.kv_indices

        if _is_hip and self.enable_deterministic and rel_bias is not None:
            return _hip.forward_decode_unified(
                self,
                q,
                o,
                layer,
                forward_batch,
                kv_indptr,
                kv_indices,
                logits_soft_cap,
                sinks,
                score_mod,
                aux_tensors,
                return_lse,
            )

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        # Select the correctly-sized attn_logits buffer for this layer.
        # The triton kernel's // Lv stride trick requires attn_logits.shape[-1]
        # to exactly match the layer's v_head_dim.
        attn_logits = self.forward_metadata.extra_attn_logits.get(
            layer.v_head_dim, self.forward_metadata.attn_logits
        )

        # Resolve Work-Centric (Lean) Attention activation. In auto mode (None) the decision
        # depends on whether this forward is a CUDA-graph capture: during capture seq_lens are
        # the fill value (1), so the seq-len gate would always bake the standard kernel and Lean
        # would never activate on the default path. There we key the bake on capture-time-known
        # signals (batch, head-tiles, is_mla) via lean_capture_policy -- Lean's fixed persistent
        # grid still adapts to raggedness on-device at replay. In eager decode, real seq_lens
        # are known, so lean_decode_seqlen_gate uses them. Deterministic inference
        # always requires the batch-invariant standard path.
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if self.enable_deterministic or return_lse or gate_sink is not None:
            enable_lean = False
        else:
            enable_lean = self.enable_lean_attention
            if enable_lean is None:
                kv_group_num = layer.tp_q_head_num // layer.tp_k_head_num
                is_mla = layer.qk_head_dim != layer.v_head_dim
                if get_is_capture_mode():
                    enable_lean = self._lean_capture_policy(
                        layer.tp_q_head_num,
                        kv_group_num,
                        forward_batch.batch_size,
                        is_mla,
                    )
                else:
                    enable_lean = self._lean_decode_seqlen_gate(
                        layer.tp_q_head_num,
                        kv_group_num,
                        forward_batch.batch_size,
                        forward_batch.seq_lens_sum,
                        is_mla,
                    )

        if self.dcp_size > 1:
            if score_mod is not None:
                raise NotImplementedError(
                    "DCP Triton decode does not support score_mod"
                )
            group = get_parallel().dcp_group
            with use_symmetric_memory(group):
                q_for_decode = q.view(
                    -1, layer.tp_q_head_num, layer.qk_head_dim
                ).contiguous()
            q_for_decode = group.all_gather(q_for_decode, dim=1).contiguous()
            o_for_decode = torch.empty(
                (q_for_decode.shape[0], q_for_decode.shape[1], layer.v_head_dim),
                dtype=torch.float32,
                device=q.device,
            )
            self.forward_metadata.attn_lse.fill_(-float("inf"))
            self.decode_attention_fwd(
                q_for_decode,
                self.kv_layers.read(layer.layer_id).key(),
                self.kv_layers.read(layer.layer_id).value(),
                o_for_decode,
                kv_indptr,
                kv_indices,
                attn_logits,
                self.forward_metadata.attn_lse,
                self.forward_metadata.num_kv_splits,
                self.max_kv_splits,
                layer.scaling,
                k_descale,
                v_descale,
                logit_cap=logits_soft_cap,
                sinks=sinks,
                xai_temperature_len=layer.xai_temperature_len,
                enable_lean=enable_lean,
                lean_Mp=self.forward_metadata.lean_Mp,
                lean_Lp=self.forward_metadata.lean_Lp,
                lean_Op=self.forward_metadata.lean_Op,
                lean_locks=self.forward_metadata.lean_locks,
                uneven_batch=self.forward_metadata.uneven_batch,
                stop_at_request_splits=self.enable_deterministic,
            )
            local_lse = torch.logsumexp(
                self.forward_metadata.attn_lse[
                    : q_for_decode.shape[0], : q_for_decode.shape[1], :
                ],
                dim=-1,
            )
            o = cp_lse_ag_out_rs_mha(o_for_decode, local_lse, group)
            return o.reshape(-1, layer.tp_q_head_num * layer.v_head_dim).to(q.dtype)

        lse = (
            q.new_empty((q.shape[0], layer.tp_q_head_num), dtype=torch.float32)
            if return_lse
            else None
        )
        attn_lse = self.forward_metadata.attn_lse
        num_kv_splits = self.forward_metadata.num_kv_splits
        max_kv_splits = self.max_kv_splits
        if self.decode_split_min_tokens and not enable_lean:
            # Sliding-window layers take the splits of their window lengths. The
            # launch covers this batch's bound; views keep the buffers' strides.
            if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
                num_kv_splits, max_kv_splits = _hip.window_num_kv_splits(
                    self, layer, kv_indptr, q.shape[0]
                )
            else:
                max_kv_splits = _hip.decode_split_bound(self, q.shape[0])
            attn_logits = attn_logits[:, :, :max_kv_splits]
            attn_lse = attn_lse[:, :, :max_kv_splits]
        raw_fp4 = self._get_fp4_block16_raw_kv(layer.layer_id)
        if raw_fp4 is not None and not self.use_mla:
            k_fp4, v_fp4, k_scale_buf, v_scale_buf, out_dtype = raw_fp4
            self.decode_attention_fp4_block16_fwd(
                q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                k_fp4,
                k_scale_buf,
                v_fp4,
                v_scale_buf,
                o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                kv_indptr,
                kv_indices,
                attn_logits,
                attn_lse,
                num_kv_splits,
                max_kv_splits,
                layer.scaling,
                k_descale,
                v_descale,
                kv_dtype=out_dtype,
                logit_cap=logits_soft_cap,
                sinks=sinks,
                xai_temperature_len=layer.xai_temperature_len,
                use_pdl=self.use_pdl,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
                stop_at_request_splits=self.enable_deterministic,
                lse_out=lse,
                gate_sink=gate_sink,
            )
            return (o, lse) if return_lse else o

        self.decode_attention_fwd(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            self.kv_layers.read(layer.layer_id).key(),
            self.kv_layers.read(layer.layer_id).value(),
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            layer.scaling,
            k_descale,
            v_descale,
            logit_cap=logits_soft_cap,
            sinks=sinks,
            xai_temperature_len=layer.xai_temperature_len,
            has_mla=self.use_mla,
            use_pdl=self.use_pdl,
            page_size=self.page_size,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            enable_lean=enable_lean,
            lean_Mp=self.forward_metadata.lean_Mp,
            lean_Lp=self.forward_metadata.lean_Lp,
            lean_Op=self.forward_metadata.lean_Op,
            lean_locks=self.forward_metadata.lean_locks,
            uneven_batch=self.forward_metadata.uneven_batch,
            stop_at_request_splits=self.enable_deterministic,
            lse_out=lse,
            gate_sink=gate_sink,
        )
        return (o, lse) if return_lse else o


class TritonMultiStepDraftBackend:
    """
    Wrap multiple triton attention backends as one for multiple consecutive
    draft decoding steps.
    """

    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        max_bs = model_runner.req_to_token_pool.size * self.topk
        self.kv_indptr = torch.zeros(
            (
                self.speculative_num_steps,
                max_bs + 1,
            ),
            dtype=torch.int32,
            device=model_runner.device,
        )
        self.attn_backends: List[TritonAttnBackend] = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                TritonAttnBackend(
                    model_runner,
                    skip_prefill=True,
                    kv_indptr_buf=self.kv_indptr[i],
                )
            )
        self.num_head = (
            model_runner.model_config.get_max_num_attention_heads()
            // get_parallel().attn_tp_size
        )
        self.device = model_runner.device
        # Cached variables for generate_draft_decode_kv_indices
        self.max_kv_len = self.attn_backends[0].max_kv_len
        self.page_size = get_schedule().page_size
        self.draft_window_size, self.draft_sink_size = resolve_draft_decode_window(
            model_runner
        )
        if self.draft_window_size:
            for step, backend in enumerate(self.attn_backends):
                backend.draft_sink_tokens = self.draft_sink_size
                backend.draft_suffix_tokens = self.draft_window_size + step
        self.runner_ids = model_runner.runner_ids
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        # Each draft step's window layers read a window-clipped rail of their
        # own: the draft's chain is not part of the committed prefix yet.
        self.sliding_window_size = model_runner.sliding_window_size
        self.window_rail = (
            self.sliding_window_size is not None and self.sliding_window_size > 0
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

    def common_template(
        self,
        forward_batch: ForwardBatch,
        kv_indices_buffer: Optional[torch.Tensor],
        call_fn: int,
        window_kv_indices_buffer: Optional[torch.Tensor] = None,
    ):
        graph = kv_indices_buffer is None
        if graph:
            kv_indices_buffer = self.cuda_graph_kv_indices
        if window_kv_indices_buffer is None:
            window_kv_indices_buffer = self.cuda_graph_window_kv_indices

        num_seqs = forward_batch.batch_size
        bs = self.topk * num_seqs
        seq_lens_sum = forward_batch.seq_lens_sum
        if seq_lens_sum is None:
            # seq_lens_sum here only slice-clamps a preallocated kv_indices buffer;
            # over-estimate is safe. Use a static UB to skip the per-iter .sum().item() D2H.
            seq_lens_sum = num_seqs * self.max_kv_len

        src = self.runner_ids.read_source(
            forward_batch.iteration_ids,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=num_seqs,
        )
        generate_draft_decode_kv_indices[
            (self.speculative_num_steps, num_seqs, self.topk)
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
                window=self.sliding_window_size,
            )

        if call_fn is None:
            return

        for i in range(self.speculative_num_steps - 1):
            forward_batch.spec_info.kv_indptr = self.kv_indptr[i, : bs + 1]
            # During capture seq_lens_sum only describes the warmup rows.
            # Replay can fill the entire backing slice at the same address.
            # The live length always comes from this step's indptr.
            step_ids = kv_indices_buffer[i]
            if not graph:
                step_ids = step_ids[
                    : draft_kv_indices_used_len(seq_lens_sum, self.topk, bs, i + 1)
                ]
            forward_batch.spec_info.kv_indices = step_ids
            if self.window_rail:
                forward_batch.spec_info.window_kv_indptr = self.window_kv_indptr[
                    i, : bs + 1
                ]
                forward_batch.spec_info.window_kv_indices = window_kv_indices_buffer[i][
                    : bs * self.sliding_window_size
                ]
            call_fn(i, forward_batch)

    def _step_writes(self, forward_batch, step: int):
        return draft_step_writes(
            forward_batch,
            step,
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            enabled=self.attn_backends[step].use_sliding_window_kv_pool,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        kv_indices_width = draft_kv_indices_buffer_width(
            forward_batch.batch_size, self.topk, self.max_kv_len
        )
        kv_indices = torch.empty(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int64,
            device=self.device,
        )
        window_kv_indices = None
        if self.window_rail:
            # zeros, not empty: a static pool translates the whole row.
            window_kv_indices = torch.zeros(
                (
                    self.speculative_num_steps,
                    forward_batch.batch_size * self.topk * self.sliding_window_size,
                ),
                dtype=torch.int64,
                device=self.device,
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
        kv_indices_width = draft_kv_indices_buffer_width(
            max_bs, self.topk, self.max_kv_len
        )
        self.cuda_graph_kv_indices = torch.zeros(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int64,
            device=self.device,
        )
        self.cuda_graph_num_kv_splits = torch.full(
            (max_num_tokens,),
            self.attn_backends[0].max_kv_splits,
            dtype=torch.int32,
            device=self.device,
        )
        if self.window_rail:
            self.cuda_graph_window_kv_indices = torch.zeros(
                (
                    self.speculative_num_steps,
                    max_bs * self.topk * self.sliding_window_size,
                ),
                dtype=torch.int64,
                device=self.device,
            )

        # Draft steps run sequentially on the same CUDA stream inside one graph,
        # so all step backends can safely reuse step 0's decode partial buffers.
        shared_kwargs: dict = {}
        for i in range(self.speculative_num_steps - 1):
            backend = self.attn_backends[i]
            backend.init_cuda_graph_state(
                max_bs,
                max_num_tokens,
                kv_indices_buf=self.cuda_graph_kv_indices[i],
                cuda_graph_num_kv_splits_buf=self.cuda_graph_num_kv_splits,
                **shared_kwargs,
            )
            if not shared_kwargs:
                shared_kwargs = {
                    "attn_logits_buf": backend.cuda_graph_attn_logits,
                    "extra_attn_logits_buf": backend.cuda_graph_extra_attn_logits,
                    "attn_lse_buf": backend.cuda_graph_attn_lse,
                    "lean_bufs": (
                        backend.cuda_graph_lean_Mp,
                        backend.cuda_graph_lean_Lp,
                        backend.cuda_graph_lean_Op,
                        backend.cuda_graph_lean_locks,
                    ),
                }

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        if in_capture:
            inner_fb = build_inner_fb_view(
                forward_batch,
                bs=forward_batch.batch_size,
                forward_mode=ForwardMode.DECODE,
            )

            def call_fn(i, _forward_batch):
                with self._step_writes(inner_fb, i):
                    self.attn_backends[i].init_forward_metadata_out_graph(
                        inner_fb, in_capture=True
                    )

            self.common_template(forward_batch, None, call_fn)
        else:
            bs = forward_batch.batch_size
            self.common_template(forward_batch, None, None)

            # NOTE: Multi-step's attention backends use the slice of
            # - kv_indptr buffer (cuda graph and non-cuda graph)
            # - kv_indices buffer (cuda graph only)
            # So we don't need to assign the KV indices inside the attention backend.

            # Compute num_kv_splits only once
            num_token = bs * self.topk
            self.attn_backends[-1].get_num_kv_splits(
                self.attn_backends[-1].cuda_graph_num_kv_splits[:num_token],
                forward_batch.seq_lens[:bs],
            )
            if self.attn_backends[0].use_sliding_window_kv_pool:
                # Each captured step writes its window layers through its own
                # backend's swa buffer: refill it from that step's columns.
                for i in range(self.speculative_num_steps - 1):
                    with self._step_writes(forward_batch, i):
                        self.attn_backends[i]._fill_cuda_graph_window_out_cache_locs(
                            forward_batch
                        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)


@triton.jit
def _fill_target_verify_window_meta_kernel(
    seq_lens_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    win_lens_ptr,
    win_indptr_ptr,
    win_offsets_ptr,
    bs,
    tokens_per_req,
    window_size,
    BLOCK_BS: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_BS)
    mask = offs < bs
    mask_q = offs <= bs
    sl = tl.load(seq_lens_ptr + offs, mask=mask, other=0).to(tl.int64)
    wl = tl.minimum(sl, window_size)
    wo = sl - wl

    kv_cs = tl.cumsum(sl, axis=0)
    win_cs = tl.cumsum(wl, axis=0)

    tl.store(
        qo_indptr_ptr + offs,
        (offs.to(tl.int64) * tokens_per_req).to(qo_indptr_ptr.dtype.element_ty),
        mask=mask_q,
    )
    tl.store(kv_indptr_ptr, tl.zeros((), dtype=kv_indptr_ptr.dtype.element_ty))
    tl.store(
        kv_indptr_ptr + 1 + offs, kv_cs.to(kv_indptr_ptr.dtype.element_ty), mask=mask
    )
    tl.store(win_lens_ptr + offs, wl.to(win_lens_ptr.dtype.element_ty), mask=mask)
    tl.store(win_indptr_ptr, tl.zeros((), dtype=win_indptr_ptr.dtype.element_ty))
    tl.store(
        win_indptr_ptr + 1 + offs,
        win_cs.to(win_indptr_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(win_offsets_ptr + offs, wo.to(win_offsets_ptr.dtype.element_ty), mask=mask)


def update_sliding_window_buffer(
    window_kv_indptr,
    runner_ids,
    plan,
    req_pool_indices,
    sliding_window_size,
    seq_lens,
    bs,
    device=None,
    token_to_kv_pool=None,
    window_kv_indices=None,
    kind=None,
):
    """Fill window KV buffers for sliding-window attention.

    Pass ``window_kv_indices`` to write into a pre-allocated buffer (CUDA-graph
    path); omit it (or pass ``None``) to allocate a fresh tensor (eager path,
    requires ``device``). ``kind`` names the window sub-pool to read, the
    runner's window storage by default.

    Unified pool: the gather reads the swa sub-pool's own id space (built
    directly from virtual ids through the swa side's own v2p), so the window
    indices come out already swa-side ids -- no translate here, eager or
    captured. Static SWA pools gather full-token ids from req_to_token and keep
    the legacy full->swa translate below.
    """
    if kind is None:
        kind = runner_ids.window_storage
    window_kv_lens = torch.minimum(
        seq_lens,
        torch.tensor(sliding_window_size),
    )
    window_kv_indptr[1 : bs + 1] = torch.cumsum(window_kv_lens, dim=0)
    window_kv_indptr = window_kv_indptr[: bs + 1]
    if window_kv_indices is None:
        window_kv_indices = torch.empty(
            window_kv_indptr[-1], dtype=torch.int64, device=device
        )
    window_kv_start_idx = seq_lens - window_kv_lens
    token_mapping = (
        token_to_kv_pool.full_to_swa_index_mapping
        if token_to_kv_pool is not None
        and not runner_ids.is_translating
        and token_to_kv_pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW)
        is not None
        else None
    )
    translated = runner_ids.pack_read_stream(
        plan,
        req_pool_indices=req_pool_indices,
        seq_lens=window_kv_lens,
        indptr=window_kv_indptr,
        out=window_kv_indices,
        kv_start_idx=window_kv_start_idx,
        kind=kind,
        token_mapping=token_mapping,
    )
    if (
        not translated
        and kind != IdSpaceKind.FULL
        and runner_ids.space(kind) is not None
    ):
        kv_last_index = window_kv_indptr[-1]
        window_kv_indices[:kv_last_index] = runner_ids.ids_in(
            kind, window_kv_indices[:kv_last_index]
        )
    return window_kv_indptr, window_kv_indices, window_kv_lens, window_kv_start_idx
