from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.metadata import (
    normal_decode_set_metadata,
    prepare_swa_spec_page_table_triton,
)
from sglang.kernels.ops.attention.utils import assert_buffer_fits
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionMetadata,
    merge_state_v2_wrapper,
)
from sglang.srt.layers.attention.graph_variants import SeqLenBucketGraphVariants
from sglang.srt.layers.attention.local_attention import (
    LocalAttentionMetadata,
    make_local_attention_virtual_batches,
)
from sglang.srt.layers.dcp import cp_lse_ag_out_rs_mha, get_dcp_lens
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.model_executor.model_runner import ModelRunner

from sgl_kernel import (
    flash_mla_decode,
    flash_mla_decode_get_workspace_size,
    flash_mla_prefill,
    flash_mla_prefill_get_workspace_size,
    merge_state_v2,
)
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

try:
    from sgl_kernel.flash_attn import (
        get_decode_context_tier_limits as _kernel_get_decode_context_tier_limits,
    )
except ImportError:
    _kernel_get_decode_context_tier_limits = None

_DECODE_SINK_ATTRS = ("sinks", "attention_sink_bias", "softmax_offset")


class XPUDCPMetadata(msgspec.Struct):
    page_table: Optional[torch.Tensor] = None
    cache_seqlens_int32: Optional[torch.Tensor] = None
    max_seq_len_k: int = 0
    empty_lse_rows: Optional[torch.Tensor] = None
    local_cache_loc: Optional[torch.Tensor] = None


_DCP_SINKS_MSG = "DCP with attention sinks is not supported on intel_xpu."

_DCP_SWA_MSG = (
    "DCP with sliding-window layers is not supported on intel_xpu. Drop --dcp-size."
)


def _dcp_shard_page_table(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    page_size: int,
    dcp_size: int,
    dcp_rank: int,
    max_local_len: int,
) -> Optional[torch.Tensor]:
    # A rank's tokens stay densely paged in its own pool, so local page p starts at
    # global position dcp_rank + p * page_size * dcp_size.
    if max_local_len == 0:
        return None
    num_pages = (max_local_len + page_size - 1) // page_size
    page_span = page_size * dcp_size
    first_slots = req_to_token[:, dcp_rank::page_span].narrow(1, 0, num_pages)
    return first_slots[req_pool_indices].floor_divide_(page_span).to(torch.int32)


def _dcp_a2a_merge(
    out: torch.Tensor, lse: torch.Tensor, group: GroupCoordinator, get_bufs
) -> torch.Tensor:
    n = group.world_size
    tokens, heads, head_dim = out.shape
    local_heads = heads // n
    out_bytes = tokens * local_heads * head_dim * out.element_size()

    # Row i holds rank i's outputs then fp32 LSE: one collective, contiguous slices.
    def views(buf):
        return (
            buf[:, :out_bytes].view(out.dtype).view(n, tokens, local_heads, head_dim),
            buf[:, out_bytes:].view(torch.float32).view(n, tokens, local_heads),
        )

    send, recv = get_bufs(out, n, out_bytes + tokens * local_heads * 4)
    send_out, send_lse = views(send)
    send_out.copy_(out.view(tokens, n, local_heads, head_dim).transpose(0, 1))
    send_lse.copy_(lse.view(tokens, n, local_heads).transpose(0, 1))
    group.all_to_all_single(recv.view(-1), send.view(-1))

    recv_out, recv_lse = views(recv)
    if n > 2:
        # Each merge rounds to its input dtype, so a bf16 chain would round n - 1 times.
        recv_out = recv_out.float()
    # Rank 0 owns position 0, so starting there never merges two empty states into NaN.
    merged, merged_lse = recv_out[0], recv_lse[0]
    for src in range(1, n):
        merged, merged_lse = merge_state_v2_wrapper(
            merged, merged_lse, recv_out[src], recv_lse[src]
        )
    return merged


def _bidirectional_image_attn_args(
    *,
    block_ids: Optional[torch.Tensor],
    window_size: tuple[int, int],
    max_seqlen_k: int,
    sliding_layers_only: bool = False,
) -> tuple[Optional[torch.Tensor], tuple[int, int]]:
    # sliding_layers_only: full-attention layers (no window) keep causal image
    # attention, as HF Gemma 4 does.
    if block_ids is None or (sliding_layers_only and window_size[0] < 0):
        return None, window_size
    # The kernel's bidirectional-block mask has no sliding-window variant. Drop the
    # window only when it cannot clip a key (kv length <= left window + 1);
    # otherwise keep local attention and leave this layer without the mask.
    if window_size[0] >= 0 and max_seqlen_k > window_size[0] + 1:
        return None, window_size
    return block_ids, (-1, -1)


def _check_page_size_1_graph_compat(*, use_mla: bool, graphs_disabled: bool) -> None:
    # sgl_kernel serves MHA page_size 1 by compacting the page table with a boolean
    # mask and reading seqlens.max().item() on every call; neither can be recorded
    # into a graph. MLA never takes that path (mla_decode rejects page_size 1).
    if not use_mla and not graphs_disabled:
        raise ValueError(
            "page_size 1 on the intel_xpu attention backend requires CUDA graph "
            "disabled (it is off by default on XPU): the page_size 1 kernel path "
            "cannot be captured."
        )


def _decode_layer_shapes(
    model_runner: ModelRunner,
) -> tuple[tuple[int, int] | tuple[int, int, bool], ...]:
    """Return unique decoder layer shape descriptors across the model.

    Emits ``(v_head_dim, sliding_window_size)`` for standard layers and
    ``(v_head_dim, sliding_window_size, True)`` when the owning attention module
    configures attention sinks.
    """
    model = getattr(model_runner, "model", None)
    if isinstance(model, torch.nn.Module):
        sink_layer_ids = {
            id(m)
            for parent in model.modules()
            for m in (
                [parent]
                if isinstance(parent, RadixAttention)
                else [c for c in parent.children() if isinstance(c, RadixAttention)]
            )
            if any(
                getattr(parent, attr, None) is not None
                or getattr(m, attr, None) is not None
                for attr in _DECODE_SINK_ATTRS
            )
        }
        shapes: set[tuple[int, int] | tuple[int, int, bool]] = set()
        for m in model.modules():
            if (
                isinstance(m, RadixAttention)
                and not m.is_cross_attention
                and m.attn_type == AttentionType.DECODER
            ):
                sw_val = -1 if m.sliding_window_size is None else m.sliding_window_size
                if id(m) in sink_layer_ids:
                    shapes.add((m.v_head_dim, sw_val, True))
                else:
                    shapes.add((m.v_head_dim, sw_val))
        if shapes:
            return tuple(sorted(shapes))

    mc = model_runner.model_config
    v_dim = getattr(mc, "v_head_dim", None) or getattr(mc, "head_dim", 0) or 0
    sw = getattr(model_runner, "sliding_window_size", None)
    sw_val = -1 if sw is None else sw
    if getattr(model_runner, "is_hybrid_swa", False):
        swa_v_dim = (
            getattr(mc, "swa_v_head_dim", None)
            or getattr(mc, "swa_head_dim", 0)
            or v_dim
        )
        return ((v_dim, -1), (swa_v_dim, sw_val))
    return ((v_dim, sw_val),)


def _decode_context_tier_limits(
    max_context_len: int,
    page_size: int,
    layer_shapes: tuple[tuple[int, int] | tuple[int, int, bool], ...] = ((0, -1),),
) -> tuple[tuple[str, int], ...]:
    """Return ascending (label, max_seq_len_k) tiers before the 'long' fallback.

    Queries ``sgl_kernel.flash_attn.get_decode_context_tier_limits`` so per-arch
    non-split vs split-KV transition rules (Xe20 vs Xe35) live in ``sgl-kernel-xpu``.
    Falls back to the Xe20 32-page rule when running against older wheels.
    """
    if _kernel_get_decode_context_tier_limits is not None:
        try:
            return _kernel_get_decode_context_tier_limits(
                max_context_len, page_size, layer_shapes
            )
        except AttributeError:
            pass

    if page_size <= 0:
        return ()
    split_threshold = 32 * page_size
    has_splittable_layer = any(
        shape[0] < 512
        and (min(max_context_len, shape[1] + 1) if shape[1] >= 0 else max_context_len)
        > split_threshold
        for shape in layer_shapes
    )
    return (("short", split_threshold),) if has_splittable_layer else ()


class XPUAttentionBackend(AttentionBackend):
    """XPU FlashAttention backend, currently based on FlashAttentionBackend, will be refactored later.

    TODO:
    - Prefill and Decode disaggregation, currently only chunked prefill is supported
    - Speculative Decoding support
    - XPU Graph support, see https://github.com/pytorch/pytorch/issues/162143
    """

    supports_prefill_cuda_graph_max_context_size: bool = True

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        speculative_step_id=0,
        topk=0,
        speculative_num_steps=0,
    ):
        super().__init__()
        self.model_runner = model_runner

        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"

        self.forward_metadata: FlashAttentionMetadata = None
        # extra metadata for handling speculative decoding topk > 1, extended draft decode and verify
        self.forward_metadata_spec_decode_expand: FlashAttentionMetadata = None
        self.num_attention_heads = (
            model_runner.model_config.hf_text_config.num_attention_heads
        )
        self.tp_size = get_parallel().tp_size
        assert self.num_attention_heads % self.tp_size == 0
        self.num_local_heads = self.num_attention_heads // self.tp_size
        self.device = model_runner.device
        self.decode_cuda_graph_metadata = {}
        self.target_verify_metadata = {}
        # Pool refs — captured at construction so they survive deletion of the
        # corresponding ForwardBatch fields.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.runner_ids = model_runner.runner_ids
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.kv_cache_dtype_str = model_runner.kv_cache_dtype_str
        self.page_size = model_runner.page_size
        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA
        self._decode_layer_shapes = _decode_layer_shapes(model_runner)
        self.skip_prefill = skip_prefill
        self.is_hybrid_swa = model_runner.is_hybrid_swa
        self._full_cg_prefill_context_len: Optional[int] = None
        self.use_sliding_window_kv_pool = (
            model_runner.token_to_kv_pool.layer_router.routes_to(
                IdSpaceKind.SLIDING_WINDOW
            )
        )
        self.topk = get_spec().speculative_eagle_topk or 0
        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.speculative_step_id = speculative_step_id

        # Local attention settings
        self.attention_chunk_size = (
            model_runner.attention_chunk_size
            if hasattr(model_runner, "attention_chunk_size")
            else None
        )

        # For each layer, the sliding_window_size can be different. This is only used for preparing SWA metadata.
        # We use `layer.sliding_window_size` to decide whether to use SWA for each layer.
        self.sliding_window_size = model_runner.sliding_window_size
        self.has_swa = (
            self.sliding_window_size is not None and self.sliding_window_size > -1
        )

        # If num_splits == 0, the kernel uses a heuristic to automatically
        # determine the number of splits. Split-KV reduces across a
        # non-deterministic number of partitions, so we pin num_splits to 1
        # when deterministic inference is enabled to keep attention reduction
        # order fixed. This mirrors the flash-attention (fa3) backend.
        self.num_splits = (
            1 if get_exec().deterministic.enable_deterministic_inference else 0
        )
        self.is_encoder_decoder = model_runner.model_config.is_encoder_decoder
        if self.is_encoder_decoder:
            from sglang.srt.model_executor.cuda_graph_config import (
                cuda_graph_fully_disabled,
            )

            # Encoder-decoder cross-/self-attention below uses a dynamic-shape
            # varlen KV gather (page_size=1 semantics) that cannot be captured.
            # XPU disables CUDA graph by default, so this holds; the guard fails
            # loudly if a future XPU graph path is force-enabled instead of
            # silently mis-indexing through the paged graph-metadata path.
            assert cuda_graph_fully_disabled(), (
                "Encoder-decoder models (e.g. Whisper) on the intel_xpu attention "
                "backend require CUDA graph disabled (off by default on XPU); the "
                "graph decode path cannot run the varlen KV gather."
            )
        if self.page_size == 1:
            from sglang.srt.model_executor.cuda_graph_config import (
                cuda_graph_fully_disabled,
            )

            _check_page_size_1_graph_compat(
                use_mla=self.use_mla, graphs_disabled=cuda_graph_fully_disabled()
            )

        is_draft = model_runner.is_draft_worker
        self.dcp_size = 1 if is_draft else get_parallel().attn_dcp_size
        self.dcp_rank = 0 if is_draft else get_parallel().attn_dcp_rank
        self.dcp_group = None
        self.dcp_metadata: Optional[XPUDCPMetadata] = None
        if self.dcp_size > 1:
            self.dcp_group = get_parallel().dcp_group
            self.dcp_comm_backend = get_parallel().dcp_comm_backend
            self._assert_dcp_supported()
        # Paged KV kernels are exact only at page 1/64/128; index per token otherwise.
        if (
            not self.use_mla
            and self.dcp_size == 1
            and self.page_size not in (1, 64, 128)
        ):
            self.page_size = 1
        self.max_kv_len = self.req_to_token_pool.row_width
        self.max_num_pages = (self.max_kv_len + self.page_size - 1) // self.page_size

        # Gemma-3 multimodal: per-token image-block id over whole sequences, set by
        # prepare_attn_masks each image EXTEND forward, consumed by forward_extend.
        self.bidirectional_block_ids = None
        # Set with the ids by models whose full-attention layers stay causal.
        self.bidirectional_sliding_layers_only = False

    def _assert_dcp_supported(self):
        if self.has_swa:
            raise ValueError(_DCP_SWA_MSG)
        # The resolved dtype, so an fp8 checkpoint under auto is refused too.
        if self.kv_cache_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "DCP with a quantized KV cache is not supported on intel_xpu."
            )

        from sglang.srt.model_executor.cuda_graph_config import (
            cuda_graph_fully_disabled,
        )

        if not cuda_graph_fully_disabled():
            raise ValueError(
                "DCP on intel_xpu requires CUDA graph disabled (it is off by "
                "default on XPU)."
            )

    def _set_kv_buffer_mha(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        cache_loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ):
        if self.dcp_size == 1:
            self.kv_layers.layer(layer.layer_id).store(
                layer,
                KVWriteLoc(
                    cache_loc,
                    window_locs=window_write_locs(
                        self.runner_ids, self.forward_metadata.swa_out_cache_loc
                    ),
                ),
                k,
                v,
                layer.k_scale,
                layer.v_scale,
            )
            return

        self.kv_layers.layer(layer.layer_id).store(
            layer,
            KVWriteLoc(
                self.dcp_metadata.local_cache_loc,
                physical=forward_batch.out_cache_loc_is_physical,
            ),
            k,
            v,
            layer.k_scale,
            layer.v_scale,
        )

    @staticmethod
    def _neutralize_empty_prefix_rows(
        output: torch.Tensor,
        lse: torch.Tensor,
        forward_batch: ForwardBatch,
        chunk_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero the rows of a prefix chunk that attended no keys.

        A batch mixing requests with and without a prefix in this chunk gives the
        varlen kernel a zero k length for some rows, and it returns NaN there.
        merge_state would then poison the whole request; -inf weighs it 0 instead.
        """
        if not forward_batch.prefix_chunk_has_zero_kv[chunk_idx]:
            return output, lse
        rows = (forward_batch.prefix_chunk_seq_lens[chunk_idx] == 0).repeat_interleave(
            forward_batch.extend_seq_lens, output_size=output.shape[0]
        )
        return (
            output.masked_fill_(rows.view(-1, 1, 1), 0.0),
            lse.masked_fill_(rows.unsqueeze(-1), -float("inf")),
        )

    def _ensure_mla_workspaces(self, batch_size: int) -> None:
        workspace_kwargs = dict(
            max_seq_len=self.max_kv_len,
            num_batches=batch_size,
            num_heads=self.num_local_heads * self.dcp_size,
            page_size=self.page_size,
        )
        # Sized for the split count every flash_mla_decode call here pins; the
        # -1 heuristic would reserve a split buffer nobody reads.
        decode_size = flash_mla_decode_get_workspace_size(
            **workspace_kwargs, num_kv_splits=1
        )
        if (
            not hasattr(self, "workspace_decode")
            or self.workspace_decode is None
            or self.workspace_decode.numel() < decode_size
        ):
            self.workspace_decode = torch.empty(
                decode_size, device=self.device, dtype=torch.uint8
            )

        prefill_size = flash_mla_prefill_get_workspace_size(
            **workspace_kwargs, num_kv_splits=-1
        )
        if (
            not hasattr(self, "workspace_prefill")
            or self.workspace_prefill is None
            or self.workspace_prefill.numel() < prefill_size
        ):
            self.workspace_prefill = torch.empty(
                prefill_size, device=self.device, dtype=torch.uint8
            )

    def _init_forward_metadata_dcp(self, forward_batch: ForwardBatch):
        metadata = FlashAttentionMetadata()
        dcp_metadata = XPUDCPMetadata()
        device = forward_batch.seq_lens.device

        if forward_batch.forward_mode.is_decode_or_idle():
            lens, lens_cpu = forward_batch.seq_lens, forward_batch.seq_lens_cpu
            seq_lens_q = None
            metadata.max_seq_len_q = 1
            metadata.cu_seqlens_q = torch.arange(
                0, forward_batch.batch_size + 1, dtype=torch.int32, device=device
            )
        elif forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed():
            lens = forward_batch.extend_prefix_lens
            lens_cpu = torch.as_tensor(forward_batch.extend_prefix_lens_cpu)
            seq_lens_q = forward_batch.extend_seq_lens
            metadata.max_seq_len_q = max(forward_batch.extend_seq_lens_cpu)
            metadata.cu_seqlens_q = torch.nn.functional.pad(
                torch.cumsum(forward_batch.extend_seq_lens, dim=0, dtype=torch.int32),
                (1, 0),
            )
        else:
            raise ValueError(
                f"DCP on intel_xpu does not support {forward_batch.forward_mode}"
            )

        dcp_metadata.cache_seqlens_int32 = get_dcp_lens(
            lens, self.dcp_size, self.dcp_rank
        ).to(torch.int32)
        local_lens_cpu = get_dcp_lens(lens_cpu, self.dcp_size, self.dcp_rank)
        dcp_metadata.max_seq_len_k = int(local_lens_cpu.max())
        # Built on the device at a host-known size: no copy, no sync on the host.
        empty_lse_rows = dcp_metadata.cache_seqlens_int32 == 0
        if seq_lens_q is not None:
            empty_lse_rows = empty_lse_rows.repeat_interleave(
                seq_lens_q, output_size=sum(forward_batch.extend_seq_lens_cpu)
            )
        dcp_metadata.empty_lse_rows = empty_lse_rows
        dcp_metadata.page_table = _dcp_shard_page_table(
            self.req_to_token_pool.req_to_token,
            forward_batch.req_pool_indices,
            self.page_size,
            self.dcp_size,
            self.dcp_rank,
            dcp_metadata.max_seq_len_k,
        )
        if forward_batch.out_cache_loc is not None:
            # Rows other ranks own get -1, which store_cache_xpu skips. positions is
            # padded with out_cache_loc, unlike dcp_kv_mask.
            owned = forward_batch.positions % self.dcp_size == self.dcp_rank
            dcp_metadata.local_cache_loc = torch.where(
                owned, forward_batch.out_cache_loc // self.dcp_size, -1
            )

        if self.use_mla:
            self._ensure_mla_workspaces(forward_batch.batch_size)
            # flash_mla_decode wants block_num % (128 / page_size) == 0, which a
            # short per-rank shard misses. cache_seqlens bounds the reads.
            align = max(1, 128 // self.page_size)
            table = dcp_metadata.page_table
            if table is not None and table.shape[1] % align:
                pad = align - table.shape[1] % align
                dcp_metadata.page_table = torch.cat(
                    [table, table[:, -1:].expand(-1, pad)], dim=1
                ).contiguous()

        self.forward_metadata = metadata
        self.dcp_metadata = dcp_metadata

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Initialize forward metadata hence all layers in the forward pass can reuse it."""
        self.bidirectional_block_ids = None
        self.bidirectional_sliding_layers_only = False
        if self.dcp_size > 1:
            self._init_forward_metadata_dcp(forward_batch)
            return

        metadata = FlashAttentionMetadata()
        seqlens_in_batch = forward_batch.seq_lens
        batch_size = forward_batch.batch_size
        device = seqlens_in_batch.device

        if forward_batch.forward_mode.is_decode_or_idle():
            # Draft Decode
            if forward_batch.spec_info is not None:
                if self.topk <= 1:
                    metadata.cache_seqlens_int32 = (
                        seqlens_in_batch + (self.speculative_step_id + 1)
                    ).to(torch.int32)
                    metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item() + (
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
                else:
                    metadata.cache_seqlens_int32 = (seqlens_in_batch).to(torch.int32)
                    metadata.max_seq_len_q = self.topk
                    metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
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
                metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
                metadata.cu_seqlens_q = torch.arange(
                    0, batch_size + 1, dtype=torch.int32, device=device
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
                )
                metadata.page_table = self.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices, : metadata.max_seq_len_k
                ]

            # TODO: we need to test this part for llama 4 eagle case
            self._init_local_attn_metadata(forward_batch, metadata, device)
        elif forward_batch.forward_mode.is_target_verify():
            if self.topk <= 1:
                # The DSpark draft block forward reuses TARGET_VERIFY but feeds
                # spec_info.num_tokens_per_req queries/req (gamma), which differs
                # from the global speculative_num_draft_tokens used by the target
                # verify. Segment queries/keys by the per-request width the
                # spec_info carries, not the global (mirrors the triton backend).
                num_tokens_per_req = forward_batch.spec_info.num_tokens_per_req
                metadata.cache_seqlens_int32 = (
                    forward_batch.seq_lens + num_tokens_per_req
                ).to(torch.int32)
                metadata.max_seq_len_q = num_tokens_per_req
                metadata.max_seq_len_k = (
                    forward_batch.seq_lens_cpu.max().item() + num_tokens_per_req
                )
                metadata.cu_seqlens_q = torch.arange(
                    0,
                    batch_size * num_tokens_per_req + 1,
                    num_tokens_per_req,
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

                self._init_local_attn_metadata(forward_batch, metadata, device)
            else:
                metadata.cache_seqlens_int32 = forward_batch.seq_lens.to(torch.int32)
                metadata.max_seq_len_q = self.speculative_num_draft_tokens
                metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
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

                # create expand page table
                offsets = torch.arange(
                    self.speculative_num_draft_tokens, device=device
                ).unsqueeze(0)  # shape: (1, self.speculative_num_draft_tokens)
                cols = offsets.expand(
                    forward_batch.seq_lens.numel(), -1
                ) + forward_batch.seq_lens.unsqueeze(1)
                cum_len = torch.nn.functional.pad(
                    torch.cumsum(
                        (
                            forward_batch.seq_lens + self.speculative_num_draft_tokens
                        ).repeat_interleave(self.speculative_num_draft_tokens),
                        dim=0,
                    ),
                    (1, 0),
                )[:-1]
                mask_extraction_indices = (
                    cols.repeat_interleave(self.speculative_num_draft_tokens, dim=0)
                    + cum_len[:, None]
                ).view(1, -1)
                mask = forward_batch.spec_info.custom_mask[
                    mask_extraction_indices
                ].view(
                    -1, self.speculative_num_draft_tokens
                )  # (bsz * draft_num, draft_num)

                # shift table indices to avoid padding
                # non_masked_page_table [[8, 9, 10],   mask (display with int format) [[1, 0, 0],
                #                        [8, 9, 10],                                   [1, 1, 0],
                #                        [8, 9, 10]]                                   [1, 0, 1]]
                # if masked with padding [[8, 0, 0],   our mask without padding       [[8, 9, 10],
                #                        [8, 9, 0],                                    [8, 9, 10],
                #                        [8, 0, 10]]                                   [8, 10, 9]]
                # note here cache_seqlens_int32 is [1, 2, 2] so extra page indices will be ignored in each row
                col_indices = offsets.expand(
                    mask.shape[0], self.speculative_num_draft_tokens
                )
                # Build keys: if an entry is valid (mask==True), keep its original index;
                # if not, add self.speculative_num_draft_tokens so that it sorts after all valid entries.
                keys = torch.where(
                    mask, col_indices, col_indices + self.speculative_num_draft_tokens
                )
                _, sort_order = torch.sort(keys, dim=1)
                non_masked_page_table = (
                    self.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices, :
                    ]
                    .gather(1, cols)
                    .repeat_interleave(self.speculative_num_draft_tokens, dim=0)
                )  # (bsz, draft_num)
                metadata_expand.page_table = non_masked_page_table.gather(1, sort_order)
                metadata_expand.cache_seqlens_int32 = mask.sum(dim=1).to(torch.int32)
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

        # DLLM_EXTEND is excluded from is_extend_or_..._mixed(); on XPU it runs
        # eager (not via CUDA graph), so build extend metadata for it here too.
        elif (
            forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed(
                include_draft_extend_v2=True
            )
            or forward_batch.forward_mode.is_dllm_extend()
        ):
            metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
            metadata.max_seq_len_k = forward_batch.seq_lens_cpu.max().item()
            metadata.cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
            )
            metadata.page_table = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices, : metadata.max_seq_len_k
            ]

            # Detect draft extend: either explicit DRAFT_EXTEND_V2 mode or EXTEND
            # mode with an EagleDraftInput spec_info.
            is_draft_extend = (
                forward_batch.forward_mode == ForwardMode.DRAFT_EXTEND_V2
                or (
                    forward_batch.spec_info is not None
                    and forward_batch.spec_info.is_draft_input()
                )
            )
            if any(forward_batch.extend_prefix_lens_cpu) or is_draft_extend:
                extend_seq_lens = forward_batch.extend_seq_lens
                metadata.max_seq_len_q = max(forward_batch.extend_seq_lens_cpu)
                metadata.cu_seqlens_q = torch.nn.functional.pad(
                    torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32), (1, 0)
                )
            else:
                metadata.max_seq_len_q = metadata.max_seq_len_k
                metadata.cu_seqlens_q = metadata.cu_seqlens_k

            # Setup local attention if enabled
            if forward_batch.forward_mode == ForwardMode.EXTEND:
                self._init_local_attn_metadata(forward_batch, metadata, device)

        # Encoder metadata for cross attention
        if forward_batch.encoder_lens is not None:
            metadata.encoder_lens_int32 = forward_batch.encoder_lens.to(torch.int32)
            metadata.encoder_cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(metadata.encoder_lens_int32, dim=0, dtype=torch.int32),
                (1, 0),
            )
            metadata.encoder_max_seq_len_k = metadata.encoder_lens_int32.max().item()
            metadata.encoder_page_table = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices, : metadata.encoder_max_seq_len_k
            ]

            # Decoder self-attn KV: per-request token-granular slice starting at
            # each request's own encoder offset encoder_lens[i], not a single max.
            text_max = metadata.max_seq_len_k
            arange_text = torch.arange(
                text_max, device=forward_batch.req_pool_indices.device
            )
            text_col = forward_batch.encoder_lens.long().unsqueeze(
                1
            ) + arange_text.unsqueeze(0)
            text_row = forward_batch.req_pool_indices.unsqueeze(1).expand(-1, text_max)
            metadata.page_table = self.req_to_token_pool.req_to_token[
                text_row, text_col
            ]

        # Translate full-pool indices to SWA-pool indices for hybrid models
        if self.use_sliding_window_kv_pool:
            # flash_attn_with_kvcache requires int32 page tables; the SWA index
            # mapping is int64, so cast (matches flashattention_backend.py).
            metadata.swa_page_table = self.runner_ids.ids_in(
                IdSpaceKind.SLIDING_WINDOW, metadata.page_table
            ).to(torch.int32)
            if forward_batch.out_cache_loc is not None:
                metadata.swa_out_cache_loc = self.runner_ids.ids_in(
                    IdSpaceKind.SLIDING_WINDOW, forward_batch.out_cache_loc
                )

        if self.use_mla:
            self._ensure_mla_workspaces(batch_size)

        # Convert the page table to a strided format which is needed by FA3 API.
        # Encoder-decoder page_table holds token-slot indices for the varlen
        # kernel (page_size=1 semantics), so it must not be page-strided.
        if self.page_size > 1 and forward_batch.encoder_lens is None:
            self.strided_indices = torch.arange(
                0, metadata.page_table.shape[1], self.page_size, device=self.device
            )

            if self.use_sliding_window_kv_pool and metadata.swa_page_table is not None:
                metadata.swa_page_table = (
                    metadata.swa_page_table[:, self.strided_indices] // self.page_size
                )

            metadata.page_table = (
                metadata.page_table[:, self.strided_indices] // self.page_size
            )

        self.forward_metadata = metadata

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
    ):
        if k is None and v is None:
            # Shared-KV RadixAttention uses kv_shared_layer_index as layer_id,
            # so the router reads the source layer directly; skip only the write.
            pass
        elif k is None or v is None:
            raise ValueError("Both k and v should be None or not None")
        else:
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                if not self.use_mla:
                    self._set_kv_buffer_mha(layer, forward_batch, cache_loc, k, v)
                else:
                    self.kv_layers.layer(layer.layer_id).store_mla(
                        layer,
                        cache_loc,
                        k,
                        k_rope,
                    )

        # Use precomputed metadata across all layers
        metadata = self.forward_metadata

        # Calculate window size (can be moved to metadata if layer properties don't change)
        # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
        # here is two side inclusive
        is_hybrid_swa = (
            layer.sliding_window_size is not None and layer.sliding_window_size > -1
        )

        # currently no FP8 KV cache supported
        k_descale, v_descale = None, None
        # # only use kv scaling if: 1) fp8 kv is explicitly enabled, 2) RadixAttention
        # # has corresponding quantization method so that layer.k_scale is not None,
        # # 3) layer.head_dim <= 256 since fa3 kernel require fp16 and bf16 data type in this case.
        # if self.kv_cache_dtype_str != "auto" and layer.head_dim <= 256:
        #     if layer.k_scale is not None:
        #         descale_shape = (forward_batch.batch_size, layer.tp_k_head_num)
        #         k_descale = layer.k_scale.expand(descale_shape)
        #         v_descale = layer.v_scale.expand(descale_shape)
        #     q = q.to(self.kv_cache_dtype)
        #     q_rope = q_rope.to(self.kv_cache_dtype) if q_rope is not None else None
        #     k_rope = k_rope.to(self.kv_cache_dtype) if k_rope is not None else None
        # Mirror FlashAttentionBackend: ENCODER_ONLY / bidirectional layers
        # (DFLASH draft full_attention) are non-causal, not just cross-attention.
        causal = not (
            layer.is_cross_attention
            or layer.attn_type
            in (AttentionType.ENCODER_ONLY, AttentionType.DECODER_BIDIRECTIONAL)
        )
        # The window tuple is (left, right) even when causal=False, so a right
        # bound of 0 would hide every later token: bidirectional layers need the
        # same local context on both sides (as in FlashAttentionBackend).
        window_size = (
            (layer.sliding_window_size, 0 if causal else layer.sliding_window_size)
            if is_hybrid_swa
            else (-1, -1)
        )

        if self.dcp_size > 1 and not self.use_mla:
            assert not is_hybrid_swa, _DCP_SWA_MSG
            return self._forward_extend_dcp(
                q, k, v, layer, forward_batch, causal, sinks
            )
        if self.dcp_size > 1:
            # The model gathers the prefix latent itself, so each rank already
            # attends the whole sequence and needs no DCP stage here. The branch
            # below reads only cu_seqlens_q / max_seq_len_q, never the page table.
            assert not is_hybrid_swa, _DCP_SWA_MSG
            assert forward_batch.attn_attend_prefix_cache is not None, (
                "DCP on intel_xpu needs the chunked-prefix MLA prefill path; "
                "absorbed MLA extend has no cross-rank merge"
            )

        # Check if we should use local attention
        has_irope = hasattr(layer, "use_irope") and layer.use_irope
        if has_irope and (
            self.attention_chunk_size is not None
            and metadata.local_attn_metadata is None
        ):
            raise ValueError(
                "Full prefill graph does not support models with "
                "attention_chunk_size and use_irope (chunked local attention); "
                "local_attn_metadata is None."
            )
        use_local_attn = (
            self.attention_chunk_size is not None
            and metadata.local_attn_metadata is not None
            and has_irope
        )

        # We do cascade attention for Target Verify with topk > 1
        # We don't use cascade attention for Sliding Window Attention:
        # - Different window sizes should be passed in for each q in the first stage of cascade attention, but FA3 interface doesn't support pass in a list of window sizes.
        # - The overhead of duplicated computation of the common prefix part is small for sliding window layers (seq_len <= window_size), so we can just expand it.
        use_cascade_attn = (
            forward_batch.forward_mode.is_target_verify()
            and self.topk > 1
            and not is_hybrid_swa
        )

        # For fa3 interface version compatibility, we put new fields into conditional keyword args
        kwargs = {}
        if sinks is not None:
            kwargs["sinks"] = sinks

        # Get the appropriate page table based on whether we're using local attention
        if use_local_attn:
            local_metadata = metadata.local_attn_metadata
            page_table = local_metadata.local_block_table
            cu_seqlens_q = local_metadata.local_query_start_loc
            cache_seqlens = local_metadata.local_seqused_k
            max_seqlen_q = local_metadata.local_max_query_len
            max_seqlen_k = int(getattr(local_metadata, "local_max_seq_len", 0) or 0)
        elif is_hybrid_swa and metadata.swa_spec_metadata is not None:
            swa_spec_metadata = metadata.swa_spec_metadata
            page_table = swa_spec_metadata.page_table
            cu_seqlens_q = swa_spec_metadata.cu_seqlens_q
            cache_seqlens = swa_spec_metadata.cache_seqlens_int32
            max_seqlen_q = swa_spec_metadata.max_seq_len_q
            max_seqlen_k = int(getattr(swa_spec_metadata, "max_seq_len_k", 0) or 0)
        else:
            page_table = metadata.page_table
            if is_hybrid_swa and self.use_sliding_window_kv_pool:
                if metadata.swa_page_table is not None:
                    page_table = metadata.swa_page_table
                else:
                    page_table = self.runner_ids.ids_in(
                        IdSpaceKind.SLIDING_WINDOW, metadata.page_table
                    ).to(torch.int32)
            cu_seqlens_q = metadata.cu_seqlens_q
            cache_seqlens = metadata.cache_seqlens_int32
            max_seqlen_q = metadata.max_seq_len_q
            max_seqlen_k = int(getattr(metadata, "max_seq_len_k", 0) or 0)

        # Use Flash Attention for prefill
        if not self.use_mla:
            # Do multi-head attention
            # The MLA branch passes num_splits explicitly per call site, since the
            # chunked-prefix varlen kernels there keep their own default.
            kwargs["num_splits"] = self.num_splits

            key_cache, value_cache = self.kv_layers.read(layer.layer_id).kv()
            key_cache = key_cache.view(
                -1, self.page_size, layer.tp_k_head_num, layer.head_dim
            )
            value_cache = value_cache.view(
                -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
            )
            if self.is_encoder_decoder and forward_batch.encoder_lens is not None:
                page_table, cache_seqlens, causal = self._encoder_decoder_page_table(
                    layer, metadata
                )
                o = self._forward_encoder_decoder_attn(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    key_cache=key_cache,
                    value_cache=value_cache,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=metadata.cu_seqlens_q,
                    max_seqlen_q=metadata.max_seq_len_q,
                    scale=layer.scaling,
                    softcap=layer.logit_cap,
                    causal=causal,
                )
                return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            if layer.is_cross_attention:
                page_table = metadata.encoder_page_table
                cache_seqlens = metadata.encoder_lens_int32
                max_seqlen_k = int(getattr(metadata, "encoder_max_seq_len_k", 0) or 0)
                window_size = (-1, -1)

            # Gemma-3 multimodal: prepare_attn_masks set bidirectional_block_ids (per
            # token image id over whole sequences, -1 for text). Run non-causal + pass
            # it so the sgl-kernel-xpu prefill re-imposes causal for text but keeps
            # image tokens bidirectional.
            causal_arg = False if use_cascade_attn else causal
            bidirectional_block_ids = None
            if not layer.is_cross_attention and not use_cascade_attn:
                bidirectional_block_ids, window_size = _bidirectional_image_attn_args(
                    block_ids=self.bidirectional_block_ids,
                    window_size=window_size,
                    max_seqlen_k=metadata.max_seq_len_k,
                    sliding_layers_only=self.bidirectional_sliding_layers_only,
                )
                if bidirectional_block_ids is not None:
                    causal_arg = False
            if bidirectional_block_ids is not None and any(
                forward_batch.extend_prefix_lens_cpu
            ):
                o = self._forward_image_blocks_after_prefix(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    key_cache=key_cache,
                    value_cache=value_cache,
                    page_table=page_table,
                    forward_batch=forward_batch,
                    metadata=metadata,
                    block_ids=bidirectional_block_ids,
                    scale=layer.scaling,
                    softcap=layer.logit_cap,
                )
                return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

            result = flash_attn_with_kvcache(
                q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                k_cache=key_cache,
                v_cache=value_cache,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k_new=None,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=layer.scaling,
                causal=causal_arg,
                window_size=window_size,
                softcap=layer.logit_cap,
                # Only Gemma-3 image batches set this; omitting it otherwise keeps
                # sgl-kernel-xpu builds without the kwarg working.
                **(
                    {"bidirectional_block_ids": bidirectional_block_ids}
                    if bidirectional_block_ids is not None
                    else {}
                ),
                k_descale=k_descale,
                v_descale=v_descale,
                return_softmax_lse=use_cascade_attn,
                # `out` is injected via out_kwargs only on the graph path (buffer
                # present, non-cascade); the eager path omits it for flash_attn
                # builds that lack the kwarg. Piecewise XPU graph for prefill
                # pre-allocates this fixed-address output buffer so graph replay
                # writes to the same storage; radix_attention sets it only on the
                # graph path, None on the eager path.
                **(
                    {
                        "out": forward_batch._attn_output.view(
                            -1, layer.tp_q_head_num, layer.v_head_dim
                        )
                    }
                    if not use_cascade_attn and forward_batch._attn_output is not None
                    else {}
                ),
                **kwargs,
            )

            if use_cascade_attn:
                o, softmax_lse, *rest = result
                expand = self.forward_metadata_spec_decode_expand
                o_expand, lse_expand, *_ = self._forward_attn_flat_page_table(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    key_cache=key_cache,
                    value_cache=value_cache,
                    page_table=expand.page_table,
                    cache_seqlens=expand.cache_seqlens_int32,
                    cu_seqlens_q=expand.cu_seqlens_q,
                    max_seqlen_q=expand.max_seq_len_q,
                    scale=layer.scaling,
                    softcap=layer.logit_cap,
                    window_size=window_size,
                    sinks=sinks,
                    return_softmax_lse=True,
                )
                o, _ = merge_state_v2_wrapper(
                    o,
                    softmax_lse.T.contiguous(),
                    o_expand,
                    # lse_expand comes back as (Hq, total_q); merge_state wants (total_q, Hq).
                    lse_expand.T.contiguous(),
                )
            else:
                o = result
        else:
            if (
                forward_batch.attn_attend_prefix_cache is not None
                and not forward_batch.forward_mode.is_target_verify()
            ):
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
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
                    output = flash_attn_varlen_func(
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
                    )
                else:
                    # MHA for extend part of sequence without attending prefix kv cache
                    output = flash_attn_varlen_func(
                        q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                        k=k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                        v=v.view(-1, layer.tp_k_head_num, layer.v_head_dim).to(q.dtype),
                        cu_seqlens_q=metadata.cu_seqlens_q,
                        cu_seqlens_k=metadata.cu_seqlens_q,
                        max_seqlen_q=metadata.max_seq_len_q,
                        max_seqlen_k=metadata.max_seq_len_q,
                        softmax_scale=layer.scaling,
                        causal=True,
                        return_softmax_lse=forward_batch.mha_return_lse,
                    )
                if forward_batch.mha_return_lse:
                    output, lse, *rest = output
                    lse = torch.transpose(lse, 0, 1).contiguous()
                    if forward_batch.attn_attend_prefix_cache:
                        output, lse = self._neutralize_empty_prefix_rows(
                            output, lse, forward_batch, chunk_idx
                        )
                    return output, lse
                return output
            else:
                assert not use_cascade_attn, (
                    "Cascade attention is not supported with MLA"
                )
                assert causal, "Non-causal MLA prefill is not supported"
                # flash_mla_prefill has no softcap argument, unlike the
                # flash_attn_with_kvcache call it replaced. No MLA model sets a
                # logit cap today; fail loudly rather than ignore one silently.
                assert not layer.logit_cap, "MLA prefill does not support logit_cap"

                # Do absorbed multi-latent attention
                kv_cache = self.kv_layers.read(layer.layer_id).key().to(q.dtype)

                if q_rope is not None:
                    q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
                    q_rope = q_rope.view(
                        -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
                    )
                else:
                    q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                    q_nope = q_all[:, :, : layer.v_head_dim]
                    q_rope = q_all[:, :, layer.v_head_dim :]

                o = flash_mla_prefill(
                    q_nope=q_nope,
                    q_pe=q_rope,
                    kv_c_and_k_pe_cache=kv_cache.view(
                        -1, self.page_size, layer.head_dim
                    ),
                    cu_seqlens_q=cu_seqlens_q,
                    seq_lens_k=cache_seqlens,
                    max_seqlen_q=max_seqlen_q,
                    page_table=page_table,
                    workspace=self.workspace_prefill,
                    sm_scale=layer.scaling,
                    causal=False if use_cascade_attn else causal,
                )

        out = o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        return out

    @staticmethod
    def _encoder_decoder_page_table(layer, metadata):
        """Pick (page_table, cache_seqlens, causal) for an encoder-decoder layer:
        cross-attention reads the encoder KV region (non-causal), decoder
        self-attention reads the decoder KV region (causal)."""
        if layer.is_cross_attention:
            return metadata.encoder_page_table, metadata.encoder_lens_int32, False
        return metadata.page_table, metadata.cache_seqlens_int32, True

    def _forward_attn_flat_page_table(
        self,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: Optional[torch.Tensor],
        max_seqlen_q: int,
        scale: float,
        softcap: float,
        causal: bool = False,
        window_size: tuple[int, int] = (-1, -1),
        sinks: Optional[torch.Tensor] = None,
        return_softmax_lse: bool = False,
    ):
        """Attention against a ``page_table`` that indexes individual token
        slots rather than ``self.page_size``-sized blocks. Serves cascade
        tree-branch expand (target-verify / draft-decode) and encoder-decoder
        cross-/self-attention.
        """
        # page_size=1 attention has no sink-logit support today; drop-on-the-floor
        # here would silently unsink the branch half of the merge.
        assert sinks is None, (
            "flat-page-table attention does not support attention sinks"
        )

        # key_cache/value_cache carry the backend's configured page_size, but
        # page_table indexes individual tokens regardless of that page_size, so
        # the cache must be re-viewed as page_size=1 to line up with it --
        # otherwise each row's block id is read as page_table[row, 0], aliasing
        # entry 0's block instead of the actual per-row token slots.
        k_cache_unpaged = key_cache.reshape(
            -1, 1, key_cache.shape[-2], key_cache.shape[-1]
        )
        v_cache_unpaged = value_cache.reshape(
            -1, 1, value_cache.shape[-2], value_cache.shape[-1]
        )

        return flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache_unpaged,
            v_cache=v_cache_unpaged,
            # Reads page_table[row, 0:cache_seqlens[row]] per row, so page_table
            # must pack its valid entries first per row.
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=None,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            return_softmax_lse=return_softmax_lse,
        )

    def _forward_image_blocks_after_prefix(
        self,
        *,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        page_table: torch.Tensor,
        forward_batch: ForwardBatch,
        metadata: FlashAttentionMetadata,
        block_ids: torch.Tensor,
        scale: float,
        softcap: float,
    ) -> torch.Tensor:
        # The kernel's block mask needs each query length to equal its KV length, so
        # pad the queries to whole sequences with placeholders over the cached prefix.
        num_kv_tokens = q.shape[0] + sum(forward_batch.extend_prefix_lens_cpu)
        # Extend token t of sequence i sits at row t + sum(prefix_lens[: i + 1]).
        prefix_offsets = torch.repeat_interleave(
            torch.cumsum(forward_batch.extend_prefix_lens, dim=0),
            forward_batch.extend_seq_lens,
            output_size=q.shape[0],
        )
        extend_rows = torch.arange(q.shape[0], device=q.device) + prefix_offsets
        padded_q = q.new_zeros((num_kv_tokens, *q.shape[1:]))
        padded_q[extend_rows] = q
        flat_kwargs = {
            "softmax_scale": scale,
            "causal": False,
            "softcap": softcap,
            "num_splits": self.num_splits,
        }
        if block_ids is not None:
            flat_kwargs["bidirectional_block_ids"] = block_ids
        o = flash_attn_with_kvcache(
            q=padded_q,
            k_cache=key_cache,
            v_cache=value_cache,
            page_table=page_table,
            cache_seqlens=metadata.cache_seqlens_int32,
            cu_seqlens_q=metadata.cu_seqlens_k,
            max_seqlen_q=metadata.max_seq_len_k,
            **flat_kwargs,
        )
        return o[extend_rows]

    def _forward_encoder_decoder_attn(
        self,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        scale: float,
        softcap: float,
        causal: bool,
    ):
        """Encoder-decoder cross-/self-attention via the flat page-table path.

        A request with cache_seqlens==0 (empty encoder region, or an idle
        decoder row) attends to no keys and the kernel returns NaN for it
        rather than zeros, so those rows are zeroed here (an all-empty batch
        skips the launch entirely). Cascade's expand rows are never empty, so
        this check -- and its two device-to-host syncs -- stays out of
        _forward_attn_flat_page_table and off that path.
        """
        if int(cache_seqlens.max().item()) == 0:
            return q.new_zeros((q.shape[0], q.shape[1], value_cache.shape[-1]))

        out = self._forward_attn_flat_page_table(
            q=q,
            key_cache=key_cache,
            value_cache=value_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            scale=scale,
            softcap=softcap,
            causal=causal,
        )
        if int(cache_seqlens.min().item()) == 0:
            seg = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
            out[(cache_seqlens == 0).repeat_interleave(seg)] = 0
        return out

    def _dcp_partial_paged_attn(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
    ):
        tokens, heads, _ = q.shape
        dcp = self.dcp_metadata
        if dcp.page_table is None:
            return (
                q.new_zeros((tokens, heads, layer.v_head_dim)),
                q.new_full((tokens, heads), -float("inf"), dtype=torch.float32),
            )

        key_cache, value_cache = self.kv_layers.read(layer.layer_id).kv()
        out, softmax_lse, *_ = flash_attn_with_kvcache(
            q=q,
            k_cache=key_cache.view(
                -1, self.page_size, layer.tp_k_head_num, layer.head_dim
            ),
            v_cache=value_cache.view(
                -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
            ),
            page_table=dcp.page_table,
            cache_seqlens=dcp.cache_seqlens_int32,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=None,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=layer.scaling,
            causal=False,
            window_size=(-1, -1),
            softcap=layer.logit_cap,
            return_softmax_lse=True,
            num_splits=self.num_splits,
        )
        lse = softmax_lse.transpose(0, 1).to(torch.float32).contiguous()
        empty = dcp.empty_lse_rows
        if empty.numel() < tokens:
            # Rows past cu_seqlens_q are padding; they must not enter the merge.
            empty = torch.cat([empty, empty.new_ones(tokens - empty.numel())])
        # A row with no local keys comes back NaN; the a2a combine would keep it NaN.
        return out.masked_fill_(empty.view(-1, 1, 1), 0.0), lse.masked_fill_(
            empty.unsqueeze(-1), -float("inf")
        )

    def _dcp_a2a_bufs(self, out: torch.Tensor, n: int, nbytes: int):
        key = (n, nbytes, out.device, out.dtype)
        if getattr(self, "_dcp_a2a_key", None) != key:
            self._dcp_a2a_send = out.new_empty((n, nbytes), dtype=torch.uint8)
            self._dcp_a2a_recv = torch.empty_like(self._dcp_a2a_send)
            self._dcp_a2a_key = key
        return self._dcp_a2a_send, self._dcp_a2a_recv

    def _forward_decode_dcp(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        sinks: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert sinks is None, _DCP_SINKS_MSG
        q_local = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
        q_all = self.dcp_group.all_gather(q_local, dim=1).contiguous()
        out, lse = self._dcp_partial_paged_attn(
            q_all, layer, self.forward_metadata.cu_seqlens_q, 1
        )
        if self.dcp_comm_backend == "a2a":
            o = _dcp_a2a_merge(out, lse, self.dcp_group, self._dcp_a2a_bufs)
        else:
            # The reduction sums the scaled partials, so it stays in fp32.
            o = cp_lse_ag_out_rs_mha(out.float(), lse, self.dcp_group)
        return o.to(q.dtype).view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _forward_decode_dcp_mla(
        self,
        q: torch.Tensor,
        q_rope: Optional[torch.Tensor],
        layer: RadixAttention,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """This rank's absorbed-MLA decode partial and its base-2 LSE.

        Unlike the MHA path, the MLA model owns both the Q all-gather and the
        cross-rank merge (deepseek_common/attention_forward_methods/forward_mla.py),
        so q already carries every rank's heads and the merge wants the partial
        state rather than a finished output.
        """
        dcp = self.dcp_metadata
        num_tokens = q.shape[0]
        if dcp.page_table is None:
            # This rank owns no position of any request in the batch, so there is
            # no page table to read. Contribute a neutral state to the merge.
            return (
                q.new_zeros((num_tokens, layer.tp_q_head_num * layer.v_head_dim)),
                q.new_full(
                    (num_tokens, layer.tp_q_head_num),
                    -float("inf"),
                    dtype=torch.float32,
                ),
            )
        kv_cache = self.kv_layers.read(layer.layer_id).key().to(q.dtype)
        if q_rope is not None:
            q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            q_rope = q_rope.view(
                -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
            )
        else:
            q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
            q_nope = q_all[:, :, : layer.v_head_dim]
            q_rope = q_all[:, :, layer.v_head_dim :]

        out, lse = flash_mla_decode(
            q_nope,
            q_rope,
            kv_cache.view(-1, self.page_size, layer.head_dim),
            dcp.cache_seqlens_int32,
            dcp.page_table,
            self.workspace_decode,
            layer.scaling,
            # Pinned for the same batch-invariance reason as the non-DCP call.
            num_kv_splits=1,
            return_lse=True,
        )
        # A rank owning no position of a request gets NaN out and -inf lse back.
        # The merge weights it 0, but 0 * NaN stays NaN.
        empty = dcp.empty_lse_rows
        out.masked_fill_(empty.view(-1, 1, 1), 0.0)
        lse.masked_fill_(empty.unsqueeze(-1), -float("inf"))
        return out.flatten(1), lse

    @staticmethod
    def _single_token_self_attn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # sgl-kernel-xpu's varlen prefill kernel hangs at seqlen_q == 1, and softmax
        # over a single score is 1, so out is v and the LSE is that score.
        tokens, q_heads, _ = q.shape
        kv_heads = k.shape[1]
        group = q_heads // kv_heads
        scores = (
            q.view(tokens, kv_heads, group, -1).to(torch.float32) * k.unsqueeze(2)
        ).sum(-1).view(tokens, q_heads) * layer.scaling
        if layer.logit_cap is not None and layer.logit_cap > 0:
            scores = layer.logit_cap * torch.tanh(scores / layer.logit_cap)
        out = (
            v.unsqueeze(2)
            .expand(tokens, kv_heads, group, layer.v_head_dim)
            .reshape(tokens, q_heads, layer.v_head_dim)
        )
        return out, scores.contiguous()

    def _forward_extend_dcp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
        sinks: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert sinks is None, _DCP_SINKS_MSG
        assert k is not None and v is not None, (
            "DCP with cross-layer KV sharing is not supported on intel_xpu."
        )
        metadata = self.forward_metadata
        q_local = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
        k_local = k.contiguous().view(-1, layer.tp_k_head_num, layer.head_dim)
        v_local = v.contiguous().view(-1, layer.tp_v_head_num, layer.v_head_dim)
        if layer.tp_k_head_num > 1:
            # A rank may hold its whole DCP group's KV heads; keep the ones its Q uses.
            start = self.dcp_rank * layer.tp_k_head_num // self.dcp_size
            end = max(
                (self.dcp_rank + 1) * layer.tp_k_head_num // self.dcp_size, start + 1
            )
            k_local = k_local[:, start:end].contiguous()
            v_local = v_local[:, start:end].contiguous()

        if metadata.max_seq_len_q == 1:
            current_out, current_lse = self._single_token_self_attn(
                q_local, k_local, v_local, layer
            )
        else:
            current_out, current_lse, *_ = flash_attn_varlen_func(
                q=q_local,
                k=k_local,
                v=v_local,
                cu_seqlens_q=metadata.cu_seqlens_q,
                cu_seqlens_k=metadata.cu_seqlens_q,
                max_seqlen_q=metadata.max_seq_len_q,
                max_seqlen_k=metadata.max_seq_len_q,
                softmax_scale=layer.scaling,
                causal=causal,
                softcap=layer.logit_cap,
                return_softmax_lse=True,
            )
            current_lse = current_lse.transpose(0, 1).contiguous()

        no_prefix_on_any_rank = not any(forward_batch.extend_prefix_lens_cpu)
        if no_prefix_on_any_rank:
            return current_out.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

        q_all = self.dcp_group.all_gather(q_local, dim=1).contiguous()
        prefix_out, prefix_lse = self._dcp_partial_paged_attn(
            q_all, layer, metadata.cu_seqlens_q, metadata.max_seq_len_q
        )
        prefix_out, prefix_lse = cp_lse_ag_out_rs_mha(
            prefix_out.float(), prefix_lse, self.dcp_group, return_lse=True
        )
        out, _ = merge_state_v2_wrapper(
            prefix_out, prefix_lse, current_out.float(), current_lse
        )
        return out.to(q.dtype).view(-1, layer.tp_q_head_num * layer.v_head_dim)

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
    ) -> torch.Tensor:
        if k is None and v is None:
            # Cross-layer KV sharing (Gemma 4): see forward_extend for details.
            pass
        elif k is None or v is None:
            raise ValueError("Both k and v should be None or not None")
        else:
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                if not self.use_mla:
                    self._set_kv_buffer_mha(layer, forward_batch, cache_loc, k, v)
                else:
                    # Pass k_rope as-is like forward_extend: when rope is folded into
                    # k (k_rope is None), set_mla_kv_buffer stores the whole kv row.
                    self.kv_layers.layer(layer.layer_id).store_mla(
                        layer,
                        cache_loc,
                        k,
                        k_rope,
                    )

        # Use precomputed metadata across all layers
        metadata = self.forward_metadata
        local_attn_metadata = getattr(metadata, "local_attn_metadata", None)
        has_irope = hasattr(layer, "use_irope") and layer.use_irope
        if (
            has_irope
            and self.attention_chunk_size is not None
            and local_attn_metadata is None
        ):
            raise ValueError(
                "XPU decode graph does not support models with "
                "attention_chunk_size and use_irope (chunked local attention); "
                "local_attn_metadata is None."
            )
        use_local_attn = (
            self.attention_chunk_size is not None
            and local_attn_metadata is not None
            and has_irope
        )

        # When Spec Decode enabled, forward_decode would be called with two mode:
        # 1. DRAFT_DECODE: we enable cascade attention when top_k > 1
        # 2. IDLE: we don’t need cascade attention, spec_info will be none in this case
        use_cascade_attn = forward_batch.spec_info is not None and self.topk > 1

        # Calculate window size (can be moved to metadata if layer properties don't change)
        # we don't do layer.sliding_window_size - 1 since in model.get_attention_sliding_window_size() we already - 1
        # here is two side inclusive
        window_size = (
            (layer.sliding_window_size, 0)
            if layer.sliding_window_size is not None and layer.sliding_window_size > -1
            else (-1, -1)
        )
        # Mirror FlashAttentionBackend: ENCODER_ONLY / bidirectional layers
        # (DFLASH draft full_attention) are non-causal, not just cross-attention.
        causal = not (
            layer.is_cross_attention
            or layer.attn_type
            in (AttentionType.ENCODER_ONLY, AttentionType.DECODER_BIDIRECTIONAL)
        )

        if self.dcp_size > 1:
            assert window_size == (-1, -1), _DCP_SWA_MSG
            if self.use_mla:
                return self._forward_decode_dcp_mla(q, q_rope, layer)
            return self._forward_decode_dcp(q, layer, sinks)

        # For fa3 interface version compatibility, we put new fields into conditional keyword args
        kwargs = {}
        if sinks is not None:
            kwargs["sinks"] = sinks

        k_descale, v_descale = None, None
        # only use kv scaling if: 1) fp8 kv is explicitly enabled, 2) RadixAttention
        # has corresponding quantization method so that layer.k_scale is not None,
        # 3) layer.head_dim <= 256 since fa3 kernel require fp16 and bf16 data type in this case.
        if self.kv_cache_dtype_str != "auto" and layer.head_dim <= 256:
            if layer.k_scale is not None:
                descale_shape = (forward_batch.batch_size, layer.tp_k_head_num)
                k_descale = layer.k_scale.expand(descale_shape)
                v_descale = layer.v_scale.expand(descale_shape)
            q = q.to(self.kv_cache_dtype)
            q_rope = q_rope.to(self.kv_cache_dtype) if q_rope is not None else None
            k_rope = k_rope.to(self.kv_cache_dtype) if k_rope is not None else None
        if not self.use_mla:
            # Do multi-head attention

            # Only the MHA kernels below take num_splits. The MLA path calls
            # flash_mla_decode, whose own num_kv_splits already defaults to 1
            # (no split-KV), so it needs no deterministic override here.
            kwargs["num_splits"] = self.num_splits

            key_cache, value_cache = self.kv_layers.read(layer.layer_id).kv()
            key_cache = key_cache.view(
                -1, self.page_size, layer.tp_k_head_num, layer.head_dim
            )
            value_cache = value_cache.view(
                -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
            )

            if self.is_encoder_decoder and forward_batch.encoder_lens is not None:
                page_table, cache_seqlens, causal = self._encoder_decoder_page_table(
                    layer, metadata
                )
                o = self._forward_encoder_decoder_attn(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    key_cache=key_cache,
                    value_cache=value_cache,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=metadata.cu_seqlens_q,
                    max_seqlen_q=1,
                    scale=layer.scaling,
                    softcap=layer.logit_cap,
                    causal=causal,
                )
                return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

            if layer.is_cross_attention:
                # Always use non-chunked logic for cross-attention
                encoder_max_k = int(getattr(metadata, "encoder_max_seq_len_k", 0) or 0)
                o = flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=metadata.encoder_page_table,
                    cache_seqlens=metadata.encoder_lens_int32,
                    cu_seqlens_q=metadata.cu_seqlens_q,
                    cu_seqlens_k_new=None,
                    max_seqlen_q=1,
                    max_seqlen_k=encoder_max_k,
                    softmax_scale=layer.scaling,
                    causal=False,
                    window_size=(-1, -1),
                    softcap=layer.logit_cap,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    **kwargs,
                )
            elif use_local_attn:
                # Use chunked (local) attention batching for self-attention
                local_max_k = int(
                    getattr(local_attn_metadata, "local_max_seq_len", 0) or 0
                )
                o = flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=local_attn_metadata.local_block_table,
                    cache_seqlens=local_attn_metadata.local_seqused_k,
                    cu_seqlens_q=local_attn_metadata.local_query_start_loc,
                    cu_seqlens_k_new=None,
                    max_seqlen_q=local_attn_metadata.local_max_query_len,
                    max_seqlen_k=local_max_k,
                    softmax_scale=layer.scaling,
                    causal=True,
                    window_size=(-1, -1),
                    softcap=layer.logit_cap,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    **kwargs,
                )
            else:
                is_swa_layer = (
                    layer.sliding_window_size is not None
                    and layer.sliding_window_size > -1
                )

                page_table = metadata.page_table
                # For SWA layers on hybrid models, use the translated
                # SWA-pool page table so KV reads hit the correct pool.
                if is_swa_layer and self.use_sliding_window_kv_pool:
                    if metadata.swa_page_table is not None:
                        page_table = metadata.swa_page_table
                    else:
                        page_table = self.runner_ids.ids_in(
                            IdSpaceKind.SLIDING_WINDOW, metadata.page_table
                        ).to(torch.int32)

                cache_seqlens = metadata.cache_seqlens_int32
                max_seqlen_q = metadata.max_seq_len_q
                q_reshaped = q.contiguous().view(
                    -1, layer.tp_q_head_num, layer.head_dim
                )

                # Default: single-token self-attention
                max_k = int(getattr(metadata, "max_seq_len_k", 0) or 0)
                result = flash_attn_with_kvcache(
                    q=q_reshaped,
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=metadata.cu_seqlens_q,
                    cu_seqlens_k_new=None,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_k,
                    softmax_scale=layer.scaling,
                    causal=False if use_cascade_attn else causal,
                    window_size=window_size,
                    softcap=layer.logit_cap,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    return_softmax_lse=use_cascade_attn,
                    **kwargs,
                )
                if use_cascade_attn:
                    o, softmax_lse, *rest = result
                    expand = self.forward_metadata_spec_decode_expand
                    o_expand, lse_expand, *_ = self._forward_attn_flat_page_table(
                        q=q_reshaped,
                        key_cache=key_cache,
                        value_cache=value_cache,
                        page_table=expand.page_table,
                        cache_seqlens=expand.cache_seqlens_int32,
                        cu_seqlens_q=expand.cu_seqlens_q,
                        max_seqlen_q=expand.max_seq_len_q,
                        scale=layer.scaling,
                        softcap=layer.logit_cap,
                        window_size=window_size,
                        sinks=sinks,
                        return_softmax_lse=True,
                    )
                    o, _ = merge_state_v2(
                        o,
                        softmax_lse.T.contiguous(),
                        o_expand,
                        # lse_expand comes back as (Hq, total_q); merge_state wants (total_q, Hq).
                        lse_expand.T.contiguous(),
                    )
                else:
                    o = result
        else:
            # Do absorbed multi-latent attention
            kv_cache = self.kv_layers.read(layer.layer_id).key().to(q.dtype)
            assert not use_cascade_attn, "Cascade attention is not supported with MLA"

            if q_rope is not None:
                q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
                q_rope = q_rope.view(
                    -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
                )
            else:
                q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                q_nope = q_all[:, :, : layer.v_head_dim]
                q_rope = q_all[:, :, layer.v_head_dim :]

            o = flash_mla_decode(
                q_nope,
                q_rope,
                kv_cache.view(-1, self.page_size, layer.head_dim),
                metadata.cache_seqlens_int32,
                metadata.page_table,
                self.workspace_decode,
                layer.scaling,
                # flash_mla_decode's heuristic only kicks in when num_kv_splits
                # < 1, and it derives the split count from batch * num_heads and
                # seq_len_kv, which is not batch-invariant. Pin it to 1 (the
                # kernel's current default) so the reduction order stays fixed
                # regardless of upstream default changes.
                num_kv_splits=1,
            )

        out = o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        return out

    def get_cuda_graph_seq_len_fill_value(self):
        """Get the fill value for sequence length in CUDA graph."""
        return 1

    def _get_decode_tier_limits(self) -> tuple[tuple[str, int], ...]:
        return _decode_context_tier_limits(
            self.max_kv_len,
            self.page_size,
            getattr(self, "_decode_layer_shapes", ((0, -1),)),
        )

    def get_decode_graph_variants(
        self, capture_forward_mode: ForwardMode, captured_req_width: int
    ) -> Optional[SeqLenBucketGraphVariants]:
        """XPU context-aware decode graph variants aligned with FlashAttention split rules."""
        # MLA decode currently pins num_kv_splits=1 (matching eager),
        # encoder-decoder graphs are disabled, and non-zero num_splits bypasses
        # kernel split heuristics; in all these cases multi-tier graphs are skipped.
        if (
            capture_forward_mode != ForwardMode.DECODE
            or captured_req_width != 1
            or getattr(self, "is_encoder_decoder", False)
            or getattr(self, "use_mla", False)
            or getattr(self, "num_splits", 0) != 0
        ):
            return None

        limits = self._get_decode_tier_limits()
        if not limits:
            return None
        return SeqLenBucketGraphVariants(
            graph_limits=limits,
            fallback_label="long",
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Pre-allocate fixed-size tensors reused across XPU graph captures."""
        if getattr(self, "use_mla", False):
            workspace_decode_size = flash_mla_decode_get_workspace_size(
                max_seq_len=self.max_kv_len,
                num_batches=max_bs,
                num_heads=self.num_local_heads,
                page_size=self.page_size,
                num_kv_splits=1,
            )
            if (
                not hasattr(self, "workspace_decode")
                or self.workspace_decode is None
                or self.workspace_decode.numel() < workspace_decode_size
            ):
                self.workspace_decode = torch.empty(
                    workspace_decode_size, device=self.device, dtype=torch.uint8
                )
        self.decode_cuda_graph_metadata = {
            "cache_seqlens": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "cu_seqlens_q": torch.arange(
                0, max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "page_table": torch.zeros(
                max_bs, self.max_num_pages, dtype=torch.int32, device=self.device
            ),
            "strided_indices": torch.arange(
                0, self.max_kv_len, self.page_size, device=self.device
            ),
        }
        self._identity_cu_seqlens_q = torch.arange(
            0, max_bs + 1, dtype=torch.int32, device=self.device
        )
        self._cu_seqlens_q_dirty = False
        if self.use_sliding_window_kv_pool:
            self.decode_cuda_graph_metadata["swa_page_table"] = torch.zeros(
                max_bs, self.max_num_pages, dtype=torch.int32, device=self.device
            )
            self.decode_cuda_graph_metadata["swa_out_cache_loc"] = torch.zeros(
                max_num_tokens, dtype=torch.int64, device=self.device
            )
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
            self.encoder_metadata = {}

    def _spec_query_kv_offsets(
        self,
        is_verify: bool,
        is_draft_extend: bool,
        is_draft_decode: bool,
        spec_info,
    ) -> tuple[int, int]:
        """Per-request query-row count and how far the KV length must extend
        past ``seq_lens`` for each spec mode.
        """
        if is_verify:
            # DSpark's draft block reuses TARGET_VERIFY but packs
            # spec_info.num_tokens_per_req rows/req (gamma), not the gamma+1 the
            # real target verify packs; segment by the width spec_info carries so
            # the graph path matches the eager verify branch (mirrors triton).
            return spec_info.num_tokens_per_req, spec_info.num_tokens_per_req
        if is_draft_extend:
            # seq_lens already includes the extend tokens (standard extend
            # convention), so no KV offset is needed.
            return spec_info.num_tokens_per_req, 0
        if is_draft_decode:
            return 1, self.speculative_step_id + 1
        return 1, 0

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        """Unified graph capture/replay entry point for XPU full graph.

        Dispatches plain EXTEND (prefill full graph) vs decode / speculative modes.
        """
        forward_mode = forward_batch.forward_mode
        if forward_mode.is_extend() and not (
            forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
            or forward_mode.is_dllm_extend()
        ):
            self._init_full_cg_prefill_metadata(forward_batch, in_capture)
        else:
            self._init_full_cg_decode_metadata(forward_batch, in_capture)

    def _init_full_cg_decode_metadata(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        """Capture/replay metadata for the decode-runner full-CG modes
        (decode / idle / target_verify / draft_extend).

        Called by DecodeCudaGraphRunner / XPUGraphRunner:
          - capture: in_capture=True  → bind static metadata buffer slices, then fill
          - replay:  in_capture=False → update pre-allocated buffers in-place
          - eager:   via init_forward_metadata() default wrapper
        """
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info

        is_verify = forward_mode.is_target_verify()
        is_draft_decode = forward_mode.is_decode_or_idle() and spec_info is not None
        is_draft_extend = forward_mode.is_draft_extend_v2()
        assert forward_mode.is_decode_or_idle() or is_verify or is_draft_extend, (
            "XPUAttentionBackend XPU graph only supports decode / target-verify / draft-extend modes"
        )
        topk = getattr(self, "topk", 0) or 0
        if topk > 1 and (is_verify or is_draft_decode):
            raise NotImplementedError(
                f"XPUAttentionBackend graph mode does not yet support tree speculative "
                f"decoding with topk > 1 (got topk={topk}); use --speculative-eagle-topk 1 "
                "or disable decode graph."
            )

        q_len_per_req, kv_len_offset = self._spec_query_kv_offsets(
            is_verify, is_draft_extend, is_draft_decode, spec_info
        )

        if in_capture:
            # Bind static-shape slices of the pre-allocated buffers so the
            # captured graph always reads from the same storage addresses.
            metadata = FlashAttentionMetadata()
            metadata.cache_seqlens_int32 = self.decode_cuda_graph_metadata[
                "cache_seqlens"
            ][:bs]
            metadata.cu_seqlens_q = self.decode_cuda_graph_metadata["cu_seqlens_q"][
                : bs + 1
            ]
            metadata.cu_seqlens_k = self.decode_cuda_graph_metadata["cu_seqlens_k"][
                : bs + 1
            ]
            metadata.page_table = self.decode_cuda_graph_metadata["page_table"][:bs, :]
            if self.use_sliding_window_kv_pool:
                # Bind SWA page table slice so the graph captures the right tensor.
                metadata.swa_page_table = self.decode_cuda_graph_metadata[
                    "swa_page_table"
                ][:bs, :]
            if self.is_encoder_decoder and forward_batch.encoder_lens is not None:
                encoder_bs = forward_batch.encoder_lens.numel()
                metadata.encoder_lens_int32 = self.encoder_metadata[
                    "encoder_lens_int32"
                ][:encoder_bs]
                metadata.encoder_cu_seqlens_k = self.encoder_metadata[
                    "encoder_cu_seqlens_k"
                ][: encoder_bs + 1]
                metadata.encoder_page_table = self.encoder_metadata[
                    "encoder_page_table"
                ][:bs, :]
            self.decode_cuda_graph_metadata[bs] = metadata

        # Both capture and replay: fill data into the pre-allocated buffers.
        seq_lens = seq_lens[:bs]
        seq_lens_cpu = seq_lens_cpu[:bs] if seq_lens_cpu is not None else None
        req_pool_indices = req_pool_indices[:bs]

        metadata = self.decode_cuda_graph_metadata[bs]
        max_len = (
            seq_lens_cpu.max().item()
            if seq_lens_cpu is not None
            else seq_lens.max().item()
        )
        metadata.max_seq_len_k = max_len + kv_len_offset

        # target-verify and draft-extend pack multiple query rows per request;
        # draft-extend may carry variable per-request accepted lengths via
        # spec_info.extend_seq_lens_tensor, whereas target-verify uses a uniform
        # strided ramp (0, q, 2q, ...). Plain/draft decode restore the identity
        # ramp so switching modes on the same backend never leaves stale offsets.
        if is_draft_extend:
            extend_seq_lens_tensor = getattr(spec_info, "extend_seq_lens_tensor", None)
            extend_seq_lens_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            dev = metadata.cu_seqlens_q.device
            if extend_seq_lens_tensor is not None:
                raw_tensor = extend_seq_lens_tensor.reshape(-1).to(
                    dtype=torch.int32, device=dev
                )
            elif extend_seq_lens_cpu is not None:
                raw_tensor = torch.as_tensor(
                    extend_seq_lens_cpu, dtype=torch.int32, device=dev
                )
            else:
                raw_tensor = None

            if raw_tensor is not None:
                if raw_tensor.numel() < bs:
                    extend_seq_lens = torch.zeros((bs,), dtype=torch.int32, device=dev)
                    extend_seq_lens[: raw_tensor.numel()].copy_(raw_tensor)
                else:
                    extend_seq_lens = raw_tensor[:bs]
            else:
                extend_seq_lens = torch.full(
                    (bs,),
                    q_len_per_req,
                    dtype=torch.int32,
                    device=dev,
                )
            metadata.max_seq_len_q = (
                int(max(extend_seq_lens_cpu[:bs], default=q_len_per_req))
                if extend_seq_lens_cpu
                else q_len_per_req
            )
            metadata.cu_seqlens_q[0] = 0
            torch.cumsum(
                extend_seq_lens,
                dim=0,
                dtype=torch.int32,
                out=metadata.cu_seqlens_q[1 : bs + 1],
            )
            self._cu_seqlens_q_dirty = True
        elif q_len_per_req > 1:
            metadata.max_seq_len_q = q_len_per_req
            torch.arange(
                0,
                (bs + 1) * q_len_per_req,
                q_len_per_req,
                dtype=torch.int32,
                device=metadata.cu_seqlens_q.device,
                out=metadata.cu_seqlens_q[: bs + 1],
            )
            self._cu_seqlens_q_dirty = True
        else:
            metadata.max_seq_len_q = 1
            if getattr(self, "_cu_seqlens_q_dirty", False):
                identity_ramp = getattr(self, "_identity_cu_seqlens_q", None)
                backing = (
                    self.decode_cuda_graph_metadata.get("cu_seqlens_q")
                    if isinstance(
                        getattr(self, "decode_cuda_graph_metadata", None), dict
                    )
                    else None
                )
                if (
                    identity_ramp is not None
                    and backing is not None
                    and backing.shape == identity_ramp.shape
                ):
                    backing.copy_(identity_ramp)
                else:
                    torch.arange(
                        0,
                        bs + 1,
                        dtype=torch.int32,
                        device=metadata.cu_seqlens_q.device,
                        out=metadata.cu_seqlens_q[: bs + 1],
                    )
                self._cu_seqlens_q_dirty = False

        if self.is_encoder_decoder and forward_batch.encoder_lens is not None:
            kv_seqlens = (seq_lens + kv_len_offset).to(torch.int32)
            metadata.cache_seqlens_int32.copy_(kv_seqlens)
            metadata.cu_seqlens_k[0] = 0
            metadata.cu_seqlens_k[1 : bs + 1].copy_(torch.cumsum(kv_seqlens, dim=0))

            encoder_lens = forward_batch.encoder_lens[:bs].to(torch.int32)
            metadata.encoder_max_seq_len_k = int(encoder_lens.max().item())
            metadata.encoder_lens_int32.copy_(encoder_lens)
            metadata.encoder_cu_seqlens_k[0] = 0
            metadata.encoder_cu_seqlens_k[1 : bs + 1].copy_(
                torch.cumsum(encoder_lens, dim=0, dtype=torch.int32)
            )
            metadata.encoder_page_table[:bs, : metadata.encoder_max_seq_len_k].copy_(
                self.req_to_token[
                    req_pool_indices, : metadata.encoder_max_seq_len_k
                ].to(torch.int32)
            )
            # Self-attention (text) page_table: decoder tokens start after encoder tokens.
            text_max = metadata.max_seq_len_k
            arange_text = torch.arange(text_max, device=req_pool_indices.device)
            text_col = encoder_lens[:bs].long().unsqueeze(1) + arange_text.unsqueeze(0)
            text_row = req_pool_indices.unsqueeze(1).expand(-1, text_max)
            metadata.page_table[:bs, :text_max].copy_(
                self.req_to_token[text_row, text_col].to(torch.int32)
            )
            metadata.page_table[:bs, text_max:].zero_()
        else:
            # cache_seqlens_int32, cu_seqlens_k, page_table (and swa_page_table)
            # in one fused Triton launch.
            self._set_decode_page_metadata(
                metadata=metadata,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_len_delta=kv_len_offset,
            )

        if self.use_sliding_window_kv_pool:
            if forward_batch.out_cache_loc is None:
                raise ValueError(
                    f"out_cache_loc is None for hybrid SWA model in graph "
                    f"{'capture' if in_capture else 'replay'} "
                    f"(forward_mode={forward_batch.forward_mode}). This should not happen."
                )
            swa_out_cache_loc = self.decode_cuda_graph_metadata["swa_out_cache_loc"]
            n = forward_batch.out_cache_loc.shape[0]
            swa_out_cache_loc[n:].zero_()
            swa_out_cache_loc[:n].copy_(
                self.runner_ids.ids_in(
                    IdSpaceKind.SLIDING_WINDOW, forward_batch.out_cache_loc
                )
            )
            metadata.swa_out_cache_loc = swa_out_cache_loc[:n]

        if in_capture:
            from sglang.srt.model_executor.runner_utils.capture_mode import (
                get_capture_attention_variant,
            )

            variant = get_capture_attention_variant()
            tier_dict = dict(self._get_decode_tier_limits())
            if variant is not None and variant != "long" and variant not in tier_dict:
                raise ValueError(f"Unknown XPU decode graph variant {variant!r}")
            metadata.max_seq_len_k = tier_dict.get(variant, self.max_kv_len)

        self.forward_metadata = metadata

    def _set_decode_page_metadata(
        self,
        *,
        metadata: FlashAttentionMetadata,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_len_delta: int,
    ) -> None:
        """Fill ``cache_seqlens_int32``, ``cu_seqlens_k`` and the page table(s)
        for (speculative) decode with one fused Triton launch.

        Uses the same ``normal_decode_set_metadata`` kernel as the FlashAttention
        backend instead of the separate gather / floor-divide / int32 cast /
        copy / zero_ sequence plus the seq-len cast and cumsum.

        Contract (shared with the FlashAttention backend): only the live prefix
        of each page-table row, ``cdiv(seq_len + seq_len_delta, page_size)``
        pages, is rewritten; columns past it keep their previous values.
        Consumers bound their reads by ``cache_seqlens_int32``, and stale
        entries are always in-range page ids written by earlier steps (or zero
        from allocation), so whole-table gathers stay in bounds too.
        """
        max_seq_pages = (metadata.max_seq_len_k + self.page_size - 1) // self.page_size
        use_swa = self.use_sliding_window_kv_pool
        normal_decode_set_metadata(
            cache_seqlens_int32=metadata.cache_seqlens_int32,
            cu_seqlens_k=metadata.cu_seqlens_k,
            page_table=metadata.page_table,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            max_seq_pages=max_seq_pages,
            seq_lens=seq_lens,
            seq_len_delta=seq_len_delta,
            page_size=self.page_size,
            swa_page_table=metadata.swa_page_table if use_swa else None,
            full_to_swa_index_mapping=(
                self.token_to_kv_pool.full_to_swa_index_mapping if use_swa else None
            ),
        )

    def _init_full_cg_prefill_metadata(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool,
    ):
        """Capture/replay metadata for plain EXTEND under XPU full prefill
        graph. Mirrors FlashAttentionBackend._init_full_cg_prefill_metadata,
        plus page_size >= 1 support (Intel XPU page size is typically in {16, 32, 64, 128}):

        - All tensors live in dedicated preallocated buffers (the captured
          kernels hold their addresses; refilled in place each replay);
        - cu_seqlens_q gets its own buffer (never aliased to cu_seqlens_k,
          unlike eager no-prefix path) so prefix replays stay correct;
        - max_seq_len_q / max_seq_len_k are baked at capture as upper bounds
          (num_tokens in this bucket / effective_context_len): the kernel reads real
          work extents from the cu_seqlens / cache_seqlens device buffers;
        - page_table is page-granularity (one column per `page_size` tokens),
          converted from the token-granularity req_to_token table via strided
          sampling + integer division, matching decode metadata.
        """
        bs = forward_batch.batch_size
        self.bidirectional_block_ids = None
        self.bidirectional_sliding_layers_only = False
        if self.attention_chunk_size is not None:
            raise ValueError(
                "Full prefill graph does not support models with "
                f"attention_chunk_size ({self.attention_chunk_size})."
            )
        max_seq_len_override = getattr(forward_batch, "max_seq_len_override", None)
        if max_seq_len_override is not None and max_seq_len_override > 0:
            effective_context_len = min(max_seq_len_override, self.max_kv_len)
            max_num_pages = (
                effective_context_len + self.page_size - 1
            ) // self.page_size
        else:
            effective_context_len = self.max_kv_len
            max_num_pages = self.max_num_pages
        existing_metadata = getattr(self, "full_cg_prefill_metadata", None)
        if (
            in_capture
            and existing_metadata is not None
            and (
                getattr(self, "_full_cg_prefill_context_len", None)
                != effective_context_len
                or existing_metadata.page_table.shape[0] != bs
            )
        ):
            raise ValueError(
                "XPU full prefill graph captures must use one fixed "
                "max_seq_len_override and request slot count (batch size); "
                "increasing or changing them after capture would invalidate "
                "metadata addresses held by earlier graphs."
            )
        if in_capture and existing_metadata is None:
            device = forward_batch.seq_lens.device
            m = FlashAttentionMetadata()
            m.cache_seqlens_int32 = torch.zeros((bs,), dtype=torch.int32, device=device)
            m.cu_seqlens_q = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
            m.cu_seqlens_k = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
            m.page_table = torch.zeros(
                (bs, max_num_pages), dtype=torch.int32, device=device
            )
            self.full_cg_prefill_metadata = m
            self._full_cg_prefill_context_len = effective_context_len
            self.full_cg_prefill_strided_indices = torch.arange(
                0, effective_context_len, self.page_size, device=device
            )
            if self.use_sliding_window_kv_pool:
                assert forward_batch.out_cache_loc is not None
                m.swa_page_table = torch.zeros(
                    (bs, max_num_pages), dtype=torch.int32, device=device
                )
                self.full_cg_prefill_swa_out_cache_loc = torch.zeros(
                    (forward_batch.out_cache_loc.shape[0],),
                    dtype=torch.int64,
                    device=device,
                )
        m = self.full_cg_prefill_metadata
        assert m is not None and bs == m.cache_seqlens_int32.shape[0], (
            "full-CG prefill metadata must be created at capture with the same "
            "fixed request-slot count used at replay"
        )

        seq_lens = forward_batch.seq_lens[:bs]
        m.cache_seqlens_int32.copy_(seq_lens.to(torch.int32))
        m.cu_seqlens_k[1:].copy_(torch.cumsum(seq_lens.to(torch.int32), dim=0))
        m.cu_seqlens_q[1:].copy_(
            torch.cumsum(forward_batch.extend_seq_lens[:bs].to(torch.int32), dim=0)
        )
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
            max_seq_len_k = int(seq_lens_cpu[:bs].max().item())
        else:
            max_seq_len_k = int(seq_lens[:bs].max().item())

        captured_limit = getattr(self, "_full_cg_prefill_context_len", None)
        if max_seq_len_k > 0:
            if captured_limit is not None and max_seq_len_k > captured_limit:
                raise ValueError(
                    f"Replay max_seq_len_k ({max_seq_len_k}) exceeds captured "
                    f"full-CG prefill context limit ({captured_limit})."
                )
            num_pages = (max_seq_len_k + self.page_size - 1) // self.page_size
            valid_mask = (
                self.full_cg_prefill_strided_indices[:num_pages][None, :]
                < seq_lens[:, None]
            )
            token_slots = self.req_to_token[
                forward_batch.req_pool_indices[:bs][:, None],
                self.full_cg_prefill_strided_indices[:num_pages][None, :],
            ]
            safe_token_slots = torch.where(
                valid_mask, token_slots, torch.zeros_like(token_slots)
            )
            page_table_slice = (
                safe_token_slots // self.page_size
                if self.page_size > 1
                else safe_token_slots
            )
            page_table_slice = torch.where(
                valid_mask, page_table_slice, torch.zeros_like(page_table_slice)
            )
            m.page_table[:, :num_pages].copy_(page_table_slice.to(torch.int32))
            m.page_table[:, num_pages:].zero_()
            if self.use_sliding_window_kv_pool:
                swa_starts = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    safe_token_slots
                )
                swa_page_slice = (
                    swa_starts // self.page_size if self.page_size > 1 else swa_starts
                )
                swa_page_slice = torch.where(
                    valid_mask, swa_page_slice, torch.zeros_like(swa_page_slice)
                )
                m.swa_page_table[:, :num_pages].copy_(swa_page_slice.to(torch.int32))
                m.swa_page_table[:, num_pages:].zero_()
        else:
            m.page_table.zero_()
            if self.use_sliding_window_kv_pool:
                m.swa_page_table.zero_()

        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            num_out = forward_batch.out_cache_loc.shape[0]
            assert_buffer_fits(
                num_out,
                self.full_cg_prefill_swa_out_cache_loc.shape[0],
                "full-CG prefill SWA write-location buffer",
            )
            if in_capture:
                self.full_cg_prefill_swa_out_cache_loc[:num_out].zero_()
            else:
                swa_write_loc = self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    forward_batch.out_cache_loc
                )
                self.full_cg_prefill_swa_out_cache_loc[:num_out].copy_(swa_write_loc)
            self.full_cg_prefill_swa_out_cache_loc[num_out:].zero_()
            m.swa_out_cache_loc = self.full_cg_prefill_swa_out_cache_loc[:num_out]

        m.max_seq_len_k = max_seq_len_k
        if in_capture:
            # Baked into the captured kernel launches; upper bounds only.
            m.max_seq_len_q = forward_batch.positions.numel()
            m.max_seq_len_k = effective_context_len
        self.forward_metadata = m

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        """Graph-recordable ops for XPU graph (no-op: all metadata setup is
        host-side and lives in init_forward_metadata_out_graph)."""

    def _init_local_attn_metadata(
        self,
        forwardbatch: ForwardBatch,
        metadata: FlashAttentionMetadata,
        device,
    ):
        """Centralized utility to initialize local_attn_metadata if chunked attention is enabled."""
        if self.attention_chunk_size is None:
            metadata.local_attn_metadata = None
            return

        cu_seqlens_q = metadata.cu_seqlens_q
        cache_seqlens_int32 = metadata.cache_seqlens_int32
        if self.is_hybrid_swa:
            page_table = self.token_to_kv_pool.full_to_swa_index_mapping[
                metadata.page_table
            ].to(torch.int32)
        else:
            page_table = metadata.page_table
        if cu_seqlens_q is None or cache_seqlens_int32 is None or page_table is None:
            metadata.local_attn_metadata = None
            return

        # make_local_attention_virtual_batches expects a page-granularity block table:
        # column p is the logical page number, and the value stored at that column is the
        # physical page index. The raw req_to_token table is token-granularity (column i =
        # the KV slot for token i), so when page_size > 1 we must stride and divide first
        # so that block_starts = k_seqstarts_absolute // page_size correctly indexes the table.
        if self.page_size > 1:
            strided_indices = torch.arange(
                0, page_table.shape[1], self.page_size, device=page_table.device
            )
            page_table = page_table[:, strided_indices] // self.page_size

        cu_seqlens_q_np = cu_seqlens_q.cpu().numpy()
        seq_lens_np = cache_seqlens_int32.cpu().numpy()
        (
            seqlens_q_local_np,
            cu_seqlens_q_local_np,
            seqlens_k_local_np,
            block_table_local,
        ) = make_local_attention_virtual_batches(
            self.attention_chunk_size,
            cu_seqlens_q_np,
            seq_lens_np,
            page_table,
            self.page_size,
        )

        local_metadata = LocalAttentionMetadata(
            local_query_start_loc=torch.from_numpy(cu_seqlens_q_local_np).to(device),
            local_seqused_k=torch.from_numpy(seqlens_k_local_np).to(device),
            local_block_table=block_table_local.to(device),
            local_max_query_len=int(seqlens_q_local_np.max()),
            local_max_seq_len=int(seqlens_k_local_np.max()),
        )
        metadata.local_attn_metadata = local_metadata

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

        prepare_swa_spec_page_table_triton(
            page_table,
            metadata.page_table,
            metadata_expand.page_table,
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

    def _has_bidirectional_mm_model(self) -> bool:
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None)
        return model is not None and hasattr(model, "prepare_attn_masks")

    def _is_full_prefill_graph(self) -> bool:
        return check_cuda_graph_backend(Phase.PREFILL, Backend.FULL)

    def can_run_prefill_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        """Route bidirectional-image multimodal models (Gemma 3/4) to eager
        under Full prefill graph; BCG handles them via per-step eager breaks."""
        if (
            self._is_full_prefill_graph()
            and self._has_bidirectional_mm_model()
            and forward_batch.contains_mm_inputs()
        ):
            return False
        return True

    def vote_prefill_cuda_graph(self, batch: Any) -> bool:
        """Schedule-time DP prefill-graph vote for bidirectional-image multimodal."""
        if (
            self._is_full_prefill_graph()
            and self._has_bidirectional_mm_model()
            and any(
                mm is not None and mm.contains_mm_input()
                for mm in getattr(batch, "multimodal_inputs", None) or ()
            )
        ):
            return False
        return True


class XPUMultiStepDraftBackend:
    """Wrap multiple XPU attention backends for consecutive draft decode steps."""

    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = [
            XPUAttentionBackend(
                model_runner,
                skip_prefill=True,
                speculative_step_id=i,
                topk=topk,
                speculative_num_steps=speculative_num_steps,
            )
            for i in range(speculative_num_steps - 1)
        ]
        self.device = model_runner.device
        self.token_to_kv_pool = model_runner.token_to_kv_pool

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for attn_backend in self.attn_backends:
            attn_backend.init_cuda_graph_state(max_bs, max_num_tokens)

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
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_out_graph(
                inner_fb, in_capture=in_capture
            )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)
