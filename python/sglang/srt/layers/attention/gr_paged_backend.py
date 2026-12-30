"""GR attention over paged context and a group-owned beam arena.

Prefill reuses FA4. SM90 and SM120 use architecture-specific CuTe decode kernels.
Context plus selected ancestry is one softmax domain during decode.
"""

from __future__ import annotations

from itertools import accumulate
from math import gcd

import msgspec
import torch

from sglang.kernels.ops.attention.flash_attention_v4 import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from sglang.kernels.ops.attention.gr_paged_decode_attention import (
    gr_paged_decode_attention,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.utils.device import async_h2d, is_pin_memory_available


class _PrefillMetadata(msgspec.Struct, frozen=True):
    context_pages: torch.Tensor
    context_len: int
    prefix_len: int
    prefill_page_size: int
    block_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    max_seqlen_k: int
    max_seqlen_q: int | None = None


class _DecodeMetadata(msgspec.Struct, frozen=True):
    page_size: int
    beam_width: int
    decode_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    context_lens: torch.Tensor
    history_lens: torch.Tensor
    persist_current: torch.Tensor | None = None
    beam_widths: torch.Tensor | None = None
    row_indices: torch.Tensor | None = None
    # Graph warmup and capture must use the same static tensor layouts.
    decode_workspace = None

    @property
    def batch_size(self):
        return self.decode_views[0].shape[0]

    def fits(self, meta) -> bool:
        # A single group can pad its beams. Multiple groups use a fixed
        # stride between leaders, so only whole groups may be padded.
        return (
            meta.page_size == self.page_size
            and meta.batch_size <= self.batch_size
            and meta.beam_width <= self.beam_width
            and (meta.batch_size == 1 or meta.beam_width == self.beam_width)
        )


def _context_locations(pages, length, page_size):
    positions = torch.arange(length, device=pages.device, dtype=torch.int64)
    return pages[positions // page_size].long() * page_size + positions % page_size


def validate_gr_paged_configuration(config):
    """One startup guard for the explicitly bounded GR backend."""
    required = {
        "enable_gr": True,
        "attention_backend": "gr_paged",
        "chunked_prefill_size": -1,
    }
    for name, expected in required.items():
        if config.get(name) != expected:
            raise ValueError(f"gr_paged requires {name}={expected!r}")
    if config.get("cuda_graph_backend_decode") not in ("disabled", "full"):
        raise ValueError("gr_paged requires decode Graph disabled or full")
    if config.get("cuda_graph_backend_prefill") not in ("disabled", "breakable"):
        raise ValueError("gr_paged requires prefill Graph disabled or breakable")
    if config.get("tp_size", 1) not in (1, 2, 4):
        raise ValueError("gr_paged currently supports TP=1, 2 or 4")
    if not isinstance(config.get("page_size"), int) or config["page_size"] <= 0:
        raise ValueError("gr_paged requires a positive integer page_size")
    for name in ("pp_size", "dp_size", "attn_dp_size", "attn_cp_size", "dcp_size"):
        if config.get(name, 1) != 1:
            raise ValueError(f"gr_paged requires {name}=1")
    for name in (
        "quantization",
        "speculative_algorithm",
        "enable_torch_compile",
        "enable_lora",
        "enable_layernorm_sp",
        "enable_hierarchical_cache",
        "enable_unified_memory",
        "enable_deterministic_inference",
        "enable_page_major_kv_layout",
        "enable_session_radix_cache",
        "enable_unified_cache_external_linker",
        "enable_prefill_cp",
        "enable_mixed_chunk",
        "enable_two_batch_overlap",
        "enable_priority_scheduling",
    ):
        if config.get(name):
            raise ValueError(f"gr_paged does not support {name}")
    for name in ("prefill_attention_backend", "decode_attention_backend"):
        if config.get(name) not in (None, "gr_paged"):
            raise ValueError(f"gr_paged requires {name}=gr_paged")


class GRPagedAttentionBackend(AttentionBackend):
    """Ordinary SGLang backend; owns compute scratch, never KV allocations."""

    _cuda_graph_metadata = None
    _loaded_beam_graph_inputs = None

    def __init__(self, runner):
        super().__init__()
        config = get_context().resolved_server_args_dict()
        # Per-phase flags may be unset when the graph modes came from
        # --cuda-graph-config or the platform defaults.
        graph = get_exec().graph.cuda_graph_config
        if graph is not None:
            config["cuda_graph_backend_decode"] = graph.decode.backend
            config["cuda_graph_backend_prefill"] = graph.prefill.backend
        validate_gr_paged_configuration(config)
        self.req_to_token_pool = runner.req_to_token_pool
        self.token_to_kv_pool = runner.token_to_kv_pool
        self.page_size = runner.page_size
        self.data_type = runner.dtype
        self.kv_cache_dtype = runner.kv_cache_dtype
        if self.data_type != torch.bfloat16 or self.kv_cache_dtype != torch.bfloat16:
            raise ValueError("gr_paged currently requires BF16 model and KV")
        if (
            runner.runner_ids.is_translating
            or type(self.token_to_kv_pool) is not MHATokenToKVPool
            or self.token_to_kv_pool.kv_cache_layout != "nhd"
        ):
            raise ValueError("gr_paged requires the plain static NHD MHA KV pool")
        if config.get("tp_size", 1) > runner.model_config.get_num_kv_heads(1):
            raise ValueError("gr_paged requires head-sharded KV (TP <= KV heads)")
        if self.token_to_kv_pool.page_size != self.page_size:
            raise ValueError("gr_paged backend and KV pool page sizes must agree")
        torch.backends.cuda.matmul.allow_tf32 = False

    @property
    def requires_eager_metadata(self):
        return True

    def shared_read_ends(self, forward_mode):
        # Native graph inputs are snapshots. GR state fences ancestry reads,
        # context checkpointing and retirement after the later beam selection.
        if forward_mode.is_decode():
            return SharedReadEnds.IN_REPLAY
        return SharedReadEnds.UNKNOWN

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        capacity = self.req_to_token_pool.row_width
        device = self.req_to_token_pool.req_to_token.device
        self._graph_beam_width = envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get()
        width = self._graph_beam_width or max_bs
        max_groups = max(1, max_bs // width)
        max_pages_per_step = max(
            (max_bs + self.page_size - 1) // self.page_size,
            max_groups * ((width + self.page_size - 1) // self.page_size),
        )
        # All captured row buckets share these buffers. Only their views differ.
        self._cuda_graph_pages = torch.zeros(
            (max_groups, (capacity + self.page_size - 1) // self.page_size),
            dtype=torch.int64,
            device=device,
        )
        self._cuda_graph_beam_pages = torch.zeros(
            (1, capacity, max_pages_per_step),
            dtype=torch.int64,
            device=device,
        )
        self._cuda_graph_ancestors = torch.zeros(
            (1, capacity, max_bs), dtype=torch.int64, device=device
        ).transpose(1, 2)
        self._cuda_graph_lengths = torch.ones(
            4 * max_groups, dtype=torch.int32, device=device
        )
        self._cuda_graph_rows = torch.arange(max_bs, dtype=torch.int64, device=device)
        self._cuda_graph_metadata = {}

    def init_dummy_forward_metadata(self, batch):
        if batch.forward_mode.is_decode() and self._cuda_graph_metadata is None:
            self.init_cuda_graph_state(batch.batch_size, batch.batch_size)
        self.init_forward_metadata_out_graph(batch, in_capture=True)

    def can_replay_gr_graph(self, meta, *, graph_size):
        captured = self._cuda_graph_metadata.get(graph_size)
        return captured is not None and captured.fits(meta)

    def prepare_beam_graph_inputs(self, graph_size, max_history_len=None):
        """Return fixed views over the existing decode graph buffers."""
        metadata = self._cuda_graph_metadata
        if graph_size > self._cuda_graph_ancestors.shape[1]:
            raise ValueError("GR beam width exceeds the decode graph capacity")
        if max_history_len is not None and not (
            0 < max_history_len <= self._cuda_graph_ancestors.shape[2]
        ):
            raise ValueError("GR history exceeds the decode graph capacity")
        width = self._graph_beam_width
        width = width if width and graph_size % width == 0 else graph_size
        groups = graph_size // width
        if graph_size not in metadata:
            page_count = (width + self.page_size - 1) // self.page_size
            beam_pages = (
                self._cuda_graph_beam_pages[0, :, : groups * page_count]
                .view(-1, groups, page_count)
                .permute(1, 0, 2)
            )
            ancestors = self._cuda_graph_ancestors[0, :graph_size].transpose(0, 1)
            ancestors = ancestors.reshape(-1, groups, width).permute(1, 2, 0)
            lengths = self._cuda_graph_lengths[: 4 * groups].view(4, groups)
            metadata[graph_size] = _DecodeMetadata(
                page_size=self.page_size,
                beam_width=width,
                decode_views=(
                    self._cuda_graph_pages[:groups],
                    beam_pages,
                    ancestors,
                ),
                context_lens=lengths[0, :groups],
                history_lens=lengths[1, :groups],
                persist_current=lengths[2, :groups],
                beam_widths=lengths[3, :groups],
                row_indices=(
                    self._cuda_graph_rows[:graph_size].clone().view(groups, width)
                    if groups > 1
                    else None
                ),
            )
        captured = metadata[graph_size]
        captured.context_lens.fill_(1)
        captured.history_lens.zero_()
        captured.persist_current.zero_()
        captured.beam_widths.fill_(width)
        pages, beam_pages, ancestors = captured.decode_views
        pages[:, 0].zero_()
        beam_pages[:, 0, 0].zero_()
        ancestors[:, :, 0].zero_()
        return captured

    def load_beam_graph_inputs(self, meta, graph_size, max_history_len=None):
        """Refresh the fixed addressing snapshot once before graph replay."""
        if meta is None or meta.page_size != self.page_size:
            raise ValueError("gr_paged decode requires matching GR page metadata")
        captured = self._cuda_graph_metadata.get(graph_size)
        if captured is None:
            captured = self.prepare_beam_graph_inputs(graph_size, max_history_len)
        width = meta.beam_width
        pages, beam_pages, ancestors = captured.decode_views
        if not captured.fits(meta):
            raise ValueError("GR metadata exceeds the decode graph capacity")
        context_lens, history_lens, persist_current, beam_widths = [], [], [], []
        for b, group in enumerate(meta.groups):
            history_len = group.step + 1
            if (
                history_len > ancestors.shape[2]
                or group.context_len > self.req_to_token_pool.row_width
                or (
                    max_history_len is not None
                    and (width != captured.beam_width or history_len > max_history_len)
                )
            ):
                raise ValueError("GR metadata exceeds the decode graph capacity")
            pages[b, : group.context_pages.numel()].copy_(group.context_pages)
            beam_pages[b, :history_len, : group.beam_pages.shape[1]].copy_(
                group.beam_pages[:history_len]
            )
            ancestors[b, :width, :history_len].copy_(group.topk_indices)
            if width < captured.beam_width:
                ancestors[b, width:, :history_len].zero_()
            context_lens.append(group.context_len)
            history_lens.append(history_len)
            persist_current.append(group.persist_current)
            beam_widths.append(group.beam_width)
        padding = captured.batch_size - meta.batch_size
        context_lens.extend([1] * padding)
        history_lens.extend([0] * padding)
        persist_current.extend([0] * padding)
        beam_widths.extend([0] * padding)
        if padding:
            pages[meta.batch_size :, 0].zero_()
        if captured.row_indices is not None:
            captured.row_indices.view(-1).copy_(self._cuda_graph_rows[:graph_size])
            if meta.row_indices is not None:
                captured.row_indices[: meta.batch_size].copy_(meta.row_indices)
        pin = is_pin_memory_available(pages.device)
        lengths = torch.tensor(
            [context_lens, history_lens, persist_current, beam_widths],
            dtype=torch.int32,
            pin_memory=pin,
        )
        self._cuda_graph_lengths[: 4 * captured.batch_size].copy_(
            lengths.view(-1), non_blocking=pin
        )
        return captured

    def bind_beam_graph_inputs(self, metadata, *, source=None):
        """Install a graph snapshot and remember which replay source loaded it."""
        if source is not None:
            self._loaded_beam_graph_inputs = (source, metadata)
        self.forward_metadata = metadata
        self.context_lens = metadata.context_lens
        self.history_lens = metadata.history_lens
        self.persist_current = metadata.persist_current
        self.beam_widths = metadata.beam_widths

    def init_forward_metadata_out_graph(self, batch, in_capture=False):
        if not batch.forward_mode.is_decode():
            return self.init_forward_metadata(batch)
        beam = batch.beam if in_capture else None
        meta = beam.gr_paged_metadata if beam is not None else None
        if meta is None:
            meta = batch.gr_paged_metadata
        loaded = self._loaded_beam_graph_inputs
        if not in_capture and loaded is not None and loaded[0] is meta:
            self.bind_beam_graph_inputs(loaded[1])
            return
        self._loaded_beam_graph_inputs = None
        if not isinstance(meta, _DecodeMetadata):
            meta = (
                self.prepare_beam_graph_inputs(batch.batch_size)
                if in_capture
                else self.load_beam_graph_inputs(meta, batch.batch_size)
            )
        self.bind_beam_graph_inputs(meta)

    def init_forward_metadata(self, batch):
        self._loaded_beam_graph_inputs = None
        if batch.forward_mode.is_decode():
            meta = batch.gr_paged_metadata
            if meta is None or meta.page_size != self.page_size:
                raise ValueError("gr_paged decode requires matching GR page metadata")
            self.forward_metadata = meta
            lengths = async_h2d(
                [
                    [group.context_len for group in meta.groups],
                    [group.step + 1 for group in meta.groups],
                    [group.persist_current for group in meta.groups],
                    [group.beam_width for group in meta.groups],
                ],
                dtype=torch.int32,
                device=meta.groups[0].context_pages.device,
            )
            (
                self.context_lens,
                self.history_lens,
                self.persist_current,
                self.beam_widths,
            ) = lengths.unbind(0)
        elif batch.forward_mode.is_extend() and not batch.forward_mode.is_mixed():
            prefixes = batch.extend_prefix_lens_cpu
            query_lens = batch.extend_seq_lens_cpu
            context_lens = [p + q for p, q in zip(prefixes, query_lens)]
            if not query_lens or min(query_lens) < 1:
                raise ValueError("gr_paged requires a nonempty prefill suffix")
            page_rows = [
                self.req_to_token_pool.req_to_token[
                    batch.req_pool_indices[b : b + 1], : length : self.page_size
                ].squeeze(0)
                // self.page_size
                for b, length in enumerate(context_lens)
            ]
            pages = page_rows[0]
            if len(page_rows) == 1:
                block_table = pages.unsqueeze(0).to(torch.int32)
            else:
                block_table = torch.zeros(
                    len(page_rows),
                    max(row.numel() for row in page_rows),
                    dtype=torch.int32,
                    device=pages.device,
                )
                for b, row in enumerate(page_rows):
                    block_table[b, : row.numel()].copy_(row)
            # Subdivide allocator pages into zero-copy prefill KV views.
            prefill_page_size = gcd(self.page_size, 64)
            ratio = self.page_size // prefill_page_size
            if ratio > 1:
                offsets = torch.arange(ratio, dtype=torch.int32, device=pages.device)
                block_table = (block_table[..., None] * ratio + offsets).flatten(1)
            self.forward_metadata = _PrefillMetadata(
                context_pages=pages,
                context_len=sum(context_lens),
                prefix_len=sum(prefixes),
                prefill_page_size=prefill_page_size,
                block_table=block_table,
                cache_seqlens=async_h2d(
                    context_lens, dtype=torch.int32, device=pages.device
                ),
                cu_seqlens_q=async_h2d(
                    [0, *accumulate(query_lens)],
                    dtype=torch.int32,
                    device=pages.device,
                ),
                max_seqlen_q=max(query_lens),
                max_seqlen_k=max(context_lens),
            )
        elif not batch.forward_mode.is_idle():
            raise ValueError("gr_paged supports prefill and decode only")

    def _write_kv(self, k, v, layer, batch, save_kv_cache):
        if layer.is_cross_attention or layer.logit_cap or layer.sliding_window_size > 0:
            raise ValueError("gr_paged requires ordinary cached self-attention Q/K/V")
        # Native Qwen can fuse RoPE with the write to batch.out_cache_loc.
        # In that case both prefill and decode read the already populated pool.
        if save_kv_cache:
            if k is None or v is None:
                raise ValueError("gr_paged KV writes require both K and V")
            self.token_to_kv_pool.set_kv_buffer(
                layer, KVWriteLoc.for_layer(batch, layer), k, v
            )

    def forward_extend(self, q, k, v, layer, batch, save_kv_cache=True, **kwargs):
        self._write_kv(k, v, layer, batch, save_kv_cache)
        key_pool, value_pool = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        query = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        out = batch._attn_output
        if out is not None:
            out = out.view(-1, layer.tp_q_head_num, layer.head_dim)
        output = self._prefill_attention(
            query, key_pool, value_pool, self.forward_metadata, layer.scaling, out=out
        )
        return output.reshape(q.shape[0], -1)

    def _prefill_attention(self, q, key_pool, value_pool, meta, scale, out=None):
        kv_heads, head_dim = key_pool.shape[-2:]
        page_size = meta.prefill_page_size
        k_cache = paged_kv_view(key_pool, page_size, kv_heads, head_dim)
        v_cache = paged_kv_view(value_pool, page_size, kv_heads, head_dim)
        if q.is_cuda and torch.cuda.get_device_capability(q.device) == (12, 0):
            # Without max_seqlen_k, SM120 plans splits for the entire KV pool.
            # The longest request includes its prefix and is known on the host.
            return flash_attn_varlen_func(
                q=q,
                k=k_cache,
                v=v_cache,
                page_table=meta.block_table,
                seqused_k=meta.cache_seqlens,
                cu_seqlens_q=meta.cu_seqlens_q,
                max_seqlen_q=meta.max_seqlen_q or q.shape[0],
                max_seqlen_k=meta.max_seqlen_k,
                softmax_scale=scale,
                causal=True,
                num_splits=0,
                return_softmax_lse=False,
                out=out,
            )
        return flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=meta.block_table,
            cache_seqlens=meta.cache_seqlens,
            cu_seqlens_q=meta.cu_seqlens_q,
            max_seqlen_q=meta.max_seqlen_q or q.shape[0],
            softmax_scale=scale,
            causal=True,
            num_splits=0,
            return_softmax_lse=False,
            out=out,
        )

    def forward_decode(self, q, k, v, layer, batch, save_kv_cache=True, **kwargs):
        if layer.is_cross_attention or layer.logit_cap or layer.sliding_window_size > 0:
            raise ValueError("gr_paged requires ordinary cached self-attention Q/K/V")
        if save_kv_cache and (k is None or v is None):
            raise ValueError("gr_paged KV writes require both K and V")
        key_pool, value_pool = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        meta = self.forward_metadata
        query = q.reshape(
            meta.batch_size,
            meta.beam_width,
            layer.tp_q_head_num,
            layer.head_dim,
        )
        output = self._decode_attention(
            query,
            key_pool,
            value_pool,
            meta,
            layer.scaling,
            current_key=k if save_kv_cache else None,
            current_value=v if save_kv_cache else None,
            persist_current=self.persist_current if save_kv_cache else None,
        )
        output = output.reshape(q.shape[0], -1)
        return output

    def _decode_attention(
        self,
        q,
        key_pool,
        value_pool,
        meta,
        scale,
        *,
        current_key=None,
        current_value=None,
        persist_current=None,
    ):
        context_pages, beam_pages, ancestor_columns = meta.decode_views
        return gr_paged_decode_attention(
            q=q,
            key_pool=key_pool,
            value_pool=value_pool,
            context_pages=context_pages,
            beam_pages=beam_pages,
            ancestor_columns=ancestor_columns,
            context_lens=self.context_lens,
            history_lens=self.history_lens,
            page_size=meta.page_size,
            scale=scale,
            current_key=current_key,
            current_value=current_value,
            persist_current=persist_current,
            row_indices=meta.row_indices if current_key is not None else None,
            qo_row_indices=meta.row_indices,
            beam_widths=self.beam_widths if current_key is not None else None,
            _workspace=meta.decode_workspace,
        )
