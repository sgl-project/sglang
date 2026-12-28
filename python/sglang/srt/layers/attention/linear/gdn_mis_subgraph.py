"""Low-memory pre-captured shared-pool CUDA sub-graphs for GDN MIS extend breakouts.

Decouples GDN MIS sub-graph execution from outer breakable prefill CUDA graph
(PCG) bucket tensor addresses via a single compact set of static staging buffers,
and pre-captures a compact set of coarse (q_tok_cap, q_seq_cap, item_tok_cap,
item_seq_cap) buckets at startup into one shared torch.cuda.graph_pool_handle().

Any batch whose shape does not fit a single pre-captured bucket (or whose
dtypes/devices/state pointers do not match) falls back cleanly to eager execution
with zero live-traffic capture pauses and strict bitwise parity.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
import time
from typing import Callable, Optional

import numpy as np
import torch
import triton

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
    PAD_SLOT_ID,
)
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)

GDN_CHUNK_SIZE = 64

# Compact coarse buckets captured largest-first into one shared graph_pool.
DEFAULT_PRECAPTURE_BUCKETS: tuple[tuple[int, int, int, int], ...] = (
    (1024, 4, 4544, 208),
    (512, 4, 2048, 128),
    (512, 4, 1024, 64),
)
MAX_STAGING_TOKENS = 5120

BucketKey = tuple[int, int, int, int]


class GDNMISGraphTables:
    """Static device tables for one (q_tok_cap, q_seq_cap, item_tok_cap, item_seq_cap) bucket."""

    def __init__(
        self,
        *,
        bucket: BucketKey,
        cache_index_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        q_tok_cap, q_seq_cap, item_tok_cap, item_seq_cap = bucket
        self.bucket = bucket
        self.q_tok_cap = q_tok_cap
        self.q_seq_cap = q_seq_cap
        self.item_tok_cap = item_tok_cap
        self.item_seq_cap = item_seq_cap
        self.cache_index_dtype = cache_index_dtype
        self.device = device

        self.q_max_chunks = triton.cdiv(q_tok_cap, GDN_CHUNK_SIZE) + q_seq_cap
        self.q_max_conv_blocks = (
            triton.cdiv(q_tok_cap, CAUSAL_CONV1D_FWD_BLOCK_M) + q_seq_cap
        )
        self.item_max_chunks = triton.cdiv(item_tok_cap, GDN_CHUNK_SIZE) + item_seq_cap
        self.item_max_conv_blocks = (
            triton.cdiv(item_tok_cap, CAUSAL_CONV1D_FWD_BLOCK_M) + item_seq_cap
        )

        sizes = [
            q_seq_cap + 1,
            q_seq_cap,
            2 * self.q_max_chunks,
            q_seq_cap + 1,
            2 * self.q_max_conv_blocks,
            q_tok_cap,
            item_seq_cap + 1,
            item_seq_cap,
            2 * self.item_max_chunks,
            item_seq_cap + 1,
            2 * self.item_max_conv_blocks,
            item_tok_cap,
        ]
        self.total_i32 = sum(sizes)
        self.packed_i32 = torch.zeros(self.total_i32, dtype=torch.int32, device=device)
        views = torch.split(self.packed_i32, sizes)
        self.q_cu_seqlens = views[0]
        self.q_src_start_loc = views[1]
        self.q_chunk_indices = views[2].view(self.q_max_chunks, 2)
        self.q_chunk_offsets = views[3]
        self.q_conv_block_table = views[4].view(self.q_max_conv_blocks, 2)
        self.q_token_indices = views[5]
        self.item_cu_seqlens = views[6]
        self.item_src_start_loc = views[7]
        self.item_chunk_indices = views[8].view(self.item_max_chunks, 2)
        self.item_chunk_offsets = views[9]
        self.item_conv_block_table = views[10].view(self.item_max_conv_blocks, 2)
        self.item_token_indices = views[11]

        self.q_cache_indices = torch.full(
            (q_seq_cap,), PAD_SLOT_ID, dtype=cache_index_dtype, device=device
        )
        self.q_has_initial_states = torch.zeros(
            q_seq_cap, dtype=torch.bool, device=device
        )
        self.item_ssm_indices = torch.full(
            (item_seq_cap,), PAD_SLOT_ID, dtype=cache_index_dtype, device=device
        )
        self.item_has_initial_states = torch.zeros(
            item_seq_cap, dtype=torch.bool, device=device
        )

    @staticmethod
    def _write_segment(
        host: np.ndarray,
        o: int,
        *,
        lens: np.ndarray,
        starts: np.ndarray,
        seq_cap: int,
        tok_cap: int,
        max_chunks: int,
        max_conv_blocks: int,
    ) -> int:
        bs = lens.shape[0]
        total = int(lens.sum())

        cu = host[o : o + seq_cap + 1]
        cu[0] = 0
        np.cumsum(lens, out=cu[1 : bs + 1])
        cu[bs + 1 :] = total
        o += seq_cap + 1

        src = host[o : o + seq_cap]
        src[:bs] = starts
        src[bs:] = 0
        o += seq_cap

        n_chunks = (lens + GDN_CHUNK_SIZE - 1) // GDN_CHUNK_SIZE
        n_c = int(n_chunks.sum())
        c_tbl = host[o : o + 2 * max_chunks].reshape(max_chunks, 2)
        if n_c:
            c_tbl[:n_c, 0] = np.repeat(np.arange(bs, dtype=np.int32), n_chunks)
            c_tbl[:n_c, 1] = np.arange(n_c, dtype=np.int32) - np.repeat(
                np.cumsum(n_chunks, dtype=np.int32) - n_chunks, n_chunks
            )
        c_tbl[n_c:, 0] = 0
        c_tbl[n_c:, 1] = int(n_chunks[0]) if bs > 0 else 0
        o += 2 * max_chunks

        offs = host[o : o + seq_cap + 1]
        offs[0] = 0
        np.cumsum(n_chunks, out=offs[1 : bs + 1])
        offs[bs + 1 :] = offs[bs]
        o += seq_cap + 1

        n_blocks = (lens + CAUSAL_CONV1D_FWD_BLOCK_M - 1) // CAUSAL_CONV1D_FWD_BLOCK_M
        n_b = int(n_blocks.sum())
        b_tbl = host[o : o + 2 * max_conv_blocks].reshape(max_conv_blocks, 2)
        if n_b:
            b_tbl[:n_b, 0] = np.repeat(np.arange(bs, dtype=np.int32), n_blocks)
            b_tbl[:n_b, 1] = np.arange(n_b, dtype=np.int32) - np.repeat(
                np.cumsum(n_blocks, dtype=np.int32) - n_blocks, n_blocks
            )
        b_tbl[n_b:, 0] = PAD_SLOT_ID
        b_tbl[n_b:, 1] = 0
        o += 2 * max_conv_blocks

        toks = host[o : o + tok_cap]
        if total:
            cum_prev = cu[:bs]
            toks[:total] = np.repeat(starts, lens) + (
                np.arange(total, dtype=np.int32) - np.repeat(cum_prev, lens)
            )
        toks[total:] = 0
        o += tok_cap
        return o

    def _stage_and_copy_packed(
        self,
        *,
        q_lens_cpu: list[int],
        q_starts_cpu: list[int],
        item_lens_cpu: list[int],
        item_starts_cpu: list[int],
    ) -> None:
        # Fresh allocator-managed host staging per batch avoids DMA overwrite races
        # across async H2D transfers and respects Confidential Computing pin rules.
        pin = is_pin_memory_available(self.device)
        host_t = torch.empty(self.total_i32, dtype=torch.int32, pin_memory=pin)
        host_np = host_t.numpy()
        o = 0
        o = self._write_segment(
            host_np,
            o,
            lens=np.asarray(q_lens_cpu, dtype=np.int32),
            starts=np.asarray(q_starts_cpu, dtype=np.int32),
            seq_cap=self.q_seq_cap,
            tok_cap=self.q_tok_cap,
            max_chunks=self.q_max_chunks,
            max_conv_blocks=self.q_max_conv_blocks,
        )
        o = self._write_segment(
            host_np,
            o,
            lens=np.asarray(item_lens_cpu, dtype=np.int32),
            starts=np.asarray(item_starts_cpu, dtype=np.int32),
            seq_cap=self.item_seq_cap,
            tok_cap=self.item_tok_cap,
            max_chunks=self.item_max_chunks,
            max_conv_blocks=self.item_max_conv_blocks,
        )
        assert o == self.total_i32
        self.packed_i32.copy_(host_t, non_blocking=pin)

    def fill(
        self,
        *,
        q_lens_cpu: list[int],
        q_starts_cpu: list[int],
        item_lens_cpu: list[int],
        item_starts_cpu: list[int],
        query_cache_indices: torch.Tensor,
        item_ssm_indices: torch.Tensor,
    ) -> None:
        self._stage_and_copy_packed(
            q_lens_cpu=q_lens_cpu,
            q_starts_cpu=q_starts_cpu,
            item_lens_cpu=item_lens_cpu,
            item_starts_cpu=item_starts_cpu,
        )

        nq = len(q_lens_cpu)
        self.q_cache_indices[:nq].copy_(query_cache_indices)
        if nq < self.q_seq_cap:
            self.q_cache_indices[nq:].fill_(PAD_SLOT_ID)

        ni = len(item_lens_cpu)
        self.item_ssm_indices[:ni].copy_(item_ssm_indices)
        if ni < self.item_seq_cap:
            self.item_ssm_indices[ni:].fill_(PAD_SLOT_ID)
        self.item_has_initial_states[:ni].fill_(True)
        if ni < self.item_seq_cap:
            self.item_has_initial_states[ni:].fill_(False)

    def fill_dummy_for_capture(self) -> None:
        """Populate a valid all-PAD dummy batch so capture touches no real cache slots."""
        self._stage_and_copy_packed(
            q_lens_cpu=[GDN_CHUNK_SIZE],
            q_starts_cpu=[0],
            item_lens_cpu=[GDN_CHUNK_SIZE],
            item_starts_cpu=[GDN_CHUNK_SIZE],
        )
        self.q_cache_indices.fill_(PAD_SLOT_ID)
        self.q_has_initial_states.fill_(False)
        self.item_ssm_indices.fill_(PAD_SLOT_ID)
        self.item_has_initial_states.fill_(False)


class GDNMISSubgraphCache:
    """Pre-captured shared-pool CUDA sub-graph cache with bounded LRU and static staging."""

    def __init__(
        self,
        *,
        buckets: tuple[BucketKey, ...] = DEFAULT_PRECAPTURE_BUCKETS,
        max_staging_tokens: int = MAX_STAGING_TOKENS,
        max_graphs: Optional[int] = None,
    ) -> None:
        self.capture_buckets: tuple[BucketKey, ...] = buckets
        self.select_buckets: tuple[BucketKey, ...] = tuple(
            sorted(buckets, key=lambda b: (b[2], b[3], b[0], b[1]))
        )
        self.max_staging_tokens = max_staging_tokens
        self.max_graphs = max_graphs
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.tables: dict[BucketKey, GDNMISGraphTables] = {}
        self.graphs: OrderedDict[tuple, torch.cuda.CUDAGraph] = OrderedDict()

        self.static_mixed_qkv: Optional[torch.Tensor] = None
        self.static_a: Optional[torch.Tensor] = None
        self.static_b: Optional[torch.Tensor] = None
        self.static_output: Optional[torch.Tensor] = None
        self.is_precaptured: bool = False
        self.capture_usage = None
        self.active_tables: Optional[GDNMISGraphTables] = None
        self.active_min_tokens: int = 0

    def _clear_capture_state(self) -> None:
        self.graphs.clear()
        self.tables.clear()
        self.static_mixed_qkv = None
        self.static_a = None
        self.static_b = None
        self.static_output = None
        self.is_precaptured = False
        self.capture_usage = None
        self.active_tables = None
        self.active_min_tokens = 0

    def _select_bucket(
        self,
        *,
        q_tokens: int,
        q_seqs: int,
        item_tokens: int,
        item_seqs: int,
    ) -> Optional[BucketKey]:
        if q_tokens <= 0 or item_tokens <= 0:
            return None
        if q_seqs <= 0 or item_seqs <= 0:
            return None
        for b in self.select_buckets:
            if (
                b in self.tables
                and q_tokens <= b[0]
                and q_seqs <= b[1]
                and item_tokens <= b[2]
                and item_seqs <= b[3]
            ):
                return b
        return None

    def _make_graph_key(
        self,
        *,
        layer_id: int,
        bucket: BucketKey,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        conv_weights: torch.Tensor,
        bias: Optional[torch.Tensor],
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> tuple:
        assert self.static_mixed_qkv is not None
        assert self.static_a is not None
        assert self.static_b is not None
        assert self.static_output is not None
        return (
            layer_id,
            bucket,
            conv_states.data_ptr(),
            conv_states.stride(),
            ssm_states.data_ptr(),
            ssm_states.stride(),
            conv_weights.data_ptr(),
            conv_weights.stride(),
            bias.data_ptr() if bias is not None else 0,
            A_log.data_ptr(),
            dt_bias.data_ptr(),
            self.static_mixed_qkv.data_ptr(),
            self.static_a.data_ptr(),
            self.static_b.data_ptr(),
            self.static_output.data_ptr(),
        )

    def precapture(
        self,
        *,
        layers: list,
        state_layer_cache_fn: Callable,
        run_segments_fn: Callable,
        dtype: torch.dtype,
        device: torch.device,
        cache_index_dtype: torch.dtype = torch.int32,
        max_capture_tokens: Optional[int] = None,
    ) -> tuple[float, float]:
        """Pre-capture eligible buckets across all GDN layers.

        Returns ``(memory_usage_gb, elapsed_seconds)``. On OOM or capture error,
        cleans up and falls back to eager execution instead of failing startup.
        """
        if self.is_precaptured or not layers:
            return 0.0, 0.0

        staging_tokens = self.max_staging_tokens
        if max_capture_tokens is not None:
            staging_tokens = min(staging_tokens, max_capture_tokens)
        if staging_tokens < 2 * GDN_CHUNK_SIZE:
            return 0.0, 0.0

        eligible_buckets = tuple(
            b
            for b in self.capture_buckets
            if b[0] <= staging_tokens and b[2] <= staging_tokens
        )
        if not eligible_buckets:
            return 0.0, 0.0

        first = layers[0]
        qkv_dim = first.q_dim + first.k_dim + first.v_dim
        num_v_heads = first.num_v_heads
        head_v_dim = first.head_v_dim

        for layer in layers[1:]:
            if (
                layer.q_dim + layer.k_dim + layer.v_dim != qkv_dim
                or layer.num_v_heads != num_v_heads
                or layer.head_v_dim != head_v_dim
            ):
                logger.warning(
                    "Skipping GDN MIS sub-graph pre-capture due to non-uniform GDN layer dimensions."
                )
                return 0.0, 0.0

        t0 = time.perf_counter()
        torch.cuda.synchronize(device)
        free_before, _ = torch.cuda.mem_get_info(device)

        try:
            self.static_mixed_qkv = torch.zeros(
                (staging_tokens, qkv_dim), dtype=dtype, device=device
            )
            self.static_a = torch.zeros(
                (staging_tokens, num_v_heads), dtype=dtype, device=device
            )
            self.static_b = torch.zeros(
                (staging_tokens, num_v_heads), dtype=dtype, device=device
            )
            self.static_output = torch.zeros(
                (1, staging_tokens, num_v_heads, head_v_dim),
                dtype=dtype,
                device=device,
            )

            num_layers = len(layers)
            effective_max_graphs = (
                self.max_graphs
                if self.max_graphs is not None
                else len(eligible_buckets) * num_layers
            )
            for bucket in eligible_buckets:
                if len(self.graphs) + num_layers > effective_max_graphs:
                    logger.info(
                        "Skipping GDN MIS bucket %s: %d existing + %d layers exceeds max_graphs=%d.",
                        bucket,
                        len(self.graphs),
                        num_layers,
                        effective_max_graphs,
                    )
                    continue

                tbl = GDNMISGraphTables(
                    bucket=bucket,
                    cache_index_dtype=cache_index_dtype,
                    device=device,
                )
                tbl.fill_dummy_for_capture()

                first_cache = state_layer_cache_fn(first.layer_id)
                run_segments_fn(
                    layer=first,
                    tbl=tbl,
                    mixed_qkv=self.static_mixed_qkv,
                    a=self.static_a,
                    b=self.static_b,
                    output=self.static_output,
                    conv_states=first_cache.conv[0],
                    ssm_states=first_cache.temporal,
                )
                torch.cuda.synchronize(device)

                bucket_graphs: list[tuple[tuple, torch.cuda.CUDAGraph]] = []
                for layer in layers:
                    layer_cache = state_layer_cache_fn(layer.layer_id)
                    conv_states = layer_cache.conv[0]
                    ssm_states = layer_cache.temporal
                    key = self._make_graph_key(
                        layer_id=layer.layer_id,
                        bucket=bucket,
                        conv_states=conv_states,
                        ssm_states=ssm_states,
                        conv_weights=layer.conv_weights,
                        bias=layer.bias,
                        A_log=layer.A_log,
                        dt_bias=layer.dt_bias,
                    )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self.graph_pool):
                        run_segments_fn(
                            layer=layer,
                            tbl=tbl,
                            mixed_qkv=self.static_mixed_qkv,
                            a=self.static_a,
                            b=self.static_b,
                            output=self.static_output,
                            conv_states=conv_states,
                            ssm_states=ssm_states,
                        )
                    bucket_graphs.append((key, g))

                if len(bucket_graphs) == num_layers:
                    self.tables[bucket] = tbl
                    for key, g in bucket_graphs:
                        self.graphs[key] = g

            if not self.tables:
                self._clear_capture_state()
                torch.cuda.empty_cache()
                return 0.0, 0.0

            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            free_after, _ = torch.cuda.mem_get_info(device)
            mem_usage_gb = max(0.0, (free_before - free_after) / (1024**3))
            elapsed = time.perf_counter() - t0
            self.is_precaptured = True
            from sglang.srt.model_executor.graph_memory_usage import GraphCaptureUsage

            self.capture_usage = GraphCaptureUsage(
                phase="prefill", memory_gb=mem_usage_gb, time_s=elapsed
            )
            logger.info(
                "Pre-captured %d GDN MIS sub-graphs across %d buckets in %.2f s (mem usage=%.2f GB).",
                len(self.graphs),
                len(self.tables),
                elapsed,
                mem_usage_gb,
            )
            return mem_usage_gb, elapsed
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            logger.warning(
                "GDN MIS sub-graph pre-capture failed (%s); falling back to eager MIS execution.",
                exc,
            )
            self._clear_capture_state()
            torch.cuda.empty_cache()
            return 0.0, 0.0

    def prepare_batch(
        self,
        *,
        total_tokens: int,
        q_lens_cpu: list[int],
        q_starts_cpu: list[int],
        item_lens_cpu: list[int],
        item_starts_cpu: list[int],
        query_cache_indices: torch.Tensor,
        item_ssm_indices: torch.Tensor,
        has_empty_queries: bool,
    ) -> Optional[GDNMISGraphTables]:
        self.active_tables = None
        self.active_min_tokens = 0
        if (
            not self.is_precaptured
            or has_empty_queries
            or self.static_mixed_qkv is None
            or total_tokens <= 0
            or total_tokens > self.static_mixed_qkv.shape[0]
        ):
            return None

        bucket = self._select_bucket(
            q_tokens=sum(q_lens_cpu),
            q_seqs=len(q_lens_cpu),
            item_tokens=sum(item_lens_cpu),
            item_seqs=len(item_lens_cpu),
        )
        if bucket is None:
            return None

        max_end = 0
        for st, ln in zip(q_starts_cpu, q_lens_cpu):
            if st < 0 or ln < 0:
                return None
            if st + ln > max_end:
                max_end = st + ln
        for st, ln in zip(item_starts_cpu, item_lens_cpu):
            if st < 0 or ln < 0:
                return None
            if st + ln > max_end:
                max_end = st + ln
        if max_end <= 0 or max_end > self.static_mixed_qkv.shape[0]:
            return None

        tbl = self.tables[bucket]
        tbl.fill(
            q_lens_cpu=q_lens_cpu,
            q_starts_cpu=q_starts_cpu,
            item_lens_cpu=item_lens_cpu,
            item_starts_cpu=item_starts_cpu,
            query_cache_indices=query_cache_indices,
            item_ssm_indices=item_ssm_indices,
        )
        self.active_tables = tbl
        self.active_min_tokens = max_end
        return tbl

    def replay_batch(
        self,
        *,
        layer,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
    ) -> bool:
        """Replay the prepared single-tile sub-graph for ``layer``. Returns False on miss."""
        tbl = self.active_tables
        if (
            tbl is None
            or self.static_mixed_qkv is None
            or self.static_a is None
            or self.static_b is None
            or self.static_output is None
        ):
            return False

        if (
            mixed_qkv.ndim != 2
            or a.ndim != 2
            or b.ndim != 2
            or output.ndim != 4
        ):
            return False

        t_len = mixed_qkv.shape[0]
        if (
            t_len <= 0
            or t_len < self.active_min_tokens
            or t_len > self.static_mixed_qkv.shape[0]
            or mixed_qkv.shape[1] != self.static_mixed_qkv.shape[1]
            or mixed_qkv.dtype != self.static_mixed_qkv.dtype
            or mixed_qkv.device != self.static_mixed_qkv.device
            or a.shape != (t_len, self.static_a.shape[1])
            or a.dtype != self.static_a.dtype
            or a.device != self.static_a.device
            or b.shape != (t_len, self.static_b.shape[1])
            or b.dtype != self.static_b.dtype
            or b.device != self.static_b.device
            or output.shape[0] != 1
            or output.shape[1] != t_len
            or output.shape[2:] != self.static_output.shape[2:]
            or output.dtype != self.static_output.dtype
            or output.device != self.static_output.device
        ):
            return False

        key = self._make_graph_key(
            layer_id=layer.layer_id,
            bucket=tbl.bucket,
            conv_states=conv_states,
            ssm_states=ssm_states,
            conv_weights=layer.conv_weights,
            bias=layer.bias,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
        )
        g = self.graphs.get(key)
        if g is None:
            return False
        self.graphs.move_to_end(key)

        self.static_mixed_qkv[:t_len].copy_(mixed_qkv)
        self.static_a[:t_len].copy_(a)
        self.static_b[:t_len].copy_(b)
        g.replay()
        zero_len = tbl.q_tok_cap + tbl.item_tok_cap + tbl.item_seq_cap + tbl.q_seq_cap
        copy_len = min(t_len, zero_len)
        output[:, :copy_len].copy_(self.static_output[:, :copy_len])
        if t_len > copy_len:
            output[:, copy_len:].zero_()
        return True

    def clear(self) -> None:
        self._clear_capture_state()

    def cleanup(self) -> None:
        self.clear()
