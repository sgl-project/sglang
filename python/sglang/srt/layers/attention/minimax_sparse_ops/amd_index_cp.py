# SPDX-License-Identifier: Apache-2.0
"""TP4 scoring of replicated MiniMax NVFP4 index pages on gfx950."""

from __future__ import annotations

import ctypes
import os

import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.minimax_sparse.decode import m31_sparse_adapter
from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono
from sglang.srt.layers.attention.minimax_sparse_ops.amd_verify import (
    _index_pages,
    _page_table,
)

_PAGE = 128
_WINDOW = 8192
_MAX_REQUESTS = 256


def _score_width(bound: int) -> int:
    """Each of the two 8192-page windows uses power-of-two strips of 64 pages."""
    if not 0 < bound <= 2 * _WINDOW * _PAGE:
        raise ValueError(f"TP4 index scoring requires 1..{2 * _WINDOW * _PAGE} tokens")
    pages = (bound + _PAGE - 1) // _PAGE

    def padded(count):
        return max(64, 1 << (count - 1).bit_length())

    if pages <= _WINDOW:
        return padded(pages)
    return _WINDOW + padded(pages - _WINDOW)


def _check_hip_runtime(hip_runtime) -> None:
    # Multiple HIP runtimes can be loaded in one process. An IPC allocation
    # through the wrong library would silently place every rank on device 0.

    hip = hip_runtime.load_hip_runtime()
    torch_lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
    ordinal = ctypes.c_int(-1)
    if (
        ctypes.cast(hip.hipGetDevice, ctypes.c_void_p).value
        != ctypes.cast(torch_lib.hipGetDevice, ctypes.c_void_p).value
        or hip.hipGetDevice(ctypes.byref(ordinal))
        or ordinal.value != torch.cuda.current_device()
    ):
        raise RuntimeError("MiniMax index IPC must use the active PyTorch HIP runtime")


class IndexPool:
    """Allocate IPC buffers once on each of the four participating ranks."""

    def __init__(self, group, device, bound: int, draft_rows: int):
        world_size = dist.get_world_size(group)
        if world_size != 4 or draft_rows not in (4, 8):
            raise ValueError(
                "MiniMax TP4 scoring requires 4 ranks and 4 or 8 draft rows"
            )
        comm = mono.comm(world_size)
        _check_hip_runtime(comm.hip_runtime)
        self.bound = bound
        self.draft_rows = draft_rows
        self.local = mono.attention().decode_index
        self.wide = mono.attention().index_topk
        self.wide_kernel = None
        self.cp = comm.IndexSplit(
            dist.get_rank(group),
            group,
            device,
            _MAX_REQUESTS * draft_rows,
            _score_width(bound),
            draft_rows,
        )

    def warmup(self):
        """Compile the launch shapes outside graph capture, in rank order."""
        device = self.cp.device
        pages = torch.zeros((1, 128, 72), device=device, dtype=torch.uint8)
        table = torch.zeros((1, self.bound), device=device, dtype=torch.int32)
        lens = torch.arange(1, self.draft_rows + 1, device=device, dtype=torch.int32)
        batches = [1, 2, 3, 17, 33, 64, 512 // self.draft_rows + 1]
        # Beyond 1024 rows the adapter uses score_push + wide_top16.
        # Compile it here before the first graph containing a large batch.
        if _MAX_REQUESTS * self.draft_rows > 1024:
            batches.append(1024 // self.draft_rows + 1)
        for n in batches:
            query = torch.zeros(
                (n * self.draft_rows, 128), dtype=torch.float8_e4m3fn, device=device
            )
            req_ids = torch.zeros((n,), device=device, dtype=torch.int32)
            step = IndexStep(self, table, req_ids, lens.repeat(n), self.bound)
            step.select(query, pages, 0, 1)
        if self.draft_rows == 8:
            m31_sparse_adapter.warmup(device)
        torch.cuda.synchronize(device)


class IndexStep:
    """Device metadata shared by all verification layers in one forward."""

    def __init__(self, pool: IndexPool, req_to_token, request_ids, lengths, bound: int):
        count, draft_rows = request_ids.numel(), pool.draft_rows
        if (
            not 1 <= count <= _MAX_REQUESTS
            or lengths.numel() != count * draft_rows
            or lengths.ndim != 1
            or request_ids.ndim != 1
            or not 0 < bound <= min(pool.bound, req_to_token.shape[1])
        ):
            raise ValueError("Invalid TP4 verify row count or KV page-table bound")
        self.decoder = None
        self.pool = pool
        self.bound = bound
        self.rows = count * draft_rows
        self.width = _score_width(bound)
        self.table = _page_table(req_to_token, request_ids, bound)
        self.lengths = lengths.to(torch.int32).contiguous()
        self.final = self.lengths[draft_rows - 1 :: draft_rows].contiguous()
        # The local selector has 13-bit page IDs. A verification row crossing
        # the 1M boundary must use the full-width collective, even by one page.
        self.local_scores = (
            torch.empty(
                (1, self.rows, self.width), device=lengths.device, dtype=torch.float32
            )
            if draft_rows == 8 and count <= 2 and self.width <= _WINDOW
            else None
        )

    def select(self, query, pages, init_blocks, local_blocks, *, defer_top16=False):
        """Return either page IDs or the scores for the fused attention prologue."""
        top = torch.empty((1, self.rows, 16), dtype=torch.int32, device=query.device)
        if self.local_scores is not None and init_blocks == 0 and local_blocks == 1:
            local = self.pool.local
            local.nvfp4_index_score_rows(
                query[:, None, :],
                pages,
                self.local_scores,
                self.table,
                self.final,
                init_blocks,
                local_blocks,
                query_len=8,
                max_seq_len=self.bound,
            )
            if defer_top16:
                return top, self.local_scores
            self._select_local(top)
        elif self.rows <= 1024:
            self.pool.cp.score_topk(
                query,
                pages,
                self.table,
                self.final,
                init_blocks,
                local_blocks,
                self.width,
                top,
                self.width * _PAGE,
                sharded=False,
            )
        else:
            scores = self.pool.cp.score_push(
                query,
                pages,
                self.table,
                self.final,
                init_blocks,
                local_blocks,
                self.width,
                sharded=False,
            )
            if self.pool.wide_kernel is None:
                self.pool.wide_kernel = self.pool.wide.compile_top16_v3(
                    "adapt_c1_c4_c8"
                )
            self.pool.wide.run_wide_top16(
                self.pool.wide_kernel,
                scores,
                top,
                self.lengths,
                self.width,
                query_len=1,
            )
        return top, None

    def __call__(self, q, cache, init_blocks, local_blocks, *, defer_top16=False):
        if q.shape != (self.rows, 1, 128):
            raise ValueError("MiniMax TP4 scoring requires one index head per rank")
        query = q.view(self.rows, 128).to(torch.float8_e4m3fn).contiguous()
        return self.select(
            query,
            _index_pages(cache),
            init_blocks,
            local_blocks,
            defer_top16=defer_top16,
        )

    def _select_local(self, top):
        self.pool.local.nvfp4_index_top16_from_scores(
            self.local_scores,
            self.final,
            top,
            rows=self.rows,
            query_len=8,
            max_seq_len=self.bound,
        )

    def decode(
        self,
        q,
        k_cache,
        v_cache,
        index_q,
        index_cache,
        req_to_token,
        slot_ids,
        init_blocks,
        local_blocks,
        out_quant,
        q_scale,
        k_scale,
        v_scale,
    ):
        if self.decoder is None:
            self.decoder = m31_sparse_adapter.SparseDecode(
                req_to_token, self.lengths, slot_ids
            )
        top, scores = self(
            index_q, index_cache, init_blocks, local_blocks, defer_top16=True
        )
        result = self.decoder.try_launch(
            q,
            k_cache,
            v_cache,
            top,
            out_quant,
            q_scale,
            k_scale,
            v_scale,
            index_score=scores,
            final_lengths=self.final,
            bound=self.bound,
        )
        if result is None and scores is not None:
            # The unfused fallback reads actual IDs, never an unfilled output.
            self._select_local(top)
        return top, result
