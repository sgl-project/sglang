"""LayerNorm SP prefills whose collectives run under compute.

Between an attention and the FFN after it, and between that and the next attention, an SP
pass reduce-scatters the partial output, runs the residual step (mHC, norm) on this
rank's rows and gathers the next input; on MI355X (TP4) that is a quarter of a 16K-token
pass, and the compute units wait for it. An overlapped pass (layernorm_sp.runs_overlapped)
runs in two token blocks that take turns: while the attention or FFN of one computes, the
other communicates on a side stream. The second block continues the first, as if the
scheduler had sent it as the next chunk.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from itertools import accumulate

import torch

from sglang.kernels.ops.layernorm.mhc import hc_pre_calls_hipblaslt
from sglang.srt.arg_groups.layernorm_sp_hook import require_copy_engines
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    allocate_symmetric_buffer,
)
from sglang.srt.distributed.device_communicators.pynccl_wrapper import (
    NCCL_CTA_POLICY_ZERO,
    NCCLLibrary,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.forward_batch_info import mamba_track_aligned_len
from sglang.srt.runtime_context import get_forward, mamba_cache_chunk_size
from sglang.srt.utils.device import async_h2d

# The first NCCL whose copy engines send from memory that is not a symmetric window; older
# versions run their kernels instead. RCCL has no 2.29 release, its first is 2.30.4.
MIN_NCCL_VERSION = 22902


class CopyEngineCollectives:
    """Reduce-scatter and all-gather of token rows on the GPUs' copy engines.

    NCCL's own kernels hold compute units while they move data: beside a GEMM only about
    half of their time is hidden on MI355X, on the copy engines about 90 %. Under the zero
    CTA policy, an all-gather or all-to-all into a symmetric window runs on the copy
    engines; the reduce-scatter is that all-to-all plus a local sum.

    An overlapped pass gathers into ``attention_rows`` and ``ffn_rows``. A window is
    written again only after its last reader: the pass orders the two on every rank's
    streams, and a transfer starts once all ranks have reached it.
    """

    def __init__(self, tp_group, max_rows: int, hidden_size: int, dtype: torch.dtype):
        require_copy_engines()
        self.world_size = tp_group.world_size
        self.rank_in_group = tp_group.rank_in_group
        self.stream = torch.cuda.Stream(tp_group.device)
        nccl = NCCLLibrary()
        if nccl.ncclGetRawVersion() < MIN_NCCL_VERSION:
            raise RuntimeError(
                "--layernorm-sp-overlap-min-tokens needs NCCL 2.29.2 or RCCL 2.30.4, "
                f"got {nccl.ncclGetVersion()}."
            )
        # The copy engines use none of NCCL's channels. RCCL connects every channel at
        # creation, which took 1.5 GiB more per GPU on 4x MI355X.
        self._comm = PyNcclCommunicator(
            tp_group.cpu_group,
            tp_group.device,
            cta_policy=NCCL_CTA_POLICY_ZERO,
            max_ctas=1,
        )
        # The padding of the second block lies behind the rows of the pass.
        rows = max_rows + self.world_size
        windows = []
        for _ in range(3):
            window, registered = allocate_symmetric_buffer(
                self._comm, rows * hidden_size * dtype.itemsize
            )
            if not registered:
                raise RuntimeError(
                    "--layernorm-sp-overlap-min-tokens needs symmetric NCCL windows, "
                    "which NCCL offers only with NCCL_CUMEM_ENABLE=1."
                )
            windows.append(window.view(dtype).view(rows, hidden_size))
        self.attention_rows, self.ffn_rows, self._parts = windows

    def all_gather(self, output: torch.Tensor, rows: torch.Tensor) -> None:
        with self._comm.change_state(enable=True):
            self._comm.all_gather(output, rows.contiguous())

    def reduce_scatter_tensor(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        """The call of a TP group that layernorm_sp.reduce_scatter_token_rows makes."""
        parts = self._parts.narrow(0, 0, input_.shape[0])
        with self._comm.change_state(enable=True):
            self._comm.all_to_all(parts, input_)
        torch.sum(parts.view(self.world_size, *output.shape), 0, out=output)


class TokenBlock:
    """Rows ``[start, stop)`` of an overlapped pass: the batch that computes them, what
    the attention backends hold for that batch, and what the block carries from layer to
    layer."""

    def __init__(self, start: int, stop: int, forward_batch, attn_backend):
        self.start, self.stop = start, stop
        self.batch = batch_token_range(forward_batch, start, stop)
        residual_batch.start(self.batch)
        attn_backend.init_forward_metadata(self.batch)
        self.attn_metadata = []
        for backend in attn_backend.attn_backend_list:
            backend = backend.resolve(forward_batch.forward_mode)
            names = backend.per_batch_attributes
            self.attn_metadata.append(
                (backend, {name: getattr(backend, name) for name in names})
            )
        self.topk_indices = None
        # h_res and h_post of the mHC read whose write-back is still to come.
        self.mhc = (None, None)
        self.sent = None


def token_blocks(forward_batch, attn_backend) -> list[TokenBlock]:
    """The two blocks of an extend pass."""
    lens = forward_batch.extend_seq_lens_cpu
    edges = [0, cut_position(lens), sum(lens)]
    return [
        TokenBlock(start, stop, forward_batch, attn_backend)
        for start, stop in zip(edges, edges[1:])
    ]


def cut_position(lens: list[int]) -> int:
    """Where to cut a pass over requests with these numbers of new tokens: about in the
    middle, and within a request on the chunk grid of its KDA states, so that the
    recurrence and its prefix-cache snapshots keep the chunks of the whole pass."""
    middle, start = sum(lens) // 2, 0
    for length in lens:
        if middle < start + length:
            break
        start += length
    chunk = mamba_cache_chunk_size()
    return start + min(round((middle - start) / chunk) * chunk, length)


class OverlappedPass:
    """The two streams of an overlapped pass. ``compute`` runs a block's attention or FFN
    on the forward's stream; ``communicate`` runs what lies between that and the block's
    next one on the side stream, while the other block computes."""

    def __init__(self, collectives: CopyEngineCollectives):
        self.collectives = collectives
        self._communication_started = None
        self._residual_step_done = None

    @contextmanager
    def compute(self, block: TokenBlock):
        # Once the other block communicates, this block's input is there, and its first
        # GEMM, which takes every compute unit, no longer delays the start of a transfer.
        ready = self._communication_started
        if hc_pre_calls_hipblaslt():
            # AITER's mHC has failed since start-up. Its replacement runs a GEMM in the other
            # block's residual step, and before ROCm 10.1 hipBLASLt can deadlock with two at
            # a time (fixed by ROCm/rocm-libraries#10951).
            ready = self._residual_step_done
        torch.cuda.current_stream().wait_event(ready)
        block.sent = None
        for backend, attributes in block.attn_metadata:
            for name, value in attributes.items():
                setattr(backend, name, value)
        with get_forward().scoped(
            sp_active=False, sp_residual_step=self._residual_step_done
        ):
            yield

    @contextmanager
    def communicate(self, block: TokenBlock, output: torch.Tensor):
        """``output``: what the block has computed."""
        side = self.collectives.stream
        side.wait_stream(torch.cuda.current_stream())
        self._communication_started = side.record_event()
        # The side stream reads memory of the forward's stream: keep it referenced until
        # that stream has waited for the read, or the allocator would reuse it early.
        block.sent = output
        with torch.cuda.stream(side):
            yield

    def gather(self, block: TokenBlock, value: torch.Tensor, rows: torch.Tensor):
        """End ``communicate``: all-gather the block's next input into the window
        ``rows``. The first block's padding lands on rows of the second, whose own
        all-gather comes later on this stream."""
        self._residual_step_done = self.collectives.stream.record_event()
        padded = value.shape[0] * self.collectives.world_size
        self.collectives.all_gather(rows.narrow(0, block.start, padded), value)

    def finish(self, rows: torch.Tensor) -> torch.Tensor:
        """What the last ``gather`` of each block has left in a window, for the forward's
        stream: a copy, because the next pass writes the window again."""
        torch.cuda.current_stream().wait_stream(self.collectives.stream)
        return rows.clone()


def batch_token_range(forward_batch, start: int, stop: int):
    """The batch that computes the tokens ``[start, stop)`` of an extend batch after its
    earlier tokens: a request cut at ``start`` continues from there."""
    rows, lens, prefixes, at = [], [], [], 0
    for row, (length, prefix) in enumerate(
        zip(forward_batch.extend_seq_lens_cpu, forward_batch.extend_prefix_lens_cpu)
    ):
        low, high = max(start, at), min(stop, at + length)
        if low < high:
            rows.append(row)
            lens.append(high - low)
            prefixes.append(prefix + low - at)
        at += length
    rows = slice(rows[0], rows[-1] + 1)
    ends = [prefix + length for prefix, length in zip(prefixes, lens)]
    starts = list(accumulate(lens[:-1], initial=0))

    batch = copy.copy(forward_batch)
    for name in ("input_ids", "positions", "out_cache_loc"):
        setattr(batch, name, getattr(forward_batch, name)[start:stop])
    for name in ("req_pool_indices", "req_pool_indices_cpu", "mamba_track_indices"):
        value = getattr(forward_batch, name)
        if value is not None:
            setattr(batch, name, value[rows])

    def to_device(values, like):
        return async_h2d(values, dtype=like.dtype, device=like.device)

    batch.batch_size = len(lens)
    batch.extend_num_tokens = stop - start
    batch.seq_lens_sum = sum(ends)
    batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu = lens, prefixes
    batch.seq_lens_cpu = torch.tensor(ends, dtype=forward_batch.seq_lens_cpu.dtype)
    batch.seq_lens = to_device(ends, forward_batch.seq_lens)
    batch.extend_seq_lens = to_device(lens, forward_batch.extend_seq_lens)
    batch.extend_prefix_lens = to_device(prefixes, forward_batch.extend_prefix_lens)
    batch.extend_start_loc = to_device(starts, forward_batch.extend_start_loc)

    if forward_batch.mamba_track_mask is not None:
        # The block whose tokens reach the tracked depth takes the snapshot; at the
        # block's own end that is its final state (encode_track_seqlen).
        chunk = mamba_cache_chunk_size()
        tracked, track_lens = [], []
        for track, encoded, whole_prefix, prefix, end in zip(
            forward_batch.mamba_prefill_track_mask_cpu[rows],
            forward_batch.mamba_track_seqlens_cpu[rows],
            forward_batch.extend_prefix_lens_cpu[rows],
            prefixes,
            ends,
        ):
            depth = whole_prefix + mamba_track_aligned_len(encoded, whole_prefix, chunk)
            tracked.append(bool(track) and prefix < depth <= end)
            track_lens.append(end if depth == end else encoded)
        batch.mamba_prefill_track_mask_cpu = tracked
        batch.mamba_track_seqlens_cpu = track_lens
        batch.mamba_track_mask = to_device(tracked, forward_batch.mamba_track_mask)
        batch.mamba_track_seqlens = to_device(
            track_lens, forward_batch.mamba_track_seqlens
        )
    return batch
