# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo's sequence-parallel extend on the attention TP group
(``SGLANG_ERGO_PREFILL_SEQ_PARALLEL``, ``SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL``).

An EXTEND pass of ``T >= SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS`` tokens keeps
the fp32 residual stream and every norm on each rank's ``R = ceil(T / W)`` token
rows (``W`` = attention TP size) instead of all ``T`` rows on every rank:

* rank ``r`` holds tokens ``[r * R, r * R + R)``; the last ranks' slices are
  zero-padded to ``R`` rows (``SeqShard.num_real_rows`` of them are tokens);
* a column-parallel projection (wqkv, the TP-sharded shared expert's up
  projection, dense up) reads every token: its input is all-gathered from the
  rows (``SeqShard.gather``);
* a row-parallel projection (wo, the shared expert's and dense down projection)
  produces TP partial sums of every token: they are reduce-scattered onto the
  rows (``SeqShard.row_parallel`` / ``SeqShard.reduce_scatter``) instead of
  all-reduced;
* routed experts: under all-reduce EP every rank runs its experts on every token
  and the partial sums are reduce-scattered; an all-to-all backend (MegaMoE)
  routes this rank's rows and returns this rank's rows;
* after the last block one all-gather of the final hidden states and of the
  packed aux captures (``SeqShard.gather_outputs``), or of the DSpark draft's
  context projection of this rank's rows (``SeqShard.gather_projected_outputs``,
  ``SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS``).

Padding rows stay zero through every block (each branch maps a zero row to a zero
row) and are dropped by the final gather. Decode, target verify, mixed and idle
passes, DP attention and CUDA-graph passes keep the replicated path.

Interface for the model and the MoE backends:

* ``seq_parallel_requested()``: static per server (read at model init);
* ``prefill_seq_shard(forward_batch, num_tokens, hidden_size)``: the pass's
  ``SeqShard`` or None, the same decision on every rank of the group;
* ``SeqShard``: the row layout of one pass and its collectives (below).

``SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM``: the reduce-scatters and all-gathers on
hidden-wide BF16 rows run as NVLS multimem kernels (``MultimemPlane``) on two
persistent symmetric buffers of the attention TP group, each ``[rows, hidden]``
BF16 with ``rows`` the largest extend pass. A row-parallel projection writes its
TP-partial output straight into ``partial`` and the reduce-scatter reduces this
rank's rows from the multicast alias (``multimem.ld_reduce .acc::f32``: FP32
accumulation, the InferenceX Ergo reduction policy); the all-gather
multicast-stores this rank's rows into every rank's ``gathered``. Neither stages
a copy. Both kernels barrier on the group workspace's pull semaphores at entry
and exit and run on the compute stream, as the custom all-reduce does, so a
buffer is rewritten only after every rank is done reading it. NCCL when the
group has no multicast workspace or a pass does not fit the buffers.

``SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN=peer``: head-parallel (Ulysses-style)
attention projections. Every rank keeps the whole wqkv and wo, runs wqkv on its
own rows and sends each rank its heads; the attention output comes back as row
blocks and goes through the whole wo (``head_parallel_qkv`` /
``head_parallel_out``). The pieces are stored straight into the peers' symmetric
buffers (``HeadParallelPeer``) instead of the hidden-wide all-gather and
reduce-scatter.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.srt.distributed import reduction_policy
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel, get_schedule

logger = logging.getLogger(__name__)

_logged = False

# Launch widths of sp_collective's pull reduce-scatter and direct all-gather.
# Measured on VR TP8 (2 x 4, one NVLink domain) at H 8192 and 1.5K-16K rows:
# both are link-bound from 32 blocks up, the reduce-scatter 1-3 % faster at 192
# (VR's pull width is one block per SM, 212).
_RS_BLOCKS = 192
_AG_BLOCKS = 32
_BLOCK_SIZE = 1024


class MultimemPlane:
    """The two buffers of one attention TP group and their multicast addresses."""

    def __init__(
        self,
        *,
        world_size: int,
        partial: torch.Tensor,
        partial_mc: int,
        gathered: torch.Tensor,
        gathered_mc: int,
        owner: object,
    ) -> None:
        self.world_size = world_size
        self.partial = partial
        self.partial_mc = partial_mc
        self.gathered = gathered
        self.gathered_mc = gathered_mc
        # Keeps the symmetric allocation alive.
        self._owner = owner

    @property
    def max_rows(self) -> int:
        return self.partial.shape[0]

    def fits(self, padded_rows: int, width: int) -> bool:
        return padded_rows <= self.max_rows and width == self.partial.shape[1]

    def partial_rows(self, padded_rows: int) -> torch.Tensor:
        """``[padded_rows, hidden]`` storage for a TP-partial projection output
        that :meth:`reduce_scatter` reads in place."""
        return self.partial[:padded_rows]

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the sum over ranks of ``partial``, a leading
        :meth:`partial_rows` slice whose rows split evenly over the ranks."""
        from sglang.kernels.ops.communication import sp_collective

        padded_rows = partial.shape[0]
        assert partial.data_ptr() == self.partial.data_ptr()
        reduction_policy.maybe_record("multimem_rs", partial)
        return sp_collective.reduce_scatter_pull(
            self.world_size,
            partial,
            partial.new_empty((padded_rows // self.world_size, partial.shape[1])),
            None,
            input_mc_ptr=self.partial_mc,
            tuning=sp_collective.Tuning(_RS_BLOCKS, _BLOCK_SIZE),
        )

    def all_gather(self, local_rows: torch.Tensor) -> torch.Tensor:
        """Every rank's rows in rank order, ``[world_size * rows, hidden]``; a view
        of ``gathered`` that the next all-gather overwrites."""
        from sglang.kernels.ops.communication import sp_collective

        output = self.gathered[: local_rows.shape[0] * self.world_size]
        sp_collective.all_gather_direct(
            self.world_size,
            local_rows.contiguous(),
            output,
            output_mc_ptr=self.gathered_mc,
            tuning=sp_collective.Tuning(_AG_BLOCKS, _BLOCK_SIZE),
        )
        return output


def _unquantized(linear) -> bool:
    """A BF16 linear whose GEMM can write into the multimem buffer."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return isinstance(linear.quant_method, UnquantizedLinearMethod)


def _max_pass_rows(world_size: int) -> int:
    schedule = get_schedule()
    chunked = schedule.chunked_prefill_size or 0
    rows = max(chunked, schedule.max_prefill_tokens or 0)
    return -(-rows // world_size) * world_size


@cache_once
def get_multimem_plane(hidden_size: int) -> Optional[MultimemPlane]:
    """The attention TP group's plane, created on the first call (a collective:
    every rank of the group makes it at the same point, at model init, before the
    KV cache is sized and CUDA graphs are captured); None when
    SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM is off or the group cannot multicast."""
    if not envs.SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM.get():
        return None
    from sglang.kernels.ops.communication import sp_collective
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        SymmetricBuffer,
        WorkspaceRequest,
        request_group_workspace,
    )

    coordinator = get_parallel().attn_tp_group
    world_size = coordinator.world_size
    rows = _max_pass_rows(world_size)
    if world_size == 1 or rows == 0:
        return None
    # Pull semaphores only: the pull width is one block per SM (212 on VR).
    lease = request_group_workspace(
        coordinator, WorkspaceRequest(owner="ergo_seq_parallel", semaphores=1)
    )
    if lease is None or not lease.has_multicast:
        logger.warning(
            "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM: the attention TP group has no "
            "multicast symmetric workspace; the sequence-parallel extend keeps NCCL."
        )
        return None
    try:
        sp_collective.register_comm(lease.get_communicator, world_size=world_size)
    except AssertionError:
        logger.warning(
            "SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM: another TP%d communicator owns the "
            "sp_collective kernels; the sequence-parallel extend keeps NCCL.",
            world_size,
        )
        return None
    buffer_bytes = rows * hidden_size * torch.bfloat16.itemsize
    symmetric = SymmetricBuffer(
        coordinator.cpu_group, coordinator.device, 2 * buffer_bytes
    )
    if symmetric.multicast_ptr == 0:
        # The workspace's multicast probe passed on every rank, so this does not
        # split the ranks.
        raise RuntimeError("Ergo multimem buffers got no multicast mapping")
    local = symmetric.slabs[coordinator.rank_in_group]
    plane = MultimemPlane(
        world_size=world_size,
        partial=local[:buffer_bytes].view(torch.bfloat16).view(rows, hidden_size),
        partial_mc=symmetric.multicast_ptr,
        gathered=local[buffer_bytes:].view(torch.bfloat16).view(rows, hidden_size),
        gathered_mc=symmetric.multicast_ptr + buffer_bytes,
        owner=symmetric,
    )
    if coordinator.rank_in_group == 0:
        logger.info(
            "Ergo sequence-parallel multimem collectives: TP%d, 2 x %d rows x %d, "
            "%.0f MB symmetric",
            world_size,
            rows,
            hidden_size,
            2 * buffer_bytes / (1 << 20),
        )
    return plane


def head_parallel_mode() -> str:
    """SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN, checked: "" (off) or "peer"."""
    mode = envs.SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN.get().strip().lower()
    if mode not in ("", "peer"):
        raise ValueError(
            f"SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN={mode!r}: '' or 'peer' expected"
        )
    return mode


def head_parallel_requested() -> bool:
    """Head-parallel attention projections in this server's sequence-parallel
    extends. Static per server, like `seq_parallel_requested`."""
    return head_parallel_mode() == "peer" and seq_parallel_requested()


def seq_parallel_requested() -> bool:
    """Whether this server runs sequence-parallel extends at all: under
    ``--moe-a2a-backend megamoe`` with SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL (its
    launches must take and return a rank's rows only), under every other MoE
    backend with SGLANG_ERGO_PREFILL_SEQ_PARALLEL. Never with DP attention or
    without attention TP. Static per server; call it after the parallel state
    and server args are set (model init)."""
    if is_dp_attention_enabled() or get_parallel().attn_tp_size == 1:
        return False
    if get_moe_a2a_backend().is_megamoe():
        return envs.SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL.get()
    return envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()


def min_tokens() -> int:
    return max(1, envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get())


class SeqShard:
    """This rank's token rows of a sequence-parallel extend pass.

    Layout (``W`` = attention TP size, ``r`` = this rank):

    * ``num_tokens`` T: the pass's tokens; ``rows`` R = ceil(T / W);
    * ``padded_tokens`` = R * W; ``first_row`` = r * R, the pass's token index of
      this rank's first row;
    * ``num_real_rows`` = min(max(T - first_row, 0), R): the rows holding tokens,
      the rest of the R rows are zero padding.

    Every per-rank activation of the pass (residual stream, norm outputs, block
    inputs and outputs) is ``[rows, hidden]``. The methods below move between
    that and every token (``[num_tokens or padded_tokens, ...]``). ``multimem``:
    the group's ``MultimemPlane`` when this pass fits it (hidden-wide BF16 rows
    then take the multimem kernels), else None (NCCL). ``head_parallel``: the
    group's ``HeadParallelPeer`` when this pass fits it, else None (attention
    keeps the gather / reduce-scatter).
    """

    def __init__(
        self,
        num_tokens: int,
        group,
        *,
        hidden_size: int,
        multimem: Optional[MultimemPlane] = None,
        head_parallel: Optional[HeadParallelPeer] = None,
    ) -> None:
        self.group = group
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // group.world_size)
        self.padded_tokens = self.rows * group.world_size
        self.first_row = group.rank_in_group * self.rows
        self.num_real_rows = min(max(num_tokens - self.first_row, 0), self.rows)
        self.hidden_size = hidden_size
        self.multimem = (
            multimem
            if multimem is not None and multimem.fits(self.padded_tokens, hidden_size)
            else None
        )
        self.head_parallel = (
            head_parallel
            if head_parallel is not None and head_parallel.out.shape[0] >= self.rows
            else None
        )

    def shard(self, full: torch.Tensor) -> torch.Tensor:
        """This rank's rows of [num_tokens, ...] that every rank holds whole."""
        return self.pad_rows(full[self.first_row : self.first_row + self.num_real_rows])

    def pad_rows(self, local: torch.Tensor) -> torch.Tensor:
        """This rank's [num_real_rows, ...] zero-padded to [rows, ...]."""
        if local.shape[0] == self.rows:
            return local
        padded = local.new_zeros((self.rows, *local.shape[1:]))
        padded[: local.shape[0]] = local
        return padded

    def pad(self, full: torch.Tensor) -> torch.Tensor:
        """[num_tokens, ...] zero-padded to [padded_tokens, ...]."""
        if full.shape[0] == self.padded_tokens:
            return full
        padded = full.new_empty((self.padded_tokens, *full.shape[1:]))
        padded[: full.shape[0]] = full
        padded[full.shape[0] :].zero_()
        return padded

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """Every rank's rows, [padded_tokens, ...]; the first `num_tokens` are the
        pass's tokens in order, the rest zero. On the multimem path the result is
        a view that the next gather overwrites."""
        if (
            self.multimem is not None
            and local.dtype == torch.bfloat16
            and local.shape[-1] == self.hidden_size
        ):
            return self.multimem.all_gather(local)
        return layernorm_sp.all_gather_token_rows(local, group=self.group)

    def row_parallel(self, linear, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the TP sum of the row-parallel `linear(x)`, where
        `x` holds every token (`num_tokens` or `padded_tokens` rows, padding
        zero). On the multimem path the GEMM writes its partial sums straight
        into the symmetric buffer the reduce-scatter reads."""
        if not (
            self.multimem is not None
            and x.dtype == torch.bfloat16
            and linear.output_size == self.hidden_size
            and _unquantized(linear)
        ):
            output, _ = linear(self.pad(x), skip_all_reduce=True)
            return self.reduce_scatter(output)
        partial = self.multimem.partial_rows(self.padded_tokens)
        linear(x, skip_all_reduce=True, output_tensor=partial[: x.shape[0]])
        partial[x.shape[0] :].zero_()
        return self.multimem.reduce_scatter(partial)

    def reduce_scatter_computed(
        self,
        compute: Callable[[Optional[torch.Tensor]], torch.Tensor],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """This rank's rows of the sum over ranks of `compute(out)`, a
        [num_tokens, hidden] TP-partial result. On the multimem path `out` is
        the symmetric buffer's [num_tokens, hidden] slice the reduce-scatter
        reads (``multimem.ld_reduce .acc::f32``): `compute` may write into it
        and return it, or return another tensor, which is copied in; otherwise
        `out` is None and the result goes to `reduce_scatter`. The all-reduce-EP
        routed partial sums take this path, not an NCCL ring reduce-scatter
        (BF16 accumulation per hop)."""
        if (
            self.multimem is not None
            and dtype == torch.bfloat16
            and not is_in_breakable_cuda_graph()
        ):
            partial = self.multimem.partial_rows(self.padded_tokens)
            result = compute(partial[: self.num_tokens])
            if result.data_ptr() != partial.data_ptr():
                partial[: self.num_tokens].copy_(result)
            partial[self.num_tokens :].zero_()
            return self.multimem.reduce_scatter(partial)
        return self.reduce_scatter(compute(None))

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the sum over ranks of [num_tokens or
        padded_tokens, ...]."""
        if partial.shape[0] not in (self.num_tokens, self.padded_tokens):
            raise ValueError(
                f"Expected {self.num_tokens} or {self.padded_tokens} partial rows, "
                f"got {partial.shape[0]}"
            )
        return layernorm_sp.reduce_scatter_token_rows(
            self.pad(partial), group=self.group
        )

    def gather_outputs(
        self, hidden_states: torch.Tensor, aux_hidden_states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The model's outputs for every token in order: the LM head and the
        draft model read all of them. The aux captures go in one gather, packed
        as the logits processor would pack them ([num_tokens, K * hidden])."""
        hidden_states = layernorm_sp.all_gather_token_rows(
            hidden_states, group=self.group
        )[: self.num_tokens]
        if not aux_hidden_states:
            return hidden_states, None
        packed = layernorm_sp.all_gather_token_rows(
            pack_aux_hidden_states(aux_hidden_states), group=self.group
        )
        return hidden_states, packed[: self.num_tokens]

    def gather_projected_outputs(
        self,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor],
        projector: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`gather_outputs` with the DSpark draft's context projection run on this
        rank's rows before the gather (SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS): one
        hidden-wide gather instead of the K x hidden one, and the fc on this rank's
        rows instead of every token on every rank."""
        hidden_states = layernorm_sp.all_gather_token_rows(
            hidden_states, group=self.group
        )[: self.num_tokens]
        projected = projector(pack_aux_hidden_states(aux_hidden_states))
        gathered = layernorm_sp.all_gather_token_rows(projected, group=self.group)
        return hidden_states, gathered[: self.num_tokens]


def prefill_seq_shard(
    forward_batch, num_tokens: int, hidden_size: int
) -> Optional[SeqShard]:
    """The rows of this pass, or None to keep every token on every rank. Call
    only when `seq_parallel_requested()`. Every rank of the attention TP group
    runs the same batch, so all take the same decision."""
    if (
        # Extend only: decode, target verify, mixed and idle passes keep the
        # all-reduce path, and so do their CUDA graphs.
        forward_batch.forward_mode != ForwardMode.EXTEND
        or num_tokens < min_tokens()
        or torch.cuda.is_current_stream_capturing()
        or is_in_breakable_cuda_graph()
        or is_in_tc_piecewise_cuda_graph()
    ):
        return None
    seq_shard = SeqShard(
        num_tokens,
        get_parallel().attn_tp_group,
        hidden_size=hidden_size,
        multimem=get_multimem_plane(hidden_size),
        head_parallel=_head_parallel_peer,
    )
    global _logged
    if not _logged:
        _logged = True
        if seq_shard.group.rank_in_group == 0:
            logger.info(
                "Ergo prefill sequence parallelism on: %d tokens -> %d rows per "
                "rank (min %d tokens, MegaMoE %s, multimem collectives %s)",
                num_tokens,
                seq_shard.rows,
                min_tokens(),
                get_moe_a2a_backend().is_megamoe(),
                seq_shard.multimem is not None,
            )
    return seq_shard


# ---- head-parallel attention projections (SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN) ----


def gather_head_parallel_weights(
    wqkv_local: torch.Tensor,
    wo_local: torch.Tensor,
    wqkv_full: torch.Tensor,
    wo_full: torch.Tensor,
    group,
) -> None:
    """Fill the replicated projections from every rank's TP shard (a collective
    over the attention TP group). ``wqkv_full`` [world * n, hidden] is rank-major:
    rank p's block is p's own [q, k, v] rows, so the exchange sends block p to
    rank p. ``wo_full`` [hidden, world * k] holds rank p's columns at
    [p * k, (p + 1) * k), the head order of the exchange's receive rows."""
    import torch.distributed as dist

    world = dist.get_world_size(group)
    dist.all_gather_into_tensor(wqkv_full, wqkv_local.contiguous(), group=group)
    hidden, k = wo_local.shape
    stacked = wo_local.new_empty((world, hidden, k))
    dist.all_gather_into_tensor(stacked, wo_local.contiguous(), group=group)
    wo_full.view(hidden, world, k).copy_(stacked.transpose(0, 1))


class HeadParallelPeer:
    """Symmetric receive buffers of the head-parallel exchange on one group: the
    qkv rows ``[max_tokens, n]`` and the attention-output rows
    ``[max_rows, world * k]``. A sender stores its pieces straight into its
    peers' buffers in their final layout; a barrier before (peers are done
    reading) and after (every store landed) fences each exchange."""

    def __init__(self, group, max_tokens: int, n: int, k: int, dtype, device):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        max_rows = -(-max_tokens // self.world)
        self.qkv = symm_mem.empty(
            (max_rows * self.world, n), dtype=dtype, device=device
        )
        self.qkv_handle = symm_mem.rendezvous(self.qkv, group)
        self.out = symm_mem.empty(
            (max_rows, self.world * k), dtype=dtype, device=device
        )
        self.out_handle = symm_mem.rendezvous(self.out, group)
        self.qkv_peers = torch.tensor(
            list(self.qkv_handle.buffer_ptrs), dtype=torch.int64, device=device
        )
        self.out_peers = torch.tensor(
            list(self.out_handle.buffer_ptrs), dtype=torch.int64, device=device
        )
        self.qkv_handle.barrier(channel=0)


_head_parallel_peer: Optional[HeadParallelPeer] = None


def init_head_parallel_peer(n: int, k: int, dtype: torch.dtype) -> None:
    """Make the attention TP group's head-parallel buffers for the largest extend
    pass (a collective: every rank calls it at model init, before the KV cache is
    sized and graphs are captured). n: a rank's wqkv rows; k: its wo columns."""
    global _head_parallel_peer
    coordinator = get_parallel().attn_tp_group
    _head_parallel_peer = HeadParallelPeer(
        coordinator.device_group,
        _max_pass_rows(coordinator.world_size),
        n,
        k,
        dtype,
        torch.device("cuda", torch.cuda.current_device()),
    )


def _peer_store(
    src,
    src_p_stride,
    src_row_stride,
    peers,
    rank,
    dst_offset,
    dst_row_stride,
    rows,
    cols,
    world,
):
    from sglang.srt.layers.communication.ergo_head_parallel_kernel import (
        peer_store_2d,
    )

    peer_store_2d(
        src,
        src_p_stride,
        src_row_stride,
        peers,
        rank,
        dst_offset,
        dst_row_stride,
        rows,
        cols,
        world,
    )


def head_parallel_qkv(
    local_rows: torch.Tensor, wqkv_full: torch.Tensor, peer: HeadParallelPeer
) -> torch.Tensor:
    """``all_gather(local_rows) @ wqkv_local.T`` ([world * rows, n], token order;
    a view of the peer buffer that the next exchange overwrites) as this rank's
    rows through the whole wqkv, then an exchange of the head blocks. Bit-exact
    with the gather-then-project path when the GEMM picks the same kernel per
    row (each output element is one full-K dot)."""
    world = peer.world
    rows = local_rows.shape[0]
    n = wqkv_full.shape[0] // world
    y = torch.mm(local_rows, wqkv_full.t())  # [rows, world * n]
    handle = peer.qkv_handle
    handle.barrier(channel=0)  # peers are done reading their qkv buffer
    # Block p = y[:, p*n:(p+1)*n] -> rank p's rows [rank*rows, (rank+1)*rows).
    _peer_store(
        y,
        n,
        world * n,
        peer.qkv_peers,
        peer.rank,
        peer.rank * rows * n,
        n,
        rows,
        n,
        world,
    )
    handle.barrier(channel=0)  # every store landed
    return peer.qkv[: world * rows]


def head_parallel_out(
    attn_out: torch.Tensor,
    padded_rows: int,
    wo_full: torch.Tensor,
    peer: HeadParallelPeer,
) -> torch.Tensor:
    """This rank's rows of the TP sum of ``attn_out @ wo_local.T``
    ([padded_rows / world, hidden]): an exchange brings every head of this rank's
    rows, then one GEMM through the whole wo (its fp32 accumulation replaces the
    reduce-scatter of BF16 partials)."""
    world = peer.world
    rows = padded_rows // world
    k = attn_out.shape[1]
    if attn_out.shape[0] != padded_rows:
        attn_out = torch.nn.functional.pad(
            attn_out, (0, 0, 0, padded_rows - attn_out.shape[0])
        )
    attn_out = attn_out.contiguous()
    handle = peer.out_handle
    handle.barrier(channel=0)
    # Rows [p*rows, (p+1)*rows) -> rank p's columns [rank*k, (rank+1)*k).
    _peer_store(
        attn_out,
        rows * k,
        k,
        peer.out_peers,
        peer.rank,
        peer.rank * k,
        world * k,
        rows,
        k,
        world,
    )
    handle.barrier(channel=0)
    return torch.mm(peer.out[:rows], wo_full.t())
