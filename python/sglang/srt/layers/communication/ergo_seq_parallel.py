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
  packed aux captures (``SeqShard.gather_outputs``).

Padding rows stay zero through every block (each branch maps a zero row to a zero
row) and are dropped by the final gather. Decode, target verify, mixed and idle
passes, DP attention and CUDA-graph passes keep the replicated path.

Interface for the model and the MoE backends:

* ``seq_parallel_requested()``: static per server (read at model init);
* ``prefill_seq_shard(forward_batch, num_tokens, hidden_size)``: the pass's
  ``SeqShard`` or None, the same decision on every rank of the group;
* ``SeqShard``: the row layout of one pass and its collectives (below).
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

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
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_logged = False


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
    that and every token (``[num_tokens or padded_tokens, ...]``).
    """

    def __init__(self, num_tokens: int, group, *, hidden_size: int) -> None:
        self.group = group
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // group.world_size)
        self.padded_tokens = self.rows * group.world_size
        self.first_row = group.rank_in_group * self.rows
        self.num_real_rows = min(max(num_tokens - self.first_row, 0), self.rows)
        self.hidden_size = hidden_size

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
        pass's tokens in order, the rest zero."""
        return layernorm_sp.all_gather_token_rows(local, group=self.group)

    def row_parallel(self, linear, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the TP sum of the row-parallel `linear(x)`, where
        `x` holds every token (`num_tokens` or `padded_tokens` rows, padding
        zero)."""
        output, _ = linear(self.pad(x), skip_all_reduce=True)
        return self.reduce_scatter(output)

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
        num_tokens, get_parallel().attn_tp_group, hidden_size=hidden_size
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
                False,
            )
    return seq_shard
