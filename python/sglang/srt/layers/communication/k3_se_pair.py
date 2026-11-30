"""The shared-expert TP2 all-gather / reduce-scatter of an
SP-MoE layer as copy-engine pulls from symmetric memory.

T5 prefill shards the BF16 shared experts over pairs of ranks
(--shared-experts-tp-size 2). Under SBO (KimiK3MoE._forward_unfused) the pair
gathers its two token shards with an NCCL all-gather on the main stream before
the routed down-projection, and reduce-scatters the shared MLP's partial sums
with an NCCL reduce-scatter on the main stream after MegaMoE: on a 32k-token
T5 pass both run as NCCL RING kernels, ~160 us each per MoE layer, fully
exposed (~30 ms per pass over 92 MoE layers).

This module moves both off the main stream's critical path:

  main: stage rows -> pair barrier -> (routed down-proj, MegaMoE ...)  -> add3
  side: CE pull peer rows -> gate_up/act -> down(peer rows) -> pair barrier
        -> [CE pull of the peer's partial of my rows || down(my rows)] -> add

* gather: each rank copies its MoE input rows into a persistent symmetric
  staging buffer (one D2D copy) and passes a 1-CTA pair barrier on the main
  stream; the side stream pulls the peer's rows with the copy engine (no SMs),
  so the barrier is the only main-stream cost.
* reduce-scatter: the down-projection runs first on the peer's rows, straight
  into a symmetric buffer; after a pair barrier on the side stream the copy
  engine pulls the peer's partial of this rank's rows while the
  down-projection of this rank's own rows runs, and one add completes the sum.
  The sum of two BF16 partials rounds once, as the NCCL two-rank sum does.

Buffers are double-buffered by layer parity; every rank of the pair passes the
main-stream barrier of layer L+1 only after the peer's side stream finished
reading layer L's buffers (the main stream joins the side stream before its
tail add), so a buffer is rewritten no earlier than two layers later.

The side-stream barrier can run while MegaMoE holds 150 of 152 SMs: it is one
CTA, and nothing MegaMoE waits on is queued behind it. Every decision here
depends only on the row count and static layer facts, identical on both ranks
of the pair.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_EXCHANGES: Dict[str, "SePairExchange"] = {}
_LOGGED: set = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("K3 SE pair: " + msg, *args)


class SePairExchange:
    """Persistent symmetric buffers of one shared-expert TP2 group."""

    def __init__(self, group, hidden: int, rows_cap: int, dtype, device):
        import torch.distributed._symmetric_memory as symm_mem

        assert group.world_size == 2
        self.rank = group.rank_in_group
        self.peer = 1 - self.rank
        self.rows_cap = rows_cap
        self.hidden = hidden
        # [parity][0: staged MoE input rows | 1: partial sums of the peer's rows]
        with torch.inference_mode(False):
            self.buf = symm_mem.empty(
                (2, 2, rows_cap, hidden), dtype=dtype, device=device
            )
        self.handle = symm_mem.rendezvous(self.buf, group.device_group.group_name)
        self.peer_buf = self.handle.get_buffer(
            self.peer, tuple(self.buf.shape), dtype
        )
        self.copy_stream = torch.cuda.Stream(device=device)
        logger.info(
            "K3 SE pair: symmetric pair buffers %.1f MB (rank %d/2, rows_cap %d)",
            self.buf.numel() * self.buf.element_size() / (1 << 20),
            self.rank,
            rows_cap,
        )

    # --- main stream ---------------------------------------------------------
    def stage(self, hidden_states: torch.Tensor, parity: int) -> None:
        """Publish this rank's rows for the peer (main stream)."""
        rows = hidden_states.shape[0]
        self.buf[parity, 0, :rows].copy_(hidden_states)
        self.handle.barrier(channel=0)

    # --- side stream ---------------------------------------------------------
    def gather(self, hidden_states: torch.Tensor, parity: int) -> torch.Tensor:
        """[2 * rows, H] in pair-rank order (the NCCL all-gather layout)."""
        rows = hidden_states.shape[0]
        out = hidden_states.new_empty((2 * rows, hidden_states.shape[1]))
        p, me = self.peer, self.rank
        out[p * rows : (p + 1) * rows].copy_(self.peer_buf[parity, 0, :rows])
        out[me * rows : (me + 1) * rows].copy_(hidden_states)
        return out

    def mlp_reduce_scatter(self, mlp, gathered: torch.Tensor, parity: int) -> torch.Tensor:
        """This rank's rows of the pair-summed shared MLP output."""
        rows = gathered.shape[0] // 2
        p, me = self.peer, self.rank
        gate_up, _ = mlp.gate_up_proj(gathered)
        act = mlp.act_fn(gate_up)
        part = self.buf[parity, 1, :rows]
        mlp.down_proj(
            act[p * rows : (p + 1) * rows], skip_all_reduce=True, output_tensor=part
        )
        self.handle.barrier(channel=1)
        side = torch.cuda.current_stream()
        cs = self.copy_stream
        recv = act.new_empty((rows, self.hidden))
        cs.wait_stream(side)
        with torch.cuda.stream(cs):
            recv.copy_(self.peer_buf[parity, 1, :rows])
        own, _ = mlp.down_proj(act[me * rows : (me + 1) * rows], skip_all_reduce=True)
        side.wait_stream(cs)
        return own.add_(recv)


def _weight_is_plain_bf16(linear) -> bool:
    w = getattr(linear, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.dtype == torch.bfloat16
        and w.ndim == 2
        and getattr(linear, "bias", None) is None
        and getattr(linear.quant_method, "apply_into", None) is not None
    )


def takes(moe, hidden_states: torch.Tensor) -> Optional[SePairExchange]:
    """The pair exchange for this SBO shared-expert call, or None for the
    stock NCCL path. Identical on both ranks of the pair (row count and static
    facts only)."""
    if not envs.SGLANG_OPT_K3_SE_TP2_SYMM_MEM.get():
        return None
    group = getattr(moe, "_shared_experts_tp_group", None)
    mlp = getattr(moe, "shared_experts", None)
    rows = hidden_states.shape[0]
    if (
        group is None
        or mlp is None
        or group.world_size != 2
        or rows < envs.SGLANG_OPT_K3_SE_TP2_SYMM_MEM_MIN_ROWS.get()
        or hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    cap = envs.SGLANG_OPT_K3_SE_TP2_SYMM_MEM_ROWS.get()
    if rows > cap:
        _log_once(f"cap-{rows}", "%d rows exceed the pair buffers (%d); NCCL path", rows, cap)
        return None
    if not (
        _weight_is_plain_bf16(mlp.down_proj)
        and getattr(mlp.gate_up_proj, "weight", None) is not None
        and mlp.gate_up_proj.weight.dtype == torch.bfloat16
    ):
        _log_once("weights", "shared MLP is not plain BF16; NCCL path")
        return None
    key = group.device_group.group_name
    ex = _EXCHANGES.get(key)
    if ex is None:
        ex = _EXCHANGES[key] = SePairExchange(
            group, hidden_states.shape[1], cap, hidden_states.dtype, hidden_states.device
        )
    return ex
