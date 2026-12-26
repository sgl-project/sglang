"""INT4 collectives of Kimi-K3's gfx950 TP8 row-sharded prefill
(SGLANG_ROCM_K3_ROW_INT4): the shared-expert and attention-output reduce-scatters
on AITER's QuickReduce reduce-scatter, and the stream all-gather on sglang's
QuickRsAg. Each call quantizes once on the INT4 codec and reduces in fp16, so the
result is not bitwise the BF16 collective's.

A QuickRsAg must alternate reduce-scatters and all-gathers, so it serves the
stream all-gather and the reduce-scatter before it; a call that would break the
alternation, a batch captured into a graph, or a shape the kernels do not take
runs the BF16 collective instead. Every rank makes the same calls in the same
order, so every rank takes the same route.
"""

from __future__ import annotations

import atexit
import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)

logger = logging.getLogger(__name__)

_CALLS = ("shared", "attn", "stream")
_WORLD_SIZE = 8
# 16384 tokens x 7168 bf16: the largest row-sharded batch the build serves
_MAX_BYTES = 16384 * 7168 * 2


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph()


def enabled_calls() -> frozenset:
    calls = frozenset(
        c.strip() for c in envs.SGLANG_ROCM_K3_ROW_INT4.get().split(",") if c.strip()
    )
    if unknown := calls - set(_CALLS):
        raise ValueError(
            f"SGLANG_ROCM_K3_ROW_INT4: unknown {sorted(unknown)}, expected {_CALLS}"
        )
    if "stream" in calls and not calls & {"shared", "attn"}:
        raise ValueError(
            "SGLANG_ROCM_K3_ROW_INT4=stream needs shared or attn: the INT4 "
            "all-gather alternates with an INT4 reduce-scatter"
        )
    return calls


class _RowInt4:
    def __init__(self, group, calls: frozenset):
        self.calls = calls
        self._qr: Optional[int] = None
        self._rsag = None
        self._rsag_last: Optional[str] = None
        rank, world = group.rank_in_group, group.world_size
        if calls & {"shared", "attn"}:
            import aiter
            from aiter.dist.device_communicators.quick_all_reduce import (
                qr_exchange_handles,
            )

            self._qr = aiter.init_custom_qr(rank, world, _MAX_BYTES)
            qr_exchange_handles(self._qr, world, group.cpu_group)
        if "stream" in calls:
            from sglang.kernels.ops.communication.quick_rs_ag_hip import (
                INT4,
                QuickRsAg,
            )

            self._rsag = QuickRsAg(group.cpu_group, _MAX_BYTES, level=INT4)
        logger.info(
            "Kimi-K3 row-sharded INT4 collectives: %s; buffers sized for %d MiB "
            "(AITER QuickReduce: %s, QuickRsAg: %s)",
            ",".join(c for c in _CALLS if c in calls),
            _MAX_BYTES >> 20,
            self._qr is not None,
            self._rsag is not None,
        )

    def _covers(self, call: Optional[str], *tensors: torch.Tensor) -> bool:
        return (
            (call is None or call in self.calls)
            and not _capturing()
            and all(
                t.dtype == torch.bfloat16
                and t.is_contiguous()
                and t.numel() * t.element_size() % 16 == 0
                for t in tensors
            )
        )

    def reduce_scatter(self, call: str, out: torch.Tensor, full: torch.Tensor) -> bool:
        if not (
            self._covers(call, out, full)
            and full.numel() == out.numel() * _WORLD_SIZE
            and full.numel() * full.element_size() <= _MAX_BYTES
        ):
            return False
        if self._rsag is not None and self._rsag_last != "rs":
            self._rsag.reduce_scatter(full, out=out)
            self._rsag_last = "rs"
            return True
        from aiter.ops.quick_reduce_scatter import qr_reduce_scatter

        qr_reduce_scatter(self._qr, full, out, True)
        return True

    def all_gather(self, out: torch.Tensor, shard: torch.Tensor) -> bool:
        if not (
            self._rsag is not None
            and self._rsag_last == "rs"
            and self._covers("stream", out, shard)
            and out.numel() == shard.numel() * _WORLD_SIZE
            and out.numel() * out.element_size() <= _MAX_BYTES
        ):
            return False
        self._rsag.all_gather(shard, out=out)
        self._rsag_last = "ag"
        return True

    def close(self) -> None:
        if self._rsag is not None:
            self._rsag.close()
            self._rsag = None
        if self._qr is not None:
            import aiter

            qr, self._qr = self._qr, None
            aiter.qr_destroy(qr)


_comm: Optional[_RowInt4] = None


def prepare(tp_size: int, attn_tp_size: int) -> None:
    """Post-load, on every rank in the same order: build the communicators once
    when the switch names a call and the setup is TP8 without DP or CP attention."""
    global _comm
    calls = enabled_calls()
    if _comm is not None or not calls:
        return
    if not (tp_size == attn_tp_size == _WORLD_SIZE):
        raise ValueError(
            "SGLANG_ROCM_K3_ROW_INT4 serves TP8 without DP or CP attention, got "
            f"tp_size={tp_size}, attn_tp_size={attn_tp_size}"
        )
    from sglang.srt.runtime_context import get_parallel

    _comm = _RowInt4(get_parallel().tp_group, calls)
    atexit.register(_close)


def _close() -> None:
    try:
        if _comm is not None:
            _comm.close()
    except Exception:
        pass


def takes(call: str) -> bool:
    return _comm is not None and call in _comm.calls and not _capturing()


def reduce_scatter(call: str, out: torch.Tensor, full: torch.Tensor, group) -> None:
    """``group.reduce_scatter_tensor(out, full)``, on the INT4 codec when ``call``
    is switched on and the kernels take the shapes."""
    if _comm is None or not _comm.reduce_scatter(call, out, full):
        group.reduce_scatter_tensor(out, full)


def all_gather(out: torch.Tensor, shard: torch.Tensor, group) -> None:
    """``group.all_gather_into_tensor(out, shard)``, on the INT4 codec when the
    stream is switched on and follows an INT4 reduce-scatter."""
    if _comm is None or not _comm.all_gather(out, shard):
        group.all_gather_into_tensor(out, shard)
