"""Inbox ownership and gating for the Muse Spark attention all-reduce fused with the attention boundary.

The kernel is ``sglang.kernels.ops.communication.muse_spark_attn_all_reduce_boundary``.
"""

from __future__ import annotations

import logging
import subprocess

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import muse_spark_attn_all_reduce_boundary as k
from sglang.srt.environ import envs
from sglang.srt.layers.communication.muse_spark_ipc_inbox import MuseSparkIpcInbox
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

_ENABLED = envs.SGLANG_ROCM_MUSE_ATTN_AR_BOUNDARY.get()


class AttnAllReduceBoundaryUnavailable(RuntimeError):
    pass


def enabled() -> bool:
    """TP4 on gfx950 with the custom all-reduce allowed. TP8 is off until it is validated end to end. The rank count
    is the TP group's, the group the shared IPC inbox spans."""
    return (
        _ENABLED
        and is_gfx95_supported()
        and not get_exec().comm.disable_custom_all_reduce
        and get_parallel().tp_group.world_size == 4
    )


def inbox_row_bytes() -> int:
    """Record bytes this op needs in the shared IPC inbox (0 when it is off); the MoE finalize all-reduce, which
    creates the inbox at model construction, sizes its records with this."""
    return k.ROW_BYTES if enabled() else 0


def boundary_supported(boundary) -> bool:
    """The ``FusedPostNormResidualPreNorm`` form the kernel implements, at hidden 8192."""
    return (
        boundary.hidden_size == k.HIDDEN
        and boundary.is_weightless_post_channel_gate_weighted_pre()
    )


class MuseSparkAttnAllReduceBoundary:
    """The fused op over the process's ``MuseSparkIpcInbox`` (shared with the MoE finalize all-reduce); every rank must
    issue the same sequence of calls to both.

    Construction is collective over ``cpu_group`` and creates the inbox if no one has; call it at load, outside graph
    capture. Raises AttnAllReduceBoundaryUnavailable on every rank when, on any rank, the kernel fails to build or load
    or the existing inbox is too small for it."""

    def __init__(self, cpu_group, device: torch.device, max_rows: int = k.MAX_ROWS):
        self.rank = dist.get_rank(group=cpu_group)
        self.nr = dist.get_world_size(group=cpu_group)
        self.max_rows = int(max_rows)
        with torch.cuda.device(device):
            error = None
            try:
                k.load(self.nr)
            except subprocess.CalledProcessError as e:
                error = f"hipcc failed: {e.stderr.strip()[-400:]}"
            except (OSError, RuntimeError, ValueError) as e:
                error = str(e)
            inbox = MuseSparkIpcInbox.existing()
            if error is None and inbox is not None:
                error = inbox.misfit(
                    cpu_group, self.rank, self.nr, self.max_rows, k.ROW_BYTES
                )
            errors = [None] * self.nr
            dist.all_gather_object(errors, error, group=cpu_group)
            failed = [(i, e) for i, e in enumerate(errors) if e is not None]
            if failed:
                raise AttnAllReduceBoundaryUnavailable("rank %d: %s" % failed[0])
            self.inbox = MuseSparkIpcInbox.get_or_create(
                cpu_group, self.rank, self.nr, self.max_rows, k.ROW_BYTES
            )

    def applies(self, rows: int) -> bool:
        return k.applies(rows, self.nr, self.max_rows)

    def __call__(
        self, partial: torch.Tensor, stream: torch.Tensor, boundary, fp8_out: bool
    ):
        """``k.attn_all_reduce_boundary`` with ``boundary``'s (``FusedPostNormResidualPreNorm``) operands."""
        return k.attn_all_reduce_boundary(
            partial,
            stream,
            *boundary.kernel_operands(torch.bfloat16),
            fp8_out,
            peers=self.inbox.peers,
            row_state=self.inbox.row_state,
            rank=self.rank,
            nr=self.nr,
            max_rows=self.inbox.max_rows,
            slot_stride_bytes=self.inbox.slot_stride_bytes,
            row_bytes=self.inbox.row_bytes,
        )


_instance: MuseSparkAttnAllReduceBoundary | None = None
_unavailable = False


def ensure_attn_all_reduce_boundary(
    cpu_group, device: torch.device
) -> MuseSparkAttnAllReduceBoundary | None:
    """The process-wide instance, built on first use (collective; call outside graph capture), or None when the
    kernel is unavailable: the all-reduce + Triton boundary stays in use."""
    global _instance, _unavailable
    if _instance is None and not _unavailable:
        try:
            _instance = MuseSparkAttnAllReduceBoundary(cpu_group, device)
        except AttnAllReduceBoundaryUnavailable as e:
            _unavailable = True
            logger.warning(
                "Muse attention all-reduce + boundary unavailable (%s); "
                "keeping the all-reduce + Triton attention boundary",
                e,
            )
            return None
        logger.info(
            "Muse attention all-reduce fused with the attention boundary enabled (TP%d, rank %d)",
            _instance.nr,
            _instance.rank,
        )
    return _instance
