"""All-gather of a vocab-parallel row block across a TP group.

Every implementation takes this rank's ``[rows, local_width]`` slice and returns
``[rows, world_size * local_width]`` with the ranks' slices side by side, the
layout ``GroupCoordinator.all_gather(dim=-1)`` produces.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


class VocabGather(ABC):
    """``[rows, local] -> [rows, world_size * local]``, ranks side by side."""

    @abstractmethod
    def __call__(self, local: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        """Gather compact row blocks as [world_size * rows, local_width]."""
        ...

    def gather_into(self, local: torch.Tensor, out: torch.Tensor) -> None:
        """``out[:] = self(local)[:, :out.shape[1]]``; a subclass may write the
        gathered rows into ``out`` without the intermediate whole-row tensor."""
        out.copy_(self(local)[:, : out.shape[1]])

    def gather_cols_into(self, local: torch.Tensor, out: torch.Tensor) -> bool:
        """Gather straight into ``out`` when it is the head of this gather's
        column-placed symmetric output; False (``out`` untouched) otherwise."""
        return False


class LocalVocabGather(VocabGather):
    """A group of one: the slice is the whole row."""

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        return local

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        return local


class NcclVocabGather(VocabGather):
    """The group coordinator's all_gather along the last dim (NCCL ring)."""

    def __init__(self, group) -> None:
        self.group = group

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        return self.group.all_gather(local, dim=-1)

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        return self.group.all_gather(local, dim=0)


# Collective: every rank of the group must call this, in the same order, outside
# CUDA-graph capture. The returned multicast alias is 0 when the group has none.
def _alloc_symm(
    group, shape: Tuple[int, int], dtype: torch.dtype
) -> Tuple[torch.Tensor, int]:
    from torch._C._distributed_c10d import _SymmetricMemory

    # a GroupCoordinator names the allocation by its cpu_group, as
    # CustomAllReduceV2 does; a torch process group names it itself
    pg = getattr(group, "cpu_group", group)
    buf = _SymmetricMemory.empty_strided_p2p(
        (shape[0] * shape[1],),
        [1],
        dtype,
        torch.device("cuda", torch.cuda.current_device()),
        pg.group_name,
    )
    mc_ptr = int(_SymmetricMemory.rendezvous(buf).multicast_ptr)
    return buf.view(shape), mc_ptr


def _in_graph_capture() -> bool:
    """Inside a CUDA-graph runner's capture, warm-up passes included
    (model_capture_mode)."""
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )
    except ImportError:
        return False
    return get_is_capture_mode()


class NVLinkVocabGather(VocabGather):
    """The NVLink collectives on the group's multicast symmetric workspace.

    A slice that fits one slot of the push plane takes the push kernel into a
    fresh tensor; a larger one that fits ``cols_out`` (``cols_rows`` > 0,
    SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS) takes the column-placed multicast gather
    into that symmetric-memory output, already in the final layout; one that fits
    ``pull_out`` takes the pull kernel into that symmetric-memory output, which is
    reused every call; anything else goes to ``fallback``, the NCCL ring. Both kernels gather along the row axis, so
    the ranks come back stacked and are transposed into place. ``pull_out`` is
    allocated here: the allocation is collective and captured graphs keep its
    address.
    """

    def __init__(
        self,
        *,
        lease,
        group,
        local_width: int,
        dtype: torch.dtype,
        symm_rows: int,
        fallback: VocabGather,
        cols_rows: int = 0,
        cols_graph_alias: bool = False,
        cols_into_only: bool = False,
        cols_first: bool = False,
    ) -> None:
        self._lease = lease
        self.world_size = int(group.world_size)
        self.fallback = fallback
        self.pull_out: Optional[torch.Tensor] = None
        self.pull_mc_ptr = 0
        self.cols_out: Optional[torch.Tensor] = None
        self.cols_mc_ptr = 0
        self._cols_overflow_logged = False
        # Under CUDA-graph capture return the output in place: a graph's outputs
        # already live only until its next replay. Eager calls copy it out.
        self.cols_graph_alias = cols_graph_alias
        # SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_COLS: ``cols_out`` is a caller's
        # buffer, filled only by gather_cols_into; plain calls never touch it.
        self.cols_into_only = cols_into_only
        # SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS_FIRST: a multi-row slice that fits
        # ``cols_out`` takes the column gather even when it also fits a push slot.
        self.cols_first = cols_first
        if cols_rows > 0:
            if (local_width * torch.finfo(dtype).bits // 8) % _COLS_CHUNK_BYTES:
                logger.warning(
                    "NVLink vocab gather: local width %d is not a multiple of the "
                    "%d-byte chunk; column gather off",
                    local_width,
                    _COLS_CHUNK_BYTES,
                )
            else:
                out, mc_ptr = _alloc_symm(
                    group, (cols_rows, self.world_size * local_width), dtype
                )
                if mc_ptr != 0:
                    self.cols_out, self.cols_mc_ptr = out, mc_ptr
                    logger.info(
                        "NVLink vocab gather: column-placed output %s (%d MB)",
                        tuple(out.shape),
                        out.numel() * out.element_size() >> 20,
                    )
                else:
                    logger.warning(
                        "NVLink vocab gather: no multicast alias, column gather off"
                    )
        if symm_rows > 0:
            out, mc_ptr = _alloc_symm(
                group, (self.world_size * symm_rows, local_width), dtype
            )
            if mc_ptr != 0:
                self.pull_out, self.pull_mc_ptr = out, mc_ptr
                logger.info(
                    "NVLink vocab gather: pull output %s (%d MB)",
                    tuple(out.shape),
                    out.numel() * out.element_size() >> 20,
                )
            else:
                logger.warning("NVLink vocab gather: no multicast alias, pull path off")

    # the shared workspace is allocated on first use, not at construction
    @cached_property
    def comm(self):
        from .configs.custom_all_reduce_v2 import get_all_reduce_config

        # the custom all-reduce's tuned widths, which these kernels launch with
        config = get_all_reduce_config(self._lease.world_size)
        return self._lease.get_communicator(
            push_blocks=config.num_push_blocks, pull_blocks=config.num_pull_blocks
        )

    @property
    def slot_bytes(self) -> int:
        return self._lease.request.push_slot_bytes

    def cols_fits(self, local: torch.Tensor) -> bool:
        return (
            self.cols_out is not None
            and not self.cols_into_only
            and local.dim() == 2
            and local.is_contiguous()
            and local.dtype == self.cols_out.dtype
            and 0 < local.shape[0] <= self.cols_out.shape[0]
            and local.shape[1] * self.world_size == self.cols_out.shape[1]
        )

    def fits(self, local: torch.Tensor) -> bool:
        """Whether a call on ``local`` stays on NVLink (push or column gather)."""
        if local.nbytes <= self.slot_bytes or self.cols_fits(local):
            return True
        if (
            self.cols_out is not None
            and not self.cols_into_only
            and not self._cols_overflow_logged
            and local.dim() == 2
            and local.shape[0] > self.cols_out.shape[0]
            and not torch.cuda.is_current_stream_capturing()
            and not _in_graph_capture()
        ):
            # Graphs captured for batches above the running-request cap fall back
            # silently, and so do the eager warm-ups before each capture; a replayed
            # or eager serving call past the capacity is worth one line, since the
            # whole NCCL ring + transpose copy comes back.
            self._cols_overflow_logged = True
            logger.warning(
                "NVLink vocab gather: %d rows exceed the column gather's %d; "
                "NCCL ring for those calls (size SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS "
                "to max running requests x verify tokens)",
                local.shape[0],
                self.cols_out.shape[0],
            )
        return False

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        rows = local.shape[0]
        # The push path returns rank-stacked rows that need a transposing copy past
        # one row; the column gather writes the final layout (same values).
        if self.cols_first and rows > 1 and self.cols_fits(local):
            return self._cols(local)
        if local.nbytes <= self.slot_bytes:
            return self._push(local)
        if self.cols_fits(local):
            return self._cols(local)
        total_rows = self.world_size * rows
        if self.pull_out is not None and total_rows <= self.pull_out.shape[0]:
            return self._pull(local, self.pull_out[:total_rows])
        return self.fallback(local)

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        # Compact argmax partials need rank-major output, no symmetric pull buffer.
        if (
            local.shape[1] * local.element_size() % 16 == 0
            and local.nbytes <= self.slot_bytes
        ):
            return self._push_stacked(local)
        return self.fallback.gather_stacked(local)

    @staticmethod
    def _kernel_input(local: torch.Tensor) -> torch.Tensor:
        # Storage offsets and strides can differ across ranks. Fix them locally
        # so every rank still enters the same collective.
        if local.is_contiguous() and local.data_ptr() % 16 == 0:
            return local
        return local.clone(memory_format=torch.contiguous_format)

    def gather_into(self, local: torch.Tensor, out: torch.Tensor) -> None:
        # SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS: the rank-major gathered rows go
        # into ``out`` with one transposing copy (no whole-row temporary, then a
        # second copy). Same values as the default.
        rows, width = local.shape
        if (
            rows <= 1
            or not out.is_contiguous()
            or out.shape != (rows, self.world_size * width)
            or out.dtype != local.dtype
        ):
            return super().gather_into(local, out)
        if local.nbytes <= self.slot_bytes:
            stacked = self._push_stacked(local)
        else:
            total_rows = self.world_size * rows
            if self.pull_out is None or total_rows > self.pull_out.shape[0]:
                return super().gather_into(local, out)
            from sglang.kernels.ops.communication import nvlink_comm

            stacked = self.pull_out[:total_rows]
            nvlink_comm.all_gather_pull(
                self.comm,
                self._kernel_input(local),
                stacked,
                out_mc_ptr=self.pull_mc_ptr,
            )
        out.view(rows, self.world_size, width).copy_(
            stacked.view(self.world_size, rows, width).transpose(0, 1)
        )

    def gather_cols_into(self, local: torch.Tensor, out: torch.Tensor) -> bool:
        # SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_COLS: ``out`` aliases the head of
        # ``cols_out`` (the caller's buffer is a view of it), so the column-placed
        # multicast gather leaves the rows in place: no transposing copy. Its entry
        # barrier holds every peer until that peer's earlier readers of ``out``
        # have run, in stream order. Same values as gather_into.
        cols = self.cols_out
        if (
            cols is None
            or local.dim() != 2
            or not local.is_contiguous()
            or local.dtype != cols.dtype
            or not 0 < local.shape[0] <= cols.shape[0]
            or local.shape[1] * self.world_size != cols.shape[1]
            or out.data_ptr() != cols.data_ptr()
            or out.shape != (local.shape[0], cols.shape[1])
            or not out.is_contiguous()
        ):
            return False
        from sglang.kernels.ops.communication import nvlink_comm

        nvlink_comm.all_gather_cols(
            self.comm,
            self._kernel_input(local),
            self.cols_mc_ptr,
            num_blocks=_COLS_BLOCKS,
            num_unroll=_COLS_UNROLL,
        )
        return True

    def cols_parts_fit(self, rows: int, width: int, parts: int, dtype: torch.dtype) -> bool:
        """SGLANG_OPT_LOGITS_LM_HEAD_GATHER_PIPELINE: whether a [rows, width] shard can
        go to ``cols_out`` as ``parts`` equal column parts (gather_cols_part)."""
        cols = self.cols_out
        if cols is None or self.cols_into_only or parts < 2 or width % parts:
            return False
        part_bytes = width // parts * torch.finfo(dtype).bits // 8
        return (
            dtype == cols.dtype
            and 0 < rows <= cols.shape[0]
            and width * self.world_size == cols.shape[1]
            and part_bytes % _COLS_CHUNK_BYTES == 0
        )

    def gather_cols_part(
        self, local_part: torch.Tensor, *, part_col0: int, shard_width: int, num_blocks: int
    ) -> None:
        """Gather the columns [part_col0, part_col0 + w) of every rank's
        ``shard_width``-wide shard into ``cols_out`` (cols_result reads it). Every
        rank calls it for the same parts, in the same order, on one stream."""
        from sglang.kernels.ops.communication import nvlink_comm

        nvlink_comm.all_gather_cols_part(
            self.comm,
            self._kernel_input(local_part),
            self.cols_mc_ptr,
            shard_width=shard_width,
            part_col0=part_col0,
            num_blocks=num_blocks,
            num_unroll=_COLS_UNROLL,
        )

    def cols_result(self, rows: int) -> torch.Tensor:
        full = self.cols_out[:rows]
        # In place, the result aliases the shared output that this object's next
        # call overwrites (after every rank's earlier readers, in stream order).
        if self.cols_graph_alias and torch.cuda.is_current_stream_capturing():
            return full
        return full.clone()

    def _push(self, local: torch.Tensor) -> torch.Tensor:
        return self._unstack(self._push_stacked(local))

    def _push_stacked(self, local: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication import nvlink_comm

        rows, width = local.shape
        gathered = torch.empty(
            (self.world_size * rows, width), dtype=local.dtype, device=local.device
        )
        nvlink_comm.all_gather_push(self.comm, self._kernel_input(local), gathered)
        return gathered

    def _cols(self, local: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication import nvlink_comm

        nvlink_comm.all_gather_cols(
            self.comm,
            self._kernel_input(local),
            self.cols_mc_ptr,
            num_blocks=_COLS_BLOCKS,
            num_unroll=_COLS_UNROLL,
        )
        return self.cols_result(local.shape[0])

    def _pull(self, local: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.communication import nvlink_comm

        nvlink_comm.all_gather_pull(
            self.comm, self._kernel_input(local), out, out_mc_ptr=self.pull_mc_ptr
        )
        full = self._unstack(out)
        # the transpose copies except at one row, where it would alias the
        # shared buffer that the next call overwrites
        return full.clone() if full.data_ptr() == out.data_ptr() else full

    def _unstack(self, gathered: torch.Tensor) -> torch.Tensor:
        rows = gathered.shape[0] // self.world_size
        width = gathered.shape[1]
        if rows == 1:
            return gathered.view(1, self.world_size * width)
        return (
            gathered.view(self.world_size, rows, width)
            .transpose(0, 1)
            .reshape(rows, self.world_size * width)
        )


# SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS: the column gather moves chunks of 4 x 32
# 16-byte vectors (one warp's unrolled loads), so the shard's row must be whole
# chunks; 128 CTAs (VR L0: 64-212 CTAs and unroll 2-8 within noise).
_COLS_UNROLL = 4
_COLS_CHUNK_BYTES = _COLS_UNROLL * 32 * 16
_COLS_BLOCKS = 128


def _nvlink_lease(
    group,
    *,
    local_width: int,
    dtype: torch.dtype,
    symm_rows: int,
    push_slot_bytes: Optional[int],
):
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        V2_PUSH_SLOT,
        WorkspaceRequest,
        is_multicast_supported,
        request_group_workspace,
    )

    # the kernels move 16-byte vectors along the row
    if local_width % (128 // torch.finfo(dtype).bits) != 0:
        return None
    # a request is allocated at finalize even when nothing uses it
    if not is_multicast_supported(group.cpu_group, group.device):
        return None
    # the pull path needs semaphores; any request gets at least one per SM
    lease = request_group_workspace(
        group,
        WorkspaceRequest(
            owner="vocab_gather",
            push_slot_bytes=(
                V2_PUSH_SLOT if push_slot_bytes is None else push_slot_bytes
            ),
            semaphores=int(symm_rows > 0),
        ),
    )
    return lease


def _default_symm_rows() -> int:
    try:
        from sglang.srt.runtime_context import get_exec, get_schedule

        return int(
            get_schedule().max_running_requests
            or get_exec().graph.cuda_graph_config.decode.max_bs
            or 0
        )
    except Exception:
        return 0


def make_vocab_gather(
    group,
    *,
    local_width: int,
    dtype: torch.dtype = torch.float32,
    prefer_nvlink: bool = True,
    symm_rows: Optional[int] = None,
    push_slot_bytes: Optional[int] = None,
    cols_rows: int = 0,
    cols_graph_alias: bool = False,
    cols_into_only: bool = False,
    cols_first: bool = False,
) -> VocabGather:
    """The gather for ``group``: local for a group of one, NVLink when the
    group's symmetric workspace has multicast (and ``prefer_nvlink``),
    the NCCL ring otherwise. ``symm_rows`` is the row capacity of the NVLink
    gather's symmetric-memory output for slices past the push slot; None sizes
    it for the server's largest batch, 0 leaves those slices to NCCL.
    ``push_slot_bytes`` None takes the push slot of the group's custom all-reduce.
    ``cols_rows`` > 0 adds the column-placed multicast gather for slices of up
    to that many rows past the push slot (checked before the pull path);
    ``cols_into_only`` keeps that output for gather_cols_into alone;
    ``cols_first`` sends multi-row slices that fit it there before the push slot."""
    if group is None or group.world_size == 1:
        return LocalVocabGather()
    nccl = NcclVocabGather(group)
    if not prefer_nvlink:
        return nccl
    if symm_rows is None:
        symm_rows = _default_symm_rows()
    lease = _nvlink_lease(
        group,
        local_width=local_width,
        dtype=dtype,
        # the column gather runs on the pull plane's semaphores
        symm_rows=max(symm_rows, cols_rows),
        push_slot_bytes=push_slot_bytes,
    )
    if lease is None:
        return nccl
    return NVLinkVocabGather(
        lease=lease,
        group=group,
        local_width=local_width,
        dtype=dtype,
        symm_rows=symm_rows,
        fallback=nccl,
        cols_rows=cols_rows,
        cols_graph_alias=cols_graph_alias,
        cols_into_only=cols_into_only,
        cols_first=cols_first,
    )
