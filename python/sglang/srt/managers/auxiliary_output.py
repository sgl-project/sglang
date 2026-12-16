"""Auxiliary outputs carried through the generation-result lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Callable,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


@dataclass(frozen=True)
class CommittedTokens:
    output_index: int
    token_ids: tuple[int, ...]


class DeviceAuxiliaryOutput(Protocol):
    """Device output copied later by the scheduler.

    Tensors must not alias CUDA-graph static buffers that a later replay can
    overwrite before the scheduler-side copy completes.
    """

    def copy_to_host(
        self, copy_tensor: Callable[[torch.Tensor], torch.Tensor]
    ) -> HostAuxiliaryOutput: ...


@runtime_checkable
class DeviceForwardOutput(DeviceAuxiliaryOutput, Protocol):
    """Token-aligned forward output selected before sampler output is appended."""

    def select_rows(self, indices: torch.Tensor) -> DeviceForwardOutput:
        """Gather [request, token] row indices; negative indices denote padding."""
        ...

    def reshape_block(self, batch_size: int, block_size: int) -> DeviceForwardOutput:
        """Reshape contiguous [batch_size * block_size, ...] rows into [batch_size, block_size, ...]."""
        ...


class HostAuxiliaryOutput(Protocol):
    """Scheduler-side result produced by ``DeviceAuxiliaryOutput``.

    ``consume`` runs after sampled tokens have been committed to each request
    and immediately before response streaming. ``commits`` is aligned with
    ``batch.reqs`` and identifies only the newly visible tokens. Implementations
    can buffer per-request values for a ``SchedulerOutputStreamer`` subclass to
    expose through customized response metadata.
    """

    def consume(
        self,
        batch: ScheduleBatch,
        commits: Sequence[Optional[CommittedTokens]],
    ) -> None: ...


@runtime_checkable
class RowMembershipHostAuxiliaryOutput(HostAuxiliaryOutput, Protocol):
    def consume_with_row_membership(
        self,
        batch: ScheduleBatch,
        commits: Sequence[Optional[CommittedTokens]],
        still_in_batch_rows: Sequence[bool],
    ) -> None: ...


def consume_host_auxiliary_output(
    output: HostAuxiliaryOutput,
    batch: ScheduleBatch,
    commits: Sequence[Optional[CommittedTokens]],
    still_in_batch_rows: Optional[Sequence[bool]] = None,
) -> None:
    if still_in_batch_rows is not None and isinstance(
        output, RowMembershipHostAuxiliaryOutput
    ):
        output.consume_with_row_membership(batch, commits, still_in_batch_rows)
    else:
        output.consume(batch, commits)


@dataclass(frozen=True)
class CompositeHostAuxiliaryOutput:
    outputs: tuple[HostAuxiliaryOutput, ...]

    def consume(
        self,
        batch: ScheduleBatch,
        commits: Sequence[Optional[CommittedTokens]],
    ) -> None:
        for output in self.outputs:
            output.consume(batch, commits)

    def consume_with_row_membership(
        self,
        batch: ScheduleBatch,
        commits: Sequence[Optional[CommittedTokens]],
        still_in_batch_rows: Sequence[bool],
    ) -> None:
        for output in self.outputs:
            consume_host_auxiliary_output(output, batch, commits, still_in_batch_rows)


@dataclass(frozen=True)
class CompositeDeviceAuxiliaryOutput:
    outputs: tuple[DeviceAuxiliaryOutput, ...]

    def select_rows(self, indices: torch.Tensor) -> CompositeDeviceAuxiliaryOutput:
        return CompositeDeviceAuxiliaryOutput(
            tuple(
                output.select_rows(indices)
                if isinstance(output, DeviceForwardOutput)
                else output
                for output in self.outputs
            )
        )

    def reshape_block(
        self, batch_size: int, block_size: int
    ) -> CompositeDeviceAuxiliaryOutput:
        return CompositeDeviceAuxiliaryOutput(
            tuple(
                output.reshape_block(batch_size, block_size)
                if isinstance(output, DeviceForwardOutput)
                else output
                for output in self.outputs
            )
        )

    def copy_to_host(
        self, copy_tensor: Callable[[torch.Tensor], torch.Tensor]
    ) -> CompositeHostAuxiliaryOutput:
        return CompositeHostAuxiliaryOutput(
            tuple(output.copy_to_host(copy_tensor) for output in self.outputs)
        )


def append_auxiliary_output(
    current: Optional[DeviceAuxiliaryOutput],
    output: Optional[DeviceAuxiliaryOutput],
) -> Optional[DeviceAuxiliaryOutput]:
    if output is None:
        return current
    if current is None:
        return output

    current_outputs = (
        current.outputs
        if isinstance(current, CompositeDeviceAuxiliaryOutput)
        else (current,)
    )
    new_outputs = (
        output.outputs
        if isinstance(output, CompositeDeviceAuxiliaryOutput)
        else (output,)
    )
    return CompositeDeviceAuxiliaryOutput(current_outputs + new_outputs)
