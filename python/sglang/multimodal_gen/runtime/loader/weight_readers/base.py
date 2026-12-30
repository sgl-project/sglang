# SPDX-License-Identifier: Apache-2.0
"""What a weight source has to provide, and what distinguishes one from another.

Reading a checkpoint used to be a boolean: Run:ai streamer, or `safe_open`. The
two differ in more than speed, and the differences decide correctness and memory
behaviour rather than taste, so they are stated here as capabilities:

``supports_key_filter``
    Whether the reader can skip keys while reading. The streamer materializes
    every tensor before handing any of them over, so a caller that only wants
    part of a checkpoint cannot save anything by asking it.

``retains_file_mapping``
    Whether the tensors it yields are views into the checkpoint file. Those
    pages are file-backed, so the kernel can drop them under pressure without
    swap; a reader that copies into anonymous memory gives the kernel nothing
    to reclaim.
"""

from typing import Callable, ClassVar, Iterator, Protocol, runtime_checkable

import torch
import torch.distributed as dist


@runtime_checkable
class WeightReader(Protocol):
    """Yields ``(name, tensor)`` for every weight in a set of checkpoint files."""

    name: ClassVar[str]
    supports_key_filter: ClassVar[bool]
    retains_file_mapping: ClassVar[bool]

    @classmethod
    def is_available(cls) -> bool:
        """Whether this reader can run at all in this install."""

    def iter_weights(
        self,
        files: list[str],
        *,
        device: str,
        to_cpu: bool,
        key_filter: Callable[[str], bool] | None = None,
        clone_tensors: bool = True,
        show_progress: bool = True,
        load_group: dist.ProcessGroup | None = None,
        target_dtype: Callable[[str], torch.dtype | None] | None = None,
        destination: Callable[[str], torch.Tensor | None] | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Iterate the weights, in whatever order the reader finds them.

        `load_group`, when given, is a device group whose ranks all read these
        files at the same time; a reader may split the reads across it.

        `target_dtype` names the dtype a tensor will be used in. A reader may convert
        floating-point tensors to it while loading, or keep the file's dtype.

        `destination` names contiguous memory that a tensor fills in the end. A reader
        may write the tensor there and yield that memory.
        """
