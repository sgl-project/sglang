# SPDX-License-Identifier: Apache-2.0
"""Find the memory that each checkpoint tensor fills, before any weight is read."""

from collections.abc import Callable, Generator, Iterable

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    read_safetensors_header,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class _CopyRecorder(TorchDispatchMode):
    """Records copies out of tensors without data in place of running them."""

    def __init__(self) -> None:
        super().__init__()
        self.copies: list[tuple[torch.Tensor, torch.Tensor]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.copy_.default and args[1].is_meta:
            self.copies.append((args[0], args[1]))
            return args[0]
        return func(*args, **(kwargs or {}))


def record_destinations(
    load_weights: Callable[[Iterable[tuple[str, torch.Tensor]]], object],
    files: list[str],
    key_filter: Callable[[str], bool],
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Run load_weights on tensors without data and return where it copies each one.

    Left out are tensors that load_weights changes, splits or reads the value of, and
    tensors that share their destination. The result only saves memory: load_weights
    still has to run on the weights themselves.
    """
    # made here, since each operation inside the recorder costs time
    sources = [
        (name, torch.empty(entry["shape"], dtype=dtype, device="meta"))
        for path in files
        for name, entry in read_safetensors_header(path)[1].items()
        if key_filter(name) and torch.Size(entry["shape"]).numel() > 1
    ]
    recorder = _CopyRecorder()
    found: list[tuple[int, int, str, torch.Tensor]] = []

    def tensors_without_data() -> Generator[tuple[str, torch.Tensor], None, None]:
        for name, source in sources:
            recorder.copies.clear()
            yield name, source
            for target, data in recorder.copies:
                if (
                    data.untyped_storage()._cdata == source.untyped_storage()._cdata
                    and data.numel() == source.numel()
                    and data.is_contiguous()
                    and target.is_contiguous()
                    and not target.is_meta
                ):
                    begin = target.data_ptr()
                    found.append((begin, begin + target.nbytes, name, target))
                    break

    try:
        with recorder:
            load_weights(tensors_without_data())
    except Exception as error:  # the load itself reports a bad checkpoint
        logger.warning(
            "Loading takes more GPU memory, since the destinations of the weights "
            "are not known in advance: %s",
            error,
        )
    found.sort(key=lambda item: item[:2])
    destinations = {}
    covered_end = 0
    for index, (begin, end, name, target) in enumerate(found):
        following = found[index + 1][0] if index + 1 < len(found) else end
        if begin >= covered_end and end <= following:
            destinations[name] = target
        covered_end = max(covered_end, end)
    return destinations
