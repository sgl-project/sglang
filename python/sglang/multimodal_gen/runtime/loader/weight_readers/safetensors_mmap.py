# SPDX-License-Identifier: Apache-2.0
"""`safe_open`: slower to read, and the only source whose pages stay reclaimable.

`safe_open` maps the file, so a CPU tensor it yields is a view into the
checkpoint rather than a copy. Those pages are file-backed, which is what lets
the kernel drop them under memory pressure even on a host with no swap.

Where host copies are redundant (the device shares the host pool) the mapping
is made read-only instead: safetensors maps writable, and a device copy from a
writable private mapping there turns every page it touches into anonymous
memory at a fraction of the bandwidth (see readonly_safetensors).
"""

from functools import partial
from typing import Callable, ClassVar, Iterator, TypeVar

import torch
import torch.distributed as dist
from safetensors import SafetensorError
from safetensors.torch import safe_open
from tqdm.auto import tqdm

from sglang.multimodal_gen.runtime.loader.readonly_safetensors import (
    iter_safetensors_readonly,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    host_copies_are_redundant,
)

_BAR_FORMAT = "{desc}: {percentage:.0f}%|{bar}| {n_fmt}/{total_fmt}"


class SafetensorsMmapReader:
    name: ClassVar[str] = "safetensors"
    supports_key_filter: ClassVar[bool] = True
    retains_file_mapping: ClassVar[bool] = True

    @classmethod
    def is_available(cls) -> bool:
        return True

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
        for path in tqdm(
            files,
            desc="Loading safetensors checkpoint shards",
            disable=not show_progress,
            bar_format=_BAR_FORMAT,
        ):
            if device == "cpu" and host_copies_are_redundant():
                for name, tensor in iter_safetensors_readonly(path):
                    if key_filter is not None and not key_filter(name):
                        continue
                    yield name, tensor
                continue
            handle, move_to = on_device_or_cpu(
                partial(safe_open, path, framework="pt"), device=device
            )
            with handle:
                for name in handle.keys():  # noqa: SIM118
                    if key_filter is not None and not key_filter(name):
                        continue
                    tensor = handle.get_tensor(name)
                    yield name, tensor if move_to is None else tensor.to(move_to)


T = TypeVar("T")


def on_device_or_cpu(load: Callable[..., T], *, device: str) -> tuple[T, str | None]:
    """Load on ``device``, or on CPU if safetensors rejects it,
    and return the device the result must still move to, or None."""
    try:
        return load(device=device), None
    except SafetensorError:
        if device == "cpu":
            raise
        # A genuine file error raises again from the CPU attempt.
        return load(device="cpu"), device
