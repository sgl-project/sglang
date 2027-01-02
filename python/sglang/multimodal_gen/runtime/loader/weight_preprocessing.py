# SPDX-License-Identifier: Apache-2.0
"""Run a model's preprocessing on the GPU within the memory that its weights take."""

import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    SAFETENSORS_DTYPES,
    read_safetensors_header,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

Weights = Iterable[tuple[str, torch.Tensor]]


class Rehearsal(NamedTuple):
    """What the preprocessing of a model does with the tensors of its checkpoint.

    It passes some on as they are, under the names in `passed_on`, computes with those
    in `changed`, and drops the rest. `peak_bytes` is the most memory that the changed
    tensors and their results take, and `freed_bytes` how much less the results take
    than the tensors they are made of. `tensors` holds all of them without data, in the
    order in which the readers return them. `computed` has the storage of each result
    that is no view of a checkpoint tensor, and its size.
    """

    tensors: list[tuple[str, torch.Tensor]]
    passed_on: dict[str, str]
    changed: set[str]
    peak_bytes: int
    freed_bytes: int
    computed: dict[str, tuple[int, int]]

    def is_needed(self, name: str) -> bool:
        return name in self.changed or name in self.passed_on

    def perform(
        self,
        preprocess: Callable[[Weights], Weights],
        read: Callable[[Callable[[str], bool]], Iterator[tuple[str, torch.Tensor]]],
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Preprocess what `read` returns for a filter of names.

        The weights that are passed on are read last, into the memory that the
        preprocessing has used by then. It meets them without data before, so it sees
        the tensors in the order of the checkpoint.
        """
        changed = read(self.changed.__contains__) if self.changed else iter(())
        sources = (
            next(changed) if name in self.changed else (name, without_data)
            for name, without_data in self.tensors
        )
        yield from (
            (name, tensor) for name, tensor in preprocess(sources) if not tensor.is_meta
        )
        next(changed, None)  # ends the reader, which frees its buffers
        if self.passed_on:
            for name, tensor in read(self.passed_on.__contains__):
                yield self.passed_on[name], tensor


class _UseRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.names: dict[int, str] = {}
        self.read: set[str | None] = set()
        self.users: Counter[int] = Counter()
        self.used_bytes = 0
        self.peak_bytes = 0
        self.results: dict[tuple, torch.Tensor] = {}

    def add(self, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()
        key, size = storage._cdata, storage.nbytes()
        if not self.users[key]:
            self.used_bytes += size
        self.users[key] += 1
        weakref.finalize(tensor, self._remove, key, size)

    def _remove(self, key: int, size: int) -> None:
        self.users[key] -= 1
        if not self.users[key]:
            self.used_bytes -= size
            self.names.pop(key, None)  # the next storage may get this address

    def source_of(self, tensor: torch.Tensor) -> str | None:
        return self.names.get(tensor.untyped_storage()._cdata)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        read = [self.source_of(x) for x in _tensors_in(*args, *kwargs.values())]
        self.read.update(read)
        result = self._run(func, args, kwargs)
        for tensor in _tensors_in(result):
            if tensor.is_meta and not read:
                # It would have no data in the load either, if the weight has none there.
                raise NotImplementedError(f"{func} takes the device of a weight")
            self.add(tensor)
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)
        return result

    def _run(self, func, args: tuple, kwargs: dict[str, Any]) -> Any:
        # Layers repeat, and a result without data depends on shapes and dtypes only.
        tensors = list(_tensors_in(*args, *kwargs.values()))
        if (
            not tensors
            or func.is_view
            or func._schema.is_mutable
            or not all(tensor.is_meta for tensor in tensors)
        ):
            return func(*args, **kwargs)
        key = (func, _describe(args), _describe(tuple(kwargs.items())))
        if key in self.results:
            return self.results[key].clone()
        result = func(*args, **kwargs)
        if isinstance(result, torch.Tensor) and not any(
            result.untyped_storage()._cdata == tensor.untyped_storage()._cdata
            for tensor in tensors
        ):
            self.results[key] = result.clone()
        return result


def _describe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.shape, value.stride(), value.dtype
    if isinstance(value, (list, tuple)):
        return type(value), tuple(map(_describe, value))
    return type(value), value


def _tensors_in(*values: Any) -> Iterator[torch.Tensor]:
    for value in values:
        for item in value if isinstance(value, (list, tuple)) else (value,):
            if isinstance(item, torch.Tensor):
                yield item


def rehearse_preprocessing(
    preprocess: Callable[[Weights], Weights],
    files: list[str],
    key_filter: Callable[[str], bool],
) -> Rehearsal | None:
    """Run preprocess on tensors without data. None if it needs more than their shapes."""
    recorder = _UseRecorder()
    passed_on: dict[str, str] = {}
    computed: dict[str, tuple[int, int]] = {}
    results = []

    def without_data() -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in tensors:
            tensor = torch.empty_like(tensor)  # counts until the preprocessing drops it
            recorder.names[tensor.untyped_storage()._cdata] = name
            yield name, tensor

    try:
        tensors = [
            (
                name,
                torch.empty(
                    entry["shape"],
                    dtype=SAFETENSORS_DTYPES[entry["dtype"]],
                    device="meta",
                ),
            )
            for path in sorted(files)
            for name, entry in sorted(read_safetensors_header(path)[1].items())
            if key_filter(name)
        ]
        with recorder:
            for name, tensor in preprocess(without_data()):
                source = recorder.source_of(tensor)
                if source is None:
                    storage = tensor.untyped_storage()
                    size = min(storage.nbytes(), tensor.nbytes)
                    computed[name] = storage._cdata, size
                if source is None or source in recorder.read or source in passed_on:
                    recorder.read.add(source)
                    results.append(tensor)
                else:
                    passed_on[source] = name
    except Exception as error:  # the load itself reports a bad checkpoint
        logger.debug("The preprocessing did not run without the weights: %s", error)
        return None
    changed = recorder.read - {None}
    return Rehearsal(
        tensors,
        {name: new for name, new in passed_on.items() if name not in changed},
        changed,
        recorder.peak_bytes,
        sum(
            tensor.nbytes
            for name, tensor in tensors
            if name in changed and name not in passed_on
        )
        - sum(tensor.nbytes for tensor in results),
        computed,
    )
