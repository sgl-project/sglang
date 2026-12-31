# SPDX-License-Identifier: Apache-2.0
"""Find the memory that each checkpoint tensor fills, before any weight is read."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from typing import NamedTuple

import torch
from torch.distributed import ProcessGroup
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    CASTABLE_DTYPES,
    LEAST_PINNED_BYTES,
    SAFETENSORS_DTYPES,
    WeightPart,
    pinned_bytes_for_parts,
    read_parts,
    read_safetensors_header,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

KeyFilter = Callable[[str], bool]
LoadWeights = Callable[[Iterable[tuple[str, torch.Tensor]]], object]


class PlannedLoad(NamedTuple):
    """What a load does with the tensors of its checkpoint.

    `tensors` has all of them without data, in the order in which the readers return
    them. The load only copies those in `parts`, which has the parts that the parameters
    of this rank take. `targets` are the memory spans of these copies. The `others` need
    their values.
    """

    tensors: list[tuple[str, torch.Tensor]]
    parts: dict[str, list[WeightPart]]
    targets: set[tuple[int, int]]
    others: set[str]

    def without_parts(self) -> "PlannedLoad":
        return self._replace(
            parts={}, targets=set(), others={name for name, _ in self.tensors}
        )

    def weights(
        self,
        read: Callable[[KeyFilter], Iterator[tuple[str, torch.Tensor]]],
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """All tensors, the others with the data that `read` returns for their names."""
        others = read(self.others.__contains__) if self.others else iter(())
        for name, tensor in self.tensors:
            yield next(others) if name in self.others else (name, tensor)
        yield from others  # ends the reader, which frees its buffers


class _Source(NamedTuple):
    name: str
    tensor: torch.Tensor
    file_index: int
    file_offset: int
    file_dtype: torch.dtype | None


class _Rows(NamedTuple):
    """A tensor as rows of `width` elements, which start `stride` elements apart."""

    count: int
    stride: int
    width: int


def _rows_of(tensor: torch.Tensor) -> _Rows | None:
    dims: list[list[int]] = [[1, 1]]  # [size, stride], the innermost first
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride())):
        if stride == dims[-1][0] * dims[-1][1]:
            dims[-1][0] *= size
        elif size > 1:
            dims.append([size, stride])
    width = dims[0][0]
    if len(dims) == 1:
        return _Rows(1, width, width)
    count, stride = dims[1]
    return _Rows(count, stride, width) if len(dims) == 2 and stride > width else None


def _memory_span(tensor: torch.Tensor) -> tuple[int, int]:
    begin = tensor.data_ptr()
    last = sum((n - 1) * step for n, step in zip(tensor.shape, tensor.stride()))
    return begin, begin + (last + 1) * tensor.itemsize


def _storage_key(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage()._cdata


class _CopyRecorder(TorchDispatchMode):
    """Records copies out of tensors without data in place of running them."""

    def __init__(self, sources: list[_Source]) -> None:
        super().__init__()
        self.copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.sources = {_storage_key(source.tensor): source for source in sources}
        # the sources that a storage without data was computed from
        self.origins: defaultdict[int, set[str]] = defaultdict(set)
        for key, source in self.sources.items():
            self.origins[key].add(source.name)
        # concatenated tensors with their pieces and the dimension
        self.joins: dict[int, tuple[torch.Tensor, list[torch.Tensor], int]] = {}
        self.changed: set[str] = set()
        # A freed storage would leave its key to the next one.
        self.results: list[torch.Tensor] = []

    def origins_of(self, tensor: torch.Tensor) -> set[str]:
        return self.origins[_storage_key(tensor)]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.ops.aten.copy_.default
            and args[1].is_meta
            and not args[0].is_meta
        ):
            self.copies.append((args[0], args[1]))
            return args[0]
        result = func(*args, **kwargs)
        used = [
            tensor
            for tensor in tree_leaves((args, kwargs))
            if isinstance(tensor, torch.Tensor) and tensor.is_meta
        ]
        if not used:
            return result
        names = set().union(*map(self.origins_of, used))
        if func._schema.is_mutable:
            self.changed |= names
        for tensor in tree_leaves(result):
            if isinstance(tensor, torch.Tensor):
                self.origins_of(tensor).update(names)
                self.results.append(tensor)
        if func is torch.ops.aten.cat.default:
            pieces, dim = (*args, 0)[:2]
            self.joins[_storage_key(result)] = (result, pieces, dim % result.dim())
        return result

    def parts_of(
        self, target: torch.Tensor, data: torch.Tensor
    ) -> list[tuple[str, WeightPart]] | None:
        """The parts of the sources that data consists of, each with its part of the
        target. None if they are no rows of a source, or need more than a new dtype."""
        source = self.sources.get(_storage_key(data))
        if source is None:
            return self._parts_of_join(target, data)
        into, out_of = _rows_of(target), _rows_of(data)
        if (
            into is None
            or out_of is None
            or target.shape != data.shape
            or target.device.type != "cuda"
            or source.file_dtype is None
            or (
                source.file_dtype != target.dtype
                and not {source.file_dtype, target.dtype} <= CASTABLE_DTYPES
            )
        ):
            return None
        if into.count == 1:
            into = _Rows(out_of.count, out_of.width, out_of.width)
        elif out_of.count == 1:
            out_of = _Rows(into.count, into.width, into.width)
        elif into.count != out_of.count:
            return None
        part = WeightPart(
            source.file_index,
            source.file_offset + data.storage_offset() * source.file_dtype.itemsize,
            source.file_dtype,
            out_of.stride,
            target.as_strided((into.count, into.width), (into.stride, 1)),
        )
        return [(source.name, part)]

    def _parts_of_join(
        self, target: torch.Tensor, data: torch.Tensor
    ) -> list[tuple[str, WeightPart]] | None:
        whole, pieces, dim = self.joins.get(_storage_key(data), (None, (), 0))
        if (
            whole is None
            or target.shape != data.shape
            or whole.dim() != data.dim()
            or whole.stride() != data.stride()
        ):
            return None
        starts, offset = [], data.storage_offset()
        for stride in whole.stride():
            start, offset = divmod(offset, stride)
            starts.append(start)
        parts = []
        first = 0  # of the piece in the concatenated tensor
        for piece in pieces:
            size = piece.shape[dim]
            begin = max(starts[dim], first)
            end = min(starts[dim] + data.shape[dim], first + size)
            if begin < end:
                for d, (start, length) in enumerate(zip(starts, data.shape)):
                    if d == dim:
                        start, length = begin - first, end - begin
                    piece = piece.narrow(d, start, length)
                found = self.parts_of(
                    target.narrow(dim, begin - starts[dim], end - begin), piece
                )
                if found is None:
                    return None
                parts += found
            first += size
        return parts


@torch.no_grad()
def plan_load(
    load_weights: LoadWeights,
    files: list[str],
    key_filter: KeyFilter,
    dtype: torch.dtype,
) -> PlannedLoad:
    """Run load_weights on tensors without data to see what it does with them.

    Tensors that share their destination count as others, so that the last one wins.
    """
    # made here, since each operation inside the recorder costs time
    sources = []
    tensors = []
    for file_index, path in enumerate(files):
        data_start, header = read_safetensors_header(path)
        for name in filter(key_filter, sorted(header)):
            entry = header[name]
            tensor = torch.empty(entry["shape"], dtype=dtype, device="meta")
            tensors.append((name, tensor))
            # a loader may ask for the value of a single element
            if tensor.numel() > 1:
                sources.append(
                    _Source(
                        name,
                        tensor,
                        file_index,
                        data_start + entry["data_offsets"][0],
                        SAFETENSORS_DTYPES.get(entry["dtype"]),
                    )
                )
    nothing_planned = PlannedLoad(tensors, {}, set(), set()).without_parts()
    recorder = _CopyRecorder(sources)
    try:
        with recorder:
            load_weights((source.name, source.tensor) for source in sources)
    except Exception as error:  # the load itself reports a bad checkpoint
        logger.warning(
            "The destinations of the weights are not known before they are read: %s",
            error,
        )
        return nothing_planned
    parts: defaultdict[str, list[WeightPart]] = defaultdict(list)
    needed = recorder.changed
    copies = []
    for target, data in recorder.copies:
        names = recorder.origins_of(data)
        copies.append((*_memory_span(target), names))
        found = recorder.parts_of(target, data)
        if found is None:
            needed |= names
            continue
        for name in names:
            # Another rank may take all of a tensor that is joined with others.
            parts[name].extend(part for source, part in found if source == name)
    copies.sort(key=lambda copy: copy[:2])
    covered_end, last_names = 0, set()
    for begin, end, names in copies:
        if begin < covered_end:
            needed |= names | last_names
        if end > covered_end:
            covered_end, last_names = end, names
    # A tensor without data cannot be joined with one that has it.
    count = -1
    while count < len(needed):
        count = len(needed)
        needed.update(*(names for *_, names in copies if names & needed))
    for name in needed:
        parts.pop(name, None)
    targets = {(begin, end) for begin, end, names in copies if not names & needed}
    others = nothing_planned.others - parts.keys()
    return PlannedLoad(tensors, dict(parts), targets, others)


class ReadInPlace(TorchDispatchMode):
    """Runs a load with tensors that have no data, since their parts are in place.

    Copies to these parts do nothing. Any other copy out of such a tensor fails.
    """

    def __init__(self, group: ProcessGroup) -> None:
        super().__init__()
        # the ranks that read the same files now
        self.group = group
        self.targets: set[tuple[int, int]] = set()

    def read(
        self,
        load_weights: LoadWeights,
        files: list[str],
        key_filter: KeyFilter,
        dtype: torch.dtype,
    ) -> PlannedLoad:
        """Read what load_weights only copies, if that takes no more host memory than
        the default reader."""
        load = plan_load(load_weights, files, key_filter, dtype)
        if not load.parts:
            return load
        if pinned_bytes_for_parts(load.parts) < LEAST_PINNED_BYTES:
            logger.info(
                "Reading %d tensors through host memory: they are too small to read "
                "them in parallel without extra host memory",
                len(load.parts),
            )
            return load.without_parts()
        read_parts(
            files,
            load.parts,
            self.group,
            "auto" if envs.SGLANG_DIFFUSION_PARALLEL_SAFETENSORS else "never",
        )
        self.targets |= load.targets
        return load

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.ops.aten.copy_.default
            and args[1].is_meta
            and _memory_span(args[0]) in self.targets
        ):
            return args[0]
        return func(*args, **(kwargs or {}))
