# SPDX-License-Identifier: Apache-2.0
"""Where a weight comes from in the checkpoint, and how it gets into the model.

Every kind of source answers the same questions, so nothing else asks which kind it is:

- ``names``: what does it read from the checkpoint?
- ``child``: where does a part of this module come from?
- ``load_steps``: which calls of the parameter's loader fill this parameter?
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Union

import msgspec
import torch
from torch import nn

from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader

if TYPE_CHECKING:
    from sglang.srt.model_loader.weight_layout.layout import LayoutTable

_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_PART = r"(\w|\{\w+\})+"
_PATH = re.compile(rf"({_PART}(\.{_PART})*)?")
_HOOK_ID = re.compile(r"\w+(\.\w+)+@\d+")
_FLOATS = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
_DTYPES = {
    "fp8": torch.float8_e4m3fn,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

_HOOKS: dict[str, Callable[..., torch.Tensor]] = {}


def weight_hook(name: str):
    """Register a conversion of checkpoint tensors into one, as ``model.name@version``.

    Every plan first runs it on meta tensors, so it may branch on shapes and dtypes but
    not on values.
    """
    _check_hook_id(name)

    def register(fn):
        if name in _HOOKS:
            raise ValueError(f"Weight hook {name} is already registered")
        _HOOKS[name] = fn
        return fn

    return register


class Mismatch(ValueError):
    """Why a source cannot fill a parameter."""


class ModelParam(msgspec.Struct, frozen=True, eq=False):
    """A parameter of the built model, and the module that has it."""

    path: str
    tensor: nn.Parameter
    module: nn.Module

    def loader(self, *args: Any, **kwargs: Any) -> Callable[[torch.Tensor], None]:
        """The parameter's own loader. The arguments name a part of it, such as a shard."""
        load = getattr(self.tensor, "weight_loader", default_weight_loader)
        return lambda tensor: load(self.tensor, tensor, *args, **kwargs)

    def fill(self, inputs: tuple[str, ...], **how: Any) -> LoadStep:
        """One step for the whole parameter, with ``convert`` and ``via`` in ``how``."""
        checks = [
            partial(check_dtype, self.tensor),
            partial(_check_shape, self.tensor),
            partial(_check_channels, self, None),
        ]
        return LoadStep(self.path, inputs, self.loader(), checks, **how)


class LoadStep(msgspec.Struct, frozen=True, eq=False):
    """One call of a parameter's loader, made once all its inputs are there."""

    # The parameter, and the expert in it if there is one.
    fills: str
    inputs: tuple[str, ...]
    store: Callable[[torch.Tensor], None]
    # Each refuses something that the loader would store wrong without a word.
    checks: Sequence[Callable[[torch.Tensor], None]]
    # Makes one tensor of the inputs.
    convert: Callable[..., torch.Tensor] = lambda tensor: tensor
    via: str = ""
    # Why this rank leaves the inputs unread, if it does.
    skip: str = ""

    def validate(self, headers: Mapping[str, torch.Tensor]) -> None:
        """Raise ``Mismatch`` if ``run`` would go wrong. Needs only meta tensors."""
        if absent := [name for name in self.inputs if name not in headers]:
            raise Mismatch(f"the checkpoint has no {', '.join(absent)}")
        try:
            value = self._value(headers)
            for check in self.checks:
                check(value)
        except Mismatch:
            raise
        except Exception as e:
            raise Mismatch(f"{self.via} rejects {', '.join(self.inputs)}: {e}") from e

    @torch.no_grad()
    def run(self, tensors: Mapping[str, torch.Tensor]) -> None:
        try:
            self.store(self._value(tensors))
        except Exception as e:
            e.add_note(f"while loading {self}")
            raise

    def _value(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.convert(*(tensors[name] for name in self.inputs))

    def __str__(self):
        inputs = ", ".join(self.inputs)
        return f"{self.fills} <- {f'{self.via}({inputs})' if self.via else inputs}"


class Source:
    """Where a module or a parameter of the model comes from."""

    # The checkpoint names that it reads. Each is a tensor, or a module with tensors.
    names: tuple[str, ...] = ()

    def __init__(self, *names: str, at_least: int = 1):
        kind = type(self).__name__
        if len(names) < at_least:
            raise ValueError(f"{kind} needs at least {at_least} names")
        for name in names:
            if not is_path(name):
                raise ValueError(f"{kind}: {name!r} is not a checkpoint name")
        self.names = names

    def rename(self, change: Callable[[str], str]) -> Source:
        """The same source with ``change`` applied to every checkpoint name."""
        renamed = copy.copy(self)
        renamed.names = tuple(map(change, self.names))
        return renamed

    def child(self, part: str, table: LayoutTable) -> Source:
        """The source of ``part``, if this one is for the module that has it."""
        name = table.plain_name(part)
        return self.rename(lambda above: join(above, name))

    def load_steps(self, param: ModelParam) -> Iterable[LoadStep]:
        """The steps that fill ``param``. Without any, it keeps its initial value."""
        raise Mismatch(f"{self} is for a module, not for one parameter")

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(self.names)})"


class Name(Source):
    """Another name for the same tensor or module. A layout has it as a plain string."""

    def child(self, part, table):
        return table.rules[part].rename(partial(join, *self.names))

    def load_steps(self, param):
        yield param.fill(self.names)

    def __repr__(self):
        return self.names[0]


class Concat(Source):
    """Tensors joined into one along ``dim``."""

    def __init__(self, *names: str, dim: int = 0):
        super().__init__(*names, at_least=2)
        self.dim = dim

    def load_steps(self, param):
        def concat(*tensors):
            return torch.cat(tensors, dim=self.dim)

        yield param.fill(self.names, convert=concat, via="Concat")

    def __repr__(self):
        dim = f", dim={self.dim}" if self.dim else ""
        return f"Concat({', '.join(self.names)}{dim})"


class Shards(Source):
    """Pieces of a fused parameter, by the shard IDs of its own loader."""

    def __init__(self, pieces: Mapping[Any, str]):
        super().__init__(*pieces.values())
        self.shards = tuple(pieces)

    def load_steps(self, param):
        for shard, name in zip(self.shards, self.names):
            store = param.loader(shard)
            checks = [
                partial(check_dtype, param.tensor),
                partial(_check_channels, param, shard),
            ]
            yield LoadStep(param.path, (name,), store, checks, via=f"shard {shard}")

    def __repr__(self):
        pieces = zip(self.shards, self.names)
        return f"Shards({', '.join(f'{shard}: {name}' for shard, name in pieces)})"


class Hook(Source):
    """One parameter from a conversion that ``weight_hook`` registered."""

    def __init__(self, hook_id: str, *names: str):
        _check_hook_id(hook_id)
        super().__init__(*names)
        self.hook_id = hook_id

    def child(self, part, table):
        raise Mismatch(f"{self} fills one parameter, so its key must name one")

    def load_steps(self, param):
        if self.hook_id not in _HOOKS:
            raise Mismatch(f"no weight hook is registered as {self.hook_id}")
        yield param.fill(self.names, convert=_HOOKS[self.hook_id], via=self.hook_id)

    def __repr__(self):
        return f"Hook({self.hook_id}: {', '.join(self.names)})"


class Init(Source):
    """Not in the checkpoint. The parameter keeps its initial value."""

    def __init__(self, why: str):
        if not why:
            raise ValueError("Init needs a reason")
        self.why = why

    def child(self, part, table):
        return self

    def load_steps(self, param):
        return ()

    def __repr__(self):
        return f"Init({self.why})"


class Invalid(Source):
    """Stands where a layout gives no usable source, with the reason."""

    def __init__(self, why: str):
        self.why = why

    def child(self, part, table):
        return self

    def load_steps(self, param):
        raise Mismatch(self.why)


class ByDtype(Source):
    """One source for each dtype that the model may have built the parameter with.

    The model decides that when it is initialized. The checkpoint's dtype plays no part.
    """

    def __init__(self, **sources: Union[str, Source]):
        if len(sources) < 2:
            raise ValueError("ByDtype needs at least 2 dtypes")
        if unknown := sources.keys() - _DTYPES.keys():
            raise ValueError(
                f"ByDtype knows {', '.join(_DTYPES)}, not {sorted(unknown)}"
            )
        self.sources = {k: as_source(v, f"ByDtype {k}") for k, v in sources.items()}
        self.names = tuple(name for s in self.sources.values() for name in s.names)

    def _each(self, change: Callable[[Source], Source]) -> ByDtype:
        return ByDtype(**{k: change(source) for k, source in self.sources.items()})

    def rename(self, change):
        return self._each(lambda source: source.rename(change))

    def child(self, part, table):
        return self._each(lambda source: source.child(part, table))

    def load_steps(self, param):
        for dtype, source in self.sources.items():
            if _DTYPES[dtype] == param.tensor.dtype:
                return source.load_steps(param)
        raise Mismatch(
            f"the model built it as {param.tensor.dtype}, and ByDtype has no entry for "
            "that"
        )

    def __repr__(self):
        return f"ByDtype({', '.join(f'{k}={v}' for k, v in self.sources.items())})"


def as_source(value: Union[str, Source], owner: str) -> Source:
    """What a layout says about ``owner``, where a plain string is another name."""
    if isinstance(value, str):
        return Name(value)
    if not isinstance(value, Source):
        raise TypeError(f"{owner}: {value!r} is not a source")
    return value


def _check_hook_id(name: str) -> None:
    if not _HOOK_ID.fullmatch(name):
        raise ValueError(f"A weight hook ID looks like model.name@1, not {name!r}")


def is_path(value: Any) -> bool:
    """A dotted name, whose parts can be a ``{placeholder}``. An empty one is the root."""
    return isinstance(value, str) and _PATH.fullmatch(value) is not None


def join(*parts: str) -> str:
    return ".".join(part for part in parts if part)


def placeholders_in(name: str) -> list[str]:
    return _PLACEHOLDER.findall(name)


def fill_placeholders(numbers: Mapping[str, int], name: str) -> str:
    """``name`` with the ``numbers`` in place of their ``{placeholders}``."""
    return _PLACEHOLDER.sub(lambda m: str(numbers.get(m[1], m[0])), name)


def check_dtype(param: nn.Parameter, value: torch.Tensor) -> None:
    """Refuse a cast that needs a scale."""
    if not (
        value.dtype == param.dtype
        or (value.dtype in _FLOATS and param.dtype in _FLOATS)
        or (value.dtype == torch.float8_e8m0fnu and param.dtype == torch.float32)
    ):
        raise Mismatch(f"{value.dtype} cannot be stored as {param.dtype}")


def _check_shape(param: nn.Parameter, value: torch.Tensor) -> None:
    """Refuse a shape that is certain to be wrong.

    A parameter's own loader slices and pads, so with one that is only another number of
    dimensions, or a copy that would repeat a single value.
    """
    if value.shape != param.shape and (
        not hasattr(param, "weight_loader")
        or value.dim() != param.dim()
        or any(n == 1 < m for n, m in zip(value.shape, param.shape))
    ):
        raise Mismatch(f"{tuple(value.shape)} does not match {tuple(param.shape)}")


def _check_channels(param: ModelParam, shard: Any, value: torch.Tensor) -> None:
    """Refuse a weight that has not as many channels as its linear layer, on all ranks.

    The loader of a layer that is split over ranks fills missing ones with zeros, and
    leaves out those that are too many.
    """
    layer = param.module
    if not param.path.endswith(".weight") or value.dim() != 2:
        return
    if getattr(layer, "use_presharded_weights", False):
        return
    if isinstance(layer, RowParallelLinear):
        dim, size = param.tensor.input_dim, layer.input_size
    elif isinstance(layer, QKVParallelLinear):
        # Its output_sizes count a head again on each rank that has a copy of it.
        kv_heads = layer.total_num_kv_heads
        sizes = {
            "q": layer.total_num_heads * layer.head_size,
            "k": kv_heads * layer.head_size,
            "v": kv_heads * layer.v_head_size,
        }
        dim = param.tensor.output_dim
        size = sum(sizes.values()) if shard is None else sizes[shard]
    elif isinstance(layer, ColumnParallelLinear):
        dim = param.tensor.output_dim
        size = layer.output_size if shard is None else layer.output_sizes[shard]
    else:
        return
    if value.shape[dim] != size:
        raise Mismatch(
            f"{tuple(value.shape)} has {value.shape[dim]} of the {size} channels"
        )
