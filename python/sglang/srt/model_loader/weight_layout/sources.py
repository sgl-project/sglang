# SPDX-License-Identifier: Apache-2.0
"""What an entry of a layout can be: where a weight comes from in the checkpoint.

Every kind of source answers the same questions, so nothing else asks which kind it is:

- ``names``: what does it read from the checkpoint?
- ``child``: where does a part of this module come from?
- ``load_steps``: which calls of the parameter's loader fill this parameter?
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Union

import torch

from sglang.srt.model_loader.weight_layout.paths import is_path, join
from sglang.srt.model_loader.weight_layout.steps import (
    LoadStep,
    Mismatch,
    ModelParam,
    check_dtype,
    shard_sizes,
)

_HOOK_ID = re.compile(r"\w+(\.\w+)+@\d+")
_DTYPES = {
    "fp8": torch.float8_e4m3fn,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

_HOOKS: dict[str, Callable[..., torch.Tensor]] = {}


class Source:
    """Where a module or a parameter of the model comes from."""

    # The checkpoint names that it reads. Each is a tensor, or a module with tensors.
    names: tuple[str, ...] = ()

    def __init__(self, *names: str):
        kind = type(self).__name__
        if not names:
            raise ValueError(f"{kind} needs at least 1 names")
        for name in names:
            if not is_path(name):
                raise ValueError(f"{kind}: {name!r} is not a checkpoint name")
        self.names = names

    def rename(self, change: Callable[[str], str]) -> Source:
        """The same source with ``change`` applied to every checkpoint name."""
        renamed = copy.copy(self)
        renamed.names = tuple(map(change, self.names))
        return renamed

    def child(self, part: str, rules: Rules) -> Source:
        """The source of ``part``, if this one is for the module that has it.

        Here, each checkpoint name gets the name of the part at its end.
        """
        below = plain_name(part, rules)
        return self.rename(lambda above: join(above, below))

    def load_steps(self, param: ModelParam) -> Iterable[LoadStep]:
        """The steps that fill ``param``. Without any, it keeps its initial value."""
        raise Mismatch(f"{self} is for a module, not for one parameter")

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(self.names)})"


# What the ``names`` of a layout say about single parts of a path: another name, or a
# source such as the shards of a fused projection.
Rules = Mapping[str, Source]


class Name(Source):
    """Another name for the same tensor or module. A layout has it as a plain string."""

    def child(self, part, rules):
        # What the rules have for the part, below this name. Only below a plain name can
        # that be another kind of source.
        (above,) = self.names
        return _rule(part, rules).rename(lambda below: join(above, below))

    def load_steps(self, param):
        yield param.fill(self.names)

    def __repr__(self):
        return self.names[0]


class Concat(Source):
    """Tensors joined into one along ``dim``."""

    def __init__(self, *names: str, dim: int = 0):
        if len(names) < 2:
            raise ValueError("Concat needs at least 2 names")
        super().__init__(*names)
        self.dim = dim

    def load_steps(self, param):
        def concat(*tensors):
            # torch.cat would cast a piece of another dtype without a word.
            for tensor in tensors:
                check_dtype(param.tensor, tensor)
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
        if not hasattr(param.tensor, "weight_loader"):
            raise Mismatch(f"{self} needs a parameter whose own loader takes shards")
        # A shard that is not named would keep its initial value.
        built = shard_sizes(param.module)
        if built and built.keys() != set(self.shards):
            shards = ", ".join(map(str, built))
            raise Mismatch(f"the layer has the shards {shards}, not those of {self}")
        for shard, name in zip(self.shards, self.names):
            yield param.fill((name,), shard=shard, via=f"shard {shard}")

    def __repr__(self):
        pieces = zip(self.shards, self.names)
        return f"Shards({', '.join(f'{shard}: {name}' for shard, name in pieces)})"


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


class Hook(Source):
    """One parameter from a conversion that ``weight_hook`` registered."""

    def __init__(self, hook_id: str, *names: str):
        _check_hook_id(hook_id)
        super().__init__(*names)
        self.hook_id = hook_id

    def child(self, part, rules):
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

    def child(self, part, rules):
        return self

    def load_steps(self, param):
        return ()

    def __repr__(self):
        return f"Init({self.why})"


class Invalid(Source):
    """Stands where a layout gives no usable source, with the reason."""

    def __init__(self, why: str):
        self.why = why

    def child(self, part, rules):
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

    def child(self, part, rules):
        return self._each(lambda source: source.child(part, rules))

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


def plain_name(part: str, rules: Rules) -> str:
    """What ``part`` is called in the checkpoint, where only a name can stand."""
    rule = _rule(part, rules)
    if not isinstance(rule, Name):
        raise Mismatch(f"the rule for {part} is {rule}, and this needs a plain name")
    return rule.names[0]


def _rule(part: str, rules: Rules) -> Source:
    """What ``names`` say about one part of a path. Any other part keeps its name."""
    return rules[part] if part in rules else Name(part)


def _check_hook_id(name: str) -> None:
    if not _HOOK_ID.fullmatch(name):
        raise ValueError(f"A weight hook ID looks like model.name@1, not {name!r}")
