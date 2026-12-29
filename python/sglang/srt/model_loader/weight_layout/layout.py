# SPDX-License-Identifier: Apache-2.0
"""The layout that a model file states, and the same layout for one config."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable, Mapping, Set
from functools import partial
from typing import Any, Optional, Union

import msgspec
from torch import nn

from sglang.srt.model_loader.weight_layout.sources import (
    Invalid,
    Mismatch,
    Name,
    Source,
    as_source,
    fill_placeholders,
    is_path,
    placeholders_in,
)


class ModelLayout:
    """Where the weights of one model class come from.

    when     Config attributes the layout is written for. Any other config loads as
             before.
    names    What one part of a path is in the checkpoint, wherever it occurs below the
             key that decides. The key itself is taken as written.
    weights  Where each module or parameter comes from. Both names are full paths. A
             ``{layer}`` stands for every number that the built model has there.
    ignore   Patterns of checkpoint names that something else loads.
    """

    def __init__(
        self,
        *,
        weights: Mapping[str, Union[str, Source]] = {},
        when: Mapping[str, Any] = {},
        names: Mapping[str, Union[str, Source]] = {},
        ignore: Iterable[str] = (),
    ):
        if isinstance(ignore, str):
            raise TypeError("ignore is a list of patterns, not one string")
        self.weights = {k: as_source(v, k) for k, v in weights.items()}
        self.when = dict(when)
        self.names = {k: as_source(v, f"names {k}") for k, v in names.items()}
        self.ignore = tuple(ignore)
        for key, source in self.weights.items():
            self._check_entry(key, source)
        for part, source in self.names.items():
            if not re.fullmatch(r"\w+", part):
                raise ValueError(f"names: {part!r} is not one part of a path")
            _check_placeholders(part, source)

    def _check_entry(self, key: str, source: Source) -> None:
        if not is_path(key.removesuffix("?")):
            raise ValueError(f"{key!r} is not a module or parameter of a model")
        if key.endswith("?") and key[:-1] in self.weights:
            raise ValueError(f"{key[:-1]} is listed twice")
        _check_placeholders(key, source)

    def applies_to(self, config: Any) -> bool:
        return all(getattr(config, k, None) == v for k, v in self.when.items())

    def __repr__(self):
        width = max(map(len, self.weights), default=0)
        return "\n".join(
            [
                *(f"when {k} = {v}" for k, v in self.when.items()),
                *(f"every {k} <- {v}" for k, v in self.names.items()),
                *(f"{k:{width}} <- {v}" for k, v in self.weights.items()),
                *(f"ignore {pattern}" for pattern in self.ignore),
            ]
        )


def _check_placeholders(key: str, source: Source) -> None:
    """Each ``{placeholder}`` on the right needs a number from the key."""
    used = {part for name in source.names for part in placeholders_in(name)}
    if unknown := used - set(placeholders_in(key)):
        raise ValueError(
            f"{key}: {source} uses {sorted(unknown)}, but its key does not"
        )


# Picks the layout from the config and the checkpoint's tensor names. It reads no tensor
# and does not change the model. None loads as before.
LayoutChooser = Callable[[Any, Set[str]], Optional[ModelLayout]]


def get_weight_layout(
    model: nn.Module,
) -> Optional[Union[ModelLayout, LayoutChooser]]:
    """What this exact class declares, if it can apply to its config.

    Subclasses do not inherit it: one that overrides ``load_weights`` for a different
    checkpoint would otherwise load through its parent's layout.
    """
    declared = vars(type(model)).get("weight_layout")
    if isinstance(declared, ModelLayout) and not declared.applies_to(model.config):
        return None
    return declared


def choose_weight_layout(
    declared: Union[ModelLayout, LayoutChooser],
    *,
    config: Any,
    names: Set[str],
) -> Optional[ModelLayout]:
    """The declared layout, or the one that the declared function picks."""
    layout = declared(config, names) if callable(declared) else declared
    return layout if layout is not None and layout.applies_to(config) else None


class Row(msgspec.Struct, frozen=True):
    """An entry of a layout for one number in each place of its key."""

    key: str
    source: Source


class _Rules(dict):
    """What ``names`` says about one part of a path. Any other part keeps its name."""

    def __missing__(self, part: str) -> Source:
        return Name(part)


class LayoutTable:
    """A layout for one model, with a row for every layer that the model has."""

    def __init__(self, layout: ModelLayout, model: nn.Module):
        self.keys = layout.weights.keys()
        self.rules = _Rules(layout.names)
        self.rows: dict[str, Row] = {}
        self.problems: list[str] = []
        self._found: dict[str, list[dict[str, str]]] = {}
        modules = model.named_modules(remove_duplicate=False)
        params = model.named_parameters(remove_duplicate=False)
        self._built = [path for path, _ in itertools.chain(modules, params)]
        for key, source in layout.weights.items():
            self._add_rows(key, source)

    def _add_rows(self, key: str, source: Source) -> None:
        count = len(placeholders_in(key))
        for numbers in self._numbers(key):
            fill = partial(fill_placeholders, numbers)
            path = fill(key.removesuffix("?"))
            other = self.rows.get(path)
            others = len(placeholders_in(other.key)) if other else None
            if others == count:
                self.problems.append(f"{path}: {other.key} and {key} both fit")
            elif others is None or count < others:
                # A number written out is more specific than a placeholder.
                self.rows[path] = Row(key, source.rename(fill))

    def _numbers(self, key: str) -> list[dict[str, str]]:
        """What the placeholders of ``key`` stand for, by the modules up to the last one.

        The rest of the key does not count: a rank can lack a module that others have.
        """
        end = key.rfind("}") + 1
        if not end:
            return [{}]
        if key[:end] not in self._found:
            text = re.sub(r"\{(\w+)\}", r"(?P<\1>\\d+)", key[:end].replace(".", r"\."))
            matches = map(re.compile(text).fullmatch, self._built)
            self._found[key[:end]] = [m.groupdict() for m in matches if m]
        return self._found[key[:end]]

    def source_of(self, path: str) -> Source:
        """A key decides for its own path. Any other path follows the module above it."""
        if path in self.rows:
            return self.rows[path].source
        if not path:
            return Name("")
        above, _, part = path.rpartition(".")
        try:
            return self.source_of(above).child(part, self)
        except Mismatch as e:
            return Invalid(str(e))

    def plain_name(self, part: str) -> str:
        """What ``part`` is called in the checkpoint, where only a name can stand."""
        rule = self.rules[part]
        if not isinstance(rule, Name):
            raise Mismatch(
                f"the rule for {part} is {rule}, and this needs a plain name"
            )
        return rule.names[0]
