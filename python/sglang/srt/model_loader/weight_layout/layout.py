# SPDX-License-Identifier: Apache-2.0
"""What a model file states about its checkpoint, and which layout a model loads by."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Set
from typing import Any, Optional, Union

from torch import nn

from sglang.srt.model_loader.weight_layout.paths import is_path, placeholders_in
from sglang.srt.model_loader.weight_layout.sources import Source, as_source


class ModelLayout:
    """Where the weights of one model class come from.

    when     Config attributes the layout is written for. A dict asks for values inside
             one, such as the quantization method. Any other config loads as before.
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
        used = placeholders_in(key)
        if len(set(used)) < len(used):
            raise ValueError(f"{key!r} has a placeholder twice")
        _check_placeholders(key, source)

    def applies_to(self, config: Any) -> bool:
        return _has_all(config, self.when)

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


def _has_all(config: Any, wanted: Mapping[str, Any]) -> bool:
    """Whether a config, or a dict in one, has every wanted value."""
    for key, value in wanted.items():
        if isinstance(config, Mapping):
            found = config.get(key)
        else:
            found = getattr(config, key, None)
        if isinstance(value, Mapping):
            if found is None or not _has_all(found, value):
                return False
        elif found != value:
            return False
    return True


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
    """What this exact class declares, if it can apply to its config. This needs no file,
    so a loader asks it first.

    Subclasses do not inherit it: one that overrides ``load_weights`` for a different
    checkpoint would otherwise load through its parent's layout.
    """
    declared = vars(type(model)).get("weight_layout")
    if isinstance(declared, staticmethod):
        declared = declared.__func__
    if isinstance(declared, ModelLayout) and not declared.applies_to(model.config):
        return None
    return declared


def choose_weight_layout(
    declared: Union[ModelLayout, LayoutChooser],
    *,
    config: Any,
    names: Set[str],
) -> Optional[ModelLayout]:
    """The declared layout, or the one that the declared function picks once the names of
    the checkpoint's tensors are known."""
    layout = declared(config, names) if callable(declared) else declared
    return layout if layout is not None and layout.applies_to(config) else None
