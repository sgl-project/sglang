# SPDX-License-Identifier: Apache-2.0
"""A layout for one built model: where each of its modules and parameters comes from."""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial

from sglang.srt.model_loader.weight_layout.layout import ModelLayout
from sglang.srt.model_loader.weight_layout.paths import (
    fill_placeholders,
    placeholder_numbers,
    placeholders_in,
    upward,
)
from sglang.srt.model_loader.weight_layout.sources import Invalid, Name, Source
from sglang.srt.model_loader.weight_layout.steps import Mismatch


class LayoutTable:
    """A layout with a row for every number that the model has in place of a placeholder.

    ``built`` has the path of every module and parameter of the model. ``rows`` has the
    key and the source of each path that a key names, and ``problems`` the paths that two
    keys name.
    """

    def __init__(self, layout: ModelLayout, built: Iterable[str]):
        self.keys = layout.weights.keys()
        self.rows: dict[str, tuple[str, Source]] = {}
        self.problems: list[str] = []
        self._rules = layout.names
        self._built = list(built)
        self._found: dict[str, list[dict[str, str]]] = {}
        for key, source in layout.weights.items():
            self._add_rows(key, source)

    def source_of(self, path: str) -> Source:
        """Where a module or a parameter comes from.

        The longest key that names it or a module above it decides. Each part of the path
        below that key then adds its own name, or what ``names`` have for it::

            model.layers.3.self_attn.wqkv_a.weight
              the key model.layers.{layer}.self_attn.wqkv_a decides:
                Concat(layers.3.attn.wq_a, layers.3.attn.wkv)
              weight adds its name:
                Concat(layers.3.attn.wq_a.weight, layers.3.attn.wkv.weight)
        """
        decided = next((above for above in upward(path) if above in self.rows), "")
        _, source = self.rows.get(decided, ("", Name("")))
        try:
            for part in filter(None, path.removeprefix(decided).split(".")):
                source = source.child(part, self._rules)
        except Mismatch as e:
            return Invalid(str(e))
        return source

    def _add_rows(self, key: str, source: Source) -> None:
        """A row for each path that ``key`` names. Of two keys for one path, the one with
        more numbers written out decides, and with as many, neither does."""
        count = len(placeholders_in(key))
        for numbers in self._numbers(key):
            fill = partial(fill_placeholders, numbers)
            path = fill(key.removesuffix("?"))
            row = key, source.rename(fill)
            earlier, _ = self.rows.setdefault(path, row)
            earlier_count = len(placeholders_in(earlier))
            if earlier != key and count == earlier_count:
                self.problems.append(f"{path}: {earlier} and {key} both fit")
            elif count < earlier_count:
                self.rows[path] = row

    def _numbers(self, key: str) -> list[dict[str, str]]:
        """What the placeholders of ``key`` stand for, by the modules up to the last one.

        The rest of the key does not count: a rank can lack a module that others have.
        """
        end = key.rfind("}") + 1
        if not end:
            return [{}]
        if key[:end] not in self._found:
            self._found[key[:end]] = placeholder_numbers(key[:end], self._built)
        return self._found[key[:end]]
