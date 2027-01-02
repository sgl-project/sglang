# SPDX-License-Identifier: Apache-2.0
"""Names of modules, parameters and checkpoint tensors: parts with dots between them.

A layout can have a ``{placeholder}`` where such a name has a number.
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

_PLACEHOLDER = re.compile(r"\{([A-Za-z_]\w*)\}")
# A placeholder is a whole part, as the number that it stands for.
_PART = r"(\w+|\{[A-Za-z_]\w*\})"
_PATH = re.compile(rf"({_PART}(\.{_PART})*)?")
# A number that is a part of a name, or an index in brackets.
_NUMBER = re.compile(r"(?<=[.\[])\d+(?=[.\]]|$)")


def is_path(value: Any) -> bool:
    """A dotted name, whose parts can be a ``{placeholder}``. An empty one is the root."""
    return isinstance(value, str) and _PATH.fullmatch(value) is not None


def join(*parts: str) -> str:
    return ".".join(part for part in parts if part)


def upward(path: str) -> Iterator[str]:
    """``a.b.c``, then ``a.b``, then ``a``."""
    while path:
        yield path
        path = path.rpartition(".")[0]


def placeholders_in(name: str) -> list[str]:
    return _PLACEHOLDER.findall(name)


def fill_placeholders(numbers: Mapping[str, str], name: str) -> str:
    """``name`` with the ``numbers`` in place of their ``{placeholders}``."""
    return _PLACEHOLDER.sub(lambda m: str(numbers.get(m[1], m[0])), name)


def placeholder_numbers(pattern: str, paths: Iterable[str]) -> list[dict[str, str]]:
    """What the placeholders of ``pattern`` stand for, in each path that it fits."""
    text = _PLACEHOLDER.sub(r"(?P<\1>\\d+)", pattern.replace(".", r"\."))
    matches = map(re.compile(text).fullmatch, paths)
    return [match.groupdict() for match in matches if match]


def fold(rows: Iterable[str]) -> list[str]:
    """Rows that differ only in their numbers as one, with the range of each number."""
    groups: dict[tuple[str, ...], list[list[int]]] = defaultdict(list)
    for row in rows:
        groups[tuple(_NUMBER.split(row))].append(
            [int(number) for number in _NUMBER.findall(row)]
        )
    folded = []
    for text, numbers in groups.items():
        ranges = map(_ranges, zip(*numbers))
        row = "".join(
            a + b for a, b in itertools.zip_longest(text, ranges, fillvalue="")
        )
        folded.append(row + (f"  (x{len(numbers)})" if len(numbers) > 1 else ""))
    return folded


def _ranges(values: Iterable[int]) -> str:
    """Numbers in short: 3 as ``3``, and 0, 1, 2, 5 as ``{0-2,5}``."""
    runs: list[list[int]] = []
    for value in sorted(set(values)):
        if runs and value == runs[-1][1] + 1:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    text = ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)
    return text if len(runs) == 1 and runs[0][0] == runs[0][1] else f"{{{text}}}"
