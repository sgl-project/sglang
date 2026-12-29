# SPDX-License-Identifier: Apache-2.0
"""What one rank reads from a checkpoint and where it writes it.

Every source lists its load steps. The plan runs each of them on the file headers first,
and on the weights later. It does not know the kinds of sources.
"""

from __future__ import annotations

import concurrent.futures
import fnmatch
import itertools
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Set

import torch
from torch import nn

from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.model_loader.utils import maybe_executor_submit, should_async_load
from sglang.srt.model_loader.weight_layout.layout import LayoutTable, ModelLayout
from sglang.srt.model_loader.weight_layout.sources import (
    LoadStep,
    Mismatch,
    ModelParam,
    Source,
)

_INDEX = re.compile(r"(?<=[.\[])\d+(?=[.\]]|$)")
_MAX_LISTED = 20
_OTHER_STAGE = "belong to other pipeline stages"


class LoadPlan:
    """What one rank writes from each checkpoint tensor, fixed before any is read.

    ``checkpoint`` maps every tensor name to a meta tensor. The constructor reports all
    parameters without a source and all tensors without a destination in one error.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        layout: ModelLayout,
        checkpoint: Mapping[str, torch.Tensor],
    ):
        self._name, self._checkpoint = type(model).__name__, checkpoint
        self._steps: list[LoadStep] = []
        # Parameters that no tensor fills, with the reason.
        self._kept: dict[str, str] = {}
        # Checkpoint names and prefixes that this rank leaves unread, with the reason.
        self._unread: dict[str, str] = {}

        table = LayoutTable(layout, model)
        self._problems = [*table.problems]
        for params in _parameters(model):
            self._fill(params, table)
        self._leave_out_unbuilt(model, table)
        self._check_every_tensor(layout.ignore)
        if self._problems:
            listed = self._problems[:_MAX_LISTED]
            if len(self._problems) > len(listed):
                listed.append(f"and {len(self._problems) - len(listed)} more")
            raise ValueError(
                f"The weight layout of {self._name} does not fit this checkpoint. Unset "
                "SGLANG_ENABLE_DECLARATIVE_WEIGHT_LOADER to load without it.\n  "
                + "\n  ".join(listed)
            )
        self._readers: dict[str, list[LoadStep]] = defaultdict(list)
        for step in self._steps:
            for name in dict.fromkeys(step.inputs):
                self._readers[name].append(step)

    @property
    def reads(self) -> Set[str]:
        """The checkpoint tensors that this rank needs."""
        return self._readers.keys()

    def load(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Fill the model once. The plan does not change, so it can do so again.

        A tensor must stay valid after the iterator moves on.
        """
        futures: list[concurrent.futures.Future] = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            for step, tensors in self._ready(weights):
                maybe_executor_submit(
                    executor=executor,
                    futures=futures,
                    use_async=all(map(should_async_load, tensors.values())),
                    func=step.run,
                    func_args=(tensors,),
                )
            for future in concurrent.futures.as_completed(futures):
                future.result()

    def _ready(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[LoadStep, dict[str, torch.Tensor]]]:
        """Each step with its inputs, as soon as the last of them has arrived."""
        missing = set(self.reads)
        arrived: dict[LoadStep, dict[str, torch.Tensor]] = defaultdict(dict)
        for name, tensor in weights:
            if name not in self.reads:
                continue
            if name not in missing:
                raise RuntimeError(f"{name} arrived twice")
            missing.remove(name)
            for step in self._readers[name]:
                arrived[step][name] = tensor
                if len(arrived[step]) == len(set(step.inputs)):
                    yield step, arrived.pop(step)
        if missing:
            raise RuntimeError(
                f"{len(missing)} tensors were never read, such as {min(missing)}"
            )

    def __str__(self) -> str:
        def gib(names):
            return sum(self._checkpoint[name].nbytes for name in names) / 2**30

        skipped = "".join(
            f"; {count:,} {reason}" for reason, count in self._skipped.most_common()
        )
        return (
            f"{self._name} weight layout: this rank uses {len(self.reads):,} of "
            f"{len(self._checkpoint):,} tensors ({gib(self.reads):.1f} of "
            f"{gib(self._checkpoint):.1f} GiB){skipped}"
        )

    def describe(self) -> str:
        """Where every parameter of this rank comes from. Rows that differ only in their
        indices are shown as one, with the range of each index."""
        rows = [str(step) for step in self._steps]
        rows += [f"{path} <- {why}" for path, why in self._kept.items()]
        unmatched = [f"{key}: matches nothing in this build" for key in self._unmatched]
        return "\n".join(_fold(rows) + unmatched)

    def _fill(self, params: list[ModelParam], table: LayoutTable) -> None:
        """Plan the steps of one parameter. The checkpoint may have a tied one under any
        of its names."""
        sources = [(param, table.source_of(param.path)) for param in params]
        param, source = sources[0]
        if len(sources) > 1:
            param, source = min(sources, key=self._is_missing)
        for other in params:
            if other is not param:
                self._kept[other.path] = f"tied to {param.path}"
        try:
            steps = list(source.load_steps(param))
        except Mismatch as e:
            self._problems.append(f"{param.path}: {e}")
            self._leave_unread(source, "belong to a parameter that does not fit")
            return
        if not steps:
            self._kept[param.path] = str(source)
        for step in steps:
            if step.skip:
                self._unread.update(dict.fromkeys(step.inputs, step.skip))
                continue
            try:
                step.validate(self._checkpoint)
            except Mismatch as e:
                self._problems.append(f"{step.fills}: {e}")
            self._steps.append(step)

    def _is_missing(self, choice: tuple[ModelParam, Source]) -> int:
        """0 if the checkpoint has all that fills the parameter, 1 if nothing has to."""
        param, source = choice
        try:
            steps = list(source.load_steps(param))
        except Mismatch:
            return 2
        if not steps:
            return 1
        inputs = {name for step in steps for name in step.inputs}
        return 0 if self._checkpoint.keys() >= inputs else 2

    def _leave_out_unbuilt(self, model: nn.Module, table: LayoutTable) -> None:
        """Note why the tensors of modules that this rank did not build stay unread."""
        modules = dict(model.named_modules(remove_duplicate=False))
        params = dict(model.named_parameters(remove_duplicate=False))
        built = modules.keys() | params.keys()
        other_stages = {
            path for path, m in modules.items() if isinstance(m, PPMissingLayer)
        }
        for path in other_stages:
            self._leave_unread(table.source_of(path), _OTHER_STAGE)
        matched = set()
        for path, row in table.rows.items():
            if path not in built:
                if not other_stages.isdisjoint(_upward(path)):
                    reason = _OTHER_STAGE
                elif row.key.endswith("?"):
                    reason = f"are for {row.key[:-1]}, which is off"
                else:
                    continue
                self._leave_unread(row.source, reason)
            matched.add(row.key)
        self._unmatched = [key for key in table.keys if key not in matched]

    def _leave_unread(self, source: Source, reason: str) -> None:
        for name in source.names:
            self._unread.setdefault(name, reason)

    def _check_every_tensor(self, ignore: Iterable[str]) -> None:
        """Each tensor of the checkpoint is read, or there is a reason why not."""
        read = {name for step in self._steps for name in step.inputs}
        ignored = [(p, re.compile(fnmatch.translate(p))) for p in ignore]
        self._skipped: Counter[str] = Counter()
        for name in self._checkpoint:
            if name in read:
                continue
            above = (self._unread[p] for p in _upward(name) if p in self._unread)
            matches = (f"match {p}" for p, pattern in ignored if pattern.match(name))
            if reason := next(itertools.chain(above, matches), None):
                self._skipped[reason] += 1
            else:
                self._problems.append(f"checkpoint tensor {name}: nothing reads it")


def _parameters(model: nn.Module) -> Collection[list[ModelParam]]:
    """Every parameter, under each of its names. Only a tied one has several."""
    modules = dict(model.named_modules(remove_duplicate=False))
    params: dict[int, list[ModelParam]] = defaultdict(list)
    for path, tensor in model.named_parameters(remove_duplicate=False):
        module = modules[path.rpartition(".")[0]]
        params[id(tensor)].append(ModelParam(path, tensor, module))
    return params.values()


def _upward(path: str) -> Iterator[str]:
    """``a.b.c``, then ``a.b``, then ``a``."""
    while path:
        yield path
        path = path.rpartition(".")[0]


def _fold(rows: Iterable[str]) -> list[str]:
    """Rows that differ only in their indices as one, with the range of each index."""
    groups: dict[tuple[str, ...], list[list[int]]] = defaultdict(list)
    for row in rows:
        groups[tuple(_INDEX.split(row))].append([int(i) for i in _INDEX.findall(row)])
    folded = []
    for text, indices in groups.items():
        ranges = map(_ranges, zip(*indices))
        row = "".join(
            a + b for a, b in itertools.zip_longest(text, ranges, fillvalue="")
        )
        folded.append(row + (f"  (x{len(indices)})" if len(indices) > 1 else ""))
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
