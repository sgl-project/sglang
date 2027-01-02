# SPDX-License-Identifier: Apache-2.0
"""What one rank reads from a checkpoint and where it writes it.

The plan asks the layout for the source of every parameter, and each source for its load
steps. It runs the steps on the file headers first, and on the weights later. It does not
know the kinds of sources.
"""

from __future__ import annotations

import concurrent.futures
import fnmatch
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Set

import torch
from torch import nn

from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.model_loader.utils import maybe_executor_submit, should_async_load
from sglang.srt.model_loader.weight_layout.layout import ModelLayout
from sglang.srt.model_loader.weight_layout.paths import fold, upward
from sglang.srt.model_loader.weight_layout.sources import Source
from sglang.srt.model_loader.weight_layout.steps import LoadStep, Mismatch, ModelParam
from sglang.srt.model_loader.weight_layout.table import LayoutTable

_MAX_LISTED = 20
# Steps that a worker has or that wait for one, each with the tensors it read. Tensors that
# wait for the rest of their step do not count.
_MAX_UNFINISHED = 64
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

        modules = dict(model.named_modules(remove_duplicate=False))
        params = dict(model.named_parameters(remove_duplicate=False))
        table = LayoutTable(layout, [*modules, *params])
        self._problems = [*table.problems]
        for names in _parameters(modules, params):
            self._plan_parameter(names, table)
        self._leave_out_unbuilt(modules, params, table)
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

    def _plan_parameter(self, names: list[ModelParam], table: LayoutTable) -> None:
        """Plan the steps of one parameter. A tied one has several names, and the
        checkpoint may have it under any of them."""
        sources = [(param, table.source_of(param.path)) for param in names]
        param, source = sources[0]
        if len(sources) > 1:
            param, source = min(sources, key=self._preference)
        for other in names:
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

    def _preference(self, choice: tuple[ModelParam, Source]) -> int:
        """Which name of a tied parameter to load by. The lowest wins: 0 if the
        checkpoint has all that fills it, 1 if nothing has to, and 2 if a part is missing
        or the source does not fit."""
        param, source = choice
        try:
            steps = list(source.load_steps(param))
        except Mismatch:
            return 2
        if not steps:
            return 1
        inputs = {name for step in steps for name in step.inputs}
        return 0 if self._checkpoint.keys() >= inputs else 2

    def _leave_out_unbuilt(
        self,
        modules: Mapping[str, nn.Module],
        params: Mapping[str, nn.Parameter],
        table: LayoutTable,
    ) -> None:
        """Note why the tensors of modules that this rank did not build stay unread."""
        built = modules.keys() | params.keys()
        other_stages = {
            path for path, m in modules.items() if isinstance(m, PPMissingLayer)
        }
        for path in other_stages:
            self._leave_unread(table.source_of(path), _OTHER_STAGE)
        matched = set()
        for path, (key, source) in table.rows.items():
            if path not in built:
                if not other_stages.isdisjoint(upward(path)):
                    reason = _OTHER_STAGE
                elif key.endswith("?"):
                    reason = f"are for {key[:-1]}, which is off"
                else:
                    continue
                self._leave_unread(source, reason)
            matched.add(key)
        self._unmatched = [key for key in table.keys if key not in matched]

    def _leave_unread(self, source: Source, reason: str) -> None:
        for name in source.names:
            self._unread.setdefault(name, reason)

    def _check_every_tensor(self, ignore: Iterable[str]) -> None:
        """Each tensor of the checkpoint is read, or there is a reason why not."""
        read = {name for step in self._steps for name in step.inputs}
        patterns = {p: re.compile(fnmatch.translate(p)) for p in ignore}
        self._skipped: Counter[str] = Counter()
        for name in self._checkpoint:
            if name in read:
                continue
            # A reason for the tensor or for a module above it, then a pattern.
            reasons = [self._unread[p] for p in upward(name) if p in self._unread]
            reasons += [f"match {p}" for p in patterns if patterns[p].match(name)]
            if reasons:
                self._skipped[reasons[0]] += 1
            else:
                self._problems.append(f"checkpoint tensor {name}: nothing reads it")

    @property
    def reads(self) -> Set[str]:
        """The checkpoint tensors that this rank needs."""
        return self._readers.keys()

    def load(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Fill the model once. The plan does not change, so it can do so again.

        A tensor must stay valid after the iterator moves on.
        """
        futures: list[concurrent.futures.Future] = []
        # A step keeps its tensors until it has run, so the reader must not run ahead.
        room = threading.BoundedSemaphore(_MAX_UNFINISHED)
        failed = threading.Event()

        def finish(future: concurrent.futures.Future) -> None:
            if future.exception() is not None:
                failed.set()
            room.release()

        with concurrent.futures.ThreadPoolExecutor() as executor:
            for step, tensors in self._ready(weights):
                if failed.is_set():
                    # Its error comes out below. The rest would be read for nothing.
                    break
                use_async = not step.serial and all(
                    map(should_async_load, tensors.values())
                )
                if use_async:
                    room.acquire()
                    if failed.is_set():
                        room.release()
                        break
                maybe_executor_submit(
                    executor=executor,
                    futures=futures,
                    use_async=use_async,
                    func=step.run,
                    func_args=(tensors,),
                )
                if use_async:
                    futures[-1].add_done_callback(finish)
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
            expected = self._checkpoint[name]
            if tensor.shape != expected.shape or tensor.dtype != expected.dtype:
                raise RuntimeError(
                    f"{name}: expected {tuple(expected.shape)} {expected.dtype}, "
                    f"got {tuple(tensor.shape)} {tensor.dtype}"
                )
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
        numbers are shown as one, with the range of each number."""
        rows = [str(step) for step in self._steps]
        rows += [f"{path} <- {why}" for path, why in self._kept.items()]
        unmatched = [f"{key}: matches nothing in this build" for key in self._unmatched]
        return "\n".join(fold(rows) + unmatched)


def _parameters(
    modules: Mapping[str, nn.Module], params: Mapping[str, nn.Parameter]
) -> Collection[list[ModelParam]]:
    """Every parameter, under each of its names. Only a tied one has several."""
    names: dict[int, list[ModelParam]] = defaultdict(list)
    for path, tensor in params.items():
        module = modules[path.rpartition(".")[0]]
        names[id(tensor)].append(ModelParam(path, tensor, module))
    return names.values()
