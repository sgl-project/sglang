"""Source adapters for the graph transaction. All objects here are rank-local."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import CodeType

from sglang.srt.live_update.cuda_graph.operator_replay import prepare_operator
from sglang.srt.live_update.cuda_graph.operator_source import (
    DispatchEdit,
    changed_operators,
    dispatch_edit,
    staged_dispatch,
)
from sglang.srt.live_update.cuda_graph.operators import Operator
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused


def prepare_source(path, old, new, contracts, entries):
    """Resolve a trusted provider's launcher pairs without a site or shape map.

    The provider vouches for locality, input domain and private compilation.
    It must not run an arbitrary function found by the source walker.
    """
    keys = changed_operators(path, old, new, contracts)
    entries = tuple(entries)
    prepared = {}
    for key in keys:
        op, candidate = contracts[key]
        if op.key != key:
            raise GraphUpdateRefused("operator source key mismatch")
        prepared[key] = prepare_operator(op, candidate, entries)
    return prepared


# Only this existing serving boundary is audited as a dense, stateless stage.
# Variant names, configs, launch grids and the number of shapes are not inputs.
MOE_PATH = "kernels/ops/moe/fused_moe_triton_kernels.py"
MOE_HOST = "moe_sum_reduce_triton"
MOE_KEY = f"{MOE_PATH}::{MOE_HOST}"


def serving_operators():
    module = sys.modules.get("sglang." + MOE_PATH[:-3].replace("/", "."))
    fn = getattr(module, MOE_HOST, None)
    return (Operator(MOE_KEY, fn, 1),) if fn is not None else ()


def serving_edit(path, old, new):
    """No match leaves the normal source planner and fallback policy intact."""
    if path != MOE_PATH or not old or not new:
        return None
    try:
        return dispatch_edit(old, new, MOE_HOST, 1)
    except (SyntaxError, ValueError, GraphUpdateRefused):
        return None


@dataclass
class Binding:
    code: CodeType
    kernels: dict

    @classmethod
    def current(cls, module, edit):
        return cls(
            getattr(module, edit.host).__code__,
            {k: vars(module)[k] for k in edit.kernels if k in vars(module)},
        )

    def install(self, module, edit):
        """Call only on a drained rank. Preserve all imported Python aliases."""
        fn = getattr(module, edit.host)
        if fn.__globals__ is not vars(module) or fn.__closure__:
            raise GraphUpdateRefused("operator no longer owned by its source module")
        if set(self.kernels) != set(edit.kernels) - set(edit.removed):
            raise GraphUpdateRefused("incomplete target kernel binding")
        fn.__code__ = self.code
        vars(module).update(self.kernels)
        for name in edit.removed:
            vars(module).pop(name, None)


@dataclass
class DispatchUpdate:
    edit: DispatchEdit
    previous: Binding
    target: Binding
    prepared: object

    @classmethod
    def prepare(cls, module, old, new, entries, *, kernel_paths=()):
        edit = serving_edit(MOE_PATH, old, new)
        if edit is None:
            raise GraphUpdateRefused("not a local dispatch edit")
        previous = Binding.current(module, edit)
        if set(previous.kernels) != set(edit.kernels) - set(edit.added):
            raise GraphUpdateRefused("unexpected live kernel binding")
        fn = getattr(module, edit.host)
        op = Operator(MOE_KEY, fn, edit.output)
        with staged_dispatch(module, new, edit) as candidate:
            # Keep the original file name so the service recorder continues
            # classifying the Python wrapper after the swap.
            candidate.__code__ = candidate.__code__.replace(
                co_filename=fn.__code__.co_filename
            )
            target = Binding(
                candidate.__code__,
                {
                    k: candidate.__globals__[k]
                    for k in edit.kernels
                    if k not in edit.removed
                },
            )
            prepared = prepare_operator(
                op, candidate, entries, kernel_paths=kernel_paths
            )
        return cls(edit, previous, target, prepared)

    def commit(self, module):
        if Binding.current(module, self.edit) != self.previous:
            raise GraphUpdateRefused("operator changed after verification")
        self.target.install(module, self.edit)
