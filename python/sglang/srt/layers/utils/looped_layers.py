# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Execute native decoder plans and training-free loop windows.

Native models call LoopedLayerList.run_loop explicitly. A LoopExecution
controls the core and a model callback supplies each visit's layer arguments.

When a training-free loop is configured, ``make_layers`` hands its plain ``nn.ModuleList``
to :func:`with_loop_windows`, which returns a :class:`LoopedLayerList` in its
place if a window lies on this rank. It holds the same physical layers, and
the model keeps driving them with its own loop::

    for i in range(self.start_layer, self.end_layer):
        hidden_states = self.layers[i](positions, hidden_states, forward_batch)

Indexing a window layer returns a :class:`LayerCallSite`. Calling it runs this
call's part of the window under a :class:`LoopExecution`:

- the rule declines the forward (bypassed decode, an idle batch): the physical
  layer runs as usual;
- otherwise, the window's first call site runs the whole window through the
  rule, and every later call site in the window returns its input unchanged.

Each decision depends only on the forward batch, so no state crosses calls.

Which models can drive a looped stack is a property of their forward, which
the list cannot see: an architecture must be listed in
``_LOOPABLE_ARCHITECTURES`` with the contract its decoder-layer calls meet.
"""

from __future__ import annotations

import inspect
import operator
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generic,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
    runtime_checkable,
)

import msgspec
import torch

from sglang.srt.configs.loop_plan import LayerVisit, LoopPlan, build_loop_plan

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Legacy LoopRule callbacks implicitly replay the only pass of a window.
RunPass = Callable[[torch.Tensor], torch.Tensor]


_State = TypeVar("_State")
RunLoopPass = Callable[[_State, int], _State]


class LoopExecution(Protocol[_State]):
    """Control one forward's repeated core. The stack owns the prelude and coda.

    Call run_pass(state, pass_idx) with a planned zero-based pass index.
    Keep intermediate state local to execute. The policy is shared by forwards.
    Custom schedules must respect the model's KV dependencies and captures.
    """

    def execute(
        self,
        *,
        plan: LoopPlan,
        state: _State,
        forward_batch: ForwardBatch,
        run_pass: RunLoopPass[_State],
    ) -> _State: ...


class SequentialLoopExecution(Generic[_State]):
    """Run every pass once, optionally transforming the state between passes."""

    def __init__(
        self, between_passes: Callable[[_State, ForwardBatch], _State] | None = None
    ):
        self.between_passes = between_passes

    def execute(
        self,
        *,
        plan: LoopPlan,
        state: _State,
        forward_batch: ForwardBatch,
        run_pass: RunLoopPass[_State],
    ) -> _State:
        for pass_idx in range(plan.num_passes):
            if pass_idx and self.between_passes is not None:
                state = self.between_passes(state, forward_batch)
            state = run_pass(state, pass_idx)
        return state


class LoopWindow(msgspec.Struct, frozen=True, kw_only=True):
    """Layers ``[start, end)`` that a rule runs as one unit, and whether the
    layer after them is on the next pipeline-parallel rank."""

    start: int
    end: int
    hands_off_to_pp: bool = False


class _WindowSource(Protocol):
    def windows(self) -> Sequence[Tuple[int, int]]:
        """The ``(start, end)`` global layer ids of every window, in order."""

    def should_loop(self, forward_batch: ForwardBatch) -> bool:
        """Whether this forward loops; False runs every layer once."""


@runtime_checkable
class WindowBuilder(_WindowSource, Protocol):
    """Choose a policy for each local window at stack construction."""

    def bind_window(self, window: LoopWindow) -> LoopExecution[torch.Tensor]: ...


class LoopRule(_WindowSource, Protocol):
    """Compatibility interface for existing custom run_window rules."""

    def run_window(
        self,
        *,
        window: LoopWindow,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        run_pass: RunPass,
    ) -> torch.Tensor:
        """The window's output, from its input ``hidden_states``."""


class LayerCallContract(msgspec.Struct, frozen=True, kw_only=True):
    """How an architecture's forward calls its decoder layers.

    The forward calls ``self.layers[i](...)`` once per layer, in order, and
    passes ``hidden_states`` and ``forward_batch`` by those names or in the
    positions the layer's signature gives them. Its layers return only the
    hidden states, and carry no state from one call to the next.

    A window's first call site runs every layer of the window with its own
    arguments. ``per_layer_args`` names the arguments the forward may give each
    layer differently (an auxiliary capture hook, for example); a looped
    forward accepts them only when they are None.
    """

    per_layer_args: Tuple[str, ...] = ()


# Architectures whose forward meets the contract, verified per model.
_LOOPABLE_ARCHITECTURES: Dict[str, LayerCallContract] = {
    "GptOssForCausalLM": LayerCallContract(per_layer_args=("capture_output",)),
    "LlamaForCausalLM": LayerCallContract(per_layer_args=("capture_output",)),
    "Qwen2ForCausalLM": LayerCallContract(per_layer_args=("capture_output",)),
    "Qwen3ForCausalLM": LayerCallContract(
        per_layer_args=("capture_output", "post_residual_addition")
    ),
    "Qwen3MoeForCausalLM": LayerCallContract(
        per_layer_args=("capture_output", "captured_last_layer_outputs")
    ),
}


def loopable_call_contract(architectures: Sequence[str]) -> LayerCallContract:
    """The call contract of the served architecture; raises when none is
    listed, since a looped stack its forward drives some other way would run
    unlooped without an error."""

    for architecture in architectures:
        contract = _LOOPABLE_ARCHITECTURES.get(architecture)
        if contract is not None:
            return contract
    raise NotImplementedError(
        f"looping decoder layers is not supported for {list(architectures)}; "
        f"supported: {sorted(_LOOPABLE_ARCHITECTURES)}"
    )


class StackLoop(msgspec.Struct, frozen=True, kw_only=True):
    """A loop to apply to a decoder stack as ``make_layers`` builds it."""

    rule: WindowBuilder | LoopRule
    contract: LayerCallContract


def plan_local_windows(
    rule_windows: Sequence[Tuple[int, int]],
    *,
    num_hidden_layers: int,
    start_layer: int,
    end_layer: int,
) -> Tuple[LoopWindow, ...]:
    """The windows of ``rule_windows`` inside this rank's layers
    ``[start_layer, end_layer)``; raises for a window past the last layer or
    across a pipeline-parallel rank boundary."""

    local = []
    for start, end in rule_windows:
        if end > num_hidden_layers:
            raise ValueError(
                f"loop window [{start}, {end}) is past the last of "
                f"{num_hidden_layers} layers"
            )
        if start < start_layer < end or start < end_layer < end:
            raise ValueError(
                f"loop window [{start}, {end}) crosses the pipeline-parallel rank "
                f"boundary of layers [{start_layer}, {end_layer})"
            )
        if start_layer <= start and end <= end_layer:
            local.append(
                LoopWindow(
                    start=start,
                    end=end,
                    hands_off_to_pp=end == end_layer < num_hidden_layers,
                )
            )
    return tuple(local)


def with_loop_windows(
    modules: torch.nn.ModuleList,
    loop: StackLoop,
    *,
    num_hidden_layers: int,
    start_layer: int,
    end_layer: int,
) -> torch.nn.ModuleList:
    """``modules`` as a :class:`LoopedLayerList` when ``loop`` has a window on
    this rank's layers ``[start_layer, end_layer)``; ``modules`` itself
    otherwise."""

    windows = plan_local_windows(
        loop.rule.windows(),
        num_hidden_layers=num_hidden_layers,
        start_layer=start_layer,
        end_layer=end_layer,
    )
    if not windows:
        return modules
    rule = loop.rule
    bind = (
        rule.bind_window
        if isinstance(rule, WindowBuilder)
        else partial(_LegacyWindowExecution, rule)
    )
    loops = []
    for window in windows:
        width = window.end - window.start
        # All replays of a window, including cache refreshes, reuse its slots.
        loops.append(
            BoundLoop(
                plan=build_loop_plan(width, 0, width, 1),
                execution=bind(window),
                offset=window.start,
                calls=_LayerCalls(
                    _window_signature(modules, window),
                    loop.rule.should_loop,
                    loop.contract,
                ),
            )
        )
    return LoopedLayerList(modules, loops)


def with_loop_plan(
    layers: Sequence[torch.nn.Module],
    plan: LoopPlan,
    execution: LoopExecution[_State] | None = None,
) -> LoopedLayerList[_State]:
    """Bind one explicit plan over the entire physical stack."""
    if execution is None:
        execution = SequentialLoopExecution()
    return LoopedLayerList(layers, (BoundLoop(plan=plan, execution=execution),))


class _CallSignature:
    """Where a layer's forward takes the arguments the list reads or swaps."""

    def __init__(self, signature: inspect.Signature):
        self.signature = signature
        names = list(signature.parameters)
        self.hidden_states_slot = names.index("hidden_states")

    def arguments(self, args: tuple, kwargs: dict) -> Dict[str, Any]:
        return self.signature.bind(*args, **kwargs).arguments

    def with_hidden_states(
        self, args: tuple, kwargs: dict, hidden_states: torch.Tensor
    ) -> Tuple[tuple, dict]:
        slot = self.hidden_states_slot
        if len(args) > slot:
            return (*args[:slot], hidden_states, *args[slot + 1 :]), kwargs
        return args, {**kwargs, "hidden_states": hidden_states}


def _window_signature(
    layers: Sequence[torch.nn.Module], window: LoopWindow
) -> _CallSignature:
    signatures = {
        inspect.signature(layers[index].forward)
        for index in range(window.start, window.end)
    }
    if len(signatures) != 1:
        raise NotImplementedError(
            f"loop window [{window.start}, {window.end}) mixes decoder-layer "
            f"forward signatures: {sorted(map(str, signatures))}"
        )
    return _CallSignature(signatures.pop())


class _LayerCalls(msgspec.Struct, frozen=True):
    """Adapt the original decoder call signature to the per-visit callback."""

    signature: _CallSignature
    should_loop: Callable[[ForwardBatch], bool]
    contract: LayerCallContract

    def invoke(
        self,
        stack: LoopedLayerList,
        loop: BoundLoop,
        index: int,
        args: tuple,
        kwargs: dict,
    ) -> torch.Tensor:
        arguments = self.signature.arguments(args, kwargs)
        forward_batch = arguments["forward_batch"]
        if not self.should_loop(forward_batch):
            return stack.physical(index)(*args, **kwargs)
        self._check_layer_independent(arguments)
        hidden_states = arguments["hidden_states"]
        if index != loop.offset:
            # The window ran whole at its first call site.
            return hidden_states

        def run_layer(layer, visit, state):
            call_args, call_kwargs = self.signature.with_hidden_states(
                args, kwargs, state
            )
            output = layer(*call_args, **call_kwargs)
            if isinstance(output, (tuple, list)):
                raise NotImplementedError(
                    f"layer {loop.offset + visit.layer_id} returned a {type(output).__name__}; "
                    "a looped layer must return only its hidden states"
                )
            return output

        return loop.run(
            stack, hidden_states, forward_batch=forward_batch, run_layer=run_layer
        )

    def _check_layer_independent(self, arguments: Dict[str, Any]) -> None:
        given = [
            name
            for name in self.contract.per_layer_args
            if arguments.get(name) is not None
        ]
        if given:
            raise NotImplementedError(
                f"a looped forward does not support the per-layer arguments {given} "
                "(auxiliary hidden-state capture, for example)"
            )


class BoundLoop(msgspec.Struct, Generic[_State], frozen=True):
    """A local plan and its policy, bound once to a physical layer range."""

    plan: LoopPlan
    execution: LoopExecution[_State]
    offset: int = 0
    calls: _LayerCalls | None = None

    @property
    def depth(self) -> int:
        return len(self.plan.prelude) + len(self.plan.passes[0]) + len(self.plan.coda)

    def run(
        self,
        stack: LoopedLayerList,
        state: _State,
        *,
        forward_batch: ForwardBatch,
        run_layer: Callable[[torch.nn.Module, LayerVisit, _State], _State],
    ) -> _State:
        """Run the prelude and coda once around the policy-controlled core."""
        plan = self.plan

        def run_visits(state, visits):
            for visit in visits:
                state = run_layer(
                    stack.physical(self.offset + visit.layer_id), visit, state
                )
            return state

        def run_pass(state, pass_idx):
            if type(pass_idx) is not int or not 0 <= pass_idx < plan.num_passes:
                raise ValueError(f"Invalid loop pass {pass_idx}")
            return run_visits(state, plan.passes[pass_idx])

        state = run_visits(state, plan.prelude)
        state = self.execution.execute(
            plan=plan, state=state, forward_batch=forward_batch, run_pass=run_pass
        )
        return run_visits(state, plan.coda)


class _LegacyWindowExecution(msgspec.Struct, frozen=True):
    """Adapt the window rule's repeated calls to the same physical pass."""

    rule: LoopRule
    window: LoopWindow

    def execute(self, *, plan, state, forward_batch, run_pass):
        return self.rule.run_window(
            window=self.window,
            hidden_states=state,
            forward_batch=forward_batch,
            run_pass=lambda hidden_states: run_pass(hidden_states, 0),
        )


class LoopedLayerList(torch.nn.ModuleList, Generic[_State]):
    """Physical decoder layers with explicit or call-site driven execution.

    Native models call run_loop. A training-free window's first LayerCallSite
    starts the same executor using the model's original layer arguments.
    Iteration, slicing and checkpoint keys always refer to physical layers.
    """

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        loops: Sequence[BoundLoop[_State]],
    ):
        super().__init__(layers)
        self._loops = tuple(loops)
        self._window_of = {}
        if not self._loops:
            raise ValueError("A looped stack requires a bound loop")
        for loop in self._loops:
            if isinstance(loop.execution, torch.nn.Module):
                raise TypeError("Loop execution must be a non-module policy")
            if loop.calls is None:
                if len(self._loops) != 1 or loop.offset or loop.depth != len(layers):
                    raise ValueError(
                        "An explicit loop plan must match the full stack depth"
                    )
                continue
            end = loop.offset + loop.depth
            if loop.offset < 0 or end > len(layers):
                raise ValueError("Loop range exceeds the physical stack")
            for index in range(loop.offset, end):
                if index in self._window_of:
                    raise ValueError(f"Overlapping loop ranges at layer {index}")
                self._window_of[index] = loop

    def physical(self, index: int) -> torch.nn.Module:
        return super().__getitem__(index)

    def run_loop(
        self,
        state: _State,
        *,
        forward_batch: ForwardBatch,
        run_layer: Callable[[torch.nn.Module, LayerVisit, _State], _State],
    ) -> _State:
        """Drive an explicit plan using the model's per-visit invocation."""
        if self._window_of:
            raise RuntimeError("Window loops run through layer indexing")
        return self._loops[0].run(
            self, state, forward_batch=forward_batch, run_layer=run_layer
        )

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return torch.nn.ModuleList(list(self._modules.values())[idx])
        if not self._window_of:
            return self.physical(idx)
        index = operator.index(idx)
        if index < 0:
            index += len(self)
        if index not in self._window_of:
            return self.physical(index)
        return LayerCallSite(stack=self, index=index)

    def extra_repr(self) -> str:
        ranges = []
        for loop in self._loops:
            start = loop.offset + len(loop.plan.prelude)
            ranges.append(f"[{start}, {start + len(loop.plan.passes[0])})")
        if self._window_of:
            return "loop windows: " + ", ".join(ranges)
        return f"loop core: {ranges[0]}, passes={self._loops[0].plan.num_passes}"


class LayerCallSite:
    """What indexing a :class:`LoopedLayerList` returns at a window layer.

    Calling it runs that call's part of the window. Every attribute read or
    write goes to the physical layer (``.mlp``, ``.self_attn``,
    ``.attn_boundary``); ``physical`` returns the layer itself. It is not an
    ``nn.Module``: a type check reads ``physical``.
    """

    __slots__ = ("_stack", "_index")

    def __init__(self, *, stack: LoopedLayerList, index: int):
        object.__setattr__(self, "_stack", stack)
        object.__setattr__(self, "_index", index)

    @property
    def physical(self) -> torch.nn.Module:
        return self._stack.physical(self._index)

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        loop = self._stack._window_of[self._index]
        return loop.calls.invoke(self._stack, loop, self._index, args, kwargs)

    def __getattr__(self, name: str):
        if name in LayerCallSite.__slots__:
            # Not yet set (a copy or unpickle in progress): no layer to ask.
            raise AttributeError(name)
        return getattr(self.physical, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.physical, name, value)

    def __repr__(self) -> str:
        return f"LayerCallSite({self._index}, {self.physical!r})"


__all__ = [
    "BoundLoop",
    "LayerCallContract",
    "LayerCallSite",
    "LoopExecution",
    "RunLoopPass",
    "SequentialLoopExecution",
    "LoopRule",
    "LoopWindow",
    "LoopedLayerList",
    "StackLoop",
    "WindowBuilder",
    "loopable_call_contract",
    "plan_local_windows",
    "with_loop_plan",
    "with_loop_windows",
]
