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

Native models call PlannedLayerList.run_loop explicitly. A LoopExecution
controls the core and a model callback supplies each visit's layer arguments.
Training-free windows intercept the existing forward as follows.


When a loop is configured, ``make_layers`` hands its plain ``nn.ModuleList``
to :func:`with_loop_windows`, which returns a :class:`LoopedLayerList` in its
place if a window lies on this rank. It holds the same physical layers, and
the model keeps driving them with its own loop::

    for i in range(self.start_layer, self.end_layer):
        hidden_states = self.layers[i](positions, hidden_states, forward_batch)

Indexing a window layer returns a :class:`LayerCallSite`. Calling it runs this
call's part of the window under a :class:`LoopRule`:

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
)

import msgspec
import torch

from sglang.srt.configs.loop_plan import LayerVisit, LoopPlan

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Runs the window's layers once, in order, from ``hidden_states`` (under the
# residual stream as it stands) and returns the last layer's output.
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


class _PhysicalLayerList(torch.nn.ModuleList):
    """Both execution paths keep checkpoint indices and expose plain slices."""

    def physical(self, index: int) -> torch.nn.Module:
        return super().__getitem__(index)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return torch.nn.ModuleList(list(self._modules.values())[index])
        return self.physical(index)


class PlannedLayerList(_PhysicalLayerList, Generic[_State]):
    """Physical decoder layers with an explicit, per-forward loop entry point."""

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        plan: LoopPlan,
        execution: LoopExecution[_State] | None = None,
    ):
        if len(layers) != len(plan.prelude) + len(plan.passes[0]) + len(plan.coda):
            raise ValueError("Loop plan depth must match the physical decoder stack")
        if isinstance(execution, torch.nn.Module):
            raise TypeError(
                "Loop execution must be a policy, not a registered decoder module"
            )
        super().__init__(layers)
        self.loop_plan = plan
        self.execution = SequentialLoopExecution() if execution is None else execution

    def run_loop(
        self,
        state: _State,
        *,
        forward_batch: ForwardBatch,
        run_layer: Callable[[torch.nn.Module, LayerVisit, _State], _State],
    ) -> _State:
        """Run the prelude and coda once around the policy-controlled core."""
        plan = self.loop_plan

        def run_visits(state, visits):
            for visit in visits:
                state = run_layer(self.physical(visit.layer_id), visit, state)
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


class LoopWindow(msgspec.Struct, frozen=True, kw_only=True):
    """Layers ``[start, end)`` that a rule runs as one unit, and whether the
    layer after them is on the next pipeline-parallel rank."""

    start: int
    end: int
    hands_off_to_pp: bool = False


class LoopRule(Protocol):
    """What a loop does with a window; the list decides when it runs."""

    def windows(self) -> Sequence[Tuple[int, int]]:
        """The ``(start, end)`` global layer ids of every window, in order."""

    def should_loop(self, forward_batch: ForwardBatch) -> bool:
        """Whether this forward loops; False runs every layer once."""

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

    rule: LoopRule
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
    return LoopedLayerList(
        list(modules), windows=windows, rule=loop.rule, contract=loop.contract
    )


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


class LoopedLayerList(_PhysicalLayerList):
    """A decoder stack's physical layers, with loop windows on some of them.

    Storage, module and parameter names, ``len``, iteration, ``named_modules``,
    ``state_dict`` and the mutation methods are the plain ``nn.ModuleList``'s:
    all see the physical layers. Slicing returns a plain ``nn.ModuleList`` of
    the physical layers, which runs no window. Integer indexing returns the
    physical layer, except at a window's layers, where it returns a
    :class:`LayerCallSite`.
    """

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        *,
        windows: Tuple[LoopWindow, ...],
        rule: LoopRule,
        contract: LayerCallContract,
    ):
        super().__init__(layers)
        self._loop_rule = rule
        self._loop_contract = contract
        self._loop_windows = windows
        self._window_of = {
            index: window
            for window in windows
            for index in range(window.start, window.end)
        }
        self._call_signatures = {
            window.start: self._window_signature(window) for window in windows
        }

    def _window_signature(self, window: LoopWindow) -> _CallSignature:
        signatures = {
            inspect.signature(self.physical(index).forward)
            for index in range(window.start, window.end)
        }
        if len(signatures) != 1:
            raise NotImplementedError(
                f"loop window [{window.start}, {window.end}) mixes decoder-layer "
                f"forward signatures: {sorted(map(str, signatures))}"
            )
        return _CallSignature(signatures.pop())

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return super().__getitem__(idx)
        index = operator.index(idx)
        if index < 0:
            index += len(self)
        if index not in self._window_of:
            return self.physical(index)
        return LayerCallSite(stack=self, index=index)

    def extra_repr(self) -> str:
        return "loop windows: " + ", ".join(
            f"[{w.start}, {w.end})" for w in self._loop_windows
        )

    def _call_site(self, index: int, args: tuple, kwargs: dict) -> torch.Tensor:
        window = self._window_of[index]
        signature = self._call_signatures[window.start]
        arguments = signature.arguments(args, kwargs)
        forward_batch = arguments["forward_batch"]
        if not self._loop_rule.should_loop(forward_batch):
            return self.physical(index)(*args, **kwargs)
        self._check_layer_independent(arguments)
        hidden_states = arguments["hidden_states"]
        if index != window.start:
            # The window ran whole at its first call site.
            return hidden_states
        return self._loop_rule.run_window(
            window=window,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            run_pass=self._pass_runner(window, signature, args, kwargs),
        )

    def _check_layer_independent(self, arguments: Dict[str, Any]) -> None:
        given = [
            name
            for name in self._loop_contract.per_layer_args
            if arguments.get(name) is not None
        ]
        if given:
            raise NotImplementedError(
                f"a looped forward does not support the per-layer arguments {given} "
                "(auxiliary hidden-state capture, for example)"
            )

    def _pass_runner(
        self, window: LoopWindow, signature: _CallSignature, args: tuple, kwargs: dict
    ) -> RunPass:
        def run_pass(hidden_states: torch.Tensor) -> torch.Tensor:
            for index in range(window.start, window.end):
                call_args, call_kwargs = signature.with_hidden_states(
                    args, kwargs, hidden_states
                )
                hidden_states = self.physical(index)(*call_args, **call_kwargs)
                # The output may be an owed handle the residual stream
                # completes; a tuple means the layer returns more than that.
                if isinstance(hidden_states, (tuple, list)):
                    raise NotImplementedError(
                        f"layer {index} returned a {type(hidden_states).__name__}; "
                        "a looped layer must return only its hidden states"
                    )
            return hidden_states

        return run_pass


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
        return self._stack._call_site(self._index, args, kwargs)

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
    "LayerCallContract",
    "LayerCallSite",
    "PlannedLayerList",
    "LoopExecution",
    "RunLoopPass",
    "SequentialLoopExecution",
    "LoopRule",
    "LoopWindow",
    "LoopedLayerList",
    "StackLoop",
    "loopable_call_contract",
    "plan_local_windows",
    "with_loop_windows",
]
