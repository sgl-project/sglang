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
controls the core and a model callback supplies each step's layer arguments.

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

from sglang.srt.configs.loop_plan import LayerStep, LoopPlan, build_loop_plan

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_State = TypeVar("_State")
RunPass = Callable[[_State, int], _State]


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
        run_pass: RunPass[_State],
    ) -> _State: ...


class SequentialExecution(Generic[_State]):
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
        run_pass: RunPass[_State],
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


class LoopWindowBuilder(Protocol):
    """Supply the call contract and bind a policy per local window."""

    @property
    def contract(self) -> LayerCallContract: ...

    def bind_window(self, window: LoopWindow) -> LoopExecution[torch.Tensor]: ...

    def windows(self) -> Sequence[Tuple[int, int]]:
        """The ``(start, end)`` global layer ids of every window, in order."""

    def should_loop(self, forward_batch: ForwardBatch) -> bool:
        """Whether this forward loops; False runs every layer once."""


class LayerCallContract(msgspec.Struct, frozen=True, kw_only=True):
    """How an architecture's forward calls its decoder layers.

    The forward calls ``self.layers[i](...)`` once per layer, in order, and
    passes ``hidden_states`` and ``forward_batch`` by those names or in the
    positions the layer's signature gives them. Its layers return only the
    hidden states unless carry_arg names a keyword whose next value is the
    second result. Each pass starts with the original carry.

    A window's first call site runs every layer of the window with its own
    arguments. ``per_layer_args`` names the arguments the forward may give each
    layer differently (an auxiliary capture hook, for example); a looped
    forward accepts them only when they are None.
    """

    per_layer_args: Tuple[str, ...] = ()
    written_pp: bool = False
    carry_arg: str | None = None
    cache_rows: Callable | None = None
    # Structured streams expose their rows and a constructor retaining the
    # non-interpolated state needed to read replacement rows.
    read_residual: Callable | None = None


# Architectures whose forward meets the contract, verified per model.
_LOOPABLE_ARCHITECTURES: Dict[str, LayerCallContract] = {
    "DeepseekV4ForCausalLM": LayerCallContract(),
    "InklingForConditionalGeneration": LayerCallContract(),
    "NemotronHForCausalLM": LayerCallContract(),
    "HYV4ForCausalLM": LayerCallContract(
        written_pp=True, carry_arg="prev_topk_indices"
    ),
    "BeamForCausalLM": LayerCallContract(
        per_layer_args=("capture_previous",), written_pp=True
    ),
    "ErgoForCausalLM": LayerCallContract(per_layer_args=("capture",)),
    "MuseGlimmerForCausalLM": LayerCallContract(),
    "MuseGlimmerForConditionalGeneration": LayerCallContract(),
    "MiMoV2ForCausalLM": LayerCallContract(
        per_layer_args=("captured_last_layer_outputs",)
    ),
    "MiMoV2FlashForCausalLM": LayerCallContract(
        per_layer_args=("captured_last_layer_outputs",)
    ),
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
    loop: LoopWindowBuilder,
    *,
    num_hidden_layers: int,
    start_layer: int,
    end_layer: int,
) -> torch.nn.ModuleList:
    """``modules`` as a :class:`LoopedLayerList` when ``loop`` has a window on
    this rank's layers ``[start_layer, end_layer)``; ``modules`` itself
    otherwise."""

    windows = plan_local_windows(
        loop.windows(),
        num_hidden_layers=num_hidden_layers,
        start_layer=start_layer,
        end_layer=end_layer,
    )
    if not windows:
        return modules
    loops = []
    for window in windows:
        width = window.end - window.start
        # All replays of a window, including cache refreshes, reuse its slots.
        loops.append(
            BoundLoop(
                plan=build_loop_plan(width, 0, width, 1),
                execution=loop.bind_window(window),
                offset=window.start,
                calls=_LayerCallAdapter(
                    _window_signature(modules, window),
                    loop.should_loop,
                    loop.contract,
                ),
            )
        )
    return LoopedLayerList(modules, loops)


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


def _save_rows(entries):
    """Snapshot active recurrent slots before their first write in this forward."""
    saved = []
    for indices, tensors in entries:
        # Graph padding has negative indices. Slot zero is the pool's sink.
        rows = indices.clamp_min(0).long()
        for cache in tensors:
            saved.append((cache, rows, cache.index_select(0, rows)))
    return saved


class _LayerCallAdapter(msgspec.Struct, frozen=True):
    """Adapt the original decoder call signature to the per-step callback."""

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
        carry_arg = self.contract.carry_arg
        carry = arguments[carry_arg] if carry_arg else None
        if index != loop.offset:
            # The window ran whole at its first call site.
            return (hidden_states, carry) if carry_arg else hidden_states

        saved = {}

        def run_layer(layer, step, state):
            nonlocal carry
            if self.contract.cache_rows is not None:
                if step.layer_id not in saved:
                    saved[step.layer_id] = _save_rows(
                        self.contract.cache_rows(layer, forward_batch)
                    )
                else:
                    for cache, rows, values in saved[step.layer_id]:
                        cache.index_copy_(0, rows, values)
            call_args, call_kwargs = self.signature.with_hidden_states(
                args, kwargs, state
            )
            if carry_arg:
                call_kwargs = {
                    **call_kwargs,
                    carry_arg: arguments[carry_arg] if step.layer_id == 0 else carry,
                }
                output, carry = layer(*call_args, **call_kwargs)
                return output
            output = layer(*call_args, **call_kwargs)
            if isinstance(output, (tuple, list)):
                raise NotImplementedError(
                    f"layer {loop.offset + step.layer_id} returned a {type(output).__name__}; "
                    "a looped layer must return only its hidden states"
                )
            return output

        result = loop.run(
            stack, hidden_states, forward_batch=forward_batch, run_layer=run_layer
        )
        return (result, carry) if carry_arg else result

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
    execution: LoopExecution[_State] = msgspec.field(
        default_factory=SequentialExecution
    )
    offset: int = 0
    calls: _LayerCallAdapter | None = None

    @property
    def physical_depth(self) -> int:
        return len(self.plan.prelude) + len(self.plan.passes[0]) + len(self.plan.coda)

    def run(
        self,
        stack: LoopedLayerList,
        state: _State,
        *,
        forward_batch: ForwardBatch,
        run_layer: Callable[[torch.nn.Module, LayerStep, _State], _State],
    ) -> _State:
        """Run the prelude and coda once around the policy-controlled core."""
        plan = self.plan

        def run_steps(state, steps):
            for step in steps:
                state = run_layer(
                    stack.physical(self.offset + step.layer_id), step, state
                )
            return state

        def run_pass(state, pass_idx):
            if type(pass_idx) is not int or not 0 <= pass_idx < plan.num_passes:
                raise ValueError(f"Invalid loop pass {pass_idx}")
            return run_steps(state, plan.passes[pass_idx])

        state = run_steps(state, plan.prelude)
        state = self.execution.execute(
            plan=plan, state=state, forward_batch=forward_batch, run_pass=run_pass
        )
        return run_steps(state, plan.coda)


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
                if (
                    len(self._loops) != 1
                    or loop.offset
                    or loop.physical_depth != len(layers)
                ):
                    raise ValueError(
                        "An explicit loop plan must match the full stack depth"
                    )
                continue
            end = loop.offset + loop.physical_depth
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
        run_layer: Callable[[torch.nn.Module, LayerStep, _State], _State],
    ) -> _State:
        """Drive an explicit plan using the model's per-step invocation."""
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
    "RunPass",
    "SequentialExecution",
    "LoopWindow",
    "LoopedLayerList",
    "LoopWindowBuilder",
    "loopable_call_contract",
    "plan_local_windows",
    "with_loop_windows",
]
