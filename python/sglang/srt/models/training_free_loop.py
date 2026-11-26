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
"""Training-free looped transformer (arXiv:2605.23872), installed with hooks.

A contiguous window ``[start, end)`` of decoder layers is iterated ``k`` times
at inference. Iteration ``k=1`` is the model's own pass; iterations
``k=2..K`` re-run the same layers. The result is the anchored damped-Euler
update of the paper (Algorithm 3, Eq. 16)::

    x_1 = beta * g(x_0) + (1 - beta) * F^K(x_0),   F(x) = x + (g(x) - x) / K

where ``g`` is the whole window (``mode="block"``, Eq. 3) or each window layer
on its own (``mode="layer"``, Eq. 4: every layer is iterated and anchored
before the next one runs; the paper's default for MoE models).

No model file changes. After loading, PyTorch module hooks are registered on
the window's decoder layers: a forward pre-hook takes the window input from
the residual stream, and a forward hook takes the model's own output as
iteration k=1, runs k=2..K through the same layers, and hands the result to
the next layer as a written residual stream. The model's layer loop, module
tree and parameter names are untouched.

Decode: ``decode_mode="full"`` (the default, and the paper's setting for
generation) loops every decode step too; ``decode_mode="bypass"`` loops prefill
only (the paper's setting for loglikelihood evaluations).

KV cache (``cache_strategy``): every iteration attends to its own K/V, and the
cache ends up with one entry per window layer, as in the paper. Some attention
backends (fa3, flashinfer's paged path, every decode kernel) write this
forward's K/V into the cache and then read it back, so iterations k>=2 write
their K/V into this forward's slots, and after the update one more pass of the
window writes the entry the cache keeps (the paper's stash pass): from the
window input ``x_0`` for ``cache_strategy="first"`` (default; iteration k=1's
K/V), or from the window output for ``cache_strategy="last"``. It recomputes
rather than copies, so it needs no knowledge of the KV pool's layout (sliding-
window sub-pools, quantized scales). ``cache_strategy="last_iteration"``
(experimental) skips the rewrite, so every token's slot keeps the last
iteration's K/V and no extra pass runs.

Requirements on a model (checked at install time or on every forward):
decoder layers in one ``nn.ModuleList`` (``model.layers`` or
``model.model.layers``) built from ``layers.layer_boundary`` stages, which keep
the residual in ``forward_batch.residual_stream``; layers with
``hidden_states`` and ``forward_batch`` arguments, called one by one through
``__call__`` by the forward of the base model that holds them, which takes a
``forward_batch`` argument (its wrapper checks that every window ran); in
``mode="block"``, the same arguments for every window layer. Not supported:
DP attention, two-batch overlap, weight offload, mixed chunked prefill,
dynamic EPLB, torch.compile, speculative decoding and PD-disaggregated decode.
On a pipeline-parallel rank that holds none of the window, nothing is
installed; a window may end at the last layer of a rank.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch
from torch import nn

from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)

_LAYER_PATHS = ("model.layers", "layers", "language_model.model.layers")
_MODES = ("block", "layer")
_DECODE_MODES = ("bypass", "full")
_CACHE_STRATEGIES = ("first", "last", "last_iteration")
# Accepted for configs written for the earlier per-model implementation; the
# only value it supported is the one implemented here.
_LEGACY_KEYS = {"strategy": "block_anchored"}


@dataclass(frozen=True)
class LoopConfig:
    start: int
    end: int
    k: int = 2
    mode: str = "block"
    anchor_beta: float = 0.0
    decode_mode: str = "full"
    cache_strategy: str = "first"

    @classmethod
    def from_json(cls, raw: Optional[str]) -> Optional[LoopConfig]:
        """Parse ``--training-free-loop``; None when it is unset or ``{}``."""

        data = json.loads(raw) if raw else {}
        if not data:
            return None
        if not isinstance(data, dict):
            raise ValueError("--training-free-loop must be a JSON object")
        for key, value in _LEGACY_KEYS.items():
            if key in data and data.pop(key) != value:
                raise ValueError(f"--training-free-loop: only {key}={value!r}")
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"--training-free-loop: unknown keys {unknown}")
        missing = sorted({"start", "end"} - set(data))
        if missing:
            raise ValueError(f"--training-free-loop: missing keys {missing}")
        return cls(**data)

    def __post_init__(self):
        if not 0 <= self.start < self.end:
            raise ValueError(
                f"--training-free-loop: need 0 <= start < end, got "
                f"[{self.start}, {self.end})"
            )
        if self.k < 1:
            raise ValueError(f"--training-free-loop: k must be >= 1, got {self.k}")
        if self.mode not in _MODES:
            raise ValueError(f"--training-free-loop: mode must be one of {_MODES}")
        if not 0.0 <= self.anchor_beta <= 1.0:
            raise ValueError("--training-free-loop: anchor_beta must be in [0, 1]")
        if self.decode_mode not in _DECODE_MODES:
            raise ValueError(
                f"--training-free-loop: decode_mode must be one of {_DECODE_MODES}"
            )
        if self.cache_strategy not in _CACHE_STRATEGIES:
            raise ValueError(
                "--training-free-loop: cache_strategy must be one of "
                f"{_CACHE_STRATEGIES}"
            )

    def windows(self) -> List[range]:
        """The layer ids of each window the update is applied to, in order:
        one window for ``mode="block"``, one per layer for ``mode="layer"``."""

        if self.mode == "block":
            return [range(self.start, self.end)]
        return [range(i, i + 1) for i in range(self.start, self.end)]


def anchored_euler(
    x0: torch.Tensor,
    first: torch.Tensor,
    g: Callable[[torch.Tensor], torch.Tensor],
    k: int,
    anchor_beta: float,
) -> torch.Tensor:
    """``beta * g(x0) + (1 - beta) * F^k(x0)`` with ``first = g(x0)`` given.

    ``F(x) = x + (g(x) - x) / k`` is one damped Euler sub-step; ``g`` is
    called k-1 times (iterations 2..k).
    """

    x = torch.lerp(x0, first, 1.0 / k)
    for _ in range(k - 1):
        x = torch.lerp(x, g(x), 1.0 / k)
    return torch.lerp(x, first, anchor_beta)


def find_decoder_layers(model: nn.Module):
    """``(base_model, layers, path)`` for the model's decoder-layer list.

    ``base_model`` is the module holding ``layers`` (``GptOssModel`` under
    ``GptOssForCausalLM``); in a VLM, the language model's base model.
    """

    for path in _LAYER_PATHS:
        # "model.layers" -> ["model"], "layers"
        *base_model_path, attr = path.split(".")
        try:
            base_model = functools.reduce(getattr, base_model_path, model)
            layers = getattr(base_model, attr)
        except AttributeError:
            continue
        if isinstance(layers, nn.ModuleList):
            return base_model, layers, path
    raise NotImplementedError(
        "--training-free-loop: no decoder-layer ModuleList at "
        + " / ".join(_LAYER_PATHS)
    )


def _residual():
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

    return residual_batch


_UNSET = object()


def _same(a, b) -> bool:
    if a is b:
        return True
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return False
    try:
        return bool(a == b)
    except Exception:
        return False


@dataclass
class _Window:
    loop: _Loop
    layer_ids: range
    # The layer after the window is on the next pipeline-parallel rank.
    hands_off_to_pp: bool = False
    # Per forward pass.
    active: bool = False
    done: bool = False
    x0: Optional[torch.Tensor] = None
    bound: Optional[inspect.BoundArguments] = None

    def reset(self) -> None:
        self.active, self.done, self.x0, self.bound = False, False, None, None

    def pre_hook(self, module, args, kwargs):
        loop = self.loop
        if loop.extra_iteration:
            return None
        loop.check_in_forward()
        bound = loop.layer_signature.bind(*args, **kwargs)
        forward_batch = bound.arguments["forward_batch"]
        self.reset()
        self.active = loop.should_loop(forward_batch)
        if not self.active:
            return None
        loop.check_forward(forward_batch)
        self.x0 = _residual().snapshot(bound.arguments["hidden_states"], forward_batch)
        self.bound = bound
        return None

    def inner_pre_hook(self, module, args, kwargs):
        """Block mode: the extra iterations call every window layer with the
        window input's arguments, so the model must pass the same ones."""

        loop = self.loop
        if loop.extra_iteration or not self.active:
            return None
        got = loop.layer_signature.bind(*args, **kwargs).arguments
        want = self.bound.arguments
        for name in sorted((set(got) | set(want)) - {"hidden_states"}):
            if not _same(got.get(name, _UNSET), want.get(name, _UNSET)):
                layer_id = next(i for i in self.layer_ids if loop.layers[i] is module)
                raise NotImplementedError(
                    f"--training-free-loop: layer {layer_id} gets a different "
                    f'{name!r} than layer {self.layer_ids.start}; mode="block" '
                    "needs the same arguments across the window"
                )
        return None

    def post_hook(self, module, args, kwargs, output):
        loop = self.loop
        if loop.extra_iteration or not self.active:
            return None
        x0, bound = self.x0, self.bound
        self.active, self.x0, self.bound = False, None, None
        forward_batch = bound.arguments["forward_batch"]
        residual_batch = _residual()
        first = residual_batch.snapshot(output, forward_batch)
        x = anchored_euler(
            x0,
            first,
            lambda state: loop.run_extra(self.layer_ids, bound, state),
            loop.config.k,
            loop.config.anchor_beta,
        )
        # Iterations k>=2 left their K/V in this forward's slots; one more pass
        # writes the entry the cache keeps: iteration k=1's (from x0) or the
        # window output's. last_iteration keeps the last iteration's, with no
        # extra pass.
        strategy = loop.config.cache_strategy
        if strategy != "last_iteration":
            stash = x if strategy == "last" else x0
            loop.run_extra(self.layer_ids, bound, stash, output=False)
        self.done = True
        if self.hands_off_to_pp:
            # residual_batch.to_pp sends an output/residual pair, and the next
            # rank's from_pp expects one; a written stream has no pair. Hand
            # over x as the residual with a zero output, which the next rank's
            # add+norm turns back into x exactly.
            from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
            from sglang.srt.layers.layer_boundary.residual.stream import (
                ResidualStream,
            )

            hidden_states, forward_batch.residual_stream = ResidualStream.from_handoff(
                torch.zeros_like(x), x, PLAIN_ADD
            )
            return hidden_states
        # The next layer reads x as the complete residual stream.
        return residual_batch.set_written(x, forward_batch)


@dataclass
class _Loop:
    config: LoopConfig
    base_model: nn.Module
    base_model_signature: inspect.Signature
    layers: nn.ModuleList
    layer_signature: inspect.Signature
    windows: List[_Window] = field(default_factory=list)
    handles: list = field(default_factory=list)
    extra_iteration: bool = False
    # Per forward pass of the base model.
    in_forward: bool = False
    expected: bool = False

    def begin(self, args, kwargs) -> None:
        for window in self.windows:
            window.reset()
        bound = self.base_model_signature.bind(*args, **kwargs)
        self.in_forward = True
        self.expected = self.should_loop(bound.arguments["forward_batch"])

    def end(self, output) -> None:
        # Also runs when the forward raised (output is None); only the
        # per-forward references are dropped then.
        expected, self.expected, self.in_forward = self.expected, False, False
        skipped = [w.layer_ids for w in self.windows if not w.done]
        for window in self.windows:
            window.reset()
        if output is not None and expected and skipped:
            ranges = ", ".join(f"[{r.start}, {r.stop})" for r in skipped)
            raise RuntimeError(
                f"--training-free-loop: window {ranges} did not run through the "
                "decoder-layer hooks; the model must call each layer through "
                "__call__"
            )

    def check_in_forward(self) -> None:
        if not self.in_forward:
            raise NotImplementedError(
                "--training-free-loop: a window layer ran outside "
                f"{type(self.base_model).__name__}.forward, whose wrapper checks "
                "that every window ran"
            )

    def should_loop(self, forward_batch) -> bool:
        mode = forward_batch.forward_mode
        if mode in (ForwardMode.MIXED, ForwardMode.IDLE):
            return False
        if mode == ForwardMode.EXTEND:
            return True
        if mode == ForwardMode.DECODE:
            return self.config.decode_mode == "full"
        # Speculative verify / draft, PD-disaggregation and dLLM modes: not
        # validated, so fail instead of looping or skipping silently.
        raise NotImplementedError(
            f"--training-free-loop does not support forward mode {mode.name}"
        )

    def check_forward(self, forward_batch) -> None:
        if getattr(self.base_model, "layers_to_capture", None):
            raise NotImplementedError(
                "--training-free-loop is not supported together with aux "
                "hidden-state capture (EAGLE3 / DFlash speculative decoding)"
            )

    def run_extra(
        self,
        layer_ids: range,
        bound,
        x: torch.Tensor,
        *,
        output: bool = True,
    ) -> Optional[torch.Tensor]:
        """One more pass of the window ``layer_ids`` from the complete stream
        ``x``: ``g(x)``, or nothing with ``output=False`` (the KV rewrite)."""

        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )

        forward_batch = bound.arguments["forward_batch"]
        residual_batch = _residual()
        self.extra_iteration = True
        try:
            # The written residual is updated in place by the next add+norm
            # (fused_add_rmsnorm), and the caller still reads x.
            hidden_states = residual_batch.set_written(x.clone(), forward_batch)
            for layer_id in layer_ids:
                call = inspect.BoundArguments(
                    self.layer_signature, dict(bound.arguments)
                )
                call.arguments["hidden_states"] = hidden_states
                recorder = get_global_expert_distribution_recorder()
                with recorder.with_current_layer(layer_id):
                    hidden_states = self.layers[layer_id](*call.args, **call.kwargs)
            if not output:
                return None
            return residual_batch.snapshot(hidden_states, forward_batch)
        finally:
            self.extra_iteration = False


def _is_missing(layer: nn.Module) -> bool:
    # PPMissingLayer: a layer owned by another pipeline-parallel rank.
    return type(layer).__name__ == "PPMissingLayer"


def _has_stage_boundary(layer: nn.Module) -> bool:
    # The layer_boundary stages keep the residual in forward_batch.residual_stream
    # (the same test as layer_boundary.stage.check_stage_producers).
    from sglang.srt.layers.layer_boundary.stage import StageBoundary

    return any(isinstance(v, StageBoundary) for v in vars(layer).values())


def install_training_free_loop(model: nn.Module, raw_config) -> Optional[_Loop]:
    """Register the loop hooks on ``model``; no-op when the loop is off."""

    config = LoopConfig.from_json(raw_config)
    if config is None or config.k <= 1:
        return None
    _check_runtime_supported()
    base_model, layers, path = find_decoder_layers(model)
    if config.end > len(layers):
        raise ValueError(
            f"--training-free-loop: window [{config.start}, {config.end}) is past "
            f"the last of {len(layers)} layers"
        )
    window_layers = [layers[i] for i in range(config.start, config.end)]
    missing_layers = [_is_missing(layer) for layer in window_layers]
    if all(missing_layers):
        logger.info(
            "training-free loop: layers [%d, %d) are on another pipeline-parallel rank",
            config.start,
            config.end,
        )
        return None
    if any(missing_layers):
        raise ValueError(
            "--training-free-loop: the window must lie in one pipeline-parallel "
            f"rank, got [{config.start}, {config.end})"
        )
    layer_cls = type(window_layers[0])
    if len({type(layer) for layer in window_layers}) != 1:
        raise NotImplementedError(
            "--training-free-loop needs one decoder-layer class across the window"
        )
    if not all(_has_stage_boundary(layer) for layer in window_layers):
        raise NotImplementedError(
            f"--training-free-loop: {layer_cls.__name__} does not keep its residual "
            "in layer_boundary stages (forward_batch.residual_stream)"
        )
    layer_signature = inspect.signature(window_layers[0].forward)
    missing = {"hidden_states", "forward_batch"} - set(layer_signature.parameters)
    if missing:
        raise NotImplementedError(
            f"--training-free-loop: {layer_cls.__name__}.forward has "
            f"no {sorted(missing)} argument(s)"
        )
    base_model_signature = inspect.signature(base_model.forward)
    if "forward_batch" not in base_model_signature.parameters:
        raise NotImplementedError(
            f"--training-free-loop: {type(base_model).__name__}.forward has no "
            "'forward_batch' argument"
        )
    loop = _Loop(
        config=config,
        base_model=base_model,
        base_model_signature=base_model_signature,
        layers=layers,
        layer_signature=layer_signature,
    )
    # Wrap the base model's forward on the instance instead of hooking the
    # module: some runners call base_model.forward(...) directly (the breakable
    # prefill CUDA graph captures the layer model's forward), which skips
    # module hooks but not an instance attribute. __call__ reaches it too.
    base_forward = base_model.forward

    @functools.wraps(base_forward)
    def forward(*args, **kwargs):
        loop.begin(args, kwargs)
        output = None
        try:
            output = base_forward(*args, **kwargs)
        finally:
            loop.end(output)
        return output

    base_model.forward = forward
    for layer_ids in config.windows():
        window = _Window(
            loop=loop,
            layer_ids=layer_ids,
            hands_off_to_pp=layer_ids.stop < len(layers)
            and _is_missing(layers[layer_ids.stop]),
        )
        loop.windows.append(window)
        loop.handles += [
            layers[layer_ids.start].register_forward_pre_hook(
                window.pre_hook, with_kwargs=True
            ),
            layers[layer_ids.stop - 1].register_forward_hook(
                window.post_hook, with_kwargs=True
            ),
        ]
        if config.mode == "block":
            # The extra iterations reuse the window input's arguments for every
            # window layer; a layer-mode window is a single layer.
            loop.handles += [
                layers[i].register_forward_pre_hook(
                    window.inner_pre_hook, with_kwargs=True
                )
                for i in layer_ids[1:]
            ]
    logger.info(
        "training-free loop: layers [%d, %d) of %s.%s, mode=%s, k=%d, "
        "anchor_beta=%s, decode_mode=%s, cache_strategy=%s",
        config.start,
        config.end,
        type(model).__name__,
        path,
        config.mode,
        config.k,
        config.anchor_beta,
        config.decode_mode,
        config.cache_strategy,
    )
    return loop


def _check_runtime_supported() -> None:
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    if is_dp_attention_enabled():
        # Each DP rank picks its own forward mode, so the ranks would run
        # different numbers of MoE collectives and hang.
        raise NotImplementedError(
            "--training-free-loop is not supported with DP attention"
        )
    try:
        from sglang.srt.runtime_context import get_exec, get_schedule

        exec_config, schedule = get_exec(), get_schedule()
    except Exception:  # no published config (unit tests)
        return
    unsupported = []
    if exec_config.overlap.enable_two_batch_overlap:
        # TBO runs layers as split operations, never through layer __call__,
        # so the hooks would silently not fire.
        unsupported.append("--enable-two-batch-overlap")
    if exec_config.offload.cpu_offload_gb > 0:
        # Replaces the layer forward with a (*args, **kwargs) wrapper that calls
        # the layer again, so the hooks run nested.
        unsupported.append("--cpu-offload-gb")
    if exec_config.offload.offload_group_size > 0:
        # Offloads a layer's weights once its forward ends; re-running it fails.
        unsupported.append("--offload-group-size")
    chunk = schedule.chunked_prefill_size
    if schedule.enable_mixed_chunk and chunk is not None and chunk > 0:
        # A mixed batch holds prefill and decode tokens, which need different
        # KV-write and decode_mode handling within one forward.
        unsupported.append("--enable-mixed-chunk")
    if exec_config.moe.enable_eplb:
        # The rebalancer would place experts from counts that include the extra
        # iterations' routing.
        unsupported.append("--enable-eplb")
    if exec_config.graph.enable_torch_compile:
        # The decode graph would compile the hooks' Python (bound arguments,
        # per-forward state, the extra-iteration loop); not verified yet.
        unsupported.append("--enable-torch-compile")
    if unsupported:
        raise NotImplementedError(
            "--training-free-loop is not supported with " + ", ".join(unsupported)
        )


__all__ = [
    "LoopConfig",
    "anchored_euler",
    "find_decoder_layers",
    "install_training_free_loop",
]
