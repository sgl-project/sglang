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
"""Training-free looped transformer (arXiv:2605.23872).

A contiguous window ``[start, end)`` of decoder layers is iterated ``k`` times
at inference. Iteration ``k=1`` is the model's own pass; iterations
``k=2..K`` re-run the same layers. The result is the anchored damped-Euler
update of the paper (Algorithm 3, Eq. 16)::

    x_1 = beta * g(x_0) + (1 - beta) * F^K(x_0),   F(x) = x + (g(x) - x) / K

where ``g`` is the whole window (``mode="block"``, Eq. 3) or each window layer
on its own (``mode="layer"``, Eq. 4: every layer is iterated and anchored
before the next one runs; the paper's default for MoE models).

How it is wired:

- ``make_pp_layers`` reads ``--training-free-loop``
  (:meth:`LoopConfig.from_server_args`) and builds the plan
  (:func:`build_loop_plan`) next to the layers: which windows this pipeline
  rank runs, whether one ends at the rank's last layer, and whether the server
  configuration supports it.
- The model runs its layers through ``layer_runner.run_layer_stack``, which
  hands the plan this forward's layer range; :meth:`LoopPlan.run` runs the
  windows with the iteration state in local variables.
- Only the architectures in ``_SUPPORTED_ARCHITECTURES`` may loop; any other
  model fails at startup rather than ignoring the plan. A supported model runs
  its decoder stack through ``run_layer_stack``, and its layers can be re-run
  on the same input (attention layers that overwrite this forward's K/V slots,
  stateless MLP / MoE). Layers with recurrent or rolling convolution state, or
  that return more than the hidden states, cannot.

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

Window interface: a window starts from the complete residual stream (``R + P``
summed by ``snapshot``) and every iteration starts from a written stream
(``set_written``), so the rows a window reads and returns have one layout. A
window may not contain the stack's entry (layer 0) under LayerNorm sequence
parallelism, whose one-time entry scatter would change that layout and run
again on every iteration.

Not supported: DP attention, two-batch overlap, weight offload, mixed chunked
prefill, dynamic EPLB, torch.compile, speculative decoding and
PD-disaggregated decode. A window must lie in one pipeline-parallel rank; it
may end at the rank's last layer.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)

_MODES = ("block", "layer")
_DECODE_MODES = ("bypass", "full")
_CACHE_STRATEGIES = ("first", "last", "last_iteration")
# Accepted for configs written for the earlier per-model implementation; the
# only value it supported is the one implemented here.
_LEGACY_KEYS = {"strategy": "block_anchored"}
# Models whose decoder stack runs through ``layer_runner.run_layer_stack`` and
# whose layers can be re-run on the same input.
_SUPPORTED_ARCHITECTURES = ("GptOssForCausalLM",)

# Runs ``layer_ids`` in order from ``hidden_states`` and returns the last
# layer's output; the layer runner wraps every call in its recorder scope.
RunLayers = Callable[[range, torch.Tensor], torch.Tensor]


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

    @classmethod
    def from_server_args(cls) -> Optional[LoopConfig]:
        """The published ``--training-free-loop``; None when the loop is off
        (unset, ``{}`` or ``k <= 1``). Raises when the served model is not one
        of ``_SUPPORTED_ARCHITECTURES``."""

        from sglang.srt.runtime_context import get_model, process_model_config

        config = cls.from_json(get_model().training_free_loop)
        if config is None or config.k <= 1:
            return None
        architectures = process_model_config().hf_config.architectures or []
        if not set(architectures) & set(_SUPPORTED_ARCHITECTURES):
            raise NotImplementedError(
                f"--training-free-loop is not supported for {architectures}; "
                f"supported: {list(_SUPPORTED_ARCHITECTURES)}"
            )
        return config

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


def _residual():
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

    return residual_batch


@dataclass(frozen=True)
class LoopWindow:
    layer_ids: range
    # The layer after the window is on the next pipeline-parallel rank.
    hands_off_to_pp: bool = False


@dataclass(frozen=True)
class LoopPlan:
    """The windows one pipeline rank loops, in layer order."""

    config: LoopConfig
    windows: Tuple[LoopWindow, ...]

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

    def run(
        self,
        layer_ids: range,
        hidden_states: torch.Tensor,
        forward_batch,
        run_layers: RunLayers,
        *,
        capturing: bool = False,
    ) -> torch.Tensor:
        """Run this forward's ``layer_ids``, looping the plan's windows."""

        if not self.should_loop(forward_batch):
            return run_layers(layer_ids, hidden_states)
        if capturing:
            raise NotImplementedError(
                "--training-free-loop is not supported together with aux "
                "hidden-state capture (EAGLE3 / DFlash speculative decoding)"
            )
        next_id = layer_ids.start
        for window in self.windows:
            ids = window.layer_ids
            if not (layer_ids.start <= ids.start and ids.stop <= layer_ids.stop):
                raise RuntimeError(
                    f"--training-free-loop: window [{ids.start}, {ids.stop}) is "
                    f"outside this forward's layers [{layer_ids.start}, "
                    f"{layer_ids.stop})"
                )
            hidden_states = run_layers(range(next_id, ids.start), hidden_states)
            hidden_states = self._run_window(
                window, hidden_states, forward_batch, run_layers
            )
            next_id = ids.stop
        return run_layers(range(next_id, layer_ids.stop), hidden_states)

    def _run_window(
        self, window: LoopWindow, hidden_states, forward_batch, run_layers: RunLayers
    ) -> torch.Tensor:
        residual_batch = _residual()
        ids, config = window.layer_ids, self.config
        x0 = residual_batch.snapshot(hidden_states, forward_batch)
        # Iteration k=1 is the model's own pass on the stream as it arrives.
        first = residual_batch.snapshot(run_layers(ids, hidden_states), forward_batch)

        def pass_from(x: torch.Tensor) -> torch.Tensor:
            # The written residual is updated in place by the next add+norm
            # (fused_add_rmsnorm), and the caller still reads x.
            return run_layers(ids, residual_batch.set_written(x.clone(), forward_batch))

        x = anchored_euler(
            x0,
            first,
            lambda state: residual_batch.snapshot(pass_from(state), forward_batch),
            config.k,
            config.anchor_beta,
        )
        # Iterations k>=2 left their K/V in this forward's slots; one more pass
        # writes the entry the cache keeps: iteration k=1's (from x0) or the
        # window output's. last_iteration keeps the last iteration's, with no
        # extra pass.
        if config.cache_strategy != "last_iteration":
            pass_from(x if config.cache_strategy == "last" else x0)
        if window.hands_off_to_pp:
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


def build_loop_plan(
    config: LoopConfig, num_hidden_layers: int, start_layer: int, end_layer: int
) -> Optional[LoopPlan]:
    """The plan for the layers ``[start_layer, end_layer)`` this rank holds;
    None when the rank holds none of the windows."""

    if config.end > num_hidden_layers:
        raise ValueError(
            f"--training-free-loop: window [{config.start}, {config.end}) is past "
            f"the last of {num_hidden_layers} layers"
        )
    if config.start < start_layer < config.end or config.start < end_layer < config.end:
        raise ValueError(
            "--training-free-loop: the window must lie in one pipeline-parallel "
            f"rank, got [{config.start}, {config.end}) across a rank boundary at "
            f"{start_layer if config.start < start_layer else end_layer}"
        )
    if config.end <= start_layer or end_layer <= config.start:
        logger.info(
            "training-free loop: layers [%d, %d) are on another pipeline-parallel rank",
            config.start,
            config.end,
        )
        return None
    _check_runtime_supported(config)
    windows = tuple(
        LoopWindow(
            layer_ids=ids,
            hands_off_to_pp=ids.stop == end_layer and end_layer < num_hidden_layers,
        )
        for ids in config.windows()
    )
    logger.info(
        "training-free loop: layers [%d, %d), mode=%s, k=%d, anchor_beta=%s, "
        "decode_mode=%s, cache_strategy=%s",
        config.start,
        config.end,
        config.mode,
        config.k,
        config.anchor_beta,
        config.decode_mode,
        config.cache_strategy,
    )
    return LoopPlan(config=config, windows=windows)


def _check_runtime_supported(config: LoopConfig) -> None:
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    if is_dp_attention_enabled():
        # Each DP rank picks its own forward mode, so the ranks would run
        # different numbers of MoE collectives and hang.
        raise NotImplementedError(
            "--training-free-loop is not supported with DP attention"
        )
    try:
        from sglang.srt.runtime_context import (
            get_exec,
            get_parallel,
            get_schedule,
            get_spec,
        )

        exec_config, schedule = get_exec(), get_schedule()
        speculative = get_spec().speculative_algorithm
        layernorm_sp = get_parallel().enable_layernorm_sp
    except Exception:  # no published config (unit tests)
        return
    unsupported = []
    if speculative is not None:
        # A draft model, aux hidden-state capture and verify forwards are not
        # part of the loop; the server is either looped or speculative.
        unsupported.append("speculative decoding")
    if exec_config.overlap.enable_two_batch_overlap:
        # TBO runs layers as split operations, not through the layer runner.
        unsupported.append("--enable-two-batch-overlap")
    if exec_config.offload.cpu_offload_gb > 0:
        # Replaces the layer forward with a wrapper that runs it again.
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
        # The decode graph would compile the loop's Python; not verified yet.
        unsupported.append("--enable-torch-compile")
    if layernorm_sp and config.start == 0:
        # The stack's entry scatters the rows across TP ranks once per forward;
        # a window holding it would start from all rows, end on a shard, and
        # scatter again on every iteration.
        unsupported.append("--enable-layernorm-sp with a window starting at layer 0")
    if unsupported:
        raise NotImplementedError(
            "--training-free-loop is not supported with " + ", ".join(unsupported)
        )


__all__ = [
    "LoopConfig",
    "LoopPlan",
    "LoopWindow",
    "anchored_euler",
    "build_loop_plan",
]
