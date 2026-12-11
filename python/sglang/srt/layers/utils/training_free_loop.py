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
before the next one runs).

:class:`TrainingFreeLoop` is the rule; ``looped_layers.LoopedLayerList``, which
``make_pp_layers`` builds when ``--training-free-loop`` is set, runs it inside
the model's own layer loop.

KV cache (``cache_strategy``): every iteration attends to its own K/V, since
paged attention writes this forward's K/V and reads it back. Iterations k>=2
overwrite this forward's slots; after the update, one more pass of the window
writes the entry the cache keeps (the paper's stash pass): from the window
input ``x_0`` for ``"first"`` (iteration k=1's K/V), or from the window output
for ``"last"``. Recomputing instead of copying keeps the KV pool layout out of
this module. ``"last_iteration"`` (default) skips the pass, so the cache keeps
the last iteration's K/V.

Window interface: a window starts from the complete residual stream (``R + P``
summed by ``snapshot``) and every iteration starts from a written stream
(``set_written``), so the rows a window reads and returns have one layout.
"""

from __future__ import annotations

import logging
from typing import (
    TYPE_CHECKING,
    Annotated,
    Callable,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
)

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.utils.looped_layers import (
    LoopWindow,
    RunPass,
    StackLoop,
    loopable_call_contract,
    plan_local_windows,
)
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class LoopConfig(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """``--training-free-loop``: loop layers ``[start, end)`` ``k`` times."""

    start: Annotated[int, msgspec.Meta(ge=0)]
    end: Annotated[int, msgspec.Meta(ge=1)]
    k: Annotated[int, msgspec.Meta(ge=1)] = 2
    mode: Literal["block", "layer"] = "block"
    anchor_beta: Annotated[float, msgspec.Meta(ge=0.0, le=1.0)] = 0.0
    # "full" loops every decode step too (the paper's setting for generation);
    # "bypass" loops prefill only (its setting for loglikelihood evaluations).
    decode_mode: Literal["full", "bypass"] = "full"
    cache_strategy: Literal["first", "last", "last_iteration"] = "last_iteration"

    def __post_init__(self):
        if self.start >= self.end:
            raise ValueError(f"need start < end, got [{self.start}, {self.end})")


def parse_loop_config(raw: Optional[str]) -> Optional[LoopConfig]:
    """The loop ``--training-free-loop`` asks for; None when it is unset or
    asks for ``k=1``, which is the plain model."""

    if raw is None:
        return None
    try:
        config = msgspec.json.decode(raw, type=LoopConfig)
    except msgspec.ValidationError as error:
        raise ValueError(f"--training-free-loop: {error}") from error
    except msgspec.DecodeError as error:
        raise ValueError(f"--training-free-loop is not valid JSON: {error}") from error
    return config if config.k > 1 else None


def check_loop_placement(
    config: LoopConfig, *, num_hidden_layers: int, pp_size: int
) -> None:
    """Raise unless the window fits the model and lies in one
    pipeline-parallel rank on every rank."""

    from sglang.srt.distributed.utils import get_pp_indices

    windows = TrainingFreeLoop(config=config).windows()
    for pp_rank in range(pp_size):
        start_layer, end_layer = get_pp_indices(num_hidden_layers, pp_rank, pp_size)
        plan_local_windows(
            windows,
            num_hidden_layers=num_hidden_layers,
            start_layer=start_layer,
            end_layer=end_layer,
        )


def loop_layer_costs(config: LoopConfig, *, num_hidden_layers: int) -> List[int]:
    """Decoder-layer passes per looped forward, by layer: ``k`` iterations in
    the window, plus the stash pass of ``cache_strategy`` ``"first"`` or
    ``"last"``; 1 outside it. ``decode_mode="bypass"`` decode steps run the
    window once, so this is the prefill cost."""

    passes = config.k + (0 if config.cache_strategy == "last_iteration" else 1)
    return [
        passes if config.start <= idx < config.end else 1
        for idx in range(num_hidden_layers)
    ]


def loop_pp_layer_partition(
    config: LoopConfig, *, num_hidden_layers: int, pp_size: int
) -> Tuple[int, ...]:
    """The layers per pipeline stage closest to the even split that keep every
    loop window inside one stage; the even split itself when it already does."""

    return _loop_partition(
        config,
        costs=[1] * num_hidden_layers,
        num_hidden_layers=num_hidden_layers,
        pp_size=pp_size,
    )


def _compute_balanced_loop_pp_layer_partition(
    config: LoopConfig, *, num_hidden_layers: int, pp_size: int
) -> Tuple[int, ...]:
    """The split that balances looped compute. Not the default: it moves
    layers onto the other stages, and the stage with the most layers sets the
    KV pool, so it is slower once the KV cache is the limit."""

    return _loop_partition(
        config,
        costs=loop_layer_costs(config, num_hidden_layers=num_hidden_layers),
        num_hidden_layers=num_hidden_layers,
        pp_size=pp_size,
    )


def _loop_partition(
    config: LoopConfig, *, costs: List[int], num_hidden_layers: int, pp_size: int
) -> Tuple[int, ...]:
    from sglang.srt.distributed.utils import get_cost_balanced_pp_partition

    return get_cost_balanced_pp_partition(
        costs,
        pp_size,
        unsplittable=TrainingFreeLoop(config=config).windows(),
        # Two layers keep both attention kinds of an alternating hybrid-SWA
        # stack (GPT-OSS) on every stage, which unified memory requires.
        min_stage_layers=2 if num_hidden_layers >= 2 * pp_size else 1,
    )


def apply_loop_pp_layer_partition(
    config: Optional[LoopConfig], *, num_hidden_layers: int, pp_size: int
) -> None:
    """Set SGLANG_PP_LAYER_PARTITION to ``loop_pp_layer_partition`` when the
    user has not set it and that split differs from the even one. Every
    reader of the split (``get_pp_indices``, the weight cache) goes through
    the variable, and the processes the server spawns inherit it."""

    global _loop_set_partition
    from sglang.srt.distributed.utils import get_even_pp_partition

    current = envs.SGLANG_PP_LAYER_PARTITION.get()
    if current is not None and current != _loop_set_partition:
        return  # set by the user: it wins, and check_loop_placement validates it
    partition = None
    if config is not None and pp_size > 1 and config.end <= num_hidden_layers:
        partition = loop_pp_layer_partition(
            config, num_hidden_layers=num_hidden_layers, pp_size=pp_size
        )
        even = get_even_pp_partition(num_hidden_layers, pp_size)
        _log_loop_partition(
            config, partition=partition, num_hidden_layers=num_hidden_layers
        )
        if partition == even:
            partition = None
    if partition is not None:
        _loop_set_partition = ",".join(map(str, partition))
        envs.SGLANG_PP_LAYER_PARTITION.set(_loop_set_partition)
    elif current is not None:
        # Our split from an earlier engine in this process; it must not
        # read as a user setting for this one.
        envs.SGLANG_PP_LAYER_PARTITION.clear()
        _loop_set_partition = None


# The value apply_loop_pp_layer_partition last wrote, to tell it from a user's.
_loop_set_partition: Optional[str] = None


def unsupported_with(
    config: LoopConfig, *, enabled: Sequence[Tuple[str, bool]], layernorm_sp: bool
) -> List[str]:
    """The names of the enabled features the loop cannot run with."""

    names = [name for name, on in enabled if on]
    if layernorm_sp and config.start == 0:
        # The stack's entry scatters rows across TP ranks once per forward; a
        # window holding it would end on a shard and scatter again each pass.
        names.append("--enable-layernorm-sp with a window starting at layer 0")
    return names


def configured_stack_loop() -> Optional[StackLoop]:
    """The loop the server's ``--training-free-loop`` applies to the served
    model's decoder stack, or None."""

    from sglang.srt.runtime_context import get_model, process_model_config

    config = parse_loop_config(get_model().training_free_loop)
    if config is None:
        return None
    architectures = process_model_config().hf_config.architectures or []
    contract = loopable_call_contract(architectures)
    logger.info("training-free loop: %s", config)
    return StackLoop(rule=TrainingFreeLoop(config=config), contract=contract)


def anchored_euler(
    *,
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


class TrainingFreeLoop(msgspec.Struct, frozen=True, kw_only=True):
    """The loop rule for one ``LoopConfig``."""

    config: LoopConfig

    def windows(self) -> List[Tuple[int, int]]:
        """One window for ``mode="block"``, one per layer for ``mode="layer"``."""

        config = self.config
        if config.mode == "block":
            return [(config.start, config.end)]
        return [(i, i + 1) for i in range(config.start, config.end)]

    def should_loop(self, forward_batch: ForwardBatch) -> bool:
        mode = forward_batch.forward_mode
        if mode == ForwardMode.EXTEND:
            return True
        if mode == ForwardMode.DECODE:
            return self.config.decode_mode == "full"
        if mode == ForwardMode.IDLE:
            return False
        # Mixed, speculative, PD-disaggregation and dLLM forwards are rejected
        # at startup; fail instead of looping or skipping silently.
        raise NotImplementedError(
            f"--training-free-loop does not support forward mode {mode.name}"
        )

    def run_window(
        self,
        *,
        window: LoopWindow,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        run_pass: RunPass,
    ) -> torch.Tensor:
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        config = self.config
        x0 = residual_batch.snapshot(hidden_states, forward_batch)
        # Iteration k=1 is the model's own pass on the stream as it arrives.
        first = residual_batch.snapshot(run_pass(hidden_states), forward_batch)

        def pass_from(x: torch.Tensor) -> torch.Tensor:
            # The next add+norm updates the written residual in place, and the
            # caller still reads x.
            return run_pass(residual_batch.set_written(x.clone(), forward_batch))

        x = anchored_euler(
            x0=x0,
            first=first,
            g=lambda state: residual_batch.snapshot(pass_from(state), forward_batch),
            k=config.k,
            anchor_beta=config.anchor_beta,
        )
        if config.cache_strategy != "last_iteration":
            pass_from(x if config.cache_strategy == "last" else x0)
        if window.hands_off_to_pp:
            return _pp_handoff(x, forward_batch)
        # The next layer reads x as the complete residual stream.
        return residual_batch.set_written(x, forward_batch)


def _pp_handoff(x: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
    """x as the output/residual pair that ``residual_batch.to_pp`` sends and
    the next rank's ``from_pp`` expects: a written stream has no pair, so x
    goes as the residual with a zero output, which the next rank's add+norm
    turns back into x exactly."""

    from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
    from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

    hidden_states, forward_batch.residual_stream = ResidualStream.from_handoff(
        torch.zeros_like(x), x, PLAIN_ADD
    )
    return hidden_states


def _log_loop_partition(
    config: LoopConfig, *, partition: Tuple[int, ...], num_hidden_layers: int
) -> None:
    costs = loop_layer_costs(config, num_hidden_layers=num_hidden_layers)
    balanced = _compute_balanced_loop_pp_layer_partition(
        config, num_hidden_layers=num_hidden_layers, pp_size=len(partition)
    )
    logger.info(
        "training-free loop: PP layer partition %s (looped stage costs %s)",
        list(partition),
        _stage_costs(costs, partition),
    )
    if balanced != partition:
        logger.info(
            "training-free loop: SGLANG_PP_LAYER_PARTITION=%s balances looped "
            "compute (stage costs %s) but puts up to %d layers on one stage "
            "instead of %d, which shrinks the KV pool; it is faster only while "
            "the running batch fits that pool",
            ",".join(map(str, balanced)),
            _stage_costs(costs, balanced),
            max(balanced),
            max(partition),
        )


def _stage_costs(costs: Sequence[int], partition: Sequence[int]) -> List[int]:
    stage_costs, start = [], 0
    for size in partition:
        stage_costs.append(sum(costs[start : start + size]))
        start += size
    return stage_costs


__all__ = [
    "LoopConfig",
    "TrainingFreeLoop",
    "anchored_euler",
    "apply_loop_pp_layer_partition",
    "check_loop_placement",
    "configured_stack_loop",
    "loop_layer_costs",
    "loop_pp_layer_partition",
    "parse_loop_config",
    "unsupported_with",
]
