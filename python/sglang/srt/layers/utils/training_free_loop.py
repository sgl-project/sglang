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
completed by ``materialize``) and every iteration starts from a written stream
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

from sglang.srt.configs.loop_plan import LoopPlan
from sglang.srt.layers.utils.looped_layers import (
    LayerCallContract,
    LoopWindow,
    RunPass,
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

    def windows(self) -> List[Tuple[int, int]]:
        """One window for ``mode="block"``, one per layer for ``mode="layer"``."""

        if self.mode == "block":
            return [(self.start, self.end)]
        return [(i, i + 1) for i in range(self.start, self.end)]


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


def loop_has_recurrent_state(raw: str, hf_config) -> bool:
    """Whether a replay reads state indexed by the current request rows."""
    config = parse_loop_config(raw)
    if config is None:
        return False
    architectures = hf_config.architectures or ()
    if "NemotronHForCausalLM" in architectures:
        from sglang.srt.configs.nemotron_h import MAMBA

        return MAMBA in hf_config.hybrid_override_pattern[config.start : config.end]
    if "InklingForConditionalGeneration" in architectures:
        return hf_config.text_config.use_sconv
    return False


def check_loop_placement(
    config: LoopConfig, *, num_hidden_layers: int, pp_size: int
) -> None:
    """Raise unless the window fits the model and lies in one
    pipeline-parallel rank on every rank."""

    from sglang.srt.distributed.utils import get_pp_indices

    windows = config.windows()
    for pp_rank in range(pp_size):
        start_layer, end_layer = get_pp_indices(num_hidden_layers, pp_rank, pp_size)
        plan_local_windows(
            windows,
            num_hidden_layers=num_hidden_layers,
            start_layer=start_layer,
            end_layer=end_layer,
        )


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


def configured_stack_loop(
    *, cache_rows=None, read_residual=None
) -> Optional[TrainingFreeLoop]:
    """The loop the server's ``--training-free-loop`` applies to the served
    model's decoder stack, or None."""

    from sglang.srt.runtime_context import get_model, process_model_config

    config = parse_loop_config(get_model().training_free_loop)
    if config is None:
        return None
    architectures = process_model_config().hf_config.architectures or []
    contract = loopable_call_contract(architectures)
    contract = msgspec.structs.replace(
        contract, cache_rows=cache_rows, read_residual=read_residual
    )
    logger.info("training-free loop: %s", config)
    return TrainingFreeLoop(config=config, contract=contract)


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
    """Bind an Euler execution to each local window of the configured stack."""

    config: LoopConfig
    contract: LayerCallContract
    hands_off_to_pp: bool = False

    def bind_window(self, window: LoopWindow) -> TrainingFreeLoop:
        return msgspec.structs.replace(self, hands_off_to_pp=window.hands_off_to_pp)

    def windows(self) -> List[Tuple[int, int]]:
        return self.config.windows()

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

    def execute(
        self,
        *,
        plan: LoopPlan,
        state: torch.Tensor,
        forward_batch: ForwardBatch,
        run_pass: RunPass[torch.Tensor],
    ) -> torch.Tensor:
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        config = self.config

        read = self.contract.read_residual
        restore_entry = restore_exit = None
        if read is not None:
            rows, restore_entry = read(state, forward_batch)
            state = residual_batch.stream_of(forward_batch).residual
            x0 = rows.clone()
        else:
            stream = residual_batch.stream_of(forward_batch)
            if stream.pending is not None:
                if stream.pending.update.is_plain_add:
                    state = residual_batch.complete_output(state, forward_batch)
                else:
                    state = residual_batch.materialize(state, forward_batch)
            x0 = residual_batch.snapshot(state, forward_batch)

        def evaluate(hidden):
            nonlocal restore_exit
            value = run_pass(hidden, 0)
            if read is None:
                return residual_batch.materialize(value, forward_batch)
            # Keep the outgoing mix of the same pass that writes the cache.
            rows, restore_exit = read(value, forward_batch)
            return rows

        # Iteration k=1 is the model's own pass on the stream as it arrives.
        first = evaluate(state).clone()

        def pass_from(x: torch.Tensor) -> torch.Tensor:
            # The next add+norm updates the written residual in place, and the
            # caller still reads x.
            state = x.clone()
            if restore_entry is not None:
                state = restore_entry(state)
            return evaluate(residual_batch.set_written(state, forward_batch))

        x = anchored_euler(
            x0=x0,
            first=first,
            g=pass_from,
            k=config.k,
            anchor_beta=config.anchor_beta,
        )
        if config.cache_strategy != "last_iteration":
            pass_from(x if config.cache_strategy == "last" else x0)
        if restore_exit is not None:
            x = restore_exit(x)
        if self.hands_off_to_pp and not self.contract.written_pp:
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


__all__ = [
    "LoopConfig",
    "TrainingFreeLoop",
    "anchored_euler",
    "check_loop_placement",
    "configured_stack_loop",
    "parse_loop_config",
    "unsupported_with",
]
