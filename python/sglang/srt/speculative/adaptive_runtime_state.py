from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

DP_CONSENSUS_ABSTAIN_SENTINEL = 1 << 20

if TYPE_CHECKING:
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.cpu_graph_runner import CPUGraphRunner
    from sglang.srt.model_executor.runner import DecodeCudaGraphRunner


@dataclass
class SpecRuntimeState:
    """A complete set of runtime resources bound to a specific speculative
    decoding configuration.

    The draft and verify resources are required by adaptive workers. Algorithms
    with a draft-extend stage can also populate its optional resources.
    Switching adaptive steps swaps the entire state atomically.
    """

    # -- Configuration (determines shapes for all stages) --
    speculative_num_steps: int
    speculative_num_draft_tokens: int

    # -- Draft stage: draft model multi-step autoregressive generation --
    draft_attn_backend: "AttentionBackend | None"
    cuda_graph_runner: "DecodeCudaGraphRunner | None"

    # -- Verify stage: target model one-pass tree verification --
    target_attn_backend: "AttentionBackend"
    target_graph_runner: "DecodeCudaGraphRunner | CPUGraphRunner | None"

    # -- Extend stage: draft model KV cache catch-up after verify --
    draft_extend_attn_backend: "AttentionBackend | None"
    cuda_graph_runner_for_draft_extend: "DecodeCudaGraphRunner | None"


class AdaptiveSpecWorker(Protocol):
    """Protocol that a worker must implement to use AdaptiveController."""

    speculative_num_steps: int

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ) -> SpecRuntimeState: ...

    def apply_runtime_state(self, state: SpecRuntimeState) -> None: ...


class AdaptiveSpecPolicy(Protocol):
    """Policy interface used by AdaptiveController to select runtime states."""

    @property
    def candidate_steps(self) -> list[int]: ...

    def set_cuda_graph_bs(self, cuda_graph_bs: list[int] | None) -> None: ...

    def get_steps_for_batch(self, batch_size: int) -> int: ...

    def on_verify_complete(
        self,
        num_correct_drafts_per_req: list[int],
        batch_size: int,
        executed_steps: int | None = None,
    ) -> int | None: ...

    def cuda_graph_bs_for_step(self, step: int) -> list[int] | None: ...


class AdaptiveController:
    """Facade that owns adaptive decision-making and runtime state switching.

    Works with any worker that implements AdaptiveSpecWorker protocol:
      - build_adaptive_runtime_state(steps, draft_tokens) → runtime state
      - apply_runtime_state(state) → apply it to the worker

    The worker only needs to:
      1. Call register() for the initial state, then init_states()
         once during startup.
      2. Call on_verify_complete(num_correct_drafts_per_req) after each decode verify.
    """

    def __init__(
        self,
        worker: AdaptiveSpecWorker,
        policy: AdaptiveSpecPolicy,
    ):
        self.worker = worker
        self.params: AdaptiveSpecPolicy = policy
        self._states: dict[int, SpecRuntimeState] = {}

    @property
    def candidate_steps(self) -> list[int]:
        return self.params.candidate_steps

    def register(self, state: SpecRuntimeState, steps: int | None = None) -> None:
        """Register a pre-built runtime state.

        *steps* defaults to state.speculative_num_steps when not given.
        """
        key = steps if steps is not None else state.speculative_num_steps
        self._states[key] = state

    def cuda_graph_runners(self) -> list:
        """The graph runners of every registered state, active or not."""
        return [
            runner
            for state in self._states.values()
            for runner in (
                state.cuda_graph_runner,
                state.target_graph_runner,
                state.cuda_graph_runner_for_draft_extend,
            )
        ]

    def init_states(self, cuda_graph_bs: list[int] | None = None) -> None:
        """Build and register runtime states for all candidate steps."""
        self.params.set_cuda_graph_bs(cuda_graph_bs)

        for steps in self.candidate_steps:
            if steps in self._states:
                continue

            pruned_bs = self.params.cuda_graph_bs_for_step(steps)
            state = self.worker.build_adaptive_runtime_state(
                speculative_num_steps=steps,
                speculative_num_draft_tokens=steps + 1,
                cuda_graph_bs=pruned_bs,
            )
            self._states[steps] = state

        # Start on the initial step.
        self._activate(self.worker.speculative_num_steps)

    def activate_step(self, speculative_num_steps: int) -> None:
        """Activate a specific step tier if it differs from the worker's active tier."""
        if speculative_num_steps != self.worker.speculative_num_steps:
            self._activate(speculative_num_steps)

    def sync_dp_step(
        self,
        batch_size: int,
        is_active_decode: bool,
        all_reduce_min: Callable[[int], int],
    ) -> int | None:
        """Synchronize adaptive speculative depth across attention-DP ranks.

        Active decode ranks vote their local slot's step; idle and prefill ranks
        abstain with ``DP_CONSENSUS_ABSTAIN_SENTINEL``. The minimum active vote
        is activated atomically on every rank. Returns the consensus step, or
        ``None`` when all ranks abstained.
        """
        local_vote = (
            self.params.get_steps_for_batch(batch_size)
            if is_active_decode
            else DP_CONSENSUS_ABSTAIN_SENTINEL
        )
        consensus_step = all_reduce_min(local_vote)
        if consensus_step < DP_CONSENSUS_ABSTAIN_SENTINEL:
            self.activate_step(consensus_step)
            return consensus_step
        return None

    def activate_step_by_batch(self, batch_size: int) -> None:
        target = self.params.get_steps_for_batch(batch_size)
        if target != self.worker.speculative_num_steps:
            self._activate(target)

    def on_verify_complete(
        self,
        num_correct_drafts_per_req: list[int],
        batch_size: int,
        defer_activate: bool = False,
        executed_steps: int | None = None,
    ) -> None:
        """Feed verify results; switch runtime state if the policy requests it.

        When *defer_activate* is ``True`` (used under attention DP), only the
        local slot EMA is updated; tier activation is deferred to the next
        synchronized cross-rank consensus step.
        """
        new_step = self.params.on_verify_complete(
            num_correct_drafts_per_req,
            batch_size,
            executed_steps=executed_steps,
        )
        if new_step is not None and not defer_activate:
            self._activate(new_step)

    def _activate(self, speculative_num_steps: int) -> None:
        state = self._states.get(speculative_num_steps)
        if state is None:
            raise ValueError(
                f"Missing adaptive runtime state for steps={speculative_num_steps}"
            )
        self.worker.apply_runtime_state(state)
