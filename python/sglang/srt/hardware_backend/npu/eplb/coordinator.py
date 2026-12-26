"""Single-flight EPLB protocol, independent of device and transport APIs.

Only the forward thread owns transitions and installs layouts. Workers publish
results through Futures; an error is voted on by all ranks before any install.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from enum import IntEnum
from typing import Any, Callable, NoReturn, Protocol


class Phase(IntEnum):
    IDLE = 0
    PLANNING = 1
    STAGING = 2
    DISABLED = 3
    FAILED = 4
    SNAPSHOT = 5


class ControlPoint(IntEnum):
    """Vote identifiers outside the nonnegative MoE layer IDs."""

    NO_LAYER = -1
    RECORDER_WINDOW = -2
    PREFILL_ADMISSION = -3
    SNAPSHOT_ADMISSION = -4
    SNAPSHOT_PREPARE = -5
    SNAPSHOT_COMPLETE = -6


class RebalanceAborted(RuntimeError):
    """All ranks drained successfully; installed layers remain valid."""


class UnsafeRebalanceFailure(RuntimeError):
    """Quiescence or install integrity is unknown. The worker must terminate."""


class Control(Protocol):
    wait_seconds: float

    # layer is a nonnegative layer ID or one of the reserved ControlPoint values.
    def vote(
        self, epoch: int, phase: int, layer: int, ready: bool, error: bool
    ) -> tuple[bool, bool]: ...

    def close(self) -> None: ...


WeightWriteback = Callable[[], None]


class Runtime(Protocol):
    world_size: int
    order_submissions: bool

    def initialize_worker(self) -> None: ...

    def prepare(self, placement: Any) -> tuple[int, ...]: ...

    def next_install_count(self) -> int: ...

    def take_prefetched(self, step: int) -> WeightWriteback | None: ...

    def record_source_ready(self) -> None: ...

    def stage(self, layer: int, submitted: Future[None] | None) -> WeightWriteback: ...

    def install(self, layer: int, writeback: WeightWriteback) -> None: ...

    def synchronize(self) -> None: ...

    def close(self) -> None: ...


# Keep the runtime and its tensors alive until the failed process exits.
_FAILED_OWNERS: list[AsyncEplbCoordinator] = []


class AsyncEplbCoordinator:
    """Run one plan or layer transfer at a time.

    A failed plan can be disabled once every worker has drained. An uncertain
    transfer or partial install is fatal because other ranks may own live work.
    """

    def __init__(
        self,
        control: Control,
        runtime: Runtime,
        timeout: float = 60,
        *,
        planning_drain_timeout: float = 5,
        uses_deepep: bool = False,
    ):
        self._control, self.runtime, self.timeout = control, runtime, timeout
        self._planning_drain_timeout = planning_drain_timeout
        self.epoch = 0
        self._layers: tuple[int, ...] = ()
        self._install_count = 1
        self.layers_installed = 0
        self.submission_wait_seconds = 0.0
        self._future: Future[tuple[int, ...]] | Future[WeightWriteback] | None = None
        self._error: BaseException | None = None
        self._enter_phase(Phase.IDLE)
        self._deadline = 0.0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eplb")
        self._closed = False
        self._uses_dp_sync = False
        # One scheduler decision, consumed only by the next forward poll.
        self._dp_ready: tuple[bool, bool] | None = None
        # Only ordered decode and normal DeepEP dispatch wait for HCCL enqueue.
        self._uses_deepep = uses_deepep
        self._pending_submission: Future[None] | None = None

    def initialize_worker(self) -> None:
        # Start the sole worker and bind its device before the startup vote.
        self._executor.submit(self.runtime.initialize_worker).result()

    def shutdown_worker(self) -> None:
        self._executor.shutdown(wait=True)

    def _enter_phase(
        self,
        phase: Phase,
        layer: int = ControlPoint.NO_LAYER,
        *,
        ready: bool | None = None,
        failed: bool = False,
    ) -> None:
        self.phase = phase
        self._vote_layer = layer
        # Planning and staging each own one future. Once it succeeds, local
        # readiness cannot change until the next phase, even if peers lag.
        self._awaiting_local_vote = self.active
        if ready is None:
            ready = self._awaiting_local_vote
            failed = self._error is not None
        self._stable_vote = (
            self.epoch,
            phase.value,
            int(layer),
            int(ready),
            int(failed),
        )
        self._stable_row = list(self._stable_vote)
        # Only these phases consume a decision at the next forward.
        self._unanimous_result = (
            (ready, failed) if self.active or phase is Phase.SNAPSHOT else None
        )

    @property
    def active(self) -> bool:
        return self.phase in (Phase.PLANNING, Phase.STAGING)

    @property
    def control_wait_seconds(self) -> float:
        return self._control.wait_seconds

    def vote(self, point: int, ready: bool, error: bool = False) -> tuple[bool, bool]:
        """Vote at the forward thread's current epoch and phase."""
        try:
            return self._control.vote(self.epoch, self.phase, point, ready, error)
        except Exception as exc:
            self._fatal("EPLB control agreement failed", exc)

    def start(self, planner: Callable[[], Any]) -> None:
        if self.phase != Phase.IDLE or self._closed:
            raise RuntimeError("EPLB coordinator is not idle")
        self.epoch += 1
        self._layers = ()
        self.layers_installed = 0
        self._control.wait_seconds = 0.0
        self.submission_wait_seconds = 0.0
        self._error = None

        def plan_layers():
            return self.runtime.prepare(planner())

        self._enter_phase(Phase.PLANNING)
        self._deadline = time.monotonic() + self.timeout
        try:
            self._future = self._executor.submit(plan_layers)
        except Exception as error:
            self._fatal("EPLB could not launch the planner", error)

    def _local_ready(self, layer: int) -> bool:
        if self._error is not None:
            return False
        try:
            if self._future is not None and self._future.done():
                self._error = self._future.exception()
                return self._error is None
            if time.monotonic() >= self._deadline:
                operation = (
                    "planning"
                    if self.phase == Phase.PLANNING
                    else f"staging layer {layer}"
                )
                self._error = TimeoutError(f"EPLB {operation} did not finish")
        except Exception as error:
            self._error = error
        return False

    @property
    def has_dp_vote(self) -> bool:
        return self._dp_ready is not None

    def defer_snapshot_vote(self, ready: bool, failed: bool) -> bool:
        """Use the next scheduler gather when this group participates in DP sync."""
        if not self._uses_dp_sync:
            return False
        self._enter_phase(
            Phase.SNAPSHOT, ControlPoint.SNAPSHOT_PREPARE, ready=ready, failed=failed
        )
        return True

    def snapshot_vote(self, ready: bool, failed: bool) -> tuple[bool, bool]:
        """Consume a scheduler vote, falling back to Gloo if no gather ran."""
        if self.phase is Phase.SNAPSHOT:
            result, self._dp_ready = self._dp_ready, None
            self._enter_phase(Phase.IDLE)
            if result is not None:
                return result
        return self.vote(ControlPoint.SNAPSHOT_PREPARE, ready, failed)

    def dp_vote(self) -> tuple[int, ...]:
        """Snapshot readiness before the scheduler launches the next forward."""
        if self._awaiting_local_vote:
            layer = self._vote_layer
            if not self._local_ready(layer):
                return self.epoch, self.phase, layer, 0, int(self._error is not None)
            self._awaiting_local_vote = False
        return self._stable_vote

    def observe_dp_votes(
        self, rows: list[list[int]], *, reduced_from: int | None = None
    ) -> None:
        """Consume all TP votes or their column extrema, including idle ranks."""
        if not self._uses_dp_sync:
            self._uses_dp_sync = True
        mismatch = "EPLB ranks reached different DP sync boundaries"
        if reduced_from is None:
            reduced_from = len(rows)
        elif len(rows) != 2:
            self._fatal(mismatch, None)
        if reduced_from != self.runtime.world_size:
            self._fatal(mismatch, None)
        if rows.count(self._stable_row) == len(rows):
            self._dp_ready = self._unanimous_result
            return
        if self.phase is Phase.IDLE:
            self._fatal(mismatch, None)
        expected = (self.epoch, self.phase, self._vote_layer)
        all_ready, any_error = True, False
        for epoch, phase, layer, ready, error in rows:
            if (epoch, phase, layer) != expected:
                self._fatal(mismatch, None)
            all_ready = all_ready and ready
            any_error = any_error or error
        if self._unanimous_result is not None:
            self._dp_ready = (bool(all_ready), bool(any_error))

    def _all_ranks_ready(self, layer: int) -> bool:
        if self._dp_ready is None:
            ready = self._local_ready(layer)
            all_ready, any_error = self.vote(layer, ready, self._error is not None)
        else:
            all_ready, any_error = self._dp_ready
            self._dp_ready = None
        if any_error:
            cause = self._error
            if self.phase == Phase.STAGING:
                self._fatal("EPLB staging failed; transfer completion unknown", cause)
            self.cancel()
            raise RebalanceAborted("EPLB aborted on at least one rank") from cause
        return all_ready

    def _install_staged(self, first: WeightWriteback) -> None:
        for offset in range(self._install_count):
            layer = self._layers[self.layers_installed]
            writeback = first if offset == 0 else self.runtime.take_prefetched(layer)
            if writeback is None:
                raise RuntimeError("EPLB missing a staged layer after agreement")
            self.runtime.install(layer, writeback)
            self.layers_installed += 1

    def poll(self) -> bool:
        """Advance at a forward boundary. Return True when the coordinator is idle."""
        if not self.active:
            return self.phase == Phase.IDLE
        planning = self.phase == Phase.PLANNING
        vote_layer = self._vote_layer
        if not self._all_ranks_ready(vote_layer):
            return False

        future = self._future
        assert future is not None
        if planning:
            self._layers = future.result()
        else:
            try:
                self._install_staged(future.result())
            except Exception as error:
                self._fatal("EPLB install failed; layout integrity unknown", error)
        self._future = None
        self._pending_submission = None
        # The completed future owns the writeback's tensor slices. Release
        # them before the next worker can contend for the GIL during cleanup.
        del future

        if self.layers_installed == len(self._layers):
            self._enter_phase(Phase.IDLE)
            return True

        self._start_stage(self._layers[self.layers_installed])
        return False

    def _start_stage(self, layer: int) -> None:
        try:
            # The broadcast plan fixes the order, and each step ID is unique
            # even for split layers. Vote on the last step of this prefix.
            self._install_count = self.runtime.next_install_count()
            last = self._layers[self.layers_installed + self._install_count - 1]
            self._enter_phase(Phase.STAGING, last)
            self._deadline = time.monotonic() + self.timeout
            prefetched = self.runtime.take_prefetched(layer)
            if prefetched is not None:
                self._future = Future()
                self._future.set_result(prefetched)
                return
            self.runtime.record_source_ready()
            track_enqueue = self.runtime.order_submissions or self._uses_deepep
            submitted = Future() if track_enqueue else None
            self._future = self._executor.submit(self.runtime.stage, layer, submitted)
        except Exception as error:
            # Peers may already be waiting for our transfers on this layer.
            self._fatal(f"EPLB could not launch transfers for layer {layer}", error)
        self._pending_submission = submitted
        if self.runtime.order_submissions:
            self.wait_for_submission()

    @property
    def submission_pending(self) -> bool:
        return self._pending_submission is not None

    def wait_for_submission(self) -> None:
        """Wait for local HCCL enqueue before a conflicting dispatch."""
        submitted, staged = self._pending_submission, self._future
        assert submitted is not None and staged is not None
        self._pending_submission = None
        start = time.perf_counter()
        try:
            done, _ = wait(
                (submitted, staged),
                timeout=max(0.0, self._deadline - time.monotonic()),
                return_when=FIRST_COMPLETED,
            )
            if staged in done:
                staged.result()
            if submitted not in done:
                raise TimeoutError("EPLB did not submit the layer transfers")
        except Exception as error:
            self._fatal("EPLB could not enqueue transfers before dispatch", error)
        finally:
            self.submission_wait_seconds += time.perf_counter() - start

    def _drain_local_work(self) -> None:
        future = self._future
        if future is not None:
            remaining = max(0.0, self._deadline - time.monotonic())
            if self.phase == Phase.PLANNING:
                # The CPU planner may finish shortly after its work deadline.
                remaining = max(remaining, self._planning_drain_timeout)
            if not wait((future,), timeout=remaining).done:
                raise TimeoutError("EPLB worker did not drain")
            try:
                future.result()
            except Exception:
                if self.phase == Phase.STAGING:
                    # A submission can fail after enqueuing work on peers.
                    raise
        if self.phase == Phase.STAGING and self._error is not None:
            raise self._error
        self.runtime.synchronize()

    def cancel(self) -> None:
        """Collective: no rank may restart or free storage until all are drained."""
        if self._closed:
            return
        if self.phase == Phase.FAILED:
            raise UnsafeRebalanceFailure("Cannot reuse a failed EPLB coordinator")
        local_error = None
        try:
            self._drain_local_work()
        except Exception as error:
            local_error = error
        try:
            # Keep the same collective as a forward vote. If a peer is still
            # polling, the phase mismatch is reported on both ranks.
            drained, _ = self._control.vote(
                self.epoch,
                Phase.DISABLED,
                ControlPoint.NO_LAYER,
                local_error is None,
                False,
            )
        except Exception as error:
            self._fatal("EPLB drain agreement failed", error)
        if not drained:
            self._fatal("EPLB could not drain every rank", local_error)
        self._future = None
        self._dp_ready = None
        self._pending_submission = None
        self._enter_phase(Phase.DISABLED)

    def close(self) -> None:
        if self._closed:
            return
        self.cancel()
        try:
            self.runtime.close()
            self._control.close()
        except Exception as error:
            self._fatal("EPLB transport close failed", error)
        self.shutdown_worker()
        self._closed = True

    def reset(self) -> None:
        self.cancel()
        self._error = None
        self._enter_phase(Phase.IDLE)

    def _fatal(self, message: str, cause: BaseException | None) -> NoReturn:
        self._enter_phase(Phase.FAILED)
        _FAILED_OWNERS.append(self)
        raise UnsafeRebalanceFailure(message) from cause
