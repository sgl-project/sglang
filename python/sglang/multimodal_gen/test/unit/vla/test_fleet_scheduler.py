# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the policy-agnostic multi-robot fleet action scheduler."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

import sglang.multimodal_gen.runtime.vla.fleet_scheduler.mixin as mixin_mod
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.managers.scheduler import (
    Scheduler as ProductionScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    BatchMetricsWindow,
)
from sglang.multimodal_gen.runtime.vla.fleet_scheduler import (
    ActionFleetSchedulerConfig,
    ActionFleetSchedulerMixin,
    FleetCandidate,
    GpuTimePredictor,
    select_fleet_batch,
)


class FakeActionReq:
    def __init__(
        self,
        name: str,
        *,
        steps: int = 10,
        signature: str = "a",
        deadline_ms: float | None = None,
        buffer_remaining_ms: float | None = None,
        reject: bool = False,
    ) -> None:
        self.request_id = name
        self.num_inference_steps = steps
        self.num_outputs_per_prompt = 1
        self.is_warmup = False
        self.signature = signature
        self.reject = reject
        self.extra = {"vla": {}}
        self.sampling_params = SimpleNamespace(
            data_type=DataType.ACTION,
            deadline_ms=deadline_ms,
            buffer_remaining_ms=buffer_remaining_ms,
        )


class FakeFleetScheduler(ActionFleetSchedulerMixin):
    def __init__(
        self,
        rows: list[tuple[object, float]],
        *,
        policy: str = "buffer_aware",
        drop_expired: bool = False,
        initial_gpu_time_ms: float = 50.0,
        max_batch_size: int = 4,
        batch_delay_ms: float = 0.0,
        rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        self.waiting_queue = deque((b"client", req, ts) for req, ts in rows)
        self.server_args = SimpleNamespace(
            action_fleet_scheduling_policy=policy,
            action_fleet_drop_expired=drop_expired,
            action_fleet_initial_gpu_time_ms=initial_gpu_time_ms,
            tp_size=tp_size,
        )
        self.worker = SimpleNamespace(
            tp_group=SimpleNamespace(rank=rank, ranks=list(range(tp_size))),
            tp_cpu_group=None,
        )
        self._batching_max_size = max_batch_size
        self._batching_delay_s = batch_delay_ms / 1000.0
        self._batch_admission = SimpleNamespace(
            batch_is_full=lambda rs: False,
            reject_reason_for_candidate=lambda rs, r: "capacity" if r.reject else None,
            max_admissible_batch_size=lambda r: self._batching_max_size,
        )
        self.metrics = None
        self._batch_metrics_enabled = True
        self._batch_metrics_window = BatchMetricsWindow()
        self.returned: list[tuple[str, object]] = []
        self._init_fleet_scheduler()

    _record_batch_dispatch_metrics = ProductionScheduler._record_batch_dispatch_metrics

    def _return_item_result(self, item, output) -> None:
        self.returned.append((item[1].request_id, output))

    def _dynamic_batching_enabled(self) -> bool:
        return self._batching_max_size > 1

    def _can_dynamic_batch(self, a, b) -> bool:
        return a.signature == b.signature


@pytest.fixture(autouse=True)
def patch_req_type(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mixin_mod, "Req", FakeActionReq)
    monkeypatch.setattr(mixin_mod.time, "monotonic", lambda: 10.0)


def test_gpu_time_predictor_ewma_and_interpolation() -> None:
    pred = GpuTimePredictor(initial_ms=40.0, ema_alpha=0.5, batch_slope=0.5)
    assert pred.predict_ms(1, 10) == pytest.approx(40.0)
    assert pred.predict_ms(3, 10) == pytest.approx(80.0)

    pred.observe(1, 10, 60.0)
    assert pred.predict_ms(1, 10) == pytest.approx(60.0)
    pred.observe(1, 10, 100.0)
    assert pred.predict_ms(1, 10) == pytest.approx(80.0)
    assert pred.bucket_count(1, 10) == 2

    # Half the steps scales linearly from the nearest bucket.
    assert pred.predict_ms(1, 5) == pytest.approx(40.0)
    # Invalid timings are ignored.
    pred.observe(1, 10, -5.0)
    pred.observe(1, 10, float("nan"))
    assert pred.predict_ms(1, 10) == pytest.approx(80.0)


def test_gpu_time_predictor_clamps_cold_start_capture_spike() -> None:
    pred = GpuTimePredictor(initial_ms=45.0, ema_alpha=0.25, max_step_up_ratio=2.0)
    # Lazy CUDA graph capture spike must not poison estimates and trigger false 504 drops.
    pred.observe(1, 2, 6500.0)
    assert pred.predict_ms(1, 2) == pytest.approx(90.0)
    # Steady-state samples pull the estimate back toward actual GPU latency.
    for _ in range(12):
        pred.observe(1, 2, 30.0)
    assert pred.predict_ms(1, 2) < 35.0


def test_buffer_aware_beats_fifo_and_edf_on_heterogeneous_step_costs() -> None:
    """A heavy-step robot with slightly larger buffer has less slack than a fast-step robot."""
    pred = GpuTimePredictor(initial_ms=50.0)
    pred.observe(1, 2, 15.0)
    pred.observe(1, 10, 80.0)

    # Robot A arrived first with ample buffer; Robot B has 100ms buffer & 15ms cost (85ms slack);
    # Robot C has 120ms buffer & 80ms cost (40ms slack) -> C must go first under buffer_aware!
    cands = [
        FleetCandidate(
            0,
            arrival_s=9.99,
            sequence=0,
            num_inference_steps=2,
            buffer_remaining_ms=300.0,
        ),
        FleetCandidate(
            1,
            arrival_s=9.995,
            sequence=1,
            num_inference_steps=2,
            buffer_remaining_ms=100.0,
        ),
        FleetCandidate(
            2,
            arrival_s=10.0,
            sequence=2,
            num_inference_steps=10,
            buffer_remaining_ms=120.0,
        ),
    ]

    fifo_dec = select_fleet_batch(cands, now_s=10.0, policy="fifo", predictor=pred)
    edf_dec = select_fleet_batch(cands, now_s=10.0, policy="edf", predictor=pred)
    buf_dec = select_fleet_batch(
        cands, now_s=10.0, policy="buffer_aware", predictor=pred
    )

    assert fifo_dec.selected_indices == (0,)
    assert edf_dec.selected_indices == (1,)
    assert buf_dec.selected_indices == (2,)
    assert buf_dec.head_slack_ms == pytest.approx(40.0)


def test_buffer_aware_blocks_batch_growth_that_would_cause_head_underrun() -> None:
    pred = GpuTimePredictor(initial_ms=50.0)
    pred.observe(1, 10, 80.0)
    pred.observe(2, 10, 115.0)

    cands = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=95.0,
        ),
        FleetCandidate(
            1,
            arrival_s=10.0,
            sequence=1,
            num_inference_steps=10,
            buffer_remaining_ms=400.0,
        ),
    ]
    # Single batch (80ms) meets 95ms buffer, but bs=2 (115ms) would underrun head -> dispatch bs=1.
    dec = select_fleet_batch(
        cands,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=2,
        can_batch=lambda i, j: True,
    )
    assert dec.selected_indices == (0,)

    # When head has 130ms buffer, bs=2 (115ms) still has +15ms slack -> batch both.
    cands_relaxed = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=130.0,
        ),
        FleetCandidate(
            1,
            arrival_s=10.0,
            sequence=1,
            num_inference_steps=10,
            buffer_remaining_ms=400.0,
        ),
    ]
    dec2 = select_fleet_batch(
        cands_relaxed,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=2,
        can_batch=lambda i, j: True,
    )
    assert dec2.selected_indices == (0, 1)


def test_batch_delay_never_holds_past_robot_buffer_slack() -> None:
    pred = GpuTimePredictor(initial_ms=50.0)
    pred.observe(1, 10, 80.0)

    # Tight robot has 90ms buffer -> 10ms slack, less than 30ms remaining batch delay -> dispatch now.
    tight = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=90.0,
        )
    ]
    dec_tight = select_fleet_batch(
        tight,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        batch_delay_s=0.03,
        can_batch=lambda i, j: True,
    )
    assert dec_tight.hold_for_batch is False
    assert dec_tight.selected_indices == (0,)

    # Relaxed robot has 200ms buffer -> 120ms slack > 30ms delay -> hold to form a batch.
    relaxed = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=200.0,
        )
    ]
    dec_relaxed = select_fleet_batch(
        relaxed,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        batch_delay_s=0.03,
        can_batch=lambda i, j: True,
    )
    assert dec_relaxed.hold_for_batch is True
    assert dec_relaxed.selected_indices == ()


def test_buffer_aware_feasible_robot_preempts_doomed_robot() -> None:
    """A doomed robot (slack < 0) must not block a salvageable robot (slack >= 0)."""
    pred = GpuTimePredictor(initial_ms=50.0)
    pred.observe(1, 2, 15.0)
    pred.observe(1, 10, 80.0)

    cands = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=30.0,
        ),
        FleetCandidate(
            1,
            arrival_s=10.0,
            sequence=1,
            num_inference_steps=2,
            buffer_remaining_ms=35.0,
        ),
    ]
    dec = select_fleet_batch(cands, now_s=10.0, policy="buffer_aware", predictor=pred)
    assert dec.selected_indices == (1,)
    assert dec.head_slack_ms == pytest.approx(20.0)


def test_mixin_control_barrier_and_prelaunch_expiry() -> None:
    expired = FakeActionReq("expired", steps=10, buffer_remaining_ms=50.0)
    urgent = FakeActionReq("urgent", steps=10, buffer_remaining_ms=100.0)
    control = SimpleNamespace(request_id="update_weights")
    after_ctrl = FakeActionReq("after_ctrl", steps=10, buffer_remaining_ms=120.0)

    sched = FakeFleetScheduler(
        [
            (expired, 9.9),  # waited 100ms > 50ms buffer -> expired
            (urgent, 9.99),  # waited 10ms, 90ms left -> live
            (control, 9.995),  # barrier: after_ctrl cannot jump ahead of control
            (after_ctrl, 9.999),
        ],
        policy="buffer_aware",
        drop_expired=True,
        max_batch_size=1,
    )

    batch1 = sched._get_next_fleet_action_batch()
    assert [r.request_id for _, r in batch1] == ["urgent"]
    assert len(sched.returned) == 1
    assert sched.returned[0][0] == "expired"
    assert sched.returned[0][1].deadline_expired is True

    batch2 = sched._get_next_fleet_action_batch()
    assert [r.request_id for _, r in batch2] == ["update_weights"]

    batch3 = sched._get_next_fleet_action_batch()
    assert [r.request_id for _, r in batch3] == ["after_ctrl"]


def test_mixin_tp_broadcast_and_queue_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    def fake_broadcast(value, rank, group, src):
        if rank == 0:
            captured.append(value)
        return captured[-1]

    monkeypatch.setattr(mixin_mod, "broadcast_pyobj", fake_broadcast)

    r0_a, r0_b = (
        FakeActionReq("a", buffer_remaining_ms=300.0),
        FakeActionReq("b", buffer_remaining_ms=180.0),
    )
    r1_a, r1_b = (
        FakeActionReq("a", buffer_remaining_ms=300.0),
        FakeActionReq("b", buffer_remaining_ms=180.0),
    )
    s0 = FakeFleetScheduler(
        [(r0_a, 9.9), (r0_b, 9.9)], rank=0, tp_size=2, max_batch_size=1
    )
    s1 = FakeFleetScheduler(
        [(r1_a, 9.9), (r1_b, 9.9)], rank=1, tp_size=2, max_batch_size=1
    )

    b0 = s0._get_next_fleet_action_batch()
    b1 = s1._get_next_fleet_action_batch()
    assert [r.request_id for _, r in b0] == ["b"]
    assert [r.request_id for _, r in b1] == ["b"]

    # Mismatched rank-1 queue raises cleanly.
    s_bad = FakeFleetScheduler(
        [(FakeActionReq("other"), 9.9)], rank=1, tp_size=2, max_batch_size=1
    )
    with pytest.raises(RuntimeError, match="differs between TP ranks"):
        s_bad._get_next_fleet_action_batch()


def test_action_sampling_params_validates_buffer_remaining_ms() -> None:
    sp = ActionSamplingParams(buffer_remaining_ms=120.5)
    assert sp.buffer_remaining_ms == 120.5

    for bad in (0, -10.0, float("nan"), float("inf"), True, "100"):
        with pytest.raises(ValueError, match="buffer_remaining_ms"):
            ActionSamplingParams(buffer_remaining_ms=bad)  # type: ignore[arg-type]


def test_fleet_config_validation() -> None:
    with pytest.raises(ValueError, match="action_fleet_scheduling_policy"):
        ActionFleetSchedulerConfig(policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="action_fleet_initial_gpu_time_ms"):
        ActionFleetSchedulerConfig(initial_gpu_time_ms=0.0)
