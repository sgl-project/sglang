# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the policy-agnostic multi-robot fleet action scheduler."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

import sglang.multimodal_gen.runtime.vla.fleet_scheduler.mixin as mixin_mod
from sglang.multimodal_gen.configs.pipeline_configs.cosmos3 import Cosmos3Config
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    action_metadata,
    build_action_sampling_params,
)
from sglang.multimodal_gen.runtime.managers.scheduler import (
    Scheduler as ProductionScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    BatchMetricsWindow,
    OutputBatch,
)
from sglang.multimodal_gen.runtime.server_args.server_args import ServerArgs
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
        self.realtime_session_id = None
        self.session = None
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
        sp_degree: int = 1,
        enable_cfg_parallel: bool = False,
        pp_size: int = 1,
        tp_ranks: list[int] | None = None,
        sp_ranks: list[int] | None = None,
        is_leader: bool | None = None,
    ) -> None:
        self.waiting_queue = deque((b"client", req, ts) for req, ts in rows)
        self.server_args = SimpleNamespace(
            action_fleet_scheduling_policy=policy,
            action_fleet_drop_expired=drop_expired,
            action_fleet_initial_gpu_time_ms=initial_gpu_time_ms,
            tp_size=tp_size,
            sp_degree=sp_degree,
            enable_cfg_parallel=enable_cfg_parallel,
            pp_size=pp_size,
        )
        t_ranks = tp_ranks if tp_ranks is not None else list(range(tp_size))
        s_ranks = sp_ranks if sp_ranks is not None else list(range(sp_degree))
        leader = (
            (rank == t_ranks[0] and rank == s_ranks[0])
            if is_leader is None
            else is_leader
        )
        self.receiver = object() if leader else None
        self.worker = SimpleNamespace(
            tp_group=SimpleNamespace(rank=rank, ranks=t_ranks),
            tp_cpu_group=None,
            sp_group=SimpleNamespace(rank=rank, ranks=s_ranks),
            sp_cpu_group=None,
            cfg_group=SimpleNamespace(rank=rank, ranks=[0]),
            cfg_cpu_group=None,
            pp_group=SimpleNamespace(rank=rank, ranks=[0]),
            pp_cpu_group=None,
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


def test_gpu_time_predictor_ewma_and_affine_interpolation() -> None:
    pred = GpuTimePredictor(
        initial_ms=40.0,
        ema_alpha=0.5,
        batch_slope=0.5,
        fixed_overhead_fraction=0.4,
    )
    assert pred.predict_ms(1, 10) == pytest.approx(40.0)
    assert pred.predict_ms(3, 10) == pytest.approx(80.0)

    pred.observe(1, 10, 60.0)
    assert pred.predict_ms(1, 10) == pytest.approx(60.0)
    pred.observe(1, 10, 100.0)
    assert pred.predict_ms(1, 10) == pytest.approx(80.0)
    assert pred.bucket_count(1, 10) == 2

    # Single observed step count uses damped affine scaling (fixed vision/prefix + denoise).
    assert pred.predict_ms(1, 5) == pytest.approx(80.0 * (0.4 + 0.6 * 0.5))
    # Invalid timings are ignored.
    pred.observe(1, 10, -5.0)
    pred.observe(1, 10, float("nan"))
    assert pred.predict_ms(1, 10) == pytest.approx(80.0)

    # Once 2+ step counts are observed, fits exact affine VLA model: prefix_ms + step_ms * steps.
    vla_pred = GpuTimePredictor(initial_ms=45.0, batch_slope=0.35)
    vla_pred.observe(1, 2, 28.2)
    vla_pred.observe(1, 10, 49.4)
    # step_ms = (49.4 - 28.2) / 8 = 2.65; prefix_ms = 22.9; 5-step = 36.15ms.
    assert vla_pred.predict_ms(1, 5) == pytest.approx(36.15)
    assert vla_pred.predict_ms(2, 2) == pytest.approx(28.2 * 1.35)


def test_gpu_time_predictor_clamps_and_recovers_from_capture_spike() -> None:
    pred = GpuTimePredictor(
        initial_ms=45.0, ema_alpha=0.25, batch_slope=0.35, max_step_up_ratio=2.0
    )
    # Lazy CUDA graph capture spike must not poison estimates and trigger false 504 drops.
    pred.observe(1, 2, 6500.0)
    assert pred.predict_ms(1, 2) == pytest.approx(90.0)
    # First steady-state sample replaces the clamped cold-start placeholder in one step.
    pred.observe(1, 2, 30.0)
    assert pred.predict_ms(1, 2) == pytest.approx(30.0)

    # Once steady-state buckets exist, a one-shot per-shape capture spike (e.g. lazy
    # bs=2 ragged denoise CUDA graph capture) must not poison bs=2 or extrapolate to bs=3.
    baseline_bs2 = pred.predict_ms(2, 2)
    baseline_bs3 = pred.predict_ms(3, 2)
    pred.observe(2, 2, 635.0)
    assert pred.predict_ms(2, 2) == pytest.approx(baseline_bs2)
    assert pred.predict_ms(3, 2) == pytest.approx(baseline_bs3)
    pred.observe(2, 2, 48.0)
    assert pred.predict_ms(2, 2) == pytest.approx(48.0)

    # Two consecutive slow samples for a new shape confirm it is genuinely slow.
    pred.observe(4, 2, 220.0)
    assert pred.predict_ms(4, 2) < 150.0
    pred.observe(4, 2, 210.0)
    assert pred.predict_ms(4, 2) == pytest.approx(210.0)

    # Two consecutive slow samples on the very first bucket converge immediately.
    slow_pred = GpuTimePredictor(initial_ms=45.0, max_step_up_ratio=2.0)
    slow_pred.observe(1, 10, 300.0)
    assert slow_pred.predict_ms(1, 10) == pytest.approx(90.0)
    slow_pred.observe(1, 10, 290.0)
    assert slow_pred.predict_ms(1, 10) == pytest.approx(290.0)


def test_buffer_aware_moore_hodgson_evicts_heavy_bottleneck_under_overload() -> None:
    """Under overload, buffer_aware evicts a heavy bottleneck to save more lighter robots."""
    pred = GpuTimePredictor(initial_ms=50.0, batch_slope=0.35)
    pred.observe(1, 2, 15.0)
    pred.observe(1, 10, 80.0)

    # Heavy robot 0 (80ms, rem=85ms) has the earliest deadline, so FIFO and EDF run it first,
    # causing both lighter robots 1 and 2 (batch cost 20.25ms, rem=90ms) to underrun.
    # Batch-aware Moore-Hodgson evicts bottleneck 0 and saves both 1 and 2 in one batch.
    cands = [
        FleetCandidate(
            0,
            arrival_s=9.99,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=85.0,
        ),
        FleetCandidate(
            1,
            arrival_s=9.995,
            sequence=1,
            num_inference_steps=2,
            buffer_remaining_ms=90.0,
        ),
        FleetCandidate(
            2,
            arrival_s=10.0,
            sequence=2,
            num_inference_steps=2,
            buffer_remaining_ms=90.0,
        ),
    ]

    def can_b(i: int, j: int) -> bool:
        return cands[i].num_inference_steps == cands[j].num_inference_steps

    fifo_dec = select_fleet_batch(
        cands,
        now_s=10.0,
        policy="fifo",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        can_batch=can_b,
    )
    edf_dec = select_fleet_batch(
        cands,
        now_s=10.0,
        policy="edf",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        can_batch=can_b,
    )
    buf_dec = select_fleet_batch(
        cands,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        can_batch=can_b,
    )

    assert fifo_dec.selected_indices == (0,)
    assert edf_dec.selected_indices == (0,)
    assert buf_dec.selected_indices == (1, 2)


def test_buffer_aware_zero_underrun_edd_beats_greedy_lsf() -> None:
    """When all robots can finish on time, EDD order achieves zero underruns."""
    pred = GpuTimePredictor(initial_ms=50.0)
    pred.observe(1, 10, 72.0)
    pred.observe(1, 2, 18.0)

    # Robot 0: rem=100ms, cost=72ms (slack 28ms).
    # Robot 1: rem=48ms, cost=18ms (slack 30ms).
    # Greedy LSF runs 0 first (72+18=90 > 48 -> underrun!).
    # Moore-Hodgson runs 1 first (18 <= 48, then 18+72=90 <= 100 -> 0 underruns!).
    cands = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=100.0,
        ),
        FleetCandidate(
            1,
            arrival_s=10.0,
            sequence=1,
            num_inference_steps=2,
            buffer_remaining_ms=48.0,
        ),
    ]
    dec = select_fleet_batch(cands, now_s=10.0, policy="buffer_aware", predictor=pred)
    assert dec.selected_indices == (1,)


def test_buffer_aware_lawler_moore_dp_prefers_larger_feasible_batch_over_singleton() -> (
    None
):
    """Exact Lawler-Moore DP saves a 2-robot batch over a 1-robot batch on conflict."""
    pred = GpuTimePredictor(initial_ms=50.0, batch_slope=0.35)
    pred.observe(1, 2, 25.0)
    pred.observe(1, 10, 48.0)
    pred.observe(2, 10, 65.0)

    # Batch of two 10-step robots (w=2, cost=65ms, d=75ms) conflicts with one 2-step robot
    # (w=1, cost=25ms, d=85ms) since 65 + 25 = 90 > 85. Even though cost-per-robot is higher
    # for the 10-step batch (32.5 > 25.0), keeping it saves 2 robots instead of 1.
    cands = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=75.0,
        ),
        FleetCandidate(
            1,
            arrival_s=10.0,
            sequence=1,
            num_inference_steps=10,
            buffer_remaining_ms=120.0,
        ),
        FleetCandidate(
            2,
            arrival_s=10.0,
            sequence=2,
            num_inference_steps=2,
            buffer_remaining_ms=85.0,
        ),
    ]

    def can_b(i: int, j: int) -> bool:
        return cands[i].num_inference_steps == cands[j].num_inference_steps

    dec = select_fleet_batch(
        cands,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        can_batch=can_b,
    )
    assert dec.selected_indices == (0, 1)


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

    # Zero-slack robot (80.5ms buffer, 0.5ms slack < 1ms margin) dispatches immediately.
    urgent = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=80.5,
        )
    ]
    dec_urgent = select_fleet_batch(
        urgent,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        batch_delay_s=0.03,
        can_batch=lambda i, j: True,
    )
    assert dec_urgent.hold_for_batch is False
    assert dec_urgent.hold_wait_s is None
    assert dec_urgent.selected_indices == (0,)

    # Tight robot (90ms buffer -> 10ms slack < 30ms delay) caps hold_wait_s to 10ms.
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
    assert dec_tight.hold_for_batch is True
    assert dec_tight.hold_wait_s == pytest.approx(0.009)
    assert dec_tight.selected_indices == ()

    # Relaxed robot (200ms buffer -> 120ms slack > 30ms delay) holds up to full 30ms delay.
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
    assert dec_relaxed.hold_wait_s == pytest.approx(0.03)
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
        if rank == src:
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
    with pytest.raises(RuntimeError, match="differs between parallel ranks"):
        s_bad._get_next_fleet_action_batch()


def test_mixin_dp_replica_with_nonzero_global_rank_and_sp_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict] = []

    def fake_broadcast(value, rank, group, src):
        if rank == src:
            captured.append(value)
        return captured[-1]

    monkeypatch.setattr(mixin_mod, "broadcast_pyobj", fake_broadcast)

    # DP replica 1 owns global ranks [2, 3] with sp_degree=2; rank 2 is replica leader.
    s2 = FakeFleetScheduler(
        [
            (FakeActionReq("a", buffer_remaining_ms=300.0), 9.9),
            (FakeActionReq("b", buffer_remaining_ms=150.0), 9.9),
        ],
        rank=2,
        sp_degree=2,
        sp_ranks=[2, 3],
        tp_ranks=[2],
        is_leader=True,
        max_batch_size=1,
    )
    s3 = FakeFleetScheduler(
        [
            (FakeActionReq("a", buffer_remaining_ms=300.0), 9.9),
            (FakeActionReq("b", buffer_remaining_ms=150.0), 9.9),
        ],
        rank=3,
        sp_degree=2,
        sp_ranks=[2, 3],
        tp_ranks=[3],
        is_leader=False,
        max_batch_size=1,
    )
    b2 = s2._get_next_fleet_action_batch()
    b3 = s3._get_next_fleet_action_batch()
    assert [r.request_id for _, r in b2] == ["b"]
    assert [r.request_id for _, r in b3] == ["b"]


def test_mixin_excludes_stateful_sessions_and_ignores_failed_timings() -> None:
    session_req = FakeActionReq("sess", buffer_remaining_ms=400.0)
    session_req.realtime_session_id = "rt-1"
    urgent = FakeActionReq("urgent", buffer_remaining_ms=120.0)
    sched = FakeFleetScheduler(
        [(session_req, 9.9), (urgent, 9.95)],
        policy="buffer_aware",
        max_batch_size=1,
    )
    # Stateful session request acts as a barrier and is not reordered past.
    batch = sched._get_next_fleet_action_batch()
    assert [r.request_id for _, r in batch] == ["sess"]

    # Errors, cancellations, and non-OutputBatch deferred returns do not update predictor.
    req = FakeActionReq("r", steps=4)
    sched._observe_fleet_batch_time([(b"c", req)], 5.0, OutputBatch(error="boom"))
    sched._observe_fleet_batch_time([(b"c", req)], 5.0, OutputBatch(cancelled=True))
    sched._observe_fleet_batch_time([(b"c", req)], 5.0, object())
    assert sched._fleet_predictor.bucket_count(1, 4) == 0

    sched._observe_fleet_batch_time([(b"c", req)], 32.0, OutputBatch())
    assert sched._fleet_predictor.bucket_count(1, 4) == 1

    # Multi-item dynamic batches return list[OutputBatch] from _dispatch_items.
    req2 = FakeActionReq("r2", steps=4)
    sched._observe_fleet_batch_time(
        [(b"c", req), (b"c", req2)], 44.0, [OutputBatch(), OutputBatch()]
    )
    assert sched._fleet_predictor.bucket_count(2, 4) == 1
    sched._observe_fleet_batch_time(
        [(b"c", req), (b"c", req2)],
        5.0,
        [OutputBatch(), OutputBatch(error="boom")],
    )
    assert sched._fleet_predictor.bucket_count(2, 4) == 1

    # Default fifo skips predictor updates entirely.
    fifo_sched = FakeFleetScheduler([], policy="fifo", max_batch_size=1)
    fifo_sched._observe_fleet_batch_time([(b"c", req)], 32.0, OutputBatch())
    assert fifo_sched._fleet_predictor.bucket_count(1, 4) == 0

    # Direct wiring check through ProductionScheduler.get_next_batch_to_run.
    sched._pi05_segments_enabled = lambda: False  # type: ignore[attr-defined]
    wired = ProductionScheduler.get_next_batch_to_run(sched)
    assert [r.request_id for _, r in wired] == ["urgent"]


def test_buffer_aware_batch_growth_protects_candidate_slack() -> None:
    pred = GpuTimePredictor(initial_ms=50.0, batch_slope=0.5)
    pred.observe(1, 10, 50.0)
    pred.observe(1, 2, 10.0)
    # Batch size 2 with 10 steps predicts 75ms. Cand 1 (2-step, rem=45ms, cost=10ms)
    # runs first in EDD order and refuses to merge with cand 0 (10-step, rem=80ms)
    # because merging would raise batch cost to 75ms > 45ms; running 1 then 0 saves both.
    cands = [
        FleetCandidate(
            0,
            arrival_s=10.0,
            sequence=0,
            num_inference_steps=10,
            buffer_remaining_ms=80.0,
        ),
        FleetCandidate(
            1,
            arrival_s=10.0,
            sequence=1,
            num_inference_steps=2,
            buffer_remaining_ms=45.0,
        ),
    ]
    dec = select_fleet_batch(
        cands,
        now_s=10.0,
        policy="buffer_aware",
        predictor=pred,
        dynamic_batching_enabled=True,
        max_batch_size=4,
        can_batch=lambda i, j: True,
    )
    assert dec.selected_indices == (1,)


def test_server_args_and_protocol_fleet_wiring_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sglang.multimodal_gen.runtime.entrypoints.action.protocol as protocol_mod
    from sglang.multimodal_gen.configs.sample.cosmos3 import Cosmos3SamplingParams

    args = ServerArgs(model_path="lerobot/pi05_base")
    args.action_fleet_initial_gpu_time_ms = float("nan")
    with pytest.raises(ValueError, match="positive and finite"):
        args._validate_batching()

    args = ServerArgs(model_path="lerobot/pi05_base")
    args.action_fleet_drop_expired = True
    args.action_fleet_scheduling_policy = "fifo"
    with pytest.raises(ValueError, match="action_fleet_drop_expired"):
        args._validate_batching()

    args = ServerArgs(
        model_path="lerobot/pi05_base",
        pipeline_config=Pi05PipelineConfig(enable_segmented_actions=True),
    )
    args.action_fleet_scheduling_policy = "buffer_aware"
    with pytest.raises(ValueError, match="enable_segmented_actions"):
        args._validate_batching()

    monkeypatch.setattr(
        protocol_mod,
        "_resolve_action_sampling_params_cls",
        lambda _args: Cosmos3SamplingParams,
    )
    cosmos_args = SimpleNamespace(
        model_id=None,
        model_path="cosmos3-local",
        pipeline_config=Cosmos3Config(),
        action_fleet_scheduling_policy="buffer_aware",
    )
    with pytest.raises(ValueError, match="Cosmos3"):
        build_action_sampling_params(
            {"runtime": {"buffer_remaining_ms": 100.0}},
            cosmos_args,  # type: ignore[arg-type]
        )


def test_action_metadata_and_openpi_flat_buffer_remaining_ms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    import sglang.multimodal_gen.runtime.entrypoints.action.protocol as protocol_mod
    from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams

    monkeypatch.setattr(
        protocol_mod,
        "_resolve_action_sampling_params_cls",
        lambda _args: Pi05SamplingParams,
    )
    pi05_args = SimpleNamespace(
        model_id=None,
        model_path="lerobot/pi05_base",
        served_model_name="pi05-fleet",
        output_path=None,
        comfyui_mode=False,
        num_gpus=1,
        tp_size=1,
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        kv_gather_degree=1,
        pipeline_config=Pi05PipelineConfig(),
        action_fleet_scheduling_policy="buffer_aware",
        action_fleet_drop_expired=True,
    )
    meta = action_metadata(pi05_args)  # type: ignore[arg-type]
    assert meta["runtime"]["fleet_scheduling"] == {
        "policy": "buffer_aware",
        "drop_expired": True,
    }
    assert meta["capabilities"]["buffer_aware_scheduling"] is True

    flat_payload = {
        "task": "pick up cup",
        "observation.images.base_0_rgb": np.zeros((4, 4, 3), dtype=np.uint8),
        "observation.state": [0.0] * 32,
        "buffer_remaining_ms": 95.0,
    }
    flat_sp = build_action_sampling_params(
        flat_payload,
        pi05_args,  # type: ignore[arg-type]
    )
    assert flat_sp.buffer_remaining_ms == pytest.approx(95.0)

    pi05_args.action_fleet_scheduling_policy = "fifo"
    with pytest.raises(ValueError, match="buffer_remaining_ms"):
        build_action_sampling_params(
            flat_payload,
            pi05_args,  # type: ignore[arg-type]
        )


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
