"""Unit tests for L2 HiCache load-back overhead, pipelining, and physical hooks."""

import importlib.util
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.simulation.sglang import forward_timing
from sglang_simulator.simulation.sglang.cache_controller import C_HiCacheController
from sglang_simulator.simulation.sglang.forward_timing import (
    AttentionDPTimingCoordinator,
    ForwardTiming,
    ForwardTimingCoordinator,
    compute_pipelined_step_timing,
)
from sglang_simulator.simulation.sglang.mem_pool_host import (
    C_L2TransferEngineHook,
    _install_transport_methods,
    _sim_backup_from_device_all_layer_physical,
    _sim_load_to_device_per_layer,
    _sim_load_to_device_per_layer_physical,
)
from sglang_simulator.simulation.sglang.model_runner import C_ModelRunnerHook
from sglang_simulator.simulation.sglang.req_stats_manager import request_stats_manager
from sglang_simulator.simulation.sglang.scheduler import C_SchedulerHook
from sglang_simulator.simulation.types import PlatformConfig, SimulationMode
from sglang_simulator.simulation.utils import calc_iteration_metrics
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest


@pytest.fixture(autouse=True)
def _reset_state_and_platform(monkeypatch):
    StateManager.reset()
    platform = PlatformConfig(
        device="a100_sxm",
        memory_read_bandwidth_gb=32.0,
        memory_write_bandwidth_gb=32.0,
    )
    monkeypatch.setattr(
        ConfigManager, "get_platform_config", classmethod(lambda cls: platform)
    )
    monkeypatch.setattr(
        ConfigManager, "get_scheduler_config", classmethod(lambda cls: None)
    )
    yield
    StateManager.reset()


def _make_unified_pool_class():
    class _UnifiedPool:
        stores_page_envelope = True
        page_size = 64
        item_bytes = 64 * 57344
        size_per_token = 57344
        dtype = torch.uint8
        layer_num = 1

        def __init__(self):
            pass

        def get_size_per_token(self) -> int:
            return self.size_per_token

        def _has_transfer_indices(self, host_indices, device_indices) -> bool:
            return (
                host_indices is not None
                and device_indices is not None
                and host_indices.numel() > 0
            )

        def _to_page_indices(self, indices: torch.Tensor) -> torch.Tensor:
            return indices[:: self.page_size] // self.page_size

        def load_to_device_per_layer_physical(self, *a, **kw): ...
        def backup_from_device_all_layer_physical(self, *a, **kw): ...

    _install_transport_methods(_UnifiedPool)
    return _UnifiedPool


def test_kernel_vs_direct_fragmented_load():
    class _Pool:
        layer_num = 28
        dtype = torch.bfloat16

        def get_size_per_token(self) -> float:
            return 57344.0

    pool = _Pool()
    idx = torch.arange(0, 400, 2, dtype=torch.int64)  # 200 non-contiguous segments

    for layer_id in range(28):
        _sim_load_to_device_per_layer(pool, None, idx, idx, layer_id, "kernel")
    kernel_dur, kernel_layers = StateManager.pop_hicache_l2_load_dur_and_layers()
    kernel_stats = StateManager.pop_hicache_l2_load_stats()

    for layer_id in range(28):
        _sim_load_to_device_per_layer(pool, None, idx, idx, layer_id, "direct")
    direct_dur, direct_layers = StateManager.pop_hicache_l2_load_dur_and_layers()

    assert kernel_layers == direct_layers == 28
    assert kernel_stats["h2d_load_call_count"] == 28
    assert kernel_stats["h2d_load_segment_count"] == 28 * 200
    assert direct_dur - kernel_dur == pytest.approx(28 * 199 * 6.67e-6, rel=1e-4)


def test_physical_hooks_and_unified_envelope_pool():
    class _Base:
        def __init__(self):
            pass

        def load_to_device_per_layer(self, *a, **kw): ...
        def load_to_device_per_layer_physical(self, *a, **kw): ...
        def backup_from_device_all_layer(self, *a, **kw): ...
        def backup_from_device_all_layer_physical(self, *a, **kw): ...

    class _Overriding(_Base):
        def load_to_device_per_layer_physical(self, *a, **kw): ...
        def backup_from_device_all_layer_physical(self, *a, **kw): ...

    class _Delegating(_Base):
        pass

    _install_transport_methods(_Overriding)
    _install_transport_methods(_Delegating)

    assert (
        _Overriding.load_to_device_per_layer_physical
        is _sim_load_to_device_per_layer_physical
    )
    assert (
        _Overriding.backup_from_device_all_layer_physical
        is _sim_backup_from_device_all_layer_physical
    )
    assert "load_to_device_per_layer_physical" not in _Delegating.__dict__

    pool_cls = _make_unified_pool_class()
    pool = pool_cls.__new__(pool_cls)
    assert not hasattr(pool, "slot_page_size")
    idx = torch.arange(0, 128, dtype=torch.int64)  # 2 pages = 7,340,032 bytes

    for layer_id in range(28):
        pool.load_to_device_per_layer_physical(None, idx, idx, layer_id, "kernel")
    dur, layers = StateManager.pop_hicache_l2_load_dur_and_layers()
    stats = StateManager.pop_hicache_l2_load_stats()

    expected_bytes = 2 * 64 * 57344
    assert dur > 0
    assert layers == 1
    assert stats["h2d_load_call_count"] == 1
    assert stats["h2d_load_bytes"] == pytest.approx(expected_bytes)

    with pytest.raises(NotImplementedError):
        pool.load_to_device_per_layer_physical(
            None, idx, idx, 0, "kernel", is_draft=True
        )

    pool.backup_from_device_all_layer_physical(None, idx, idx, "kernel")
    d2h_dur = StateManager.pop_hicache_l2_backup_dur()
    eff_bw = 32e9 * 0.85
    expected_d2h = 4e-6 + expected_bytes / eff_bw
    assert d2h_dur == pytest.approx(expected_d2h, rel=1e-4)


@pytest.mark.parametrize(
    ("row_bytes", "expected_total_bytes"),
    [
        (9216, 36864),  # MiniMax NVFP4 Index K: 2 pages x 2 layers x 9,216 B
        (18432, 73728),  # MiniMax NVFP4 Main KV: 2 pages x 2 layers x 18,432 B
    ],
)
@pytest.mark.parametrize("with_bf16_sched_dtype", [False, True])
def test_page_row_pool_physical_and_logical_accounting(
    monkeypatch, row_bytes, expected_total_bytes, with_bf16_sched_dtype
):
    if with_bf16_sched_dtype:
        sched_cfg = SimpleNamespace(kv_cache_data_type=SimpleNamespace(bytes=2))
        monkeypatch.setattr(
            ConfigManager, "get_scheduler_config", classmethod(lambda cls: sched_cfg)
        )

    class _PageRowPool:
        page_size = 128
        layer_num = 2
        dtype = torch.uint8

        def __init__(self):
            pass

        @property
        def page_bytes(self) -> int:
            return self.layer_num * self.row_bytes

        def get_size_per_token(self) -> int:
            return self.page_bytes // self.page_size

        def _transfer_page_indices(self, host_indices, device_indices, io_backend):
            return (
                host_indices[:: self.page_size] // self.page_size,
                device_indices[:: self.page_size] // self.page_size,
            )

        def load_to_device_per_layer_physical(self, *a, **kw): ...
        def backup_from_device_all_layer_physical(self, *a, **kw): ...

    _PageRowPool.row_bytes = row_bytes
    _install_transport_methods(_PageRowPool)
    pool = _PageRowPool.__new__(_PageRowPool)

    eff_bw = 32e9 * 0.85
    expected_d2h = 4e-6 + expected_total_bytes / eff_bw

    # Physical path receives pre-translated page indices from prepare_transfer_indices.
    page_idx = torch.tensor([0, 1], dtype=torch.int64)
    for layer_id in range(2):
        pool.load_to_device_per_layer_physical(
            None, page_idx, page_idx, layer_id, "kernel"
        )
    phys_dur, phys_layers = StateManager.pop_hicache_l2_load_dur_and_layers()
    phys_stats = StateManager.pop_hicache_l2_load_stats()
    assert phys_dur > 0
    assert phys_layers == 2
    assert phys_stats["h2d_load_bytes"] == pytest.approx(expected_total_bytes)

    pool.backup_from_device_all_layer_physical(None, page_idx, page_idx, "kernel")
    assert StateManager.pop_hicache_l2_backup_dur() == pytest.approx(
        expected_d2h, rel=1e-4
    )

    # Logical path receives token indices (256 tokens = 2 pages) and matches physical bytes.
    token_idx = torch.arange(0, 256, dtype=torch.int64)
    for layer_id in range(2):
        pool.load_to_device_per_layer(None, token_idx, token_idx, layer_id, "kernel")
    StateManager.pop_hicache_l2_load_dur_and_layers()
    log_stats = StateManager.pop_hicache_l2_load_stats()
    assert log_stats["h2d_load_bytes"] == pytest.approx(expected_total_bytes)

    pool.backup_from_device_all_layer(None, token_idx, token_idx, "kernel")
    assert StateManager.pop_hicache_l2_backup_dur() == pytest.approx(
        expected_d2h, rel=1e-4
    )


def test_l2_transfer_engine_outer_layers_restore_and_fence():
    @dataclass
    class _Transfer:
        host_pool: object
        device_pool: object
        host_indices: torch.Tensor
        device_indices: torch.Tensor
        layer_mapper: object = None
        is_draft: bool = False

    class _FakeEngine:
        io_backend = "kernel"
        _h2d_on_current_stream = False

        def submit_host_to_device(
            self,
            transfers,
            *,
            transfer_layer_id_max,
            start_event=None,
            on_layer_done=None,
        ):
            for layer_id in range(transfer_layer_id_max):
                for transfer in transfers:
                    local_id = (
                        transfer.layer_mapper(layer_id)
                        if transfer.layer_mapper is not None
                        else layer_id
                    )
                    if local_id is None:
                        continue
                    transfer.host_pool.load_to_device_per_layer_physical(
                        transfer.device_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                        local_id,
                        self.io_backend,
                        is_draft=transfer.is_draft,
                    )
                if on_layer_done is not None:
                    on_layer_done(layer_id)

    class _LayerPool:
        layer_num = 3
        dtype = torch.bfloat16

        def __init__(self):
            pass

        def get_size_per_token(self) -> float:
            return 12288.0

        def load_to_device_per_layer_physical(self, *a, **kw): ...

    _install_transport_methods(_LayerPool)
    C_L2TransferEngineHook.hook(_FakeEngine)
    engine = _FakeEngine()
    idx = torch.arange(0, 128, dtype=torch.int64)

    # Interleaved hybrid pools map distinct outer layers to identical local ids (0, 1, 2).
    done_layers = []
    engine.submit_host_to_device(
        [
            _Transfer(
                _LayerPool.__new__(_LayerPool),
                None,
                idx,
                idx,
                layer_mapper=lambda l: l // 2 if l % 2 == 0 else None,
            ),
            _Transfer(
                _LayerPool.__new__(_LayerPool),
                None,
                idx,
                idx,
                layer_mapper=lambda l: l // 2 if l % 2 == 1 else None,
            ),
        ],
        transfer_layer_id_max=6,
        on_layer_done=done_layers.append,
    )
    dur, layers, fenced = StateManager.pop_hicache_l2_load_timing()
    assert dur > 0
    assert layers == 6
    assert not fenced
    assert done_layers == [0, 1, 2, 3, 4, 5]

    # Unified envelope pool only loads on layer 0 even with a 28-layer outer loop.
    unified_cls = _make_unified_pool_class()
    unified_pool = unified_cls.__new__(unified_cls)
    engine.submit_host_to_device(
        [_Transfer(unified_pool, None, idx, idx)],
        transfer_layer_id_max=28,
        on_layer_done=lambda _: None,
    )
    u_dur, u_layers, u_fenced = StateManager.pop_hicache_l2_load_timing()
    assert u_dur > 0
    assert u_layers == 1
    assert not u_fenced

    # Whole-transfer restore (on_layer_done=None) must serialize (layers=1) and fence.
    engine.submit_host_to_device(
        [_Transfer(_LayerPool.__new__(_LayerPool), None, idx, idx)],
        transfer_layer_id_max=3,
    )
    r_dur, r_layers, r_fenced = StateManager.pop_hicache_l2_load_timing()
    assert r_dur > 0
    assert r_layers == 1
    assert r_fenced

    # Same-stream copy (_h2d_on_current_stream=True) serializes even with a callback.
    engine._h2d_on_current_stream = True
    engine.submit_host_to_device(
        [_Transfer(_LayerPool.__new__(_LayerPool), None, idx, idx)],
        transfer_layer_id_max=3,
        on_layer_done=lambda _: None,
    )
    s_dur, s_layers, s_fenced = StateManager.pop_hicache_l2_load_timing()
    assert s_dur > 0
    assert s_layers == 1
    assert s_fenced

    # HiCacheController.start_loading marks fenced only when load_fence_stream is set.
    class _FakeController:
        def __init__(self):
            pass

        def terminate_prefetch(self, op):
            return 0, []

        def _storage_hit_query(self, op):
            return [], 0

        def append_host_mem_release(self, host_indices):
            pass

        def start_loading(self):
            return self._ret

    C_HiCacheController.hook(_FakeController)
    ctrl = _FakeController.__new__(_FakeController)
    ctrl.load_fence_stream = object()
    ctrl._ret = -1
    assert ctrl.start_loading() == -1
    assert not StateManager.pop_hicache_l2_load_timing()[2]
    ctrl._ret = 0
    assert ctrl.start_loading() == 0
    assert StateManager.pop_hicache_l2_load_timing()[2]


@pytest.mark.parametrize(
    (
        "prev_ready",
        "upstream",
        "stage_dur",
        "load_dur",
        "layers",
        "load_start",
        "exp_ready",
        "exp_vis",
    ),
    [
        # Compute-bound layer-wise overlap: visible stall = load / L
        (0.0, 0.0, 0.020, 0.007, 28, None, 10.020 + 0.007 / 28, 0.007 / 28),
        # H2D-bound layer-wise overlap: ready = now + load + fwd / L
        (0.0, 0.0, 0.015, 0.022, 28, None, 10.022 + 0.015 / 28, 0.007 + 0.015 / 28),
        # Zero compute duration still waits for full L2 load completion
        (0.0, 0.0, 0.0, 0.028, 28, None, 10.028, 0.028),
        # Single-shot all-layer pool (L=1): fully serialized
        (0.0, 0.0, 0.020, 0.007, 1, None, 10.027, 0.007),
        # Unfenced load hidden behind prior forward
        (10.010, 0.0, 0.015, 0.022, 28, None, 10.025, 0.0),
        # Fenced behind prior forward (overlap schedule): H2D starts at prev_ready
        (
            10.010,
            0.0,
            0.015,
            0.022,
            28,
            10.010,
            10.032 + 0.015 / 28,
            0.007 + 0.015 / 28,
        ),
        # Fenced behind prior forward but still hidden behind PP upstream activation
        (10.005, 10.025, 0.010, 0.015, 14, 10.005, 10.035, 0.0),
    ],
)
def test_compute_pipelined_step_timing(
    prev_ready, upstream, stage_dur, load_dur, layers, load_start, exp_ready, exp_vis
):
    ready, vis = compute_pipelined_step_timing(
        now=10.0,
        prev_ready_at=prev_ready,
        upstream_ready_at=upstream,
        stage_duration=stage_dur,
        load_duration=load_dur,
        load_layers=layers,
        load_start=load_start,
    )
    assert ready == pytest.approx(exp_ready)
    assert vis == pytest.approx(exp_vis)


def test_compute_pipelined_step_timing_attn_dp_sync(monkeypatch):
    def _run_two_ranks(rank0_kwargs, rank1_kwargs):
        barrier = threading.Barrier(2, timeout=2.0)
        inbox = {}
        call_counts = [0, 0]

        def _make_sync(rank):
            def _sync(base_ready_at: float, ready_at: float) -> tuple[float, float]:
                call_counts[rank] += 1
                inbox[rank] = (base_ready_at, ready_at)
                barrier.wait()
                b0, r0 = inbox[0]
                b1, r1 = inbox[1]
                return max(b0, b1), max(r0, r1)

            return _sync

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(
                compute_pipelined_step_timing,
                **rank0_kwargs,
                sync_deadlines_fn=_make_sync(0),
            )
            f1 = pool.submit(
                compute_pipelined_step_timing,
                **rank1_kwargs,
                sync_deadlines_fn=_make_sync(1),
            )
            return f0.result(timeout=3.0), f1.result(timeout=3.0), call_counts

    # Asymmetric load across Attention-DP ranks: single collective, no deadlock.
    r0, r1, counts = _run_two_ranks(
        dict(
            now=10.0,
            prev_ready_at=0.0,
            upstream_ready_at=0.0,
            stage_duration=0.015,
            load_duration=0.022,
            load_layers=28,
        ),
        dict(
            now=10.0,
            prev_ready_at=0.0,
            upstream_ready_at=0.0,
            stage_duration=0.015,
            load_duration=0.0,
            load_layers=1,
        ),
    )
    assert counts == [1, 1]
    assert r0 == pytest.approx(r1)
    assert r0[0] == pytest.approx(10.022 + 0.015 / 28)
    assert r0[1] == pytest.approx(0.007 + 0.015 / 28)

    # Cross-rank launch skew with zero load must not fabricate visible_load.
    r0, r1, counts = _run_two_ranks(
        dict(
            now=10.000,
            prev_ready_at=0.0,
            upstream_ready_at=0.0,
            stage_duration=0.015,
            load_duration=0.0,
            load_layers=1,
        ),
        dict(
            now=10.003,
            prev_ready_at=0.0,
            upstream_ready_at=0.0,
            stage_duration=0.015,
            load_duration=0.0,
            load_layers=1,
        ),
    )
    assert counts == [1, 1]
    assert r0 == pytest.approx((10.018, 0.0))
    assert r1 == pytest.approx((10.018, 0.0))

    # Verify AttentionDPTimingCoordinator.shared_step_deadlines packs both into one MAX.
    coord = AttentionDPTimingCoordinator.__new__(AttentionDPTimingCoordinator)
    cpu_group = object()
    coord.tp_group = SimpleNamespace(cpu_group=cpu_group)
    seen = []

    def _fake_all_reduce(tensor, op=None, group=None):
        seen.append((tensor.clone(), op, group))
        tensor[0] = max(tensor[0].item(), 10.020)
        tensor[1] = max(tensor[1].item(), 10.035)

    monkeypatch.setattr(forward_timing.dist, "all_reduce", _fake_all_reduce)
    synced_base, synced_ready = coord.shared_step_deadlines(10.015, 10.025)
    assert len(seen) == 1
    assert seen[0][0].tolist() == pytest.approx([10.015, 10.025])
    assert seen[0][1] is forward_timing.dist.ReduceOp.MAX
    assert seen[0][2] is cpu_group
    assert (synced_base, synced_ready) == pytest.approx((10.020, 10.035))


@pytest.mark.parametrize(
    ("fwd_s", "load_s", "layers", "exp_ms"),
    [
        (0.020, 0.007, 28, 20.25),
        (0.015, 0.022, 28, 22.0 + 15.0 / 28),
        (0.020, 0.007, 1, 27.0),
        (0.020, 0.0, 1, 20.0),
    ],
)
def test_profile_metrics_use_visible_l2_load_latency(
    tmp_path, monkeypatch, fwd_s, load_s, layers, exp_ms
):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(
        ConfigManager, "ignore_cpu_overhead", classmethod(lambda cls: True)
    )
    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.scheduler.is_pp_rank_zero",
        lambda: True,
    )

    if importlib.util.find_spec("sglang") is None:
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.disaggregation",
            "sglang.srt.disaggregation.mode",
            "sglang.srt.managers",
            "sglang.srt.managers.io_struct",
        ):
            mod = ModuleType(name)
            mod.__path__ = []
            if name.endswith("mode"):
                mod.DisaggregationMode = SimpleNamespace(
                    PREFILL="prefill", DECODE="decode", NULL="null"
                )
            elif name.endswith("io_struct"):
                mod.ProfileReqOutput = lambda success, message: SimpleNamespace(
                    success=success, message=message
                )
            monkeypatch.setitem(sys.modules, name, mod)

    class ProfileReq:
        req_type = SimpleNamespace(name="STOP_PROFILE")

    class _FakeScheduler:
        def _create_generation_req(self, *args, **kwargs):
            return None

        def init_req_max_new_tokens(self, *args, **kwargs):
            return None

        def get_new_batch_prefill(self):
            return None

        def get_new_prebuilt_batch(self):
            return None

        def run_batch(self, batch):
            return None

        def process_batch_result(self, batch, result):
            if result.copy_done is not None:
                result.copy_done.synchronize()
            batch.reqs[0].output_ids.append(1)

        def process_disagg_prefill_transfer_queue(self):
            return list(getattr(self, "_done_disagg_reqs", ()))

        def _prefetch_kvcache(self, *args, **kwargs):
            return getattr(self, "_prefetch_ret", True)

        def init_request_dispatcher(self):
            self._request_dispatcher = SimpleNamespace(
                _mapping={ProfileReq: lambda req: None}
            )

    monkeypatch.setattr(C_SchedulerHook, "SIM_MODE", SimulationMode.OFFLINE)
    C_SchedulerHook.hook(_FakeScheduler)
    C_SchedulerHook.ITERATION_STATS.clear()
    request_stats_manager.reset()

    sched = _FakeScheduler.__new__(_FakeScheduler)
    sched.server_args = SimpleNamespace(disaggregation_mode="null")
    sched.sim_draft_distribution = SimpleNamespace(enabled=False)
    sched.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(simulation_predictor=None, simulation_ready_at=0.0)
    )
    sched.init_request_dispatcher()

    req_stats = request_stats_manager.get_req_stats("r0")
    req_stats.rid = "r0"
    req_stats.input_length = 128
    req_stats.output_length = 1
    req_stats.created_time = 0.0
    req_stats.queue_start = 0.0
    req_stats.queue_end = 0.0
    req_stats.last_event_time = 0.0

    ready_at, visible_load = compute_pipelined_step_timing(
        now=0.0,
        prev_ready_at=0.0,
        upstream_ready_at=0.0,
        stage_duration=fwd_s,
        load_duration=load_s,
        load_layers=layers,
    )
    timing = ForwardTiming(
        batch=ScheduleBatch([ScheduleRequest(128, 0)], prefill=True, prefill_count=1),
        duration=fwd_s,
        ready_at=ready_at,
        prediction_cost=0.0,
        mode=SimulationMode.OFFLINE,
        load_duration=load_s,
        visible_load=visible_load,
        ignore_cpu_overhead=True,
    )
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rid="r0", output_ids=[])],
        forward_mode=SimpleNamespace(is_decode=lambda: False),
    )
    result = SimpleNamespace(
        simulation_timing=timing,
        copy_done=None,
        simulation_l2_stats={},
        simulation_preprocess=0.0,
    )
    sched.process_batch_result(batch, result)
    out = sched._request_dispatcher._mapping[ProfileReq](ProfileReq())
    assert out.success

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    iter_row = json.loads((tmp_path / "iteration.jsonl").read_text().splitlines()[0])

    assert iter_row["l2_load_latency"] == pytest.approx(load_s)
    assert iter_row["l2_visible_load_latency"] == pytest.approx(visible_load)
    assert metrics["mean_ttft_ms"] == pytest.approx(exp_ms)
    assert metrics["avg_iter_latency_ms"] == pytest.approx(exp_ms)
    assert metrics["avg_iters_per_req"] == pytest.approx(1.0)

    # Legacy iteration records without l2_visible_load_latency fall back to l2_load_latency.
    legacy = calc_iteration_metrics(
        [{"forward_latency": 0.020, "l2_load_latency": 0.007, "cpu_overhead": 0.0}]
    )
    assert legacy["avg_iter_latency_ms"] == pytest.approx(27.0)

    if (layers, fwd_s) == (28, 0.020):
        # SGLangBenchmarkRunner calls start_profile() at both pass start and pass end:
        # the closing call must drain the 3-tick D2H -> L3 backup + ACK pipeline
        # (unless multi-stage PP relays ProfileReq across stages), exclude
        # undispatched RequestStats placeholders (created_time < 0), and clear profile_active.
        backup_stage = [0]
        l3_committed = []

        def _step_hicache_pipeline(should_retry_storage_prefetch=True):
            assert should_retry_storage_prefetch is False
            backup_stage[0] += 1
            if backup_stage[0] == 3:
                l3_committed.append("final_batch_page")

        sched._process_hicache_events = _step_hicache_pipeline
        start_req = SimpleNamespace(req_type=SimpleNamespace(name="START_PROFILE"))
        handler = sched._request_dispatcher._mapping[ProfileReq]
        assert handler(start_req).success
        assert C_SchedulerHook.REQ_DISPATCHER.profile_active is True
        # A duplicate START_PROFILE before any request runs stays in starting state.
        assert handler(start_req).success
        assert C_SchedulerHook.REQ_DISPATCHER.profile_active is True
        assert l3_committed == []

        request_stats_manager.get_req_stats("__storage_hit_query__")
        real = request_stats_manager.get_req_stats("r1")
        real.rid = "r1"
        real.input_length = 64
        real.output_length = 1
        real.created_time = 2.0
        real.queue_start = 2.0
        real.queue_end = 2.0
        real.last_event_time = 2.01
        real.gen_token_latencies = [0.01]

        assert handler(start_req).success
        assert C_SchedulerHook.REQ_DISPATCHER.profile_active is False
        assert l3_committed == ["final_batch_page"]
        exported = [
            json.loads(line)
            for line in (tmp_path / "request.jsonl").read_text().splitlines()
        ]
        assert [row["rid"] for row in exported] == ["r1"]
        assert exported[0]["created_time"] == pytest.approx(0.0)

        backup_stage[0] = 0
        pp_local_flushes = []
        sched.pp_group = SimpleNamespace(world_size=2)
        sched.tree_cache = SimpleNamespace(
            host_memory_mode="cache",
            buffer_pipeline=SimpleNamespace(
                flush_pending_writes=lambda: pp_local_flushes.append("buf_flush")
            ),
            writing_check=lambda write_back=False: pp_local_flushes.append(
                f"writing_check:{write_back}"
            ),
            cache_controller=SimpleNamespace(
                handle_backup_operation=lambda: pp_local_flushes.append("drain_backup")
            ),
        )
        # Non-zero PP stages have no dispatched_stats; running a batch still marks
        # the active profile pass so a closing START_PROFILE flushes local backups.
        assert handler(start_req).success
        assert C_SchedulerHook.REQ_DISPATCHER.profile_active is True
        sched.process_batch_result(batch, result)
        assert "buf_flush" in pp_local_flushes
        pp_local_flushes.clear()
        assert handler(start_req).success
        assert C_SchedulerHook.REQ_DISPATCHER.profile_active is False
        assert backup_stage[0] == 0
        assert pp_local_flushes == ["writing_check:True", "drain_backup"]
        assert (
            sched._prefetch_kvcache(
                SimpleNamespace(rid="r_pp_ticket", prefix_len=256, host_hit_length=64)
            )
            is True
        )
        ticket_stats = request_stats_manager.get_req_stats("r_pp_ticket")
        assert (ticket_stats.recv_device_hit_len, ticket_stats.recv_host_hit_len) == (
            256,
            64,
        )

        l3_clock_calls = []
        sched.enable_hicache_storage = True
        sched.running_batch = SimpleNamespace(reqs=[])
        sched.running_mbs = [SimpleNamespace(is_empty=lambda: True)]
        sched.waiting_queue = []
        sched.disagg_decode_prealloc_queue = None
        sched.disagg_decode_transfer_queue = None
        sched.tree_cache.cache_controller.enable_storage = True
        sched.tree_cache.cache_controller.storage_backend = SimpleNamespace(
            on_offline_clock=lambda clock, **kw: l3_clock_calls.append((clock, kw))
        )
        sched.mbs = [None, None]
        sched.get_new_batch_prefill()
        assert l3_clock_calls[-1][1]["sync_from_pp_zero"] is False

        # Disaggregated prefill retires requests in process_disagg_prefill_transfer_queue;
        # flush buffer_only staged writes only when transferred requests retire.
        pp_local_flushes.clear()
        sched._done_disagg_reqs = []
        assert sched.process_disagg_prefill_transfer_queue() == []
        assert pp_local_flushes == []
        sched._done_disagg_reqs = ["pd_done_0"]
        assert sched.process_disagg_prefill_transfer_queue() == ["pd_done_0"]
        assert pp_local_flushes == ["buf_flush"]

        # In-flight overlap steps (inflight_steps) or pending disagg prefill transfers
        # must prevent both premature OFFLINE idle jumps and 5ms waits_without_batch steps.
        StateManager.set_global_clock(0.1)
        C_SchedulerHook.REQ_DISPATCHER.future_queue = [(5.0, 0, object())]
        try:
            sched.inflight_steps = [object()]
            sched.waiting_queue = [object()]
            sched.get_new_batch_prefill()
            assert StateManager.get_global_clock() == pytest.approx(0.1)
            sched.waiting_queue = []
            sched.get_new_batch_prefill()
            assert StateManager.get_global_clock() == pytest.approx(0.1)
            sched.inflight_steps = []
            sched.disagg_prefill_transfer_queue = [object()]
            sched.get_new_batch_prefill()
            assert StateManager.get_global_clock() == pytest.approx(0.1)
            sched.disagg_prefill_transfer_queue = []
            sched.get_new_batch_prefill()
            assert StateManager.get_global_clock() == pytest.approx(5.0 + 1e-6)
        finally:
            C_SchedulerHook.REQ_DISPATCHER.future_queue.clear()
            StateManager.set_global_clock(0.0)

        # Non-zero PP stages sync from PP0 only after all microbatches and
        # pending buffer/cache writes have drained on that stage.
        with monkeypatch.context() as pp_mp:
            pp_mp.setattr(
                "sglang_simulator.simulation.sglang.scheduler.is_pp_rank_zero",
                lambda: False,
            )
            l3_clock_calls.clear()
            sched.tree_cache.buffer_pipeline.pending_write_queue = ["pending_intent"]
            sched.get_new_batch_prefill()
            assert l3_clock_calls == []
            sched.tree_cache.buffer_pipeline.pending_write_queue = []
            sched.mbs = [object(), None]
            sched.get_new_batch_prefill()
            assert l3_clock_calls == []
            sched.mbs = [None, None]
            sched.get_new_batch_prefill()
            assert l3_clock_calls[-1][1]["sync_from_pp_zero"] is True
            l3_clock_calls.clear()
            sched.get_new_prebuilt_batch()
            assert l3_clock_calls[-1][1]["sync_from_pp_zero"] is True


@pytest.mark.parametrize(
    ("io_backend", "expected_visible_load"),
    [
        # Kernel-backend H2D shares GPU SMs with forward_stream and does not hide
        # layer-by-layer behind compute.
        ("kernel", 0.014),
        # Direct DMA overlaps layer-by-layer with forward compute (load / L).
        ("direct", 0.014 / 28),
    ],
)
def test_model_runner_l2_load_pipelining_by_io_backend(
    monkeypatch, io_backend, expected_visible_load
):
    if importlib.util.find_spec("sglang") is None:
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.layers",
            "sglang.srt.layers.logits_processor",
            "sglang.srt.model_executor",
            "sglang.srt.model_executor.forward_batch_info",
            "sglang.srt.model_executor.model_runner",
        ):
            mod = ModuleType(name)
            mod.__path__ = []
            if name.endswith("logits_processor"):
                mod.LogitsProcessorOutput = lambda next_token_logits: SimpleNamespace(
                    next_token_logits=next_token_logits
                )
            elif name.endswith("forward_batch_info"):
                mod.PPProxyTensors = lambda tensors: SimpleNamespace(tensors=tensors)
            elif name.endswith("model_runner"):
                mod.ModelRunnerOutput = lambda **kwargs: SimpleNamespace(**kwargs)
            monkeypatch.setitem(sys.modules, name, mod)
    else:
        from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
            install_load_utils_stub,
        )

        install_load_utils_stub()

    class _FakeRunner:
        def load_model(self):
            pass

        def forward(self, forward_batch, *args, **kwargs):
            raise AssertionError("unhooked forward")

        def sample(self, *args, **kwargs):
            raise AssertionError("unhooked sample")

        def init_cuda_graphs(self):
            pass

        def init_piecewise_cuda_graphs(self):
            pass

        def init_device_graphs(self):
            pass

        def init_memory_pool(self, *args, **kwargs):
            pass

        def initialize_jit_dir(self):
            pass

    C_ModelRunnerHook.hook(_FakeRunner)
    runner = _FakeRunner()
    runner.device = "cpu"
    runner.server_args = SimpleNamespace(hicache_io_backend=io_backend)
    runner.simulation_predictor = SimpleNamespace(predict_step=lambda batches: 0.040)
    runner.simulation_coordinator = ForwardTimingCoordinator()
    runner.simulation_ready_at = 10.050
    runner.simulation_mode = SimulationMode.OFFLINE
    runner.simulation_ignore_cpu_overhead = True
    runner.simulation_pp_rank = 0
    runner.simulation_pp_size = 1
    runner.simulation_num_proposed_drafts = 0
    runner.pp_group = SimpleNamespace(is_last_rank=True)

    StateManager.set_global_clock(10.0)
    for layer_id in range(28):
        StateManager.inc_hicache_l2_load_dur(0.014 / 28, layer_id=layer_id)
    StateManager.mark_hicache_l2_load_fenced()

    batch = SimpleNamespace(
        batch_size=1,
        forward_mode=SimpleNamespace(is_extend=lambda: True, is_decode=lambda: False),
        extend_seq_lens_cpu=[128],
        extend_prefix_lens_cpu=[0],
        simulation_prefill_count=1,
    )
    out = runner.forward(batch)
    timing = out.logits_output.simulation_timing

    assert timing.load_duration == pytest.approx(0.014)
    assert timing.visible_load == pytest.approx(expected_visible_load)
    assert timing.ready_at == pytest.approx(10.050 + 0.040 + expected_visible_load)
