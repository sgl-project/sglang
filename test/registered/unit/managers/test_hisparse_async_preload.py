"""Unit tests for HiSparse async side-stream short-request preload.

Target upstream path: test/registered/unit/managers/test_hisparse_async_preload.py
"""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.admit_cap import DecodeAdmitCap
from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeStream:
    def __init__(self, name: str, log: list[tuple]) -> None:
        self.name = name
        self.log = log

    def wait_event(self, event: _FakeEvent) -> None:
        self.log.append(("wait_event", self.name, event.name))

    def wait_stream(self, other: _FakeStream) -> None:
        self.log.append(("wait_stream", self.name, other.name))

    def synchronize(self) -> None:
        self.log.append(("stream_sync", self.name))


class _FakeEvent:
    _counter = 0

    def __init__(
        self, log: list[tuple], *, ready: bool = False, name: str | None = None
    ):
        _FakeEvent._counter += 1
        self.name = name or f"ev{_FakeEvent._counter}"
        self.log = log
        self.ready = ready

    def record(self, stream: _FakeStream | None = None) -> None:
        sname = stream.name if stream is not None else "current"
        self.log.append(("event_record", self.name, sname))

    def wait(self, stream: _FakeStream | None = None) -> None:
        sname = stream.name if stream is not None else "current"
        self.log.append(("event_wait", self.name, sname))

    def query(self) -> bool:
        self.log.append(("event_query", self.name, self.ready))
        return self.ready

    def synchronize(self) -> None:
        self.log.append(("event_sync", self.name))
        self.ready = True


class _FakeReq(FakeReq):
    def __init__(self, rid: str, req_pool_idx: int, kv_allocated_len: int):
        super().__init__(
            rid=rid,
            kv=SimpleNamespace(
                req_pool_idx=req_pool_idx,
                kv_allocated_len=kv_allocated_len,
                restore_done_event=None,
                kv_committed_len=None,
            ),
            hisparse_staging=False,
            hisparse_preload_event=None,
            retracted_stain=False,
            last_node=None,
            origin_input_ids=[1] * max(1, kv_allocated_len),
        )

    def finished(self) -> bool:
        return False

    def init_next_round_input(self, _tree_cache) -> None:
        pass


@contextlib.contextmanager
def _stream_ctx(stream: _FakeStream, log: list[tuple]):
    log.append(("enter_stream", stream.name))
    try:
        yield
    finally:
        log.append(("exit_stream", stream.name))


class TestHiSparseAsyncPreload(unittest.TestCase):
    def setUp(self) -> None:
        _FakeEvent._counter = 0

    def _make_coordinator(self, log: list[tuple], *, is_m3: bool = False):
        """Construct a real HiSparseCoordinator via __init__ on CPU with stub pools."""
        stream_names = iter(["staging", "preload", "backup"])
        cur_stream = _FakeStream("schedule", log)
        fake_dev_mod = SimpleNamespace(
            Stream=lambda: _FakeStream(next(stream_names), log),
            Event=lambda: _FakeEvent(log),
            current_stream=lambda: cur_stream,
            stream=lambda s: _stream_ctx(s, log),
        )

        req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(64, dtype=torch.int64).reshape(4, 16),
            row_width=16,
            max_context_len=16,
        )

        device_pool = SimpleNamespace(
            layer_num=2,
            start_layer=2 if is_m3 else 0,
            end_layer=4 if is_m3 else 2,
            page_size=4,
            size=16,
            host_capacity_tokens=None,
            index_kpool=1,
            kv_cache_dim=4,
            head_num=1,
            bytes_per_token_k=8,
            get_device_pool_infos=lambda: [SimpleNamespace(buffer_info=None)],
            translate_loc_from_full_to_compressed=lambda locs: locs,
            full_to_hisparse_device_index_mapping=torch.zeros(64, dtype=torch.int64),
        )
        if is_m3:
            kvcache = MagicMock(spec=MiniMaxSparseKVPool)
            kvcache.main_pool = device_pool
        else:
            kvcache = device_pool

        allocator = MagicMock(spec=HiSparseTokenToKVPoolAllocator)
        allocator.compress_ratio = 1
        allocator.get_kvcache.return_value = kvcache
        allocator.get_hisparse_kvcache.return_value = device_pool

        fake_host_pool = MagicMock()
        fake_host_pool.token_stride_size = 8

        with (
            patch(
                "sglang.srt.managers.hisparse_coordinator.device_module", fake_dev_mod
            ),
            patch("torch.distributed.get_world_size", return_value=1),
            patch(
                "sglang.srt.managers.hisparse_coordinator.MLATokenToKVPoolHost",
                return_value=fake_host_pool,
            ),
            patch(
                "sglang.srt.managers.hisparse_coordinator.HiSparseMHATokenToKVPoolHost",
                return_value=fake_host_pool,
            ),
        ):
            coord = HiSparseCoordinator(
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                top_k=4,
                device_buffer_size=8,
                device="cpu",
                tp_group=None,
                num_draft_tokens=0,
            )

        # Reset counter after __init__'s _backup_done_event allocation.
        _FakeEvent._counter = 0
        return coord, fake_dev_mod

    def test_preload_stream_event_ordering_and_record_stream(self) -> None:
        """Verify schedule -> preload_stream handoff, per-layer loads, record_stream."""
        log: list[tuple] = []
        coord, fake_dev_mod = self._make_coordinator(log, is_m3=False)
        coord.mem_pool_host.load_to_device_per_layer.side_effect = (
            lambda _dev, _h, _d, layer_id, io_backend: log.append(
                ("load_layer", layer_id, io_backend)
            )
        )

        # Simulate CUDA index tensors to verify record_stream(preload_stream) calls.
        class _FakeCudaTensor:
            def __init__(self, name: str):
                self.name = name
                self.is_cuda = True

            def record_stream(self, stream: _FakeStream) -> None:
                log.append(("record_stream", self.name, stream.name))

        coord.req_to_host_pool = MagicMock()
        coord.req_to_device_buffer = MagicMock()
        coord.req_to_host_pool.__getitem__.return_value = _FakeCudaTensor("host_idx")
        coord.req_to_device_buffer.__getitem__.return_value = _FakeCudaTensor("dev_idx")

        req = _FakeReq("r0", 0, 4)
        with patch(
            "sglang.srt.managers.hisparse_coordinator.device_module", fake_dev_mod
        ):
            coord._preload_to_device_buffer(req)
            self.assertIsNotNone(req.hisparse_preload_event)
            coord.finish_preload(req)
            self.assertIsNone(req.hisparse_preload_event)

        self.assertEqual(
            log,
            [
                ("event_record", "ev1", "current"),
                ("enter_stream", "preload"),
                ("event_wait", "ev1", "preload"),
                ("load_layer", 0, "kernel"),
                ("load_layer", 1, "kernel"),
                ("event_record", "ev2", "preload"),
                ("record_stream", "host_idx", "preload"),
                ("record_stream", "dev_idx", "preload"),
                ("exit_stream", "preload"),
                ("wait_event", "schedule", "ev2"),
            ],
        )

    def test_preload_m3_layer_range_on_preload_stream(self) -> None:
        """MiniMax M3 uses [start_layer, end_layer) inside preload_stream."""
        log: list[tuple] = []
        coord, fake_dev_mod = self._make_coordinator(log, is_m3=True)
        coord.mem_pool_host.load_to_device_per_layer.side_effect = (
            lambda _dev, _h, _d, layer_id, io_backend: log.append(
                ("load_layer", layer_id, io_backend)
            )
        )

        req = _FakeReq("m3", 0, 4)
        with patch(
            "sglang.srt.managers.hisparse_coordinator.device_module", fake_dev_mod
        ):
            coord._preload_to_device_buffer(req)

        self.assertEqual(
            [e for e in log if e[0] == "load_layer"],
            [("load_layer", 2, "kernel"), ("load_layer", 3, "kernel")],
        )
        self.assertIsNotNone(req.hisparse_preload_event)

    def test_preload_zero_tokens_skips_stream(self) -> None:
        """Zero host tokens clear preload event without launching on preload_stream."""
        log: list[tuple] = []
        coord, fake_dev_mod = self._make_coordinator(log, is_m3=False)
        req = _FakeReq("empty", 0, 0)
        with patch(
            "sglang.srt.managers.hisparse_coordinator.device_module", fake_dev_mod
        ):
            coord._preload_to_device_buffer(req)
        self.assertIsNone(req.hisparse_preload_event)
        self.assertEqual(log, [])

    def test_release_request_synchronizes_event_before_device_and_host_free(
        self,
    ) -> None:
        """Release syncs only the request event before freeing device and host slots."""
        log: list[tuple] = []
        coord, _ = self._make_coordinator(log, is_m3=False)
        coord.req_device_buffer_size[0] = 4
        coord.req_device_buffer_token_locs[:, 0, :4] = torch.tensor(
            [10, 11, 12, 13], dtype=torch.int32
        )
        coord.req_to_host_pool_allocated_len[0] = 4
        coord.token_to_kv_pool_allocator.free_hisparse_indices.side_effect = (
            lambda locs: log.append(("free_device", locs.tolist()))
        )
        coord.mem_pool_host.allocated_host_indices.return_value = torch.tensor(
            [20, 21, 22, 23], dtype=torch.int64
        )
        coord.mem_pool_host.free.side_effect = lambda locs: log.append(
            ("free_host", locs.tolist())
        )

        ev = _FakeEvent(log, ready=False, name="req0_preload_ev")
        req = _FakeReq("r0", 0, 4)
        req.hisparse_preload_event = ev

        coord.release_request(req)

        self.assertIsNone(req.hisparse_preload_event)
        self.assertIn(("event_sync", "req0_preload_ev"), log)
        self.assertNotIn(("stream_sync", "preload"), log)
        sync_pos = log.index(("event_sync", "req0_preload_ev"))
        dev_free_pos = log.index(("free_device", [10, 11, 12, 13]))
        host_free_pos = log.index(("free_host", [20, 21, 22, 23]))
        self.assertLess(sync_pos, dev_free_pos)
        self.assertLess(sync_pos, host_free_pos)

    def test_hisparse_preloads_ready_tp_cp_and_pp_consensus(self) -> None:
        """Readiness enforces TP/CP MIN consensus and bypasses PP collectives."""
        log: list[tuple] = []
        waiting = IndexedReqList(ListKind.WAITING)
        r0 = _FakeReq("r0_slow", 0, 8192)
        r1 = _FakeReq("r1_long", 1, 16384)
        r2 = _FakeReq("r2_fast", 2, 1024)
        r0.hisparse_preload_event = _FakeEvent(log, ready=False, name="ev_slow")
        r2.hisparse_preload_event = _FakeEvent(log, ready=True, name="ev_fast")
        move([r0, r1, r2], waiting)

        sched = SimpleNamespace(
            waiting_queue=waiting,
            attn_tp_cpu_group="fake_tp_group",
            attn_cp_cpu_group="fake_cp_group",
        )

        seen_groups: list[str] = []

        def fake_all_reduce_tp_cp_agree(tensor, op, group):
            seen_groups.append(group)
            tensor.copy_(torch.minimum(tensor, torch.tensor([0, 1], dtype=torch.int32)))

        with (
            patch(
                "sglang.srt.disaggregation.decode.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            patch("torch.distributed.get_world_size", return_value=2),
            patch(
                "torch.distributed.all_reduce", side_effect=fake_all_reduce_tp_cp_agree
            ),
        ):
            ready = SchedulerDisaggregationDecodeMixin._hisparse_preloads_ready(sched)
        self.assertEqual(seen_groups, ["fake_tp_group", "fake_cp_group"])
        self.assertEqual(ready, {id(r2)})

        def fake_all_reduce_cp_lag(tensor, op, group):
            if group == "fake_cp_group":
                tensor.zero_()

        with (
            patch(
                "sglang.srt.disaggregation.decode.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_reduce", side_effect=fake_all_reduce_cp_lag),
        ):
            ready = SchedulerDisaggregationDecodeMixin._hisparse_preloads_ready(sched)
        self.assertEqual(ready, set())

        with (
            patch(
                "sglang.srt.disaggregation.decode.get_parallel",
                return_value=SimpleNamespace(pp_size=2),
            ),
            patch(
                "torch.distributed.all_reduce",
                side_effect=AssertionError("PP must not run all_reduce here"),
            ),
        ):
            ready = SchedulerDisaggregationDecodeMixin._hisparse_preloads_ready(sched)
        self.assertEqual(ready, {id(r0), id(r2)})

    def _make_selector_scheduler(
        self,
        waiting_reqs: list,
        *,
        enable_hisparse: bool | None,
        admit_cap: DecodeAdmitCap | None = None,
        ready_ids: set[int] | None = None,
    ):
        waiting = IndexedReqList(ListKind.WAITING)
        running = IndexedReqList(ListKind.DECODING)
        move(waiting_reqs, waiting)

        sched = SimpleNamespace(
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            waiting_queue=waiting,
            running_reqs=running,
            enable_priority_scheduling=False,
            req_to_token_pool=SimpleNamespace(size=16, resident_row_lifecycle=None),
            get_max_running_requests=lambda: 16,
            disagg_decode_admit_cap=admit_cap,
            tree_cache=None,
            token_to_kv_pool_allocator=None,
            model_config=None,
            spec_algorithm=None,
            device="cpu",
            sampling_params_pool=MagicMock(),
            hisparse_coordinator=MagicMock(),
            _hisparse_preloads_ready=lambda: set() if ready_ids is None else ready_ids,
        )
        if enable_hisparse is not None:
            sched.enable_hisparse = enable_hisparse
        return sched

    def test_get_new_prebuilt_batch_admit_cap_does_not_leak_exemption(self) -> None:
        """Ready req behind an exempt preloading head must not steal cap exemption."""
        now = [0.0]
        cap = DecodeAdmitCap(
            k=1, max_wait_s=0.005, sync_groups=(), log_stats=False, clock=lambda: now[0]
        )
        running_req = _FakeReq("run0", 0, 1024)
        req_a = _FakeReq("req_a_exempt_preloading", 1, 1024)
        req_b = _FakeReq("req_b_new_ready", 2, 16384)
        req_a.hisparse_preload_event = _FakeEvent([], ready=False, name="ev_a")

        cap.allowance(waiting_queue=[req_a], running_reqs=[running_req], free_slots=15)
        cap.on_admitted([])
        now[0] = 0.006

        sched = self._make_selector_scheduler(
            [req_a, req_b],
            enable_hisparse=True,
            admit_cap=cap,
            ready_ids=set(),
        )
        running_batch = SimpleNamespace(batch_size=lambda: 1, reqs=[running_req])

        with (
            patch(
                "sglang.srt.disaggregation.decode.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1,
                    disaggregation_decode_enable_radix_cache=False,
                ),
            ),
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                side_effect=AssertionError(
                    "Must not admit req_b using req_a exemption"
                ),
            ),
        ):
            batch = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
                sched, running_batch
            )

        self.assertIsNone(batch)
        self.assertEqual(cap._stats.guard_admitted, 0)
        self.assertEqual([r.rid for r in sched.waiting_queue], [req_a.rid, req_b.rid])

    def test_get_new_prebuilt_batch_disabled_hisparse_missing_attr_and_mock_req(
        self,
    ) -> None:
        """Fixtures omitting enable_hisparse and using MagicMock reqs must not fail."""
        mock_req = MagicMock(rid="mock_0", owner_list=None)
        mock_req.kv.restore_done_event = None
        mock_req.kv.kv_committed_len = None

        sched = self._make_selector_scheduler(
            [mock_req],
            enable_hisparse=None,
            admit_cap=None,
        )
        running_batch = SimpleNamespace(batch_size=lambda: 0, reqs=[])
        fake_batch = MagicMock()

        with (
            patch(
                "sglang.srt.disaggregation.decode.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1,
                    disaggregation_decode_enable_radix_cache=False,
                ),
            ),
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                return_value=fake_batch,
            ),
            patch("sglang.srt.disaggregation.decode.set_time_batch"),
        ):
            batch = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
                sched, running_batch
            )

        self.assertIs(batch, fake_batch)
        sched.hisparse_coordinator.finish_preload.assert_not_called()

    def test_get_new_prebuilt_batch_skips_unready_and_finishes_ready_preload(
        self,
    ) -> None:
        """Without admit_cap, ready requests proceed while unready ones stay queued."""
        log: list[tuple] = []
        r0 = _FakeReq("r0_preloading", 0, 8192)
        r1 = _FakeReq("r1_long_no_preload", 1, 16384)
        r2 = _FakeReq("r2_preload_ready", 2, 1024)
        r0.hisparse_preload_event = _FakeEvent(log, ready=False, name="ev0")
        r2.hisparse_preload_event = _FakeEvent(log, ready=True, name="ev2")

        sched = self._make_selector_scheduler(
            [r0, r1, r2],
            enable_hisparse=True,
            admit_cap=None,
            ready_ids={id(r2)},
        )
        running_batch = SimpleNamespace(batch_size=lambda: 0, reqs=[])
        admitted_captured: list = []

        def fake_init_new(reqs, *_a, **_k):
            admitted_captured.extend(reqs)
            return MagicMock()

        with (
            patch(
                "sglang.srt.disaggregation.decode.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1,
                    disaggregation_decode_enable_radix_cache=False,
                ),
            ),
            patch(
                "sglang.srt.disaggregation.decode.ScheduleBatch.init_new",
                side_effect=fake_init_new,
            ),
            patch("sglang.srt.disaggregation.decode.set_time_batch"),
        ):
            batch = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(
                sched, running_batch
            )

        self.assertIsNotNone(batch)
        self.assertEqual(
            [r.rid for r in admitted_captured],
            ["r1_long_no_preload", "r2_preload_ready"],
        )
        self.assertEqual([r.rid for r in sched.waiting_queue], ["r0_preloading"])
        sched.hisparse_coordinator.finish_preload.assert_called_once_with(r2)

    def test_destroy_synchronizes_preload_stream_before_host_destroy(self) -> None:
        log: list[tuple] = []
        coord, _ = self._make_coordinator(log, is_m3=False)
        coord.mem_pool_host.destroy.side_effect = lambda: log.append(("host_destroy",))
        coord.destroy()
        self.assertIn(("stream_sync", "preload"), log)
        self.assertLess(
            log.index(("stream_sync", "preload")),
            log.index(("host_destroy",)),
        )


if __name__ == "__main__":
    unittest.main()
