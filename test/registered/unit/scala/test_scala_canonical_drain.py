# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical write-back ordering: the per-unit join and the host drain (CPU only)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils import replay_hooks
from sglang.srt.scala import state as scala_state
from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.engine import ScalaEngine
from sglang.srt.scala.families import Ownership, StateFamily, TensorGeometry, Writeback
from sglang.srt.scala.hybrid_pool import ScalaHybridMambaPool
from sglang.srt.scala.membership import MembershipLedger, MembershipSnapshot
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestUnitWritebackJoin(unittest.TestCase):
    def _finish(self, *, unit_mode, pd_enabled):
        """Finish one launched unit; return what ran on the forward stream."""
        events = []
        streams = [Mock(name="kv"), Mock(name="state")]
        compute = Mock()
        compute.wait_stream.side_effect = events.append
        engine = SimpleNamespace(
            _poisoned=False,
            pd_enabled=pd_enabled,
            _slot_writers=np.empty(0, dtype=object),
            unit_mode=unit_mode,
            _launched=True,
            machine=SimpleNamespace(
                device="cuda:0",
                transfer_streams=streams,
                end_prefill_unit=Mock(
                    side_effect=lambda: events.append("end_prefill_unit")
                ),
            ),
        )
        engine._join_canonical_writeback = lambda: (
            ScalaEngine._join_canonical_writeback(engine)
        )
        with patch("torch.cuda.current_stream", return_value=compute):
            ScalaEngine.finish_unit(engine)
        self.assertIsNone(engine.unit_mode)
        for stream in streams:
            # The join rides the forward stream; the host never waits.
            stream.synchronize.assert_not_called()
        return events, streams

    def test_decode_unit_joins_every_transfer_stream_on_a_pd_node(self):
        events, streams = self._finish(unit_mode="decode", pd_enabled=True)
        self.assertEqual(events, streams)

    def test_decode_unit_joins_nothing_without_pd(self):
        events, _ = self._finish(unit_mode="decode", pd_enabled=False)
        self.assertEqual(events, [])

    def test_prefill_join_is_unchanged(self):
        events, streams = self._finish(unit_mode="prefill", pd_enabled=True)
        self.assertEqual(events, ["end_prefill_unit", *streams])
        events, _ = self._finish(unit_mode="prefill", pd_enabled=False)
        self.assertEqual(events, ["end_prefill_unit"])


def _recurrent_engine(stream):
    # Only descriptors are built on CPU. The mock machine never copies data.
    geometry = TensorGeometry(
        host_base=np.array([0x1000], dtype=np.int64),
        arena_base=np.array([0x2000], dtype=np.int64),
        row_bytes=4,
        rows=8,
    )
    family = StateFamily(
        name="kda",
        layer_ids=(0,),
        ownership=Ownership.REQUEST_SLOTS,
        writeback=Writeback.FULL_STATE,
        slot_base=0,
        tensors=(geometry,),
        arena_count=1,
    )
    machine = SimpleNamespace(
        device=torch.device("cpu"),
        consumer_order=family.layer_ids,
        slot_of_layer={0: family.slot_of_ordinal(0)},
        arena_state=torch.zeros(1, dtype=torch.int32),
        transfer_streams=[stream],
        enqueue=Mock(),
    )
    engine = ScalaEngine(families=(family,), machine=machine)

    def launch(version, slots, checkpoints=()):
        snapshot = MembershipSnapshot(
            mode="decode",
            pages_version=0,
            pages=np.empty(0, dtype=np.int64),
            rows=np.empty(0, dtype=np.int64),
            slots_version=version,
            request_slots=np.array(slots, dtype=np.int64),
            tracked_request_slots=checkpoints,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            scala_membership=snapshot,
            batch_size=len(slots),
        )
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            engine.begin_unit(batch)
        engine.launch_unit()

    return engine, launch


class TestCanonicalWritebackDrain(unittest.TestCase):
    def test_pd_slot_reuse_waits_only_for_its_last_writer(self):
        stream, compute = Mock(), Mock()
        first, second = Mock(), Mock()
        compute.record_event.side_effect = [first, second]
        engine, launch = _recurrent_engine(stream)
        engine.pd_enabled = True
        with patch("torch.cuda.current_stream", return_value=compute):
            launch(1, [1, 3], checkpoints=(4,))
            engine.finish_unit()
            launch(2, [3, 5])
            engine.finish_unit()
        self.assertEqual(
            [op[0] for op in compute.mock_calls],
            ["wait_stream", "record_event"] * 2,
        )
        engine.wait_for_recurrent_slot(7)
        first.synchronize.assert_not_called()
        second.synchronize.assert_not_called()
        engine.wait_for_recurrent_slot(1)
        engine.wait_for_recurrent_slot(1)
        first.synchronize.assert_called_once_with()
        second.synchronize.assert_not_called()
        engine.wait_for_recurrent_slot(4)
        self.assertEqual(first.synchronize.call_count, 2)
        engine.wait_for_recurrent_slot(3)
        second.synchronize.assert_called_once_with()
        stream.synchronize.assert_not_called()
        launch(3, [5])
        engine.abort_unit()
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            engine.wait_for_recurrent_slot(5)
        second.synchronize.assert_called_once_with()

    def test_engine_drain_synchronizes_every_transfer_stream(self):
        order = []
        streams = [Mock(name="kv"), Mock(name="state")]
        for stream in streams:
            stream.synchronize.side_effect = lambda stream=stream: order.append(stream)
        engine = SimpleNamespace(
            _poisoned=False, machine=SimpleNamespace(transfer_streams=streams)
        )
        ScalaEngine.drain_canonical_writeback(engine)
        self.assertEqual(order, streams)

    def test_engine_drain_raises_on_a_poisoned_engine_without_waiting(self):
        streams = [Mock(name="kv"), Mock(name="state")]
        engine = SimpleNamespace(
            _poisoned=True, machine=SimpleNamespace(transfer_streams=streams)
        )
        with self.assertRaisesRegex(RuntimeError, "poisoned SCALA engine"):
            ScalaEngine.drain_canonical_writeback(engine)
        for stream in streams:
            stream.synchronize.assert_not_called()

    def test_state_drain_without_a_runtime_does_nothing(self):
        with patch.object(scala_state, "_runtime", None):
            self.assertIsNone(scala_state.drain_canonical_writeback())

    def test_state_drain_forwards_to_the_installed_runtime(self):
        stream = Mock()
        runtime, launch = _recurrent_engine(stream)
        with (
            patch.object(scala_state, "_runtime", runtime),
            patch.object(
                runtime,
                "drain_canonical_writeback",
                wraps=runtime.drain_canonical_writeback,
            ) as drain,
        ):
            scala_state.drain_canonical_writeback()
            drain.assert_called_once_with()
            launch(1, [1])
            runtime.abort_unit()
            with self.assertRaisesRegex(RuntimeError, "poisoned SCALA engine"):
                scala_state.drain_canonical_writeback()
        stream.synchronize.assert_called_once_with()


class TestSingleReplayDecodeGuard(unittest.TestCase):
    def test_decode_unit_raises_while_a_replay_hook_is_registered(self):
        runtime = SimpleNamespace(begin_unit=Mock(), requires_prefill_graph=True)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with patch.object(replay_hooks, "_HOOKS", []):
            self.assertIs(
                ScalaEngine.begin_unit_checked(
                    runtime,
                    batch,
                    decode_can_run_graph=True,
                    prefill_can_run_graph=False,
                ),
                runtime,
            )
            runtime.begin_unit.assert_called_once_with(batch)

            runtime.begin_unit.reset_mock()
            replay_hooks.register_replay_hook(lambda: False)
            with self.assertRaisesRegex(RuntimeError, "single-replay CUDA graph"):
                ScalaEngine.begin_unit_checked(
                    runtime,
                    batch,
                    decode_can_run_graph=True,
                    prefill_can_run_graph=False,
                )
            runtime.begin_unit.assert_not_called()

    def test_prefill_unit_begins_while_a_replay_hook_is_registered(self):
        runtime = SimpleNamespace(begin_unit=Mock(), requires_prefill_graph=True)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        with patch.object(replay_hooks, "_HOOKS", []):
            replay_hooks.register_replay_hook(lambda: False)
            self.assertIs(
                ScalaEngine.begin_unit_checked(
                    runtime,
                    batch,
                    decode_can_run_graph=False,
                    prefill_can_run_graph=True,
                ),
                runtime,
            )
        runtime.begin_unit.assert_called_once_with(batch)


class TestUnitScope(unittest.TestCase):
    def test_scope_finishes_the_unit_once_the_forward_returned(self):
        engine, launch = _recurrent_engine(Mock())
        launch(1, [1])
        with (
            patch.object(engine, "finish_unit", wraps=engine.finish_unit) as finish,
            patch.object(engine, "abort_unit", wraps=engine.abort_unit) as abort,
        ):
            with engine.unit_scope():
                self.assertTrue(engine.unit_active)
                finish.assert_not_called()
            finish.assert_called_once_with()
            abort.assert_not_called()
        self.assertFalse(engine.unit_active)
        # A successful forward must leave the engine usable for the next step.
        launch(2, [1])
        engine.finish_unit()

    def test_scope_aborts_the_unit_when_the_forward_raises(self):
        for error in (RuntimeError, KeyboardInterrupt):
            with self.subTest(error=error.__name__):
                engine = SimpleNamespace(finish_unit=Mock(), abort_unit=Mock())
                with self.assertRaises(error):
                    with ScalaEngine.unit_scope(engine):
                        raise error("forward failed")
                engine.abort_unit.assert_called_once_with()
                engine.finish_unit.assert_not_called()


class _CanonicalStorage:
    """Canonical host storage whose every buffer access is recorded."""

    def __init__(self, events, buffer):
        self._events = events
        self.rows = buffer

    @property
    def buffer(self):
        self._events.append("canonical")
        return self.rows


class TestHostAccessDrainsFirst(unittest.TestCase):
    def setUp(self):
        self.events = []
        patcher = patch(
            "sglang.srt.scala.state.drain_canonical_writeback",
            side_effect=lambda: self.events.append("drain"),
        )
        self.drain = patcher.start()
        self.addCleanup(patcher.stop)

    def _storage(self, width):
        return _CanonicalStorage(
            self.events,
            torch.arange(16 * width, dtype=torch.float32).reshape(2, 8, width),
        )

    def _assert_drained_before(self, access):
        self.assertEqual(self.events[0], "drain")
        self.assertEqual(self.events.count("drain"), 1)
        self.assertIn(access, self.events)
        self.events.clear()

    def test_dense_pool_cpu_copies_drain_before_canonical_access(self):
        storage = self._storage(2)
        pool = ScalaDenseMHATokenToKVPool(
            size=7,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=2,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        pool.scala_storage.canonical["k_buffer"] = storage
        rows = torch.tensor([1, 3], dtype=torch.int64)
        expected = storage.rows[:, rows].clone()

        backup = pool.get_cpu_copy(rows)
        self._assert_drained_before("canonical")
        torch.testing.assert_close(backup["k_buffer"], expected)

        storage.rows[:, rows] = -1
        pool.load_cpu_copy(backup, rows)
        self._assert_drained_before("canonical")
        torch.testing.assert_close(storage.rows[:, rows], expected)

    def test_recurrent_pool_cpu_copies_drain_before_canonical_access(self):
        storage = self._storage(3)
        pool = SimpleNamespace(canonical_hosts=(storage,), resident_pool=None)
        rows = torch.tensor([2, 5], dtype=torch.int64)
        expected = storage.rows[:, rows].clone()

        backup = ScalaHybridMambaPool.get_cpu_copy(pool, rows)
        self._assert_drained_before("canonical")

        storage.rows[:, rows] = -1
        ScalaHybridMambaPool.load_cpu_copy(pool, backup, rows)
        self._assert_drained_before("canonical")
        torch.testing.assert_close(storage.rows[:, rows], expected)

    def _import_preallocation(self, *, track_request_slots):
        def take_scala_allocated_pages():
            self.events.append("take")
            return (3, 7)

        request_table = SimpleNamespace(
            record_scala_request_slots=Mock(), get_scala_mamba_slot=Mock(return_value=6)
        )
        ledger = MembershipLedger(
            page_size=4,
            track_request_slots=track_request_slots,
            request_table=request_table if track_request_slots else None,
        )
        allocator = SimpleNamespace(
            take_scala_allocated_pages=take_scala_allocated_pages
        )
        req = SimpleNamespace(rid="decode", kv=ReqKvInfo(mamba_needs_clear=True))

        def wait(slot):
            self.assertFalse(req.kv.scala_membership_registered)
            self.events.append(("wait", slot))

        runtime = SimpleNamespace(wait_for_recurrent_slot=wait)
        with patch.object(scala_state, "_runtime", runtime):
            ledger.import_pd_decode_preallocation(req, allocator, fill_len=8)
        self.assertEqual(req.kv.scala_kv_pages, [3, 7])

    def test_tracked_preallocation_fences_slot_before_publishing_membership(self):
        self._import_preallocation(track_request_slots=True)
        self.assertEqual(self.events, ["take", ("wait", 6)])
        self.drain.assert_not_called()

    def test_dense_preallocation_import_never_drains(self):
        self._import_preallocation(track_request_slots=False)
        self.assertEqual(self.events, ["take"])
        self.drain.assert_not_called()


if __name__ == "__main__":
    unittest.main()
