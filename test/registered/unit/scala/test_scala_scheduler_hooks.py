# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA scheduler hooks with and without a membership ledger."""

import unittest
from array import array
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.mamba_utils import SnapshotGrid
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    _decode_fits_or_scala_reclaims,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefResult,
    IncLockRefResult,
    TreeLock,
)
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.prefill_checkpoint import (
    PrefillCheckpoint,
    PrefillCheckpoints,
)
from sglang.srt.runtime_context import reset_context
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.membership import MembershipLedger
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.scala.scheduler import DecodeScheduler

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ScalaAllocator:
    """An allocator double the shared hooks see as SCALA: its class is
    registered with the allocator base and it carries a ledger."""

    page_size = 4

    def __init__(self, *, available=0, quarantined=0, ledger=None):
        self.scala_ledger = object() if ledger is None else ledger
        self.available = available
        self.scala_quarantined_size = quarantined
        self.retire_scala_pages = Mock()

    def available_size(self):
        return self.available


BaseTokenToKVPoolAllocator.register(_ScalaAllocator)


class _ScalaMockAllocator(MagicMock):
    """A mock allocator for `PrefillAdder` that the hooks see as SCALA."""

    scala_ledger = object()


BaseTokenToKVPoolAllocator.register(_ScalaMockAllocator)


def _paged_allocator(cls=PagedTokenToKVPoolAllocator):
    return cls(
        size=8,
        page_size=4,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )


def _allocator_with_quarantined_page():
    allocator = _paged_allocator(ScalaPagedTokenToKVPoolAllocator)
    allocator.scala_ledger = MembershipLedger(
        page_size=allocator.page_size, track_request_slots=False
    )
    row = allocator.alloc(allocator.page_size)
    allocator.free(row, host_page_ids=allocator.take_scala_allocated_pages())
    allocator.retire_scala_pages = Mock(wraps=allocator.retire_scala_pages)
    return allocator


def _update_batch(scheduler, batch):
    with patch(
        "sglang.srt.managers.scheduler.retract_decode",
        side_effect=lambda batch, request_retirer: batch.retract_decode(
            request_retirer
        ),
    ):
        return scheduler.update_running_batch(batch)


# What upstream's tests hand to the hooks where a real scheduler has its
# allocator. None of them is SCALA.
def _non_scala_allocators():
    return (
        None,
        SimpleNamespace(scala_ledger=object()),
        MagicMock(),
        Mock(spec=PagedTokenToKVPoolAllocator, scala_ledger=None),
        _paged_allocator(),
    )


class TestReqKvInfoScalaFields(CustomTestCase):
    def test_release_of_an_unregistered_row_leaves_the_mirror_alone(self):
        kv = ReqKvInfo(kv_allocated_len=8)
        pages = kv.scala_kv_pages
        kv.mark_kv_released()
        self.assertEqual(kv.kv_allocated_len, 0)
        self.assertIs(kv.scala_kv_pages, pages)
        self.assertEqual(kv.scala_pages_version, 0)

    def test_release_clears_a_registered_mirror_and_keeps_the_serial(self):
        pages = [3, 5]
        kv = ReqKvInfo(
            kv_allocated_len=8,
            scala_kv_pages=pages,
            scala_last_kv_slot=21,
            scala_pages_version=4,
            scala_membership_registered=True,
            scala_serial=9,
        )
        kv.mark_kv_released()

        self.assertEqual(kv.kv_allocated_len, 0)
        self.assertEqual(kv.scala_kv_pages, [])
        # The list is replaced, not emptied in place: a snapshot may hold it.
        self.assertEqual(pages, [3, 5])
        self.assertIsNone(kv.scala_last_kv_slot)
        self.assertEqual(kv.scala_pages_version, 5)
        self.assertFalse(kv.scala_membership_registered)
        self.assertEqual(kv.scala_serial, 9)

        # A second release of the now unregistered record changes nothing.
        kv.mark_kv_released()
        self.assertEqual(kv.scala_pages_version, 5)


class TestScheduleBatchScalaMembership(CustomTestCase):
    def test_field_is_keyword_only_and_not_carried_by_copy(self):
        field = ScheduleBatch.__dataclass_fields__["scala_membership"]
        self.assertTrue(field.kw_only)
        self.assertIsNone(ScheduleBatch(reqs=[]).scala_membership)

        snapshot = object()
        batch = ScheduleBatch(reqs=[], scala_membership=snapshot)
        self.assertIs(batch.scala_membership, snapshot)
        self.assertIsNone(batch.copy().scala_membership)

    def _decode_batch(self, allocator):
        def req():
            return SimpleNamespace(
                decode_batch_idx=0,
                kv=SimpleNamespace(kv_committed_len=3, kv_allocated_len=3),
                beam_group=None,
            )

        batch = ScheduleBatch(reqs=[req(), req()])
        batch.device = "cpu"
        batch.token_to_kv_pool_allocator = allocator
        batch.model_config = SimpleNamespace(is_encoder_decoder=False)
        batch.enable_overlap = False
        batch.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        batch.sampling_info = SimpleNamespace(
            penalizer_orchestrator=SimpleNamespace(is_required=False)
        )
        batch.hisparse_coordinator = None
        batch.seq_lens = torch.tensor([3, 5], dtype=torch.int64)
        batch.seq_lens_cpu = torch.tensor([3, 5], dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor([3, 5], dtype=torch.int32)
        return batch

    def _prepare_for_decode(self, batch):
        execution = SimpleNamespace(
            mamba=SimpleNamespace(
                enable_mamba_extra_buffer=False, enable_mamba_decode_tracking=False
            )
        )
        with (
            patch(
                "sglang.srt.mem_cache.decode_tracking.get_exec", return_value=execution
            ),
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_decode",
                return_value=torch.tensor([6, 7], dtype=torch.int64),
            ),
        ):
            batch.prepare_for_decode()

    def test_decode_snapshot_sees_the_allocation_and_the_launch_lengths(self):
        snapshot = object()
        seen = {}

        def decode_snapshot(batch):
            seen["out_cache_loc"] = batch.out_cache_loc.tolist()
            seen["seq_lens_cpu"] = batch.seq_lens_cpu.tolist()
            return snapshot

        ledger = SimpleNamespace(decode_snapshot=Mock(side_effect=decode_snapshot))
        batch = self._decode_batch(_ScalaAllocator(ledger=ledger))
        self._prepare_for_decode(batch)

        ledger.decode_snapshot.assert_called_once_with(batch)
        self.assertEqual(seen, {"out_cache_loc": [6, 7], "seq_lens_cpu": [4, 6]})
        self.assertIs(batch.scala_membership, snapshot)
        self.assertEqual(batch.seq_lens_cpu.tolist(), [4, 6])

    def test_decode_takes_no_snapshot_without_a_scala_allocator(self):
        for allocator in _non_scala_allocators():
            with self.subTest(allocator=type(allocator).__name__):
                batch = self._decode_batch(allocator)
                self._prepare_for_decode(batch)
                self.assertIsNone(batch.scala_membership)
                self.assertEqual(batch.seq_lens_cpu.tolist(), [4, 6])

    def _extend_batch(self, allocator):
        def req(prefix_len, fill_len):
            fill_ids = array("q", range(fill_len))
            return SimpleNamespace(
                prefix_len=prefix_len,
                extend_end=fill_len,
                extend_len=fill_len - prefix_len,
                origin_input_ids=fill_ids,
                full_untruncated_fill_ids=fill_ids,
                get_fill_ids=lambda: fill_ids,
                get_extend_ids=lambda: fill_ids[prefix_len:fill_len],
                logprob_start_len=-1,
                extend_batch_idx=0,
                input_embeds=None,
                positional_embed_overrides=None,
                multimodal_inputs=None,
                retracted_stain=True,
                is_retracted=False,
                kv=ReqKvInfo(
                    mamba_needs_clear=True,
                    mamba_pool_idx=torch.tensor(prefix_len),
                ),
            )

        return ScheduleBatch(
            reqs=[req(0, 4), req(4, 8)],
            device="cpu",
            token_to_kv_pool_allocator=allocator,
            req_to_token_pool=SimpleNamespace(
                req_index_to_mamba_ping_pong_track_buffer_mapping=torch.tensor(
                    [[6, 7], [8, 9]]
                )
            ),
            model_config=SimpleNamespace(is_encoder_decoder=False, vocab_size=128),
        )

    def _prepare_for_extend(self, batch, *, extra_buffer):
        checkpoints = (
            PrefillCheckpoints(
                rows=[PrefillCheckpoint(1, 4), PrefillCheckpoint(0)],
                snapshots=SnapshotGrid(chunk_size=4),
            )
            if extra_buffer
            else None
        )
        with (
            patch(
                "sglang.srt.model_executor.encoder_swa_replay.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
                ),
            ),
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_extend",
                return_value=(torch.arange(8), torch.tensor([0, 1]), [0, 1]),
            ),
            patch(
                "sglang.srt.managers.schedule_batch.prepare_prefill_checkpoints",
                return_value=checkpoints,
            ),
            patch("sglang.srt.managers.schedule_batch.SamplingBatchInfo"),
        ):
            batch.prepare_for_extend()

    def test_extend_snapshot_gets_the_units_checkpoint_slots(self):
        """The ledger is handed upstream's own prefill track entries, after the
        allocation and before the deferred clear flags are consumed."""
        snapshot = object()
        seen = {}

        def extend_snapshot(batch, *, track_mask, track_positions):
            seen["out_cache_loc"] = batch.out_cache_loc.tolist()
            seen["track"] = (list(track_mask), list(track_positions))
            seen["needs_clear"] = [req.kv.mamba_needs_clear for req in batch.reqs]
            return snapshot

        ledger = SimpleNamespace(extend_snapshot=Mock(side_effect=extend_snapshot))
        batch = self._extend_batch(_ScalaAllocator(ledger=ledger))
        self._prepare_for_extend(batch, extra_buffer=True)

        ledger.extend_snapshot.assert_called_once()
        self.assertEqual(ledger.extend_snapshot.call_args.args, (batch,))
        self.assertEqual(
            seen,
            {
                "out_cache_loc": list(range(8)),
                "track": ([True, False], [1, 0]),
                "needs_clear": [True, True],
            },
        )
        self.assertIs(batch.scala_membership, snapshot)
        self.assertEqual(batch.mamba_track_indices.tolist(), [7, 8])
        self.assertEqual(batch.mamba_track_mask.tolist(), [True, False])
        # The deferred clear ran after the snapshot.
        self.assertEqual(
            [req.kv.mamba_needs_clear for req in batch.reqs], [False, False]
        )

    def test_extend_snapshot_gets_empty_track_lists_without_the_extra_buffer(self):
        snapshot = object()
        ledger = SimpleNamespace(extend_snapshot=Mock(return_value=snapshot))
        batch = self._extend_batch(_ScalaAllocator(ledger=ledger))
        self._prepare_for_extend(batch, extra_buffer=False)
        ledger.extend_snapshot.assert_called_once_with(
            batch, track_mask=[], track_positions=[]
        )
        self.assertIs(batch.scala_membership, snapshot)
        self.assertIsNone(batch.mamba_track_indices)
        self.assertIsNone(batch.mamba_track_mask)

    def test_extend_snapshot_sees_cow_before_handoff_for_reused_row(self):
        sources = []

        def extend_snapshot(batch, **kwargs):
            sources.append(batch.reqs[1].kv.mamba_cow_src_index.item())

        ledger = SimpleNamespace(extend_snapshot=extend_snapshot)
        batch = self._extend_batch(_ScalaAllocator(ledger=ledger))
        reused = batch.reqs[1].kv
        reused.req_pool_idx = 1
        reused.mamba_cow_src_index = torch.tensor([3])
        reused.mamba_needs_clear = False

        self._prepare_for_extend(batch, extra_buffer=False)

        self.assertEqual(sources, [3])
        self.assertIsNone(reused.mamba_cow_src_index)
        pending = batch.pending_state_init
        self.assertEqual(pending.cow_rows, (1,))
        self.assertEqual(pending.cow_sources.tolist(), [3])
        self.assertEqual(pending.cow_destinations.tolist(), [4])
        self.assertEqual(pending.clear_indices.tolist(), [0])

    def test_extend_takes_no_snapshot_without_a_scala_allocator(self):
        for allocator in _non_scala_allocators():
            with self.subTest(allocator=type(allocator).__name__):
                batch = self._extend_batch(allocator)
                self._prepare_for_extend(batch, extra_buffer=True)
                self.assertIsNone(batch.scala_membership)


class TestDecodeReclaimBubble(CustomTestCase):
    def _batch(self, allocator, *, fits, need=4):
        batch = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            new_tokens_required_next_decode=lambda selected_indices=None: need,
            check_decode_mem=Mock(return_value=fits),
        )
        batch.needs_decode_mem_scala_retire = MethodType(
            ScheduleBatch.needs_decode_mem_scala_retire, batch
        )
        return batch

    def test_predicate_is_true_only_when_the_quarantine_closes_the_gap(self):
        cases = [
            # available, quarantined, need, expected
            (0, 4, 4, True),
            (0, 8, 4, True),
            (0, 0, 4, False),  # nothing to retire
            (0, 3, 4, False),  # the quarantine is not enough
            (4, 4, 4, False),  # fits already
            (8, 0, 4, False),
        ]
        for available, quarantined, need, expected in cases:
            with self.subTest(available=available, quarantined=quarantined, need=need):
                batch = self._batch(
                    _ScalaAllocator(available=available, quarantined=quarantined),
                    fits=False,
                    need=need,
                )
                self.assertIs(batch.needs_decode_mem_scala_retire(), expected)

    def test_quarantine_is_asked_only_after_a_failed_fit_check(self):
        cases = [
            # the fit check passes, quarantined, the loop may stop, predicate asked
            (True, 0, True, False),
            (False, 4, True, True),
            (False, 0, False, True),
        ]
        for fits, quarantined, expected, asked in cases:
            with self.subTest(fits=fits, quarantined=quarantined):
                batch = self._batch(_ScalaAllocator(quarantined=quarantined), fits=fits)
                predicate = Mock(wraps=batch.needs_decode_mem_scala_retire)
                batch.needs_decode_mem_scala_retire = predicate

                self.assertIs(_decode_fits_or_scala_reclaims(batch, [0, 1]), expected)

                batch.check_decode_mem.assert_called_once_with(selected_indices=[0, 1])
                self.assertEqual(
                    predicate.call_args_list,
                    [call(selected_indices=[0, 1])] if asked else [],
                )

    def test_equals_the_fit_check_without_a_scala_allocator(self):
        for allocator in _non_scala_allocators():
            for fits in (True, False):
                with self.subTest(allocator=type(allocator).__name__, fits=fits):
                    batch = self._batch(allocator, fits=fits)
                    batch.needs_decode_mem_scala_retire = Mock(
                        side_effect=AssertionError("SCALA predicate reached")
                    )
                    self.assertIs(_decode_fits_or_scala_reclaims(batch, [0]), fits)


class _DecodeBatch:
    """The parts of a decode batch `Scheduler.update_running_batch` drives."""

    is_prefill_only = False
    scala_decode_waits = False

    def __init__(self, reqs, *, fits=False, finished=()):
        self.reqs = list(reqs)
        self.finished = list(finished)
        self.fits = fits
        self.batch_is_full = True
        self.retract_decode = Mock(side_effect=self._retract)
        self.prepare_for_decode = Mock()

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=None):
        self.reqs = [req for req in self.reqs if req not in self.finished]

    def check_decode_mem(self):
        return self.fits

    def _retract(self, _request_retirer):
        return [self.reqs.pop()], []


def _decode_scheduler(allocator):
    scheduler = DecodeScheduler(allocator)
    scheduler.decode_offload_manager = Mock(
        spec=["check_offload_progress", "require_no_pending_offload"]
    )
    return scheduler


class TestUpdateRunningBatch(CustomTestCase):
    def _reqs(self, n):
        return [
            SimpleNamespace(
                rid=f"r{i}",
                origin_input_ids=[1],
                output_ids=[2],
                sampling_params=SimpleNamespace(max_new_tokens=3),
            )
            for i in range(n)
        ]

    def test_bubbles_before_retracting_when_the_quarantine_covers_the_need(self):
        batch = _DecodeBatch(self._reqs(2))
        batch.needs_decode_mem_scala_retire = Mock(return_value=True)
        scheduler = _decode_scheduler(_ScalaAllocator(quarantined=4))

        self.assertIsNone(_update_batch(scheduler, batch))

        batch.needs_decode_mem_scala_retire.assert_called_once_with()
        batch.retract_decode.assert_not_called()
        batch.prepare_for_decode.assert_not_called()
        self.assertEqual(scheduler.decode_offload_manager.method_calls, [])
        scheduler._add_request_to_queue.assert_not_called()
        self.assertEqual(batch.batch_size(), 2)
        # Nothing left the batch, so it stays closed to new requests.
        self.assertTrue(batch.batch_is_full)

    def test_bubble_reopens_a_batch_that_lost_a_finished_request(self):
        reqs = self._reqs(2)
        batch = _DecodeBatch(reqs, finished=reqs[1:])
        batch.needs_decode_mem_scala_retire = Mock(return_value=True)
        scheduler = _decode_scheduler(_ScalaAllocator(quarantined=4))

        self.assertIsNone(_update_batch(scheduler, batch))
        batch.retract_decode.assert_not_called()
        self.assertFalse(batch.batch_is_full)

    def test_retracts_when_the_quarantine_does_not_cover_the_need(self):
        batch = _DecodeBatch(self._reqs(2))
        batch.needs_decode_mem_scala_retire = Mock(return_value=False)
        scheduler = _decode_scheduler(_ScalaAllocator(quarantined=0))

        self.assertIs(_update_batch(scheduler, batch), batch)

        batch.retract_decode.assert_called_once_with(scheduler.request_retirer)
        # Initial check, capacity recheck after offload progress, then requeue.
        self.assertEqual(batch.needs_decode_mem_scala_retire.call_count, 3)
        scheduler._add_request_to_queue.assert_called_once()
        batch.prepare_for_decode.assert_called_once_with()
        self.assertFalse(batch.batch_is_full)

    def test_fitting_batch_never_asks_the_scala_predicate(self):
        batch = _DecodeBatch(self._reqs(2), fits=True)
        batch.needs_decode_mem_scala_retire = Mock(
            side_effect=AssertionError("SCALA predicate reached")
        )
        scheduler = _decode_scheduler(_ScalaAllocator(quarantined=4))
        with patch("sglang.srt.managers.scheduler.TEST_RETRACT", False):
            self.assertIs(_update_batch(scheduler, batch), batch)
        batch.retract_decode.assert_not_called()
        batch.prepare_for_decode.assert_called_once_with()

    def test_stand_in_over_a_native_allocator_takes_the_retraction_path(self):
        """A native scheduler and batch need no SCALA methods to retract safely."""
        for allocator in (_paged_allocator(), MagicMock()):
            with self.subTest(allocator=type(allocator).__name__):
                batch = _DecodeBatch(self._reqs(2))
                scheduler = _decode_scheduler(allocator)

                self.assertIs(_update_batch(scheduler, batch), batch)

                batch.retract_decode.assert_called_once_with(scheduler.request_retirer)
                self.assertEqual(
                    scheduler.decode_offload_manager.method_calls,
                    [call.check_offload_progress(), call.require_no_pending_offload()],
                )
                scheduler._add_request_to_queue.assert_called_once()
                batch.prepare_for_decode.assert_called_once_with()
                self.assertEqual(batch.batch_size(), 1)
                self.assertFalse(batch.batch_is_full)


class TestStepRetirement(CustomTestCase):
    def _batch(self, forward_iter):
        batch = ScheduleBatch(
            reqs=[SimpleNamespace(inflight_steps=0)], forward_iter=forward_iter
        )
        batch.add_inflight_step()
        batch.drop_inflight_step = Mock(wraps=batch.drop_inflight_step)
        return batch

    def test_retires_with_whether_a_newer_step_was_launched(self):
        cases = [
            # forward_ct, the processed step's forward_iter, a newer step exists
            (3, 3, False),
            (4, 3, True),
            (9, 3, True),
            (1, 1, False),
            # A step that was never stamped counts as older than any launch.
            (1, None, True),
            (0, None, False),
        ]
        for forward_ct, forward_iter, expected in cases:
            with self.subTest(forward_ct=forward_ct, forward_iter=forward_iter):
                allocator = _allocator_with_quarantined_page()
                scheduler = SimpleNamespace(
                    invariant_checker=Mock(),
                    token_to_kv_pool_allocator=allocator,
                    forward_ct=forward_ct,
                )
                batch = self._batch(forward_iter)

                Scheduler._on_step_processed(scheduler, batch, None)

                batch.drop_inflight_step.assert_called_once_with()
                allocator.retire_scala_pages.assert_called_once_with(
                    has_inflight_consumer=expected
                )
                self.assertEqual(batch.reqs[0].inflight_steps, 0)
                self.assertEqual(allocator.scala_quarantined_size, 4 if expected else 0)
                self.assertEqual(allocator.available_size(), 4 if expected else 8)

    def test_non_scala_step_drops_inflight_reference_without_retiring_pages(self):
        for allocator in _non_scala_allocators():
            with self.subTest(allocator=type(allocator).__name__):
                scheduler = SimpleNamespace(
                    invariant_checker=Mock(),
                    token_to_kv_pool_allocator=allocator,
                    forward_ct=1,
                )
                batch = self._batch(forward_iter=None)

                Scheduler._on_step_processed(scheduler, batch, None)

                batch.drop_inflight_step.assert_called_once_with()
                self.assertEqual(batch.reqs[0].inflight_steps, 0)
                if isinstance(allocator, MagicMock):
                    allocator.retire_scala_pages.assert_not_called()


class TestNoForwardRetirement(CustomTestCase):
    def _idle_scheduler(self, allocator):
        # A stalled scheduler has no batch to run but still has queued work.
        return SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            scheduler_stage_metrics=None,
            deferred_responses=DeferredResponses(
                output_streamer=None, request_retirer=None, send_abort=None
            ),
            disaggregation_mode=DisaggregationMode.NULL,
            enable_hicache_storage=False,
            enable_unified_cache_external_linker=False,
            enable_lmcache=False,
            maybe_send_health_check_signal=Mock(),
            is_fully_idle=Mock(return_value=False),
            publish_load_snapshot=Mock(return_value=None),
            load_publisher=Mock(),
            load_inquirer=Mock(),
            metrics_reporter=Mock(),
            dp_attn_adapter=Mock(),
            _last_stall_publish_ts=float("-inf"),
        )

    def test_no_forward_retires_scala_before_full_idle_guard(self):
        order = Mock()
        allocator = _allocator_with_quarantined_page()
        scheduler = self._idle_scheduler(allocator)
        order.attach_mock(allocator.retire_scala_pages, "retire")
        order.attach_mock(scheduler.is_fully_idle, "is_fully_idle")

        Scheduler.on_idle(scheduler)

        self.assertEqual(allocator.scala_quarantined_size, 0)
        self.assertEqual(allocator.available_size(), 8)
        self.assertEqual(
            order.mock_calls,
            [call.retire(has_inflight_consumer=False), call.is_fully_idle()],
        )
        scheduler.publish_load_snapshot.assert_called_once_with(force=True)
        self.assertGreater(scheduler._last_stall_publish_ts, float("-inf"))

    def test_on_idle_completes_without_a_scala_allocator(self):
        for allocator in _non_scala_allocators():
            with self.subTest(allocator=type(allocator).__name__):
                scheduler = self._idle_scheduler(allocator)
                Scheduler.on_idle(scheduler)
                scheduler.is_fully_idle.assert_called_once_with()
                self.assertGreater(scheduler._last_stall_publish_ts, float("-inf"))
                scheduler.publish_load_snapshot.assert_called_once_with(force=True)
                if isinstance(allocator, MagicMock):
                    allocator.retire_scala_pages.assert_not_called()

    def _pause_scheduler(self):
        order = Mock()
        scheduler = SimpleNamespace(
            pause_state=PauseState(),
            enable_overlap=False,
            enable_overlap_mlx=False,
            running_batch=object(),
            last_batch=object(),
            cur_batch_for_debug=object(),
            _retract_batches=order.retract_batches,
            _publish_paused_state=order.publish_paused_state,
            _start_pause_window=Mock(),
        )
        return scheduler, order

    def _pause(self, scheduler, mode):
        with (
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_schedule",
                return_value=SimpleNamespace(launches_before_result=False),
            ),
        ):
            Scheduler.pause_generation(scheduler, SimpleNamespace(mode=mode))

    def test_retract_pause_retires_after_the_retraction(self):
        """The paused loop never reaches on_idle, so the pause itself releases
        the pages its retraction freed."""
        scheduler, order = self._pause_scheduler()
        allocator = _allocator_with_quarantined_page()
        order.attach_mock(allocator.retire_scala_pages, "retire_scala_pages")
        scheduler.token_to_kv_pool_allocator = allocator
        running_batch, last_batch = scheduler.running_batch, scheduler.last_batch

        self._pause(scheduler, "retract")

        self.assertFalse(scheduler.pause_state.may_launch())
        self.assertIsNone(scheduler.last_batch)
        self.assertIsNone(scheduler.cur_batch_for_debug)
        self.assertEqual(allocator.scala_quarantined_size, 0)
        self.assertEqual(allocator.available_size(), 8)
        self.assertEqual(
            order.mock_calls,
            [
                call.retract_batches([(running_batch, last_batch)]),
                call.retire_scala_pages(has_inflight_consumer=False),
                call.publish_paused_state(),
            ],
        )

    def test_in_place_pause_does_not_retire(self):
        scheduler, order = self._pause_scheduler()
        allocator = _allocator_with_quarantined_page()
        scheduler.token_to_kv_pool_allocator = allocator
        last_batch = scheduler.last_batch
        self._pause(scheduler, "in_place")
        self.assertFalse(scheduler.pause_state.may_launch())
        self.assertIs(scheduler.last_batch, last_batch)
        self.assertEqual(allocator.scala_quarantined_size, 4)
        self.assertEqual(allocator.available_size(), 4)
        allocator.retire_scala_pages.assert_not_called()
        self.assertEqual(order.mock_calls, [])

    def test_retract_pause_completes_without_a_scala_allocator(self):
        for allocator in _non_scala_allocators():
            with self.subTest(allocator=type(allocator).__name__):
                scheduler, order = self._pause_scheduler()
                scheduler.token_to_kv_pool_allocator = allocator
                self._pause(scheduler, "retract")
                self.assertFalse(scheduler.pause_state.may_launch())
                self.assertIsNone(scheduler.last_batch)
                self.assertIsNone(scheduler.cur_batch_for_debug)
                self.assertEqual(
                    [name for name, _, _ in order.mock_calls],
                    ["retract_batches", "publish_paused_state"],
                )
                if isinstance(allocator, MagicMock):
                    allocator.retire_scala_pages.assert_not_called()


class _GateBudget(PrefillBudget):
    """A native budget plus a scripted SCALA page gate."""

    reclaim_pending = False

    def __init__(self, *args, verdicts=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.verdicts = list(verdicts)
        self.calls = []

    def reserve_pages(self, *, prefix_len, seq_len):
        self.calls.append((prefix_len, seq_len))
        return self.verdicts.pop(0)


class TestPrefillAdmissionGate(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.addCleanup(reset_context)

    # The collaborators below follow upstream's test_prefill_adder.py.
    def _tree_cache(self, *, disable=False):
        tree_cache = MagicMock()
        tree_cache.evictable_size.return_value = 0
        tree_cache.disable = disable
        tree_cache.inc_lock_ref.return_value = IncLockRefResult()
        tree_cache.dec_lock_ref.return_value = DecLockRefResult()
        tree_cache.lock.side_effect = lambda node: TreeLock(
            node, tree_cache.inc_lock_ref(node).to_dec_params()
        )
        tree_cache.unlock.side_effect = lambda lock: (
            lock is not None and tree_cache.dec_lock_ref(lock.node, lock.receipt)
        )
        tree_cache.buffer_pipeline = None
        tree_cache.window_checkpoint_interval.return_value = 0
        tree_cache.logical_page_size = 1
        tree_cache.supports_mamba.return_value = False
        tree_cache.supports_prefix_sharing.return_value = False
        tree_cache.transfers_in_flight.return_value = False
        return tree_cache

    def _allocator(self, *, scala, verdicts=()):
        allocator = _ScalaMockAllocator() if scala else MagicMock()
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.available_size.return_value = 4096
        allocator.swa_req_ring = False
        allocator.request_slot_reserve.return_value = 0
        if scala:
            allocator.create_prefill_budget.side_effect = lambda tree_cache, **kw: (
                _GateBudget(allocator, tree_cache, verdicts=verdicts, **kw)
            )
        else:
            # A native budget has no page gate: reaching one would raise.
            allocator.create_prefill_budget.side_effect = lambda tree_cache, **kw: (
                PrefillBudget(allocator, tree_cache, **kw)
            )
        return allocator

    def _adder(self, *, scala, verdicts=(), disable=False, **kwargs):
        allocator = self._allocator(scala=scala, verdicts=verdicts)
        allocator.page_size = 1
        running_batch = MagicMock()
        running_batch.reqs = []
        running_batch.is_empty.return_value = True
        defaults = dict(
            page_size=1,
            tree_cache=self._tree_cache(disable=disable),
            token_to_kv_pool_allocator=allocator,
            running_batch=running_batch,
            estimator=DecodeTokenEstimator.fixed(1.0),
            rem_input_tokens=10000,
            rem_chunk_tokens=None,
        )
        defaults.update(kwargs)
        return PrefillAdder(**defaults)

    def _req(self, rid, num_tokens, *, prefix_len=0, ignore_eos=False):
        req = MagicMock(spec=Req)
        req.kv = ReqKvInfo()
        req.rid = rid
        req.cache_request_handle = CacheRequestHandle(rid, 0)
        req.priority = 0
        req.prefix_len = prefix_len
        req.bidir_prefix_len = -1
        # A spec=Req mock gets a per-instance class; derive extend_len like Req.
        type(req).extend_len = Req.extend_len
        req.extend_end = None
        req.origin_input_ids = list(range(num_tokens))
        req.full_untruncated_fill_ids = list(range(num_tokens))
        req.output_ids = []
        req.sampling_params = SimpleNamespace(max_new_tokens=8, ignore_eos=ignore_eos)
        req.retracted_stain = False
        req.host_hit_length = 0
        req.window_host_hit_lengths = {}
        req.mamba_host_hit_length = 0
        req.storage_hit_length = 0
        req.storage_hit_start = None
        req.host_hit_is_storage = False
        req.host_loaded_length = 0
        req.materialized_host_hit_len.return_value = 0
        req.fulfilled_storage_hit_len.return_value = 0
        req.finished.return_value = False
        req.needs_host_load_back.return_value = False
        req.beam_group = None
        req.last_node = MagicMock()
        return req

    def _add(self, adder, req):
        outcome = adder.add_one_req(
            req, has_chunked_req=False, truncation_align_size=None
        )
        self.assertEqual(outcome.admitted, req in adder.can_run_list)
        return outcome.scan_verdict

    def test_flag_follows_the_allocator(self):
        self.assertFalse(PrefillAdder._scala_admission)
        self.assertTrue(self._adder(scala=True)._scala_admission)
        self.assertFalse(self._adder(scala=False)._scala_admission)

    def test_refusal_stops_the_pass_and_commits_nothing(self):
        for reclaim_pending, expected in (
            (True, AddReqResult.NO_TOKEN),
            (False, AddReqResult.OTHER),
        ):
            with self.subTest(reclaim_pending=reclaim_pending):
                adder = self._adder(scala=True, verdicts=[False])
                adder.memory_budget.reclaim_pending = reclaim_pending
                req = self._req("r", 8)

                self.assertIs(self._add(adder, req), expected)

                self.assertEqual(adder.memory_budget.calls, [(0, 8)])
                self.assertEqual(adder.can_run_list, [])
                self.assertIsNone(req.extend_end)

    def test_admitted_request_reserves_the_range_past_its_prefix_once(self):
        adder = self._adder(scala=True, verdicts=[True])
        req = self._req("r", 12, prefix_len=4)
        self.assertIs(self._add(adder, req), AddReqResult.CONTINUE)
        self.assertEqual(adder.memory_budget.calls, [(4, 12)])
        self.assertEqual(adder.can_run_list, [req])

    def test_chunk_continuation_waits_on_refusal(self):
        adder = self._adder(scala=True, verdicts=[False], rem_chunk_tokens=16)
        req = self._req("chunked", 12, prefix_len=4)

        self.assertIs(adder.add_chunked_req(req, chunk_tokens=16), req)

        self.assertEqual(adder.memory_budget.calls, [(4, 12)])
        self.assertEqual(adder.can_run_list, [])
        self.assertTrue(adder.chunked_req_waits)
        self.assertIsNone(req.extend_end)

    def test_chunk_continuation_is_gated_on_the_chunk_it_runs(self):
        adder = self._adder(scala=True, verdicts=[True], rem_chunk_tokens=4)
        req = self._req("chunked", 12, prefix_len=4)

        self.assertIs(adder.add_chunked_req(req, chunk_tokens=4), req)

        self.assertEqual(adder.memory_budget.calls, [(4, 8)])
        self.assertEqual(adder.can_run_list, [req])
        self.assertFalse(adder.chunked_req_waits)
        self.assertEqual(req.extend_end, 8)

    def test_continuation_checks_slot_and_graph_before_reserving_pages(self):
        for blocked_by in ("slot", "graph"):
            with self.subTest(blocked_by=blocked_by):
                adder = self._adder(scala=True, rem_chunk_tokens=4)
                req = self._req("chunked", 12, prefix_len=4)
                graph = adder.scala_prefill_graph = Mock()
                graph.can_replay.return_value = False
                if blocked_by == "slot":
                    allocator = adder.memory_budget.allocator
                    allocator.request_slot_reserve.return_value = (
                        allocator.available_size()
                    )

                self.assertIs(adder.add_chunked_req(req, chunk_tokens=4), req)

                self.assertTrue(adder.chunked_req_waits)
                self.assertIsNone(req.extend_end)
                self.assertEqual(adder.memory_budget.calls, [])
                if blocked_by == "slot":
                    graph.can_replay.assert_not_called()
                else:
                    graph.can_replay.assert_called_once_with(req, 1, 4)

    def test_skipped_continuation_holds_budget_without_reserving_pages(self):
        adder = self._adder(scala=True, rem_chunk_tokens=4)
        req = self._req("chunked", 12, prefix_len=4)
        adder.scala_prefill_graph = Mock()
        before = adder.rem_total_tokens

        self.assertIs(adder.add_chunked_req(req, chunk_tokens=0), req)

        self.assertLess(adder.rem_total_tokens, before)
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(adder.memory_budget.calls, [])
        adder.scala_prefill_graph.can_replay.assert_not_called()

    def test_ignore_eos_admission_is_gated_whole_and_chunked(self):
        cases = [
            # chunk limit, the range the gate is asked for, the committed end
            (None, (0, 8), 8),
            (4, (0, 4), 4),
        ]
        for rem_chunk_tokens, asked, end in cases:
            with self.subTest(rem_chunk_tokens=rem_chunk_tokens):
                adder = self._adder(
                    scala=True,
                    verdicts=[True],
                    disable=True,
                    rem_chunk_tokens=rem_chunk_tokens,
                )
                req = self._req("r", 8, ignore_eos=True)
                self._add(adder, req)
                self.assertEqual(adder.memory_budget.calls, [asked])
                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual(req.extend_end, end)

    def test_ignore_eos_refusal_commits_nothing(self):
        for rem_chunk_tokens in (None, 4):
            for reclaim_pending, expected in (
                (True, AddReqResult.NO_TOKEN),
                (False, AddReqResult.OTHER),
            ):
                with self.subTest(
                    rem_chunk_tokens=rem_chunk_tokens, reclaim_pending=reclaim_pending
                ):
                    adder = self._adder(
                        scala=True,
                        verdicts=[False],
                        disable=True,
                        rem_chunk_tokens=rem_chunk_tokens,
                    )
                    adder.memory_budget.reclaim_pending = reclaim_pending
                    req = self._req("r", 8, ignore_eos=True)

                    self.assertIs(self._add(adder, req), expected)

                    self.assertEqual(adder.can_run_list, [])
                    self.assertIsNone(adder.new_chunked_req)
                    self.assertIsNone(req.extend_end)

    def test_native_adder_never_reaches_the_gate(self):
        """A native budget has no `reserve_pages`; every admission path runs."""
        adder = self._adder(scala=False)
        req = self._req("r", 8)
        self.assertIs(self._add(adder, req), AddReqResult.CONTINUE)
        self.assertEqual(adder.can_run_list, [req])

        adder = self._adder(scala=False, rem_chunk_tokens=16)
        chunked = self._req("chunked", 12, prefix_len=4)
        self.assertIsNone(adder.add_chunked_req(chunked, chunk_tokens=16))
        self.assertEqual(adder.can_run_list, [chunked])

        for rem_chunk_tokens in (None, 4):
            adder = self._adder(
                scala=False, disable=True, rem_chunk_tokens=rem_chunk_tokens
            )
            req = self._req("r", 8, ignore_eos=True)
            self._add(adder, req)
            self.assertEqual(adder.can_run_list, [req])

    def test_batch_is_not_full_while_a_reclaim_is_pending(self):
        """Page retirement allows another pass before a running request finishes."""

        def scan(adder):
            running = adder.running_batch
            running.batch_is_full = False
            scheduler = SimpleNamespace(
                token_to_kv_pool_allocator=adder.token_to_kv_pool_allocator,
                schedule_planner=SimpleNamespace(bounded_lpm_active=False),
                waiting_queue=[self._req("waiting", 8)],
                _compatible_prefill_candidate=lambda **kw: True,
                _has_prefill_slot=lambda **kw: True,
                enable_hicache_storage=False,
                enable_lmcache=False,
                enable_unified_cache_external_linker=False,
                uocr_runtime=None,
                chunked_req=None,
                truncation_align_size=None,
                prefill_admission_no_token=False,
            )
            Scheduler._scan_waiting_queue(
                scheduler,
                adder,
                running,
                SimpleNamespace(match=lambda req: nullcontext()),
                waiting_held_rows=0,
                running_loras=None,
            )
            self.assertTrue(scheduler.prefill_admission_no_token)
            return running.batch_is_full

        native = self._adder(scala=False)
        native.can_run_list.append(self._req("admitted", 8))
        native.token_to_kv_pool_allocator.available_size.return_value = 0
        self.assertTrue(scan(native))

        adder = self._adder(scala=True, verdicts=[False])
        adder.running_batch.is_empty.return_value = False
        adder.memory_budget.reclaim_pending = True
        self.assertFalse(scan(adder))
        self.assertEqual(adder.memory_budget.calls, [(0, 8)])

        adder.memory_budget.reclaim_pending = False
        adder.token_to_kv_pool_allocator.available_size.return_value = 0
        self.assertTrue(scan(adder))
        adder.running_batch.is_empty.return_value = True
        self.assertFalse(scan(adder))


class TestInternalStateScala(CustomTestCase):
    def _controller(self, scheduler):
        return SchedulerInternalStateController(scheduler, record_step_time=False)

    def test_reports_transfer_arena_and_membership_stats(self):
        ledger = SimpleNamespace(snapshots=7, page_rebuilds=2)
        runtime = SimpleNamespace(
            stats=SimpleNamespace(to_dict=lambda: {"h2d_bytes": 5}),
            arena_state=torch.tensor([1, 0]),
        )
        scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=_ScalaAllocator(ledger=ledger),
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(scala_runtime=runtime)
            ),
        )
        state = {}
        self._controller(scheduler)._add_scala(state)
        self.assertEqual(
            state,
            {
                "scala_transfer_stats": {"h2d_bytes": 5},
                "scala_arena_state": [1, 0],
                "scala_membership_stats": {"snapshots": 7, "page_rebuilds": 2},
            },
        )

    def test_reads_no_worker_attribute_without_a_ledger(self):
        # The stand-ins have no `tp_worker`: reading it would raise.
        schedulers = [
            SimpleNamespace(token_to_kv_pool_allocator=allocator)
            for allocator in _non_scala_allocators()
        ]
        for scheduler in schedulers:
            with self.subTest(scheduler=scheduler):
                state = {}
                self._controller(scheduler)._add_scala(state)
                self.assertEqual(state, {})

    def test_reports_nothing_before_the_runtime_is_installed(self):
        scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=_ScalaAllocator(),
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(scala_runtime=None)),
        )
        state = {}
        self._controller(scheduler)._add_scala(state)
        self.assertEqual(state, {})

    def test_readback_runs_the_scala_contributor(self):
        contributors = {
            name: MagicMock()
            for name in vars(SchedulerInternalStateController)
            if name.startswith("_add_")
        }
        self.assertIn("_add_scala", contributors)
        module = "sglang.srt.managers.scheduler_components.internal_state"
        with (
            patch(f"{module}.get_context"),
            patch(f"{module}.redact_server_args_secrets", return_value={}),
            patch.multiple(SchedulerInternalStateController, **contributors),
        ):
            self._controller(SimpleNamespace()).get_internal_state(None)
        contributors["_add_scala"].assert_called_once_with({})


if __name__ == "__main__":
    unittest.main()
