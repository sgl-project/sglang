"""HiCache carry of captured routing rows between device and host KV slots."""

import contextlib
import gc
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.state_capturer import hicache_carry
from sglang.srt.state_capturer.base import TopkCaptureOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYERS, TOPK, DEVICE_ROWS, HOST_ROWS = 3, 4, 512, 1024
# A tree cache with HiCache on; only its cache_controller is read.
_HICACHE_TREE = SimpleNamespace(cache_controller=object())


def _capturer(name="routed_experts"):
    buffer = torch.zeros((DEVICE_ROWS, LAYERS, TOPK), dtype=torch.int32)
    return SimpleNamespace(
        host_cache=SimpleNamespace(
            buffer=buffer, num_layers=LAYERS, topk_size=TOPK, name=name
        )
    )


def _rows(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 1 << 20, (n, LAYERS, TOPK), generator=g, dtype=torch.int32)


def _slots(*ranges):
    return torch.cat([torch.arange(a, b) for a, b in ranges]).to(torch.int64)


def _req(slots):
    pool = SimpleNamespace(req_to_token=slots.reshape(1, -1).to(torch.int32))
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=0), extend_end=slots.numel()
    ), pool


@contextlib.contextmanager
def _global_capturers(experts, indexer=None):
    with (
        mock.patch(
            "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
            return_value=experts,
        ),
        mock.patch(
            "sglang.srt.state_capturer.indexer_topk.get_global_indexer_capturer",
            return_value=indexer,
        ),
    ):
        yield


class _CarryTestCase(CustomTestCase):
    def setUp(self):
        hicache_carry.reset()
        self.experts = _capturer("routed_experts")
        self.indexer = _capturer("indexer_topk")
        patcher = mock.patch.object(
            hicache_carry, "_capturers", return_value=[self.experts, self.indexer]
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(hicache_carry.reset)

    def _write(self, slots, rows):
        for capturer in (self.experts, self.indexer):
            capturer.host_cache.buffer[slots] = rows

    def _output(self, slots, rows):
        """A capture output created by a forward and finalized later, as under overlap."""
        return [
            TopkCaptureOutput(out_cache_loc=slots, topk=rows, host_cache=c.host_cache)
            for c in (self.experts, self.indexer)
        ]

    def _assert_device(self, slots, rows):
        for capturer in (self.experts, self.indexer):
            self.assertTrue(torch.equal(capturer.host_cache.buffer[slots], rows))


class TestBackupAndLoad(_CarryTestCase):
    def test_a_host_hit_restores_the_rows_into_new_device_slots(self):
        """#26975: load-back moves KV to new device slots, which must get its routing."""
        for device, host, new_device in (
            (_slots((0, 128)), _slots((300, 428)), _slots((200, 328))),
            (_slots((5, 9), (40, 44)), _slots((900, 908)), _slots((60, 64), (7, 11))),
        ):
            rows = _rows(device.numel(), seed=1)
            self._write(device, rows)
            hicache_carry.backup(device, host, HOST_ROWS)
            self._write(device, torch.zeros_like(rows))

            hicache_carry.load(host, new_device)

            self._assert_device(new_device, rows)

    def test_a_host_row_that_was_never_backed_up_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(_slots((10, 20)), _slots((0, 10)))

    def test_a_failed_overwrite_does_not_expose_the_previous_rows(self):
        device, host = _slots((0, 8)), _slots((100, 108))
        self._write(device, _rows(8, seed=2))
        hicache_carry.backup(device, host, HOST_ROWS)

        with mock.patch.object(hicache_carry, "_copy_rows", side_effect=OSError):
            with self.assertRaises(OSError):
                hicache_carry.backup(device, host, HOST_ROWS)

        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, device)

    def test_a_larger_host_pool_keeps_rows_already_carried(self):
        device, host = _slots((0, 8)), _slots((0, 8))
        rows = _rows(8, seed=3)
        self._write(device, rows)
        hicache_carry.backup(device, host, 16)
        hicache_carry.backup(_slots((8, 9)), _slots((600, 601)), HOST_ROWS)

        hicache_carry.load(host, _slots((100, 108)))

        self._assert_device(_slots((100, 108)), rows)

    def test_mismatched_slot_counts_are_refused(self):
        with self.assertRaisesRegex(ValueError, "device slots for"):
            hicache_carry.backup(_slots((0, 4)), _slots((0, 5)), HOST_ROWS)


class TestInflightChunks(_CarryTestCase):
    def _stash(self, req_slots, device, host):
        req, pool = _req(req_slots)
        with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
            hicache_carry.backup(device, host, HOST_ROWS)

    def test_a_chunk_stashed_before_its_capture_is_finalized_carries_the_final_rows(
        self,
    ):
        """Overlap scheduling stashes the chunk while its forward's rows are still pending."""
        slots, host = _slots((0, 64)), _slots((500, 564))
        final = _rows(64, seed=4)
        outputs = self._output(slots, final)

        self._stash(slots, slots, host)
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, _slots((200, 264)))

        for output in outputs:
            output.finalize()
        hicache_carry.load(host, _slots((200, 264)))

        self._assert_device(_slots((200, 264)), final)

    def test_without_the_deferral_the_rows_carried_are_stale(self):
        """Control: the pre-fix order backs up the rows before the forward wrote them."""
        slots, host = _slots((0, 64)), _slots((500, 564))
        outputs = self._output(slots, _rows(64, seed=5))
        hicache_carry.backup(slots, host, HOST_ROWS)
        for output in outputs:
            output.finalize()

        hicache_carry.load(host, _slots((200, 264)))

        self._assert_device(
            _slots((200, 264)), torch.zeros((64, LAYERS, TOPK), dtype=torch.int32)
        )

    def test_only_the_stashed_requests_rows_wait(self):
        req_slots, other = _slots((0, 32)), _slots((100, 132))
        other_rows = _rows(32, seed=6)
        self._write(other, other_rows)
        outputs = self._output(req_slots, _rows(32, seed=7))

        self._stash(req_slots, torch.cat([req_slots, other]), _slots((500, 564)))

        hicache_carry.load(_slots((532, 564)), _slots((300, 332)))
        self._assert_device(_slots((300, 332)), other_rows)
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(_slots((500, 532)), _slots((200, 232)))
        for output in outputs:
            output.finalize()

    def test_it_waits_for_every_output_in_flight_at_the_stash(self):
        """Pipelining can hold several of the request's chunks in flight at once."""
        first, second = _slots((0, 32)), _slots((32, 64))
        first_rows, second_rows = _rows(32, seed=8), _rows(32, seed=9)
        first_outputs = self._output(first, first_rows)
        second_outputs = self._output(second, second_rows)
        host = _slots((500, 564))

        self._stash(_slots((0, 64)), _slots((0, 64)), host)
        for output in first_outputs:
            output.finalize()
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, _slots((200, 264)))
        for output in second_outputs:
            output.finalize()

        hicache_carry.load(host, _slots((200, 264)))
        self._assert_device(_slots((200, 264)), torch.cat([first_rows, second_rows]))

    def test_a_host_row_backed_up_again_is_not_overwritten_by_the_late_deferral(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        outputs = self._output(slots, _rows(16, seed=10))
        self._stash(slots, slots, host)

        newer, newer_rows = _slots((100, 116)), _rows(16, seed=11)
        self._write(newer, newer_rows)
        hicache_carry.backup(newer, host, HOST_ROWS)
        for output in outputs:
            output.finalize()

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), newer_rows)

    def test_rows_loaded_into_a_slot_an_inflight_forward_writes_are_kept(self):
        """Overlap scheduling frees a finished request's last slot while the forward
        that writes it is still in flight; a host hit that takes the slot must keep
        the routing it loaded once that forward's rows land."""
        freed, loaded, host = _slots((0, 8)), _slots((4, 20)), _slots((500, 516))
        rows = _rows(16, seed=13)
        self._write(_slots((100, 116)), rows)
        hicache_carry.backup(_slots((100, 116)), host, HOST_ROWS)
        late = self._output(freed, _rows(8, seed=14))

        hicache_carry.load(host, loaded)
        for output in late:
            output.finalize()

        self._assert_device(loaded, rows)

    def test_nothing_is_deferred_when_no_capture_is_in_flight(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        rows = _rows(16, seed=12)
        self._write(slots, rows)

        self._stash(slots, slots, host)

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), rows)
        self.assertFalse(hicache_carry._deferred)

    def test_randomized_overlap_schedules_restore_the_routing_each_token_produced(self):
        """Chunks run, are stashed before or after their result, evicted and loaded back."""
        rng = random.Random(0)
        free_device = list(range(DEVICE_ROWS))
        free_host = list(range(HOST_ROWS))
        expected = {}  # host slot -> rows its token produced
        checked = 0
        for step in range(400):
            n = rng.randint(1, 24)
            if len(free_device) < 2 * n or len(free_host) < n:
                break
            device = torch.tensor([free_device.pop() for _ in range(n)])
            rows = _rows(n, seed=1000 + step)
            outputs = self._output(device, rows)
            host = torch.tensor([free_host.pop() for _ in range(n)])
            stash_first = rng.random() < 0.5
            if not stash_first:
                for output in outputs:
                    output.finalize()
            self._stash(device, device, host)
            if stash_first:
                for output in outputs:
                    output.finalize()
            for slot, row in zip(host.tolist(), rows):
                expected[slot] = row
            # Evict: the device slots go to another request.
            self._write(device, torch.zeros_like(rows))
            free_device[:0] = device.tolist()
            if rng.random() < 0.7:
                target = torch.tensor([free_device.pop() for _ in range(n)])
                hicache_carry.load(host, target)
                for capturer in (self.experts, self.indexer):
                    restored = capturer.host_cache.buffer[target]
                    self.assertTrue(
                        torch.equal(
                            restored, torch.stack([expected[s] for s in host.tolist()])
                        )
                    )
                checked += n
                free_device[:0] = target.tolist()
            # The host copy is dropped; its slots serve a later eviction.
            free_host[:0] = host.tolist()
        self.assertGreater(checked, 1000)
        self.assertFalse(hicache_carry._deferred)


class TestCaptureOutputLifecycle(_CarryTestCase):
    """Every output a deferral waits for must end: finalized, released, or handed
    to the output that writes its rows. One that never ends would hold every
    later deferral, and a load of those host rows would raise."""

    def _deferred(self, slots, host):
        req, pool = _req(slots)
        with hicache_carry.deferring_inflight(req, _HICACHE_TREE, lambda: pool):
            hicache_carry.backup(slots, host, HOST_ROWS)

    def _assert_drained(self):
        self.assertFalse(hicache_carry._outstanding)
        self.assertFalse(hicache_carry._waiting)
        self.assertFalse(hicache_carry._waiters)

    def test_an_idle_batchs_outputs_are_released_by_its_result(self):
        """DP attention runs idle forwards that capture nothing and are never finalized."""
        from sglang.srt.managers.scheduler_components import batch_result_processor
        from sglang.srt.managers.utils import GenerationBatchResult

        slots, host = _slots((0, 16)), _slots((500, 516))
        rows = _rows(16, seed=20)
        self._write(slots, rows)
        idle = self._output(
            torch.empty(0, dtype=torch.int64),
            torch.empty((0, LAYERS, TOPK), dtype=torch.int32),
        )
        self._deferred(slots, host)
        result = GenerationBatchResult(
            routed_experts_output=idle[0], indexer_topk_output=idle[1]
        )
        processor = SimpleNamespace(output_streamer=mock.MagicMock())

        batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_idle(
            processor, SimpleNamespace(reqs=[], return_logprob=False), result
        )

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), rows)
        self.assertIsNone(result.routed_experts_output)
        self._assert_drained()

    def test_an_output_dropped_without_finalize_is_released_when_collected(self):
        slots, host = _slots((0, 16)), _slots((500, 516))
        rows = _rows(16, seed=21)
        self._write(slots, rows)
        outputs = self._output(_slots((300, 316)), _rows(16, seed=22))
        self._deferred(slots, host)

        with self.assertLogs(hicache_carry.logger, "WARNING"):
            del outputs
            gc.collect()

        hicache_carry.load(host, _slots((200, 216)))
        self._assert_device(_slots((200, 216)), rows)
        self._assert_drained()

    def test_the_output_returned_through_the_pipeline_takes_over_the_first_stages_id(
        self,
    ):
        """Under PP the first stage's output only records the slots; the output built
        from the rows the last stage sends back is the one finalized."""
        from sglang.srt.managers import scheduler_pp_mixin
        from sglang.srt.state_capturer import routed_experts

        slots, host = _slots((0, 16)), _slots((500, 516))
        final = _rows(16, seed=23)
        first_stage = TopkCaptureOutput(
            out_cache_loc=slots,
            topk=_rows(16, seed=24),
            host_cache=self.experts.host_cache,
        )
        self._deferred(slots, host)
        source = scheduler_pp_mixin._pp_routed_experts_source(
            SimpleNamespace(routed_experts_output=first_stage)
        )
        # The first stage's own output goes away with its result.
        del first_stage
        gc.collect()
        with self.assertRaisesRegex(RuntimeError, "never backed up"):
            hicache_carry.load(host, _slots((200, 216)))

        with (
            mock.patch.object(
                routed_experts, "get_global_experts_capturer", return_value=self.experts
            ),
            mock.patch.object(routed_experts, "async_d2h", side_effect=lambda t: t),
        ):
            returned = routed_experts.returned_routed_experts_output(
                rows=final, source=source
            )
        del source
        gc.collect()
        returned.finalize()

        hicache_carry.load(host, _slots((200, 216)))
        self.assertTrue(
            torch.equal(self.experts.host_cache.buffer[_slots((200, 216))], final)
        )
        self._assert_drained()

    def test_a_rank_without_a_host_cache_registers_nothing(self):
        TopkCaptureOutput(
            out_cache_loc=_slots((0, 4)), topk=_rows(4, 1), host_cache=None
        )
        self.assertFalse(hicache_carry._outstanding)

    def test_many_finalized_outputs_leave_no_bookkeeping(self):
        for step in range(50):
            slots = _slots((step, step + 1))
            outputs = self._output(slots, _rows(1, seed=step))
            self._deferred(slots, _slots((500 + step, 501 + step)))
            for output in outputs:
                output.finalize()
        self._assert_drained()
        self.assertFalse(hicache_carry._deferred)

    def test_without_hicache_a_stash_reads_no_slots(self):
        """R3 with overlap and no HiCache: reading the slots would sync every chunk."""
        outputs = self._output(_slots((0, 16)), _rows(16, seed=25))
        get_pool = mock.MagicMock()

        with hicache_carry.deferring_inflight(
            SimpleNamespace(), SimpleNamespace(cache_controller=None), get_pool
        ):
            pass

        get_pool.assert_not_called()
        for output in outputs:
            output.finalize()

    def test_destroying_a_capturer_forgets_its_outputs_in_flight(self):
        from sglang.srt.state_capturer import routed_experts

        outputs = self._output(_slots((0, 4)), _rows(4, seed=26))
        self._deferred(_slots((0, 4)), _slots((500, 504)))
        with mock.patch.object(
            routed_experts,
            "get_resources",
            return_value=SimpleNamespace(experts_capturer=None),
        ):
            routed_experts.destroy_global_experts_capturer()

        self._assert_drained()
        self.assertFalse(hicache_carry._deferred)
        del outputs


class TestHostMemory(_CarryTestCase):
    """The store has a row per HiCache host slot, so it is sized and checked when
    HiCache starts, like the host KV pool, not grown on the first backup."""

    PER_TOKEN = 2 * (LAYERS * TOPK * 4 + 1 + 8)

    def test_the_store_takes_a_row_per_host_slot_and_its_bookkeeping(self):
        self.assertEqual(hicache_carry.host_bytes_per_token(), self.PER_TOKEN)

    def test_the_stores_are_allocated_for_every_host_slot_at_start(self):
        hicache_carry.allocate(HOST_ROWS)

        for capturer in (self.experts, self.indexer):
            carry = capturer._hicache_carry
            self.assertEqual(carry.store.shape, (HOST_ROWS, LAYERS, TOPK))
            self.assertEqual(carry.valid.shape[0], HOST_ROWS)

    def test_a_store_that_does_not_fit_in_free_host_memory_is_refused(self):
        with mock.patch(
            "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes",
            return_value=self.PER_TOKEN * HOST_ROWS - 1,
        ):
            with self.assertRaisesRegex(ValueError, "routing carry needs"):
                hicache_carry.allocate(HOST_ROWS)
        self.assertFalse(hasattr(self.experts, "_hicache_carry"))

    def test_auto_sizing_counts_the_store_with_the_kv_it_follows(self):
        from sglang.srt.mem_cache import hicache_auto_size

        params = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(size=100, size_full=64)
        )
        self.assertEqual(hicache_auto_size._carry_bytes(params), 64 * self.PER_TOKEN)
        with mock.patch.object(hicache_carry, "_capturers", return_value=[]):
            self.assertEqual(hicache_auto_size._carry_bytes(params), 0)


class TestOutputRank(CustomTestCase):
    def test_a_rank_without_a_host_cache_carries_nothing(self):
        """Only the output rank keeps routing rows; the others have no host cache."""
        with _global_capturers(SimpleNamespace(host_cache=None)):
            self.assertEqual(hicache_carry._capturers(), [])


class TestIdleEmbeddingBatch(CustomTestCase):
    def test_an_idle_embedding_result_is_streamed(self):
        from sglang.srt.managers.scheduler_components import batch_result_processor
        from sglang.srt.managers.utils import EmbeddingBatchResult

        processor = SimpleNamespace(output_streamer=mock.MagicMock())

        batch_result_processor.SchedulerBatchResultProcessor.process_batch_result_idle(
            processor,
            SimpleNamespace(reqs=[], return_logprob=False),
            EmbeddingBatchResult(embeddings=torch.empty(0)),
        )

        processor.output_streamer._stream_output_generation.assert_called_once_with(
            [], False, is_idle_batch=True
        )


def _finished_req(prompt, output, committed, finished=True):
    kv = SimpleNamespace(
        holds_kv=True,
        is_kv_released=False,
        kv_committed_len=committed,
        kv_allocated_len=committed,
        cache_protected_len=0,
        mark_kv_released=lambda: None,
    )
    return SimpleNamespace(
        kv=kv,
        origin_input_ids=[1] * prompt,
        output_ids_through_stop=[2] * output,
        skip_radix_cache_insert=False,
        lock=None,
        finished=lambda: finished,
        owned_kv_len=lambda: min(committed, prompt + output),
        refresh_fill_ids=lambda: None,
    )


def _tree(hicache=True):
    tree = mock.MagicMock()
    tree.claim_kv_row.return_value = False
    tree.supports_mamba.return_value = False
    tree.cache_controller = object() if hicache else None
    return tree


class TestFinishedCheckpoint(CustomTestCase):
    """Under overlap scheduling a finished request's stop token is forwarded once more
    and its KV slot is committed at allocation, before that forward writes its routing.
    Checkpointing the slot would back up an unwritten row and mark it valid."""

    def setUp(self):
        self.enterContext(_global_capturers(_capturer()))

    def test_the_finish_checkpoint_stops_before_the_stop_token(self):
        from sglang.srt.mem_cache import common

        # The stop token's slot (position 127, the last of the second page) is committed.
        req, tree = _finished_req(100, 28, committed=128), _tree()
        with (
            mock.patch.object(common, "_release_overallocated_kv_indices"),
            mock.patch.object(common, "kv_storage_of"),
        ):
            common.release_kv_cache(req, tree, checkpoint=True)

        self.assertEqual(tree.checkpoint.call_args.kwargs["up_to"], 127)
        # The slot is still freed with the rest of the record.
        self.assertEqual(tree.free_kv_row.call_args.args[1], [(0, 128)])

    def test_the_full_record_is_kept_when_nothing_is_in_flight(self):
        cases = {
            "no overshoot": (_finished_req(100, 28, committed=127), _tree(), 127),
            "unfinished": (_finished_req(100, 28, 128, finished=False), _tree(), 128),
            "no HiCache": (_finished_req(100, 28, 128), _tree(hicache=False), 128),
        }
        for name, (req, tree, owned) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    hicache_carry.finished_checkpoint_len(req, tree, owned), owned
                )

    def test_every_rank_checkpoints_the_same_length(self):
        """Only the output rank keeps routing rows, but every rank must checkpoint
        the same length."""
        ranks = {
            "output rank": _capturer(),
            "other rank": SimpleNamespace(host_cache=None),
        }
        for name, capturer in ranks.items():
            with self.subTest(name), _global_capturers(capturer):
                self.assertEqual(
                    hicache_carry.finished_checkpoint_len(
                        _finished_req(100, 28, 128), _tree(), 128
                    ),
                    127,
                )

    def test_the_full_record_is_kept_without_capture(self):
        with _global_capturers(None):
            self.assertEqual(
                hicache_carry.finished_checkpoint_len(
                    _finished_req(100, 28, 128), _tree(), 128
                ),
                128,
            )


class TestStorageAttach(CustomTestCase):
    def test_a_runtime_storage_attach_is_refused_while_capturing(self):
        """Storage prefetch would insert host KV without its routing rows."""
        from sglang.srt.mem_cache.unified_cache.storage_attachment import (
            StorageAttachment,
        )

        cache = mock.MagicMock(
            host_memory_mode="cpu",
            enable_storage=False,
            is_write_back=False,
            write_through_threshold=2,
            _enable_metrics_flag=False,
        )
        with _global_capturers(SimpleNamespace(host_cache=None)):
            ok, message = StorageAttachment(cache).attach(
                "file", hicache_write_policy="write_through"
            )

        self.assertFalse(ok)
        self.assertIn("--enable-return-routed-experts", message)
        cache.cache_controller.attach_storage_backend.assert_not_called()
        self.assertEqual(cache.write_through_threshold, 2)


if __name__ == "__main__":
    unittest.main()
