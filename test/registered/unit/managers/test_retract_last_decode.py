import unittest
from array import array
from http import HTTPStatus

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRetractLastDecode(CustomTestCase):
    page = 64

    def setUp(self):
        enter_scope(self, published_topology(page_size=self.page))

    def _batch(self, *, spare_pages=0, protected_pages=1, extra_tail=0):
        # Three pages belong to the decode, one to an unfinished chunk.
        p = self.page
        size = (4 + spare_pages) * p
        pool = MHATokenToKVPool(
            size=size,
            page_size=p,
            dtype=torch.float16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        alloc = PagedTokenToKVPoolAllocator(size, p, torch.float16, "cpu", pool, False)
        rows = ReqToTokenPool(3, 8 * p, "cpu", enable_memory_saver=False)
        cache = RadixCache(CacheInitParams(False, rows, alloc, p))

        def req(rid, prompt, committed, checkpoint, output=()):
            params = SamplingParams(max_new_tokens=16)
            params.normalize(None)
            r = Req(rid, "", array("q", prompt), params, stream=True)
            r.output_ids.extend(output)
            r.send_token_offset = len(output)
            r.refresh_fill_ids()
            acquire_rows(rows, alloc.state, [r])
            rows.write((r.kv.req_pool_idx, slice(0, committed)), alloc.alloc(committed))
            r.kv.kv_committed_len = r.kv.kv_allocated_len = committed
            r.extend_end = committed
            r.last_node = cache.root_node_handle()
            cache.checkpoint(r, up_to=checkpoint)
            return r

        # The most recent output is the next decode input and has no KV yet.
        dec = req(
            "decode", range(3 * p - 2), 3 * p, protected_pages * p, [401, 402, 403]
        )
        chunk = req("chunk", range(1000, 1000 + 2 * p + extra_tail), p, p)
        chunk.prefix_len = p
        batch = ScheduleBatch(
            reqs=[dec],
            tree_cache=cache,
            req_to_token_pool=rows,
            token_to_kv_pool_allocator=alloc,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            device="cpu",
        )
        self.assertEqual(alloc.available_size(), spare_pages * p)
        self.assertEqual(cache.evictable_size(), 0)
        return batch, dec, chunk, release_only_retirer(cache)

    def test_requeues_text_decode_without_replaying_its_stream(self):
        batch, dec, chunk, retirer = self._batch()
        self.assertFalse(batch.check_decode_mem())
        held_row = chunk.kv.req_pool_idx
        retr, _, aborted = batch.retract_decode(retirer, held_chunk=chunk)
        self.assertEqual(retr, [dec])
        self.assertEqual(aborted, [])
        self.assertEqual(batch.reqs, [])
        self.assertIsNone(dec.to_finish)
        self.assertTrue(dec.is_retracted)
        self.assertEqual(dec.retraction_count, 1)
        self.assertFalse(dec.kv.holds_kv)
        self.assertEqual(list(dec.output_ids), [401, 402, 403])
        self.assertEqual(dec.send_token_offset, 3)
        self.assertEqual(chunk.kv.req_pool_idx, held_row)
        self.assertEqual(chunk.kv.kv_committed_len, self.page)
        # Only the two private pages returned to the allocator. The prompt
        # checkpoint may be evicted later, but is not required for progress.
        self.assertEqual(
            batch.token_to_kv_pool_allocator.available_size(), 2 * self.page
        )
        dec.init_next_round_input(batch.tree_cache)
        self.assertEqual(dec.prefix_len, self.page)
        self.assertEqual(list(dec.full_untruncated_fill_ids[-3:]), [401, 402, 403])
        self.assertEqual(dec.send_token_offset, len(dec.output_ids))

    def test_keeps_decode_when_the_next_page_fits(self):
        batch, dec, chunk, retirer = self._batch(spare_pages=1)
        self.assertTrue(batch.check_decode_mem())
        retr, _, aborted = batch.retract_decode(retirer, held_chunk=chunk)
        self.assertEqual((retr, aborted), ([], []))
        self.assertEqual(batch.reqs, [dec])
        self.assertEqual(dec.retraction_count, 0)
        self.assertTrue(dec.kv.holds_kv)

    def test_does_not_retry_when_it_cannot_free_enough_private_kv(self):
        batch, dec, chunk, retirer = self._batch(protected_pages=2)
        retr, _, aborted = batch.retract_decode(retirer, held_chunk=chunk)
        self.assertEqual((retr, aborted), ([], [dec]))
        self.assertIsInstance(dec.to_finish, FINISH_ABORT)
        self.assertEqual(dec.to_finish.status_code, HTTPStatus.INTERNAL_SERVER_ERROR)

    def test_one_extra_tail_token_requires_another_page(self):
        # Two private pages could admit one more prompt page plus alignment
        # slack, but the whole tail occupies two pages before that slack.
        batch, dec, chunk, retirer = self._batch(extra_tail=1)
        retr, _, aborted = batch.retract_decode(retirer, held_chunk=chunk)
        self.assertEqual((retr, aborted), ([], [dec]))
        self.assertTrue(chunk.kv.holds_kv)
        self.assertEqual(dec.to_finish.status_code, HTTPStatus.INTERNAL_SERVER_ERROR)

    def test_multiple_decoders_follow_the_existing_retraction_order(self):
        batch, dec, chunk, retirer = self._batch()
        # Another decoder holds the same protected prefix as dec. Releasing
        # that row gives back no KV page, so the original last-row check runs.
        other = Req("other", "", dec.origin_input_ids[: self.page], SamplingParams())
        other.output_ids.append(77)
        other.init_next_round_input(batch.tree_cache)
        self.assertEqual(other.prefix_len, self.page)
        rows = batch.req_to_token_pool
        acquire_rows(rows, batch.token_to_kv_pool_allocator.state, [other])
        rows.write(
            (other.kv.req_pool_idx, slice(0, self.page)),
            rows.req_to_token[dec.kv.req_pool_idx, : self.page],
        )
        other.kv.kv_committed_len = other.kv.kv_allocated_len = self.page
        other.lock = batch.tree_cache.lock(other.last_node)
        batch.reqs.append(other)
        retr, _, aborted = batch.retract_decode(retirer, held_chunk=chunk)
        self.assertEqual((retr, aborted), ([other], [dec]))
        self.assertEqual(dec.to_finish.status_code, HTTPStatus.INTERNAL_SERVER_ERROR)

    def test_scheduler_only_offers_a_live_chunk_with_requeue_capacity(self):
        _, _, chunk, _ = self._batch()
        sched = Scheduler.__new__(Scheduler)
        sched.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([chunk], sched.chunked_reqs)
        sched._pending_chunked_abort_req = None
        sched.tp_size = 1
        sched.dllm_config = sched.uocr_runtime = None
        sched.spec_algorithm = SpeculativeAlgorithm.NONE
        sched._linker_ingress_pending = []
        sched.max_queued_requests = 1
        sched.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.assertIs(sched._held_chunk_for_decode_retry(), chunk)
        sched._pending_chunked_abort_req = chunk
        self.assertIsNone(sched._held_chunk_for_decode_retry())
        sched._pending_chunked_abort_req = None
        other = Req("waiting", "", array("q", [7]), SamplingParams())
        move([other], sched.waiting_queue)
        self.assertIsNone(sched._held_chunk_for_decode_retry())

    def test_old_abort_without_an_independent_holder_or_a_recoverable_decode(self):
        for reason in (
            "no_chunk",
            "self",
            "already_retried",
            "embeds_after_output",
            "held_embeds",
        ):
            with self.subTest(reason=reason):
                batch, dec, chunk, retirer = self._batch()
                if reason == "no_chunk":
                    chunk = None
                elif reason == "self":
                    chunk = dec
                elif reason == "already_retried":
                    dec.retraction_count = 1
                elif reason == "held_embeds":
                    chunk.input_embeds = torch.zeros((len(chunk.origin_input_ids), 8))
                else:
                    dec.input_embeds = torch.zeros((len(dec.origin_input_ids), 8))
                    self.assertFalse(dec.resumable_by_reprefill)
                retr, _, aborted = batch.retract_decode(retirer, held_chunk=chunk)
                self.assertEqual((retr, aborted), ([], [dec]))
                self.assertIsInstance(dec.to_finish, FINISH_ABORT)
                self.assertEqual(
                    dec.to_finish.status_code, HTTPStatus.INTERNAL_SERVER_ERROR
                )


if __name__ == "__main__":
    unittest.main()
