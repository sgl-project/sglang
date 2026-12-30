"""An FDFO dLLM request ended early (abort, timeout, retraction) gives back what
it holds exactly once.

Real request table, KV allocator, radix cache and request retirer on CPU; only
the model forward is faked.
"""

import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.scheduler import DllmManager, SchedulerDllmMixin
from sglang.srt.dllm.overlap import resolve_dllm_inputs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_all
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BLOCK = 4
MASK = 15
VOCAB = 16
KV_SLOTS = 64
ROWS = 8


class TestFdfoAbortRelease(CustomTestCase):
    def setUp(self):
        super().setUp()
        # torch_native keeps alloc_for_extend's row writes off Triton, which
        # cannot read these CPU tensors on a machine with a GPU.
        self.enterContext(
            get_context().override_server_args(
                disable_overlap_schedule=False,
                pp_size=1,
                attention_backend="torch_native",
            )
        )
        self.config = DllmConfig(
            algorithm="LowConfidence",
            algorithm_config={},
            block_size=BLOCK,
            mask_id=MASK,
            max_running_requests=ROWS,
            first_done_first_out_mode=True,
        )
        kv_pool = MHATokenToKVPool(
            size=KV_SLOTS,
            page_size=1,
            dtype=torch.float16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        self.allocator = TokenToKVPoolAllocator(
            size=KV_SLOTS,
            dtype=torch.float16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        self.req_pool = ReqToTokenPool(
            size=ROWS, row_width=64, device="cpu", enable_memory_saver=False
        )
        self.cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=self.req_pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=1,
                eviction_policy="lru",
                enable_kv_cache_events=False,
            )
        )
        self.free_kv_at_start = self.allocator.available_size()
        self.free_rows_at_start = self.req_pool.available_size()

        self.scheduler = SchedulerDllmMixin()
        self.scheduler.dllm_config = self.config
        self.scheduler.model_config = SimpleNamespace(context_len=64)
        self.scheduler.metrics_reporter = Mock(num_generated_tokens=0)
        self.scheduler.batch_result_processor = Mock()
        self.scheduler.token_to_kv_pool_allocator = self.allocator
        self.scheduler.output_streamer = Mock()
        self.scheduler.tree_cache = self.cache
        # Scheduler.stash_chunked_request outside PD prefill.
        self.scheduler.stash_chunked_request = lambda req: checkpoint_kv_cache(
            req, self.cache
        )
        self.send_abort_output = Mock()
        noop = lambda *_args, **_kwargs: None
        self.scheduler.request_retirer = RequestRetirer(
            tree_cache=self.cache,
            beam_coordinator=SimpleNamespace(retire_group=noop),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=SimpleNamespace(release=noop),
            send_abort_output=self.send_abort_output,
            stream_output=Mock(),
        )
        self.manager = DllmManager(self.config, self.scheduler._abort_dllm_req)
        self.scheduler.dllm_manager = self.manager
        self.worker = SimpleNamespace(
            dllm_algorithm=LowConfidence(self.config), model_runner=Mock()
        )

    def req(self, prompt):
        req = Req(
            rid=f"r{len(self.manager.waiting_queue)}",
            origin_input_text="",
            origin_input_ids=array("q", prompt),
            sampling_params=SamplingParams(max_new_tokens=32, temperature=0),
            vocab_size=VOCAB,
            dllm_config=self.config,
        )
        req.sampling_params.normalize(None)
        # Match against the real tree so the request holds a real tree lock.
        req.init_next_round_input(self.cache)
        # Admission sets the phase after a match.
        req.determine_dllm_phase()
        self.manager.add_waiting_reqs([req])
        return req

    def launch(self, reqs, prediction=7, *, logits=None):
        """Launch one denoising round through the real alloc_for_extend."""
        for req in reqs:
            req.extend_end = req.prefix_len + BLOCK
        batch = ScheduleBatch(
            reqs=reqs,
            req_to_token_pool=self.req_pool,
            token_to_kv_pool_allocator=self.allocator,
            tree_cache=self.cache,
            device="cpu",
            dllm_config=self.config,
            model_config=SimpleNamespace(is_encoder_decoder=False, vocab_size=VOCAB),
        )
        batch.prepare_for_extend()
        batch.add_inflight_step()
        resolve_dllm_inputs(batch)
        forward = SimpleNamespace(
            batch_size=len(reqs),
            input_ids=batch.input_ids,
            dllm_prompt_mask=None,
            forward_mode=batch.forward_mode,
            dllm_input_preparation_state=None,
            rids=[req.rid for req in reqs],
        )
        if logits is None:
            logits = torch.zeros(len(reqs) * BLOCK, VOCAB)
            logits[:, prediction] = 20
        self.worker.model_runner.forward.return_value = SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None, full_logits=logits
            ),
            can_run_graph=True,
        )
        result = TpModelWorker._forward_batch_generation_dllm(
            self.worker, forward, batch
        )
        result.copy_done = Mock()
        result.copy_to_cpu(return_logprob=False, return_hidden_states=False)
        return batch.copy(), result

    def consume(self, step):
        batch, result = step
        self.scheduler.process_batch_result_dllm(batch, result)
        batch.drop_inflight_step()

    def run_block(self, reqs):
        """Commit one block per request and hand each off to its next block."""
        # The first round fills every mask; the second persists their KV.
        self.consume(self.launch(reqs))
        self.consume(self.launch(reqs))
        for req in reqs:
            self.assertIsNotNone(req.dllm_block)
            self.assertTrue(req.dllm_block.done)
            self.scheduler.finish_dllm_forward(req)
            req.init_next_round_input()

    def drain_cache(self):
        self.cache.evict(EvictParams(num_tokens=self.cache.evictable_size()))

    def free_kv(self):
        return sorted(self.allocator.get_all_free_pages().tolist())

    def free_rows(self):
        return sorted(self.req_pool.free_slots)

    def assert_no_double_free(self):
        kv, rows = self.free_kv(), self.free_rows()
        self.assertEqual(len(kv), len(set(kv)), "a KV slot was freed twice")
        self.assertEqual(len(rows), len(set(rows)), "a request row was freed twice")

    def assert_everything_returned(self):
        self.assert_no_double_free()
        self.assertEqual(self.allocator.available_size(), self.free_kv_at_start)
        self.assertEqual(self.req_pool.available_size(), self.free_rows_at_start)
        # An aborted block is never inserted, and its tree lock is released.
        self.assertEqual(self.cache.evictable_size(), 0)
        self.assertEqual(self.cache.protected_size(), 0)

    def test_abort_between_rounds_releases_retained_block_once(self):
        req = self.req([1])
        step = self.launch([req])
        self.consume(step)
        self.assertEqual(step[1].next_token_ids.tolist(), [[1, 7, 7, 7]])
        self.assert_abort_releases_incomplete_block(req)

    def test_abort_with_masks_remaining_releases_retained_block_once(self):
        req = self.req([1])
        logits = torch.zeros(BLOCK, VOCAB)
        logits[1, 7] = 20
        step = self.launch([req], logits=logits)
        self.consume(step)
        self.assertEqual(step[1].next_token_ids.tolist(), [[1, 7, MASK, MASK]])
        self.assert_abort_releases_incomplete_block(req)

    def assert_abort_releases_incomplete_block(self, req):
        self.assertFalse(req.finished())
        self.assertIsNotNone(req.dllm_block)
        self.assertFalse(req.dllm_block.done)
        self.assertTrue(req.dllm_incomplete_ids)
        self.assertFalse(req.output_ids)
        self.assertTrue(req.kv.holds_kv)
        self.assertLess(self.allocator.available_size(), self.free_kv_at_start)

        self.scheduler._abort_dllm_req(req)

        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertFalse(req.kv.holds_kv)
        self.assertNotIn(req, list(self.manager.waiting_queue))
        self.send_abort_output.assert_called_once()
        self.assert_everything_returned()

    def test_abort_with_launch_in_flight_ignores_the_late_result(self):
        aborted = self.req([1])
        survivor = self.req([2])
        step = self.launch([aborted, survivor])

        # The abort arrives before this launch's result is processed.
        self.scheduler._abort_dllm_req(aborted)
        self.assertFalse(aborted.kv.holds_kv)
        self.assert_no_double_free()
        table = self.req_pool.req_to_token.clone()
        kv, rows = self.free_kv(), self.free_rows()

        self.consume(step)

        # The late result commits, streams and frees nothing for the aborted row.
        self.assertFalse(aborted.output_ids)
        self.scheduler.output_streamer.stream_output.assert_not_called()
        self.assertEqual(self.free_kv(), kv)
        self.assertEqual(self.free_rows(), rows)
        self.assertTrue(torch.equal(self.req_pool.req_to_token, table))
        self.assertTrue(survivor.kv.holds_kv)
        self.send_abort_output.assert_called_once()

        self.scheduler._abort_dllm_req(survivor)
        self.assert_everything_returned()

    def test_abort_after_block_commits_leaves_only_that_block_cached(self):
        req = self.req([1])
        self.run_block([req])

        # Between blocks: the committed block is in the tree, locked by the request.
        self.assertEqual(list(req.output_ids), [7, 7, 7])
        self.assertTrue(req.kv.holds_kv)
        self.assertEqual(self.cache.protected_size(), BLOCK)

        self.scheduler._abort_dllm_req(req)

        self.assertFalse(req.kv.holds_kv)
        self.assert_no_double_free()
        # The tree keeps the committed block, unlocked; the request holds nothing.
        self.assertEqual(self.cache.protected_size(), 0)
        self.assertEqual(self.cache.evictable_size(), BLOCK)
        self.assertEqual(
            self.allocator.available_size(), self.free_kv_at_start - BLOCK
        )
        self.drain_cache()
        self.assert_everything_returned()

    def test_stalled_retraction_releases_the_victim_once_and_it_resumes(self):
        survivor = self.req([1])
        victim = self.req([2])
        self.run_block([survivor, victim])

        self.scheduler._retract_stalled_dllm_request()

        # The newest holder is retracted. It keeps its output and its queue slot.
        self.assertFalse(victim.kv.holds_kv)
        self.assertFalse(victim.finished())
        self.assertIn(victim, list(self.manager.waiting_queue))
        self.assertEqual(list(victim.output_ids), [7, 7, 7])
        self.assertIsNone(victim.dllm_block)
        self.assertFalse(victim.dllm_incomplete_ids)
        self.assertTrue(survivor.kv.holds_kv)
        self.assert_no_double_free()

        # Resuming re-encodes the prompt and committed output from a fresh row.
        victim.init_next_round_input(self.cache)
        victim.determine_dllm_phase()
        self.assertEqual(list(victim.full_untruncated_fill_ids[:BLOCK]), [2, 7, 7, 7])
        self.consume(self.launch([victim]))
        self.assertTrue(victim.kv.holds_kv)
        self.assert_no_double_free()

        self.scheduler._abort_dllm_req(victim)
        self.scheduler._abort_dllm_req(survivor)
        self.drain_cache()
        self.assert_everything_returned()

    def test_pause_retract_mid_block_drops_the_block_and_rebuilds_it(self):
        first = self.req([1])
        second = self.req([2])
        self.consume(self.launch([first, second]))
        self.assertTrue(first.dllm_incomplete_ids)

        # pause_generation(mode="retract") once the in-flight result is processed.
        self.assertEqual(
            retract_all(
                reqs=[first, second], request_retirer=self.scheduler.request_retirer
            ),
            [],
        )

        for req in (first, second):
            self.assertFalse(req.finished())
            self.assertFalse(req.kv.holds_kv)
            self.assertIsNone(req.dllm_block)
            self.assertFalse(req.dllm_incomplete_ids)
        # Nothing was committed, so nothing is cached.
        self.assert_everything_returned()

        # Resuming reruns the block from its masks on fresh KV.
        for req in (first, second):
            req.init_next_round_input(self.cache)
            req.determine_dllm_phase()
        self.run_block([first, second])
        self.assertEqual(list(first.output_ids), [7, 7, 7])
        self.assertEqual(list(second.output_ids), [7, 7, 7])

        self.scheduler._abort_dllm_req(first)
        self.scheduler._abort_dllm_req(second)
        self.drain_cache()
        self.assert_everything_returned()

    def test_timeout_abort_keeps_its_reason_and_releases_once(self):
        req = self.req([1])
        self.consume(self.launch([req]))
        message = "Request running timeout reached."
        reason = {
            "type": "abort",
            "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
            "message": message,
        }

        # Scheduler.abort_request first aborts the request in its dLLM list.
        self.manager.waiting_queue.abort(
            AbortReq(
                rid=req.rid,
                exact_match=True,
                abort_message=message,
                finished_reason=reason,
            )
        )

        self.assertFalse(req.kv.holds_kv)
        self.assert_everything_returned()
        self.send_abort_output.assert_called_once()
        # The client must see the timeout, not a generic abort.
        sent = self.send_abort_output.call_args.args[0]
        self.assertEqual(sent.finished_reason, reason)


if __name__ == "__main__":
    unittest.main()
