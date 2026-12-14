"""Priority preemption recomputes running_batch.batch_is_full after freeing slots."""

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _make_req(
    rid: str,
    prompt_len: int,
    max_new_tokens: int,
    priority: int,
    token_base: int,
    entry_time: float,
) -> Req:
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", range(token_base, token_base + prompt_len)),
        sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
        priority=priority,
    )
    req.time_stats.wait_queue_entry_time = entry_time
    return req


class TestPreemptResetsBatchIsFull(unittest.TestCase):
    def _build_scheduler(
        self,
        *,
        kv_size: int = 640,
        page_size: int = 16,
        max_running_requests: int = 3,
        chunked_prefill_size: int = 512,
        req_pool_size: int = 32,
        max_running_requests_cap: int | None = None,
    ):
        server_args = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            device="cpu",
            attention_backend="torch_native",
            prefill_attention_backend="torch_native",
            decode_attention_backend="torch_native",
            page_size=page_size,
            max_running_requests=max_running_requests,
            max_running_requests_cap=max_running_requests_cap,
            pp_max_micro_batch_size=max_running_requests,
            chunked_prefill_size=chunked_prefill_size,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=True,
            schedule_policy="fcfs",
            disable_overlap_schedule=True,
        )
        server_args.check_server_args()
        override = get_context().override_server_args(
            device="cpu",
            attention_backend="torch_native",
            prefill_attention_backend="torch_native",
            decode_attention_backend="torch_native",
            page_size=page_size,
            max_running_requests=max_running_requests,
            max_running_requests_cap=max_running_requests_cap,
            pp_max_micro_batch_size=max_running_requests,
            chunked_prefill_size=chunked_prefill_size,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=True,
            schedule_policy="fcfs",
            disable_overlap_schedule=True,
        )
        override.install()
        self.addCleanup(override.restore)

        kv_pool = MHATokenToKVPool(
            size=kv_size,
            page_size=page_size,
            dtype=torch.float16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = PagedTokenToKVPoolAllocator(
            size=kv_size,
            page_size=page_size,
            dtype=torch.float16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        allocator.use_triton_kernels = False
        allocator.supports_fused_decode_write = False
        req_pool = ReqToTokenPool(
            size=req_pool_size,
            row_width=2048,
            device="cpu",
            enable_memory_saver=False,
        )
        tree_cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=page_size,
            )
        )

        sched = Scheduler.__new__(Scheduler)
        sched.server_args = server_args
        sched.page_size = page_size
        sched.max_running_requests = max_running_requests
        sched.max_prefill_tokens = 4096
        sched.max_prefill_bs = 32
        sched.chunked_prefill_size = chunked_prefill_size
        sched.new_token_ratio = 1.0
        sched.new_token_ratio_tracker = SimpleNamespace(current=1.0)
        sched.enable_mixed_chunk = False
        sched.is_mixed_chunk = False
        sched.is_hybrid_swa = False
        sched.min_free_slots_delayer = None
        sched.disagg_prefill_bootstrap_queue = None
        sched.dynamic_chunk_sizer = None
        sched.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        sched.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=SimpleNamespace(),
                prefill_aware_swa=False,
            )
        )
        sched.hisparse_coordinator = None
        sched.enable_hierarchical_cache = False
        sched.sampling_params_pool = SimpleNamespace(
            admit=lambda reqs: None, release=lambda req: None
        )
        sched.load_inquirer = SimpleNamespace(
            _get_num_pending_tokens=lambda **kwargs: 0
        )
        sched.enable_priority_scheduling = True
        sched.enable_priority_preemption = True
        sched.priority_scheduling_preemption_threshold = 0
        sched.enable_lora = False
        sched.lora_drainer = None
        sched.enable_hicache_storage = False
        sched.enable_lmcache = False
        sched.enable_unified_cache_external_linker = False
        sched.enable_unified_memory = False
        sched.enable_prefill_delayer = False
        sched.enable_dynamic_chunking = False
        sched.enable_dp_attention = False
        sched.is_generation = True
        sched.dllm_config = None
        sched.truncation_align_size = None
        sched.spec_algorithm = SpeculativeAlgorithm.NONE
        sched.disagg_prefill_transfer_queue = []
        sched.prefill_admission_no_token = False
        sched.processed_tokens_counter = 0
        sched.retracted_reqs = []
        sched.running_batch = None
        sched.tree_cache = tree_cache
        sched.req_to_token_pool = req_pool
        sched.token_to_kv_pool_allocator = allocator
        sched.model_config = SimpleNamespace(
            context_len=2048,
            token_id_vocab_size=32000,
            vocab_size=32000,
            is_encoder_decoder=False,
            is_multimodal=False,
            is_multimodal_gen=False,
            is_generation=True,
            hf_config=SimpleNamespace(),
        )
        sched.schedule_planner = SchedulePlanner(
            policy="fcfs",
            tree_cache=tree_cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=True,
        )
        sched.waiting_queue = IndexedReqList(ListKind.WAITING)
        sched.chunked_reqs = KeyedReqList(ListKind.CHUNKED)
        sched.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        sched.decoding_reqs = KeyedReqList(ListKind.DECODING)
        sched.disagg_prefill_inflight_queue = KeyedReqList(ListKind.PD_SENDING)
        sched.beam_coordinator = SimpleNamespace(
            handle_retract=lambda req: False,
            handle_abort=lambda req: False,
            pending_member_rows=lambda batch: 0,
            pending_member_rows_of=lambda reqs: 0,
        )
        sched.request_retirer = RequestRetirer(
            tree_cache=tree_cache,
            beam_coordinator=sched.beam_coordinator,
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=SimpleNamespace(release=lambda req: None),
            send_abort_output=lambda abort_req, req: None,
            stream_output=lambda *args, **kwargs: None,
        )
        sched.invariant_checker = SimpleNamespace(check_admitted=lambda admitted: None)
        sched.requeued_from_preempt = []

        def _record_requeue(req: Req, *args, **kwargs) -> None:
            sched.requeued_from_preempt.append(req.rid)
            move([req], sched.waiting_queue)

        sched._add_request_to_queue = _record_requeue
        sched._ack_waiting_health_checks = lambda: None
        sched._maybe_log_schedule_decision = lambda **kwargs: None
        sched._drop_unadmitted_match = lambda req: None
        sched._get_prefill_tile_block_m = lambda: 64
        return sched, req_pool, allocator, tree_cache

    def _attach_running(self, reqs, req_pool, allocator, tree_cache) -> ScheduleBatch:
        for r in reqs:
            slot = req_pool.alloc([r])[0]
            prompt_len = len(r.origin_input_ids)
            kv_locs = allocator.alloc_extend(
                prefix_lens=torch.tensor([0], dtype=torch.int64),
                prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([prompt_len], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([prompt_len], dtype=torch.int64),
                last_loc=torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=prompt_len,
            )
            self.assertIsNotNone(kv_locs)
            req_pool.req_to_token[slot, :prompt_len] = kv_locs
            r.kv.req_pool_idx = slot
            r.kv.set_row_len(prompt_len)
            r.kv.cache_protected_len = 0
            r.last_node = tree_cache.root_node
            r.lock = tree_cache.lock(tree_cache.root_node)

        batch = ScheduleBatch(
            reqs=list(reqs),
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=tree_cache,
            model_config=SimpleNamespace(
                context_len=2048, is_encoder_decoder=False, is_multimodal=False
            ),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            device="cpu",
        )
        batch.req_pool_indices = torch.tensor(
            [r.kv.req_pool_idx for r in reqs], dtype=torch.int64
        )
        batch.req_pool_indices_cpu = batch.req_pool_indices.clone()
        batch.seq_lens = torch.tensor(
            [len(r.origin_input_ids) for r in reqs], dtype=torch.int64
        )
        batch.seq_lens_cpu = batch.seq_lens.clone()
        batch.orig_seq_lens = batch.seq_lens.clone()
        batch.out_cache_loc = torch.zeros(len(reqs), dtype=torch.int64)
        batch.sampling_info = SimpleNamespace(filter_batch=lambda keep_indices: None)
        batch.batch_is_full = False
        return batch

    def test_preempt_freeing_multiple_slots_does_not_over_preempt_survivor(self):
        """When H1 preempts L2 and L3 (freeing 2 slots), H2 uses the remaining
        free slot without needlessly preempting L1."""
        sched, req_pool, allocator, tree_cache = self._build_scheduler()
        l1 = _make_req("L1", 32, 200, priority=10, token_base=100, entry_time=1.0)
        l2 = _make_req("L2", 32, 200, priority=10, token_base=200, entry_time=2.0)
        l3 = _make_req("L3", 32, 200, priority=10, token_base=300, entry_time=3.0)
        move([l1, l2, l3], sched.decoding_reqs)
        running_batch = self._attach_running(
            [l1, l2, l3], req_pool, allocator, tree_cache
        )
        sched.running_batch = running_batch

        h1 = _make_req("H1", 32, 200, priority=0, token_base=400, entry_time=4.0)
        h2 = _make_req("H2", 32, 32, priority=0, token_base=500, entry_time=5.0)
        move([h1, h2], sched.waiting_queue)

        new_batch, post_running = sched._get_new_batch_prefill_raw(
            running_batch=running_batch,
            prefill_delayer_single_pass=None,
        )

        self.assertIsNotNone(new_batch)
        self.assertEqual([r.rid for r in new_batch.reqs], ["H1", "H2"])
        self.assertEqual([r.rid for r in post_running.reqs], ["L1"])
        self.assertEqual(len(sched.requeued_from_preempt), 2)
        self.assertFalse(post_running.batch_is_full)

    def test_preempt_freeing_multiple_slots_admits_next_equal_priority_request(self):
        """When H1 preempts L1 and L2 leaving only equal-priority M1 running,
        H2 must be admitted into the freed slot rather than blocked on M1."""
        sched, req_pool, allocator, tree_cache = self._build_scheduler()
        m1 = _make_req("M1", 32, 200, priority=0, token_base=100, entry_time=1.0)
        l1 = _make_req("L1", 32, 200, priority=10, token_base=200, entry_time=2.0)
        l2 = _make_req("L2", 32, 200, priority=10, token_base=300, entry_time=3.0)
        move([m1, l1, l2], sched.decoding_reqs)
        running_batch = self._attach_running(
            [m1, l1, l2], req_pool, allocator, tree_cache
        )
        sched.running_batch = running_batch

        h1 = _make_req("H1", 32, 200, priority=0, token_base=400, entry_time=4.0)
        h2 = _make_req("H2", 32, 32, priority=0, token_base=500, entry_time=5.0)
        move([h1, h2], sched.waiting_queue)

        new_batch, post_running = sched._get_new_batch_prefill_raw(
            running_batch=running_batch,
            prefill_delayer_single_pass=None,
        )

        self.assertIsNotNone(new_batch)
        self.assertEqual([r.rid for r in new_batch.reqs], ["H1", "H2"])
        self.assertEqual([r.rid for r in post_running.reqs], ["M1"])
        self.assertEqual(len(sched.requeued_from_preempt), 2)
        self.assertNotIn(h2, sched.waiting_queue)
        self.assertFalse(post_running.batch_is_full)

    def test_preempt_keeps_batch_is_full_when_runtime_cap_still_saturated(self):
        """If a lowered max_running_requests_cap leaves no allocatable slots
        even after preemption, batch_is_full must remain True even with a
        single waiting candidate."""
        sched, req_pool, allocator, tree_cache = self._build_scheduler(
            kv_size=1024, max_running_requests=4, max_running_requests_cap=1
        )
        m1 = _make_req("M1", 32, 100, priority=0, token_base=100, entry_time=1.0)
        m2 = _make_req("M2", 32, 100, priority=0, token_base=200, entry_time=2.0)
        l1 = _make_req("L1", 32, 100, priority=10, token_base=300, entry_time=3.0)
        move([m1, m2, l1], sched.decoding_reqs)
        running_batch = self._attach_running(
            [m1, m2, l1], req_pool, allocator, tree_cache
        )
        sched.running_batch = running_batch

        h1 = _make_req("H1", 32, 32, priority=0, token_base=400, entry_time=4.0)
        move([h1], sched.waiting_queue)

        new_batch, post_running = sched._get_new_batch_prefill_raw(
            running_batch=running_batch,
            prefill_delayer_single_pass=None,
        )

        self.assertIsNotNone(new_batch)
        self.assertEqual([r.rid for r in new_batch.reqs], ["H1"])
        self.assertEqual([r.rid for r in post_running.reqs], ["M1", "M2"])
        self.assertTrue(post_running.batch_is_full)

    def test_preempt_counts_skipped_chunked_req_when_recomputing_batch_is_full(self):
        """A skipped chunked request in adder.counted_reqs (not can_run_list)
        must still be counted when recomputing batch_is_full after preemption."""
        sched, req_pool, allocator, tree_cache = self._build_scheduler(
            kv_size=1024, max_running_requests=3, max_running_requests_cap=2
        )
        m1 = _make_req("M1", 32, 100, priority=0, token_base=100, entry_time=1.0)
        l1 = _make_req("L1", 32, 100, priority=10, token_base=200, entry_time=2.0)
        move([m1, l1], sched.decoding_reqs)
        running_batch = self._attach_running([m1, l1], req_pool, allocator, tree_cache)
        sched.running_batch = running_batch

        # Active chunked request skipped for this pass (counted_reqs=[c0], can_run_list=[]).
        c0 = _make_req("C0", 256, 32, priority=0, token_base=300, entry_time=0.5)
        c0.prefix_len = 64
        c0.extend_end = 64
        c0.last_node = tree_cache.root_node
        c0.lock = tree_cache.lock(tree_cache.root_node)
        move([c0], sched.chunked_reqs)
        sched.schedule_planner.next_chunk_tokens = lambda *args, **kwargs: 0

        h1 = _make_req("H1", 32, 32, priority=0, token_base=700, entry_time=4.0)
        move([h1], sched.waiting_queue)

        new_batch, post_running = sched._get_new_batch_prefill_raw(
            running_batch=running_batch,
            prefill_delayer_single_pass=None,
        )

        self.assertIsNotNone(new_batch)
        self.assertEqual([r.rid for r in new_batch.reqs], ["H1"])
        self.assertEqual([r.rid for r in post_running.reqs], ["M1"])
        self.assertTrue(post_running.batch_is_full)

    def test_skipped_beam_candidate_does_not_poison_following_non_beam_candidate(self):
        """Recomputing batch_is_full after preemption must use batch-level
        capacity (not a skipped beam candidate's beam_width), so a subsequent
        non-beam candidate can still use freed request slots."""
        sched, req_pool, allocator, tree_cache = self._build_scheduler(
            kv_size=1024, max_running_requests=4, req_pool_size=5
        )
        m1 = _make_req("M1", 32, 100, priority=0, token_base=100, entry_time=1.0)
        m2 = _make_req("M2", 32, 100, priority=0, token_base=200, entry_time=2.0)
        l1 = _make_req("L1", 32, 100, priority=10, token_base=300, entry_time=3.0)
        move([m1, m2, l1], sched.decoding_reqs)
        running_batch = self._attach_running(
            [m1, m2, l1], req_pool, allocator, tree_cache
        )
        sched.running_batch = running_batch

        # Beam candidate (width 4) sees 2 free rows -> 2 // 4 == 0, triggers
        # preemption of L1 (leaving 3 free rows: still 3 // 4 == 0 for beam,
        # but 2 allocatable slots for non-beam), then skips on unfinished L3 prefetch.
        b1 = _make_req("B1", 32, 32, priority=0, token_base=400, entry_time=4.0)
        b1.beam_group = SimpleNamespace(beam_width=4)
        h2 = _make_req("H2", 32, 32, priority=0, token_base=500, entry_time=5.0)
        move([b1, h2], sched.waiting_queue)

        sched.enable_hicache_storage = True
        tree_cache.check_prefetch_progress = lambda handle: handle.rid != "B1"
        tree_cache.pop_prefetch_loaded_span = lambda handle: (0, None)
        sched._prefetch_after_device_hit_loss = lambda req: False

        new_batch, post_running = sched._get_new_batch_prefill_raw(
            running_batch=running_batch,
            prefill_delayer_single_pass=None,
        )

        self.assertIsNotNone(new_batch)
        self.assertEqual([r.rid for r in new_batch.reqs], ["H2"])
        self.assertEqual([r.rid for r in post_running.reqs], ["M1", "M2"])
        self.assertIn(b1, sched.waiting_queue)
        self.assertNotIn(h2, sched.waiting_queue)
        self.assertFalse(post_running.batch_is_full)

    def test_dllm_process_incoming_resets_batch_is_full_after_multi_slot_preempt(self):
        """SchedulerDllmMixin.process_dllm_incoming_reqs must likewise recompute
        batch_is_full after preemption frees multiple slots."""
        running_reqs = [SimpleNamespace(rid=f"L{i}") for i in range(3)]
        running_batch = SimpleNamespace(reqs=running_reqs, batch_is_full=False)
        preempt_calls = []
        alloc_calls = []

        class _FakeAdder:
            def __init__(self):
                self.can_run_list = []

            def preempt_to_schedule(self, req, retirer):
                preempt_calls.append(req.rid)
                # Preempt 2 running requests on first call -> 2 slots freed.
                running_batch.reqs[:] = running_batch.reqs[:1]
                return True

            def add_one_req(self, req, has_chunked_req, truncation_align_size):
                self.can_run_list.append(req)
                return AddReqResult.CONTINUE

        class _FakeDllmScheduler(SchedulerDllmMixin):
            def __init__(self):
                self.max_running_requests = 3
                self.enable_priority_preemption = True
                self.request_retirer = None
                self.tree_cache = None
                self.truncation_align_size = None

            def get_num_allocatable_reqs(
                self,
                running_bs,
                beam_width=None,
                running_batch=None,
                num_held_rows=0,
                admitted_reqs=(),
            ):
                alloc_calls.append((running_bs, running_batch, list(admitted_reqs)))
                return max(0, self.max_running_requests - running_bs)

        sched = _FakeDllmScheduler()
        adder = _FakeAdder()
        reqs = [
            SimpleNamespace(
                rid="H1",
                kv=SimpleNamespace(holds_kv=False),
                init_next_round_input=lambda cache: None,
            ),
            SimpleNamespace(
                rid="H2",
                kv=SimpleNamespace(holds_kv=False),
                init_next_round_input=lambda cache: None,
            ),
        ]

        res = sched.process_dllm_incoming_reqs(adder, reqs, running_batch)
        self.assertEqual(res, AddReqResult.CONTINUE)
        self.assertEqual([r.rid for r in adder.can_run_list], ["H1", "H2"])
        self.assertEqual(preempt_calls, ["H1"])
        self.assertEqual(len(alloc_calls), 3)
        for _, seen_batch, _ in alloc_calls:
            self.assertIs(seen_batch, running_batch)
        self.assertEqual(alloc_calls[0][0], 3)
        self.assertEqual(alloc_calls[1][0], 1)
        self.assertEqual(alloc_calls[1][2], [])
        self.assertEqual(alloc_calls[2][0], 1)
        self.assertEqual([r.rid for r in alloc_calls[2][2]], ["H1"])
        self.assertFalse(running_batch.batch_is_full)


if __name__ == "__main__":
    unittest.main()
