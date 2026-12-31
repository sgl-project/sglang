"""Real CPU SWA lifecycle, unlike the budget-only admission fixtures.

Forward metadata is synthetic; cache/allocator/admission/checkpoint/retirement
are production code. These tests do not prove GPU forward or collective order.
"""

import json
import os
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.role_switch.local import prefill_hooks
from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.disaggregation.role_switch.local.role_switch_admission import (
    _swa_reservation,
    admit_whole_prefill,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_pending import (
    reserve_carry_decode,
)
from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import disable_cp_strategy, get_cp_strategy
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.alloc.demand import PrefillWrite
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _Pool:
    page = 256
    chunk = 2048
    window = 128

    def __init__(self, *, eagle=False, swa=8192, full=524288, disabled=False):
        self.eagle = eagle
        self.full = full
        self.swa = swa
        self.pool = ReqToTokenPool(
            size=16, row_width=65536, device="cpu", enable_memory_saver=False
        )
        kv = SWAKVPool(
            size=full,
            size_swa=swa,
            page_size=self.page,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cpu",
        )
        self.allocator = SWATokenToKVPoolAllocator(
            size=full,
            size_swa=swa,
            page_size=self.page,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv,
            need_sort=False,
            req_to_token_pool=self.pool,
        )
        self.allocator.full_attn_allocator.use_triton_kernels = False
        self.allocator.swa_attn_allocator.use_triton_kernels = False
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=disabled,
                req_to_token_pool=self.pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=self.page,
                is_eagle=eagle,
                sliding_window_size=self.window,
                tree_core_backend="python",
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.SWA), window=self.window
                ),
            )
        )
        s = self.scheduler = SchedulerDisaggregationPrefillMixin()
        s.tree_cache = self.cache
        s.token_to_kv_pool_allocator = self.allocator
        s.req_to_token_pool = self.pool
        s.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(16)
        s.disaggregation_mode = DisaggregationMode.PREFILL
        s.page_size = self.page
        s.chunked_prefill_size = self.chunk
        s._pd_prefill_quiesced = False
        s.spec_algorithm = (
            SpeculativeAlgorithm.EAGLE if eagle else SpeculativeAlgorithm.NONE
        )
        s.spec_worker = SimpleNamespace(
            speculative_num_steps=1,
            topk=1,
            speculative_num_draft_tokens=2,
            draft_runner=SimpleNamespace(
                model_config=SimpleNamespace(spec_hidden_size=8, vocab_size=100)
            ),
        )
        s.disagg_carry_queue = IndexedReqList(LocalListKind.CARRY)
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        s.paused_decode_queue = IndexedReqList(LocalListKind.PAUSED_DECODE)
        s.chunked_req = None
        self.sent_abort_outputs = []
        s.request_retirer = RequestRetirer(
            tree_cache=self.cache,
            beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=SimpleNamespace(release=lambda req: None),
            send_abort_output=self.sent_abort_outputs.append,
            stream_output=lambda *args: None,
        )
        self.aborts = []
        s._abort_unavailable = lambda req, *, message: self.aborts.append(
            (req.rid, message)
        )
        self.reqs = []
        self.steps = []
        self.carry_tails = {}
        self.tail_identity_checks = 0
        self.p_to_d_released = 0

    def check_carry_tails(self):
        """Eviction/allocation/checkpoint must not recycle any parked tail slot."""
        for req, row, full, swa in self.carry_tails.values():
            if not req.kv.holds_kv:
                continue
            assert req.kv.req_pool_idx == row
            end = len(req.origin_input_ids)
            live_full = self.pool.req_to_token[row, end - self.window : end]
            assert torch.equal(live_full, full)
            live_swa = self.allocator.full_to_swa_index_mapping[live_full.long()]
            assert bool((live_swa > 0).all())
            assert torch.equal(live_swa, swa)
            self.tail_identity_checks += 1

    def remember_carry_tail(self, req):
        row = req.kv.req_pool_idx
        end = len(req.origin_input_ids)
        full = self.pool.req_to_token[row, end - self.window : end].clone()
        swa = self.allocator.full_to_swa_index_mapping[full.long()].clone()
        assert bool((full > 0).all()) and bool((swa > 0).all())
        self.carry_tails[req.rid] = (req, row, full, swa)

    def req(self, length=32768, *, shared=(), skip=False, output=128):
        i = len(self.reqs)
        tokens = list(shared) + list(
            range(i * 100000 + len(shared) + 1, i * 100000 + length + 1)
        )
        req = Req(
            f"swa-{i}",
            None,
            array("q", tokens),
            SamplingParams(max_new_tokens=output),
            bootstrap_host="local-cpu",
        )
        req.skip_radix_cache_insert = skip
        req.init_next_round_input(tree_cache=self.cache)
        self.reqs.append(req)
        return req

    def adder(self, *, chunk=None, continuation=False):
        adder = PrefillAdder(
            page_size=self.page,
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=None,
            estimator=DecodeTokenEstimator.fixed(1.0),
            rem_input_tokens=self.chunk,
            rem_chunk_tokens=self.chunk if chunk is None else chunk,
            max_running_requests=16,
        )
        adder._pd_continuation_pass = continuation
        reserve_carry_decode(self.scheduler, adder)
        return adder

    def admit(self, req, adder=None, *, bypass=False):
        adder = self.adder() if adder is None else adder
        if bypass:
            result = PrefillAdder.add_one_req(adder, req, False, None)
        else:
            result = admit_whole_prefill(
                PrefillAdder.add_one_req, self.scheduler, adder, req, False, None
            )
        return result, adder

    def run(self, req, *, bypass=False):
        _, adder = self.admit(req, bypass=bypass)
        assert any(r is req for r in adder.can_run_list), (self.aborts, req.rid)
        self.pool.alloc([req])
        if req.prefix_len:
            self.pool.write(
                (req.kv.req_pool_idx, slice(0, req.prefix_len)),
                self.cache.path_device_indices(req.last_node)[: req.prefix_len],
            )
            req.kv.set_row_len(req.prefix_len)
        while True:
            self.check_carry_tails()
            start, end = req.prefix_len, req.extend_end
            need = end - start
            before = (
                self.swa
                - self.allocator.swa_available_size()
                - self.cache.window_evictable_size("swa")
            )
            available = self.allocator.swa_available_size()
            assert available + self.cache.window_evictable_size("swa") >= need
            if available < need:
                self.cache.evict(
                    EvictParams(window_num_tokens={"swa": need - available})
                )
            self.check_carry_tails()
            prefix = torch.tensor([start], dtype=torch.int64)
            seq = torch.tensor([end], dtype=torch.int64)
            last = (
                self.pool.req_to_token[req.kv.req_pool_idx, start - 1].reshape(1)
                if start
                else torch.tensor([-1], dtype=torch.int64)
            )
            loc = self.allocator.alloc_extend(prefix, prefix, seq, seq, last, need)
            assert loc is not None
            self.check_carry_tails()
            self.pool.write((req.kv.req_pool_idx, slice(start, end)), loc)
            req.kv.set_row_len(end)
            finished = end == len(req.origin_input_ids)
            self.scheduler.chunked_req = None if finished else req
            if finished and self.eagle:
                req.output_ids.append(1)
                req.output_topk_p = torch.tensor([0.5])
                req.output_topk_index = torch.tensor([1])
                req.hidden_states_tensor = torch.arange(8, dtype=torch.float32)
            completion = prefill_hooks.complete(
                # Seams are plain methods, so call the native body directly and
                # let this test invoke the local completion once.
                SchedulerDisaggregationPrefillMixin._checkpoint_disagg_prefill_native,
                self.scheduler,
                req,
            )
            self.check_carry_tails()
            protected = (
                self.swa
                - self.allocator.swa_available_size()
                - self.cache.window_evictable_size("swa")
            )
            self.steps.append(
                dict(
                    rid=req.rid,
                    start=start,
                    end=end,
                    need=need,
                    before_protected=before,
                    allocation_peak=before + need,
                    protected=protected,
                    carry=len(self.scheduler.disagg_carry_queue),
                    full_available=self.allocator.full_available_size(),
                    completion=completion,
                    swa_offset=adder.memory_budget.swa_offset,
                    total_offset=adder.memory_budget.total_offset,
                )
            )
            assert all(r.kv.holds_kv for r in self.reqs)
            if finished:
                assert completion is True
                self.remember_carry_tail(req)
                break
            # Same cursor advancement as the native chunk-result path; no new
            # prefix matching/recomputation of already completed chunks.
            req.prefix_len = end
            adder = self.adder(continuation=True)
            adder.add_chunked_req(req, adder.chunk_budget(req))
            assert any(r is req for r in adder.can_run_list), req.rid
        return req

    def distribute(self, *, rank=0, width=4):
        """Run the real P->D owner distribution and replica release on one rank."""
        from sglang.srt.disaggregation.role_switch.local import (
            role_switch_dp_distribute as distribute,
        )

        releases = []
        original = self.scheduler.request_retirer.release

        def tracked(req, *, checkpoint):
            releases.append((req.rid, checkpoint))
            return original(req, checkpoint=checkpoint)

        parallel = SimpleNamespace(attn_dp_size=width, attn_dp_rank=rank, tp_rank=rank)
        with (
            patch(
                "sglang.srt.disaggregation.role_switch.local.role_switch_speculative.validate_carry"
            ),
            patch.object(distribute, "_maybe_connect_detok"),
            patch.object(distribute, "get_parallel", return_value=parallel),
            patch.object(
                self.scheduler.request_retirer,
                "release",
                side_effect=tracked,
            ),
        ):
            distribute._distribute_and_reinject(self.scheduler)
        self.p_to_d_released += len(releases)
        return releases

    def close(self, label):
        self.check_carry_tails()
        carry_before = list(self.scheduler.disagg_carry_queue)
        waiting_before = {req.rid for req in self.scheduler.waiting_queue}
        released = self.distribute()
        assert len(self.scheduler.disagg_carry_queue) == 0
        released_rids = {rid for rid, _ in released}
        assert all(checkpoint is False for _, checkpoint in released)
        released_reqs = [req for req in carry_before if req.rid in released_rids]
        owners = [req for req in carry_before if req.rid not in released_rids]
        assert all(not req.kv.holds_kv for req in released_reqs)
        assert all(req.kv.holds_kv for req in owners)
        assert {req.rid for req in self.scheduler.waiting_queue} == (
            waiting_before | {req.rid for req in owners}
        )
        assert self.sent_abort_outputs == []
        # Repeated P->D on empty carry is a no-op.
        assert self.distribute() == []
        self.check_carry_tails()
        for req in self.reqs:
            if req.kv.holds_kv:
                req.finish_outside_step(FINISH_ABORT())
                self.scheduler.request_retirer.release(req, checkpoint=False)
        self.cache.evict(
            EvictParams(num_tokens=self.full, window_num_tokens={"swa": self.swa})
        )
        assert self.allocator.full_available_size() == self.full
        assert self.allocator.swa_available_size() == self.swa
        out = os.environ.get("SWA_TEST_EVIDENCE")
        if out:
            path = Path(out) / f"{label}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    dict(
                        eagle=self.eagle,
                        full=self.full,
                        swa=self.swa,
                        steps=self.steps,
                        aborts=self.aborts,
                        released_carry=len(released),
                        p_to_d_released=self.p_to_d_released,
                        abort_outputs=len(self.sent_abort_outputs),
                        tail_identity_checks=self.tail_identity_checks,
                        protected_tail_tokens=sum(
                            len(t[2]) for t in self.carry_tails.values()
                        ),
                        pools_restored=True,
                    ),
                    indent=2,
                )
                + "\n"
            )


class SwaLifecycleTests(CustomTestCase):
    def setUp(self):
        ctx = get_context().override_server_args(
            pd_role_switch_local=True,
            tp_size=4,
            attn_cp_size=4,
            enable_prefill_cp=True,
            cp_strategy="interleave",
        )
        ctx.install()
        self.addCleanup(ctx.restore)
        self.cp = disable_cp_strategy()
        self.cp.__enter__()
        self.addCleanup(self.cp.__exit__, None, None, None)

    def test_native_eight_carries_and_continuations_recycle_swa(self):
        """Replicated P carry FULL stays alive while old SWA windows are evictable."""
        strategy = get_cp_strategy()
        self.assertEqual(strategy.cp_size, 4)
        self.assertFalse(strategy.cp_kv_sharded)
        for eagle in (False, True):
            for eager in (False, True):
                with (
                    self.subTest(eagle=eagle, eager=eager),
                    envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(
                        eager
                    ),
                ):
                    p = _Pool(eagle=eagle)
                    for _ in range(8):
                        p.run(p.req(), bypass=True)
                    self.assertEqual(len(p.scheduler.disagg_carry_queue), 8)
                    self.assertEqual(
                        p.allocator.full_available_size(), p.full - 8 * 32768
                    )
                    self.assertLessEqual(
                        max(s["allocation_peak"] for s in p.steps), p.swa
                    )
                    self.assertEqual(
                        p.steps[-1]["protected"], 8 * (512 if eagle else 256)
                    )
                    p.close(f"native_eight_eagle{eagle}_eager{eager}")

    def test_p_to_d_release_reclaims_rank_kv_and_keeps_paused_owner(self):
        """P->D keeps only rank-owned carry KV, freeing non-owner FULL/SWA slots."""
        for eagle in (False, True):
            with self.subTest(eagle=eagle):
                p = _Pool(eagle=eagle, swa=32768)
                # Skip tree insertion to observe exact allocator reclamation.
                for _ in range(8):
                    p.run(p.req(length=2048, skip=True), bypass=True)
                self.assertEqual(len(p.scheduler.disagg_carry_queue), 8)
                before_full = p.allocator.full_available_size()
                before_swa = p.allocator.swa_available_size()
                paused = p.reqs[0]
                paused._pd_decode_owner = 0
                move([paused], p.scheduler.paused_decode_queue)
                releases = p.distribute(rank=0, width=4)
                # Fresh carries are reqs[1..7]; rank 0 owns indices 1 and 5.
                released = [p.reqs[i] for i in (2, 3, 4, 6, 7)]
                owners = [p.reqs[i] for i in (1, 5)]
                self.assertEqual(
                    [rid for rid, _ in releases],
                    [req.rid for req in released],
                )
                self.assertEqual(
                    {req.rid for req in p.scheduler.waiting_queue},
                    {req.rid for req in owners},
                )
                self.assertEqual(list(p.scheduler.paused_decode_queue), [paused])
                self.assertTrue(paused.kv.holds_kv)
                self.assertFalse(paused.finished())
                self.assertTrue(all(req.kv.holds_kv for req in owners))
                self.assertTrue(all(not req.kv.holds_kv for req in released))
                freed = sum(len(req.origin_input_ids) for req in released)
                self.assertEqual(p.allocator.full_available_size(), before_full + freed)
                self.assertGreater(p.allocator.swa_available_size(), before_swa)
                self.assertEqual(p.sent_abort_outputs, [])
                p.check_carry_tails()
                # Repeated P->D is idempotent and preserves the paused decode owner.
                self.assertEqual(p.distribute(rank=0, width=4), [])
                self.assertEqual(p.allocator.full_available_size(), before_full + freed)
                self.assertEqual(list(p.scheduler.paused_decode_queue), [paused])
                self.assertTrue(paused.kv.holds_kv)
                p.close(f"p_to_d_release_eagle{eagle}")

    def test_reclaimable_whole_guard_allows_eight_long_carries(self):
        """Regression: whole-input SWA admission rejects a viable 32K chunk stream."""
        for eagle in (False, True):
            with self.subTest(eagle=eagle):
                p = _Pool(eagle=eagle)
                for _ in range(8):
                    p.run(p.req())
                self.assertFalse(p.aborts)
                p.close(f"guard_eight_eagle{eagle}")

    def test_branching_prefix_keeps_tail_and_can_continue(self):
        for eagle in (False, True):
            with self.subTest(eagle=eagle):
                p = _Pool(eagle=eagle)
                first = p.run(p.req(length=8192), bypass=True)
                second = p.req(shared=list(first.origin_input_ids))
                self.assertGreater(second.prefix_len, 0)
                p.run(second, bypass=True)
                self.assertEqual(len(p.scheduler.disagg_carry_queue), 2)
                self.assertLessEqual(
                    p.steps[-1]["protected"], 2 * (512 if eagle else 256)
                )
                p.close(f"branch_eagle{eagle}")

    def test_guarded_branching_prefix_uses_live_tail_capacity(self):
        for eagle in (False, True):
            with self.subTest(eagle=eagle):
                p = _Pool(eagle=eagle)
                first = p.run(p.req(length=8192))
                second = p.req(shared=list(first.origin_input_ids))
                self.assertGreater(second.prefix_len, 0)
                p.run(second)
                self.assertFalse(p.aborts)
                p.close(f"guard_branch_eagle{eagle}")

    def test_same_pass_reserves_future_peak_without_lending_full_rows(self):
        p = _Pool(swa=3840)
        adder = p.adder()
        short = p.req(length=512)
        p.admit(short, adder)
        self.assertIn(short, adder.can_run_list)
        long = p.req()
        p.admit(long, adder)
        self.assertIn(long, adder.can_run_list)
        budget = adder.memory_budget
        # Selected but unallocated: the FULL budget still commits all future
        # input/output rows, while SWA reserves the next full-size chunk peak.
        self.assertGreaterEqual(budget.total_offset, 1024 + 33280)
        self.assertGreaterEqual(budget.current_offset, 1024 + 33280)
        self.assertEqual(budget.swa_offset, 3840)
        before = (budget.total_offset, budget.current_offset, budget.swa_offset)
        extra = p.req(length=256)
        result, _ = p.admit(extra, adder)
        self.assertEqual(result.scan_verdict, AddReqResult.NO_TOKEN)
        self.assertFalse(result.admitted)
        self.assertNotIn(extra, adder.can_run_list)
        self.assertEqual(
            before, (budget.total_offset, budget.current_offset, budget.swa_offset)
        )
        fresh = p.adder(continuation=True)
        self.assertEqual(fresh.memory_budget.swa_offset, 0)
        result, _ = p.admit(extra, fresh)
        self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
        self.assertFalse(result.admitted)
        p.close("same_pass_peak")

    def test_current_shape_larger_than_config_or_unchunked_is_not_underpriced(self):
        p = _Pool(swa=4096)
        req = p.req()
        result, adder = p.admit(req, p.adder(chunk=8192))
        self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
        self.assertFalse(result.admitted)
        self.assertTrue(p.aborts)
        self.assertFalse(adder.can_run_list)
        p.close("larger_current_shape")
        p = _Pool()
        req = p.req()
        adder = p.adder()
        adder.rem_chunk_tokens = None
        result, _ = p.admit(req, adder)
        self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
        self.assertFalse(result.admitted)
        self.assertTrue(p.aborts)
        self.assertFalse(adder.can_run_list)
        p.close("unchunked_current_shape")

    def test_uncached_or_unbounded_paths_keep_whole_guard(self):
        for kind in ("disabled", "skip", "unchunked"):
            with self.subTest(kind=kind):
                p = _Pool(disabled=kind == "disabled")
                if kind == "unchunked":
                    p.scheduler.chunked_prefill_size = None
                req = p.req(skip=kind == "skip")
                result, adder = p.admit(req)
                self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
                self.assertFalse(result.admitted)
                self.assertFalse(adder.can_run_list)
                self.assertEqual(len(p.aborts), 1)
                self.assertFalse(req.kv.holds_kv)
                p.close(f"fallback_{kind}")

    def test_future_chunk_bound_is_not_this_pass_remaining_budget(self):
        p = _Pool(swa=2048)
        req = p.req()
        result, adder = p.admit(req, p.adder(chunk=256))
        self.assertNotEqual(result.scan_verdict, AddReqResult.CONTINUE)
        self.assertFalse(result.admitted)
        self.assertFalse(adder.can_run_list)
        self.assertFalse(req.kv.holds_kv)
        p.close("future_not_remaining")

    def test_unknown_cache_or_window_component_keeps_whole_guard(self):
        class UnknownCache(UnifiedRadixCache):
            pass

        class UnknownWindow(SWAComponent):
            pass

        for kind in ("cache", "component"):
            with self.subTest(kind=kind):
                p = _Pool()
                if kind == "cache":
                    p.cache.__class__ = UnknownCache
                else:
                    p.cache.component_of(TREE_WINDOW).__class__ = UnknownWindow
                req = p.req()
                result, adder = p.admit(req)
                self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
                self.assertFalse(result.admitted)
                self.assertFalse(adder.can_run_list)
                self.assertEqual(len(p.aborts), 1)
                p.close(f"unknown_{kind}")

    def test_fallback_live_budget_preserves_native_whole_check(self):
        """An uncached short request must not gain an extra live-budget gate."""
        p = _Pool()
        req = p.req(length=512, skip=True)
        adder = p.adder()
        budget = adder.memory_budget
        required = adder.ceil_paged_tokens(512 + 128) + adder.per_req_token_overhead
        self.assertEqual(
            _swa_reservation(p.scheduler, adder, req, 512, 128, required),
            (required, None),
        )
        # Native whole-input estimate fits, but the local page-rounded
        # reservation does not. Historically it may reserve after admission;
        # the optimization must not make this unsupported path more restrictive.
        budget.swa_offset = p.swa - budget.swa_tokens(512, 128) - 128
        self.assertLess(budget.remaining_window_tokens, required)
        self.assertTrue(
            budget.can_allocate_prefill(
                budget.price(
                    PrefillWrite(
                        extend_input_len=512,
                        max_new_tokens=128,
                        checked_input_tokens=required,
                    )
                )
            )
        )
        _, adder = p.admit(req, adder)
        self.assertIn(req, adder.can_run_list)
        self.assertFalse(p.aborts)
        p.close("fallback_live_native")

    def test_continuation_fence_and_full_output_budget_remain(self):
        p = _Pool()
        req = p.req()
        result, adder = p.admit(req, p.adder(continuation=True))
        self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
        self.assertFalse(result.admitted)
        self.assertFalse(adder.can_run_list)
        p.close("continuation_fence")
        p = _Pool(full=32768)
        req = p.req()
        result, adder = p.admit(req)
        self.assertEqual(result.scan_verdict, AddReqResult.OTHER)
        self.assertFalse(result.admitted)
        self.assertTrue(p.aborts)
        self.assertFalse(adder.can_run_list)
        p.close("full_output_guard")


if __name__ == "__main__":
    unittest.main()
