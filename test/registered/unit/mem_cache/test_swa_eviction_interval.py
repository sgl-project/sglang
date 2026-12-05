import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class _SwaCache(RadixCache):
    def __init__(self, num_rows: int = 1):
        self.disable = False
        self.sliding_window_size = 128
        self.page_size = 16
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(1024 * num_rows).reshape(num_rows, 1024)
        )
        self.token_to_kv_pool_allocator = Mock(
            spec=[
                "free_swa_segment",
                "free_group_begin",
                "free_group_end",
                "page_size",
                "storage",
                "window_pool_names",
                "target_window_pool",
                "get_kvcache",
            ]
        )
        allocator = self.token_to_kv_pool_allocator
        allocator.page_size = 16
        allocator.storage = None
        # A static window pool keeping the 128-token window.
        allocator.window_pool_names = lambda: ("swa",)
        allocator.target_window_pool = lambda: "swa"
        allocator.get_kvcache = lambda: SimpleNamespace(request_window=None)
        kv_storage_of(self.req_to_token_pool, allocator).bind_window_retention(
            128, None
        )
        self.trim_calls = 0

    def supports_swa(self):
        return True

    def swa_retain_floor(self, req):
        # Read once per window retirement the scheduler runs.
        self.trim_calls += 1
        return super().swa_retain_floor(req)


class TestSWAEvictionInterval(unittest.TestCase):
    def test_scheduler_gates_on_request_cursor_before_protected_prefix(self):
        for protected, shield in [(256, 0), (0, 249)]:
            with (
                self.subTest(protected=protected, shield=shield),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                cache = _SwaCache()
                req = SimpleNamespace(
                    seqlen=401,
                    decode_batch_idx=1,
                    kv=ReqKvInfo(
                        req_pool_idx=0,
                        cache_protected_len=protected,
                        window_evict_floor=shield,
                    ),
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                    forward_mode=ForwardMode.DECODE,
                )
                free = cache.token_to_kv_pool_allocator.free_swa_segment

                # The raw cursor makes eviction due; the protected prefix only
                # limits which rows may be freed, not when the interval starts.
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 1)
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(256, 272))
                )
                self.assertEqual(free.call_args.kwargs, {"start_pos": 256})
                self.assertEqual(req.kv.get_evicted_seqlen("swa"), 272)
                free.reset_mock()

                # Not due: the window's own cursor gates the retirement.
                req.seqlen = 528
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 1)
                free.assert_not_called()

                req.seqlen += 1
                batch.maybe_evict_swa()
                self.assertEqual(cache.trim_calls, 2)
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(272, 400))
                )

    def test_forward_cadence_is_not_gated_again_by_token_interval(self):
        cache = _SwaCache()
        req = SimpleNamespace(
            seqlen=201,
            decode_batch_idx=1,
            kv=ReqKvInfo(req_pool_idx=0),
        )
        batch = ScheduleBatch(
            reqs=[req],
            tree_cache=cache,
            req_to_token_pool=cache.req_to_token_pool,
            token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
            forward_mode=ForwardMode.DECODE,
            forward_iter=127,
        )
        free = cache.token_to_kv_pool_allocator.free_swa_segment
        with (
            patch("sglang.srt.utils.is_hip", return_value=True),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        ):
            batch.maybe_evict_swa()
            free.assert_not_called()
            batch.forward_iter += 1
            batch.maybe_evict_swa()

        free.assert_called_once()
        self.assertTrue(torch.equal(free.call_args.args[0], torch.arange(64)))
        self.assertEqual(req.kv.get_evicted_seqlen("swa"), 64)


class TestForwardCadenceRetirementIsPriced(unittest.TestCase):
    def test_extend_retires_window_for_streaming_session_rows(self):
        # A streaming session chunk extends its own row on a prefix-sharing cache;
        # without retirement every SWA row it ever wrote stays allocated. A later
        # chunk of a plain chunked prefill also holds its row but is left alone.
        sessions = (
            None,
            SimpleNamespace(streaming=False),
            SimpleNamespace(streaming=True),
        )
        for overlap, held, session in product([False, True], [True, False], sessions):
            with (
                self.subTest(overlap=overlap, held=held, session=session),
                published_topology(
                    device="cpu",
                    chunked_prefill_size=256,
                    disable_overlap_schedule=not overlap,
                ),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                cache = _SwaCache()
                req = SimpleNamespace(
                    extend_batch_idx=0,
                    kv=ReqKvInfo(req_pool_idx=0 if held else None),
                    session=session,
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    tree_cache=cache,
                    req_to_token_pool=cache.req_to_token_pool,
                    token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                    forward_mode=ForwardMode.EXTEND,
                )
                batch.prefix_lens = [800]
                free = cache.token_to_kv_pool_allocator.free_swa_segment

                batch.maybe_evict_swa()

                if not (held and session is not None and session.streaming):
                    free.assert_not_called()
                    continue
                # Overlap keeps one chunk behind the frontier for the in-flight
                # previous extend; the window itself stays in either case.
                frontier = 800 - 256 if overlap else 800
                free.assert_called_once()
                self.assertTrue(
                    torch.equal(free.call_args.args[0], torch.arange(frontier - 128))
                )
                self.assertEqual(req.kv.get_evicted_seqlen("swa"), frontier - 128)


class _DisabledRealSwaCache(RadixCache):
    """Minimal disabled hybrid-SWA cache backed by a real SWA allocator."""

    def __init__(self, req_pool, allocator, window: int, page_size: int):
        self.disable = True
        self.sliding_window_size = window
        self.page_size = page_size
        self.logical_page_size = page_size
        self.req_to_token_pool = req_pool
        self.token_to_kv_pool_allocator = allocator
        self.buffer_pipeline = None
        kv_storage_of(req_pool, allocator).bind_window_retention(window, None)

    def supports_swa(self) -> bool:
        return True

    def supports_mamba(self) -> bool:
        return False

    def supports_prefix_sharing(self) -> bool:
        return False

    def transfers_in_flight(self) -> bool:
        return False

    def window_checkpoint_interval(self) -> int:
        return 0

    def evictable_size(self) -> int:
        return 0

    def full_evictable_size(self) -> int:
        return 0

    def swa_evictable_size(self) -> int:
        return 0

    def evict(self, num_tokens: int):
        return None

    def lock(self, node):
        return None

    def unlock(self, lock):
        return None

    def cache_unfinished_req(self, req, chunked=False):
        return None

    def cache_finished_req(self, req):
        return None


class TestSWADecodeReclaimBeforeRetract(unittest.TestCase):
    def test_reclaim_swa_for_decode_retires_past_first_decode_and_skips_first(self):
        with (
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
        ):
            cache = _SwaCache(num_rows=2)
            req_ready = SimpleNamespace(
                seqlen=200, decode_batch_idx=1, kv=ReqKvInfo(req_pool_idx=0)
            )
            req_first = SimpleNamespace(
                seqlen=400, decode_batch_idx=0, kv=ReqKvInfo(req_pool_idx=1)
            )
            # Also exercises forward_mode=EXTEND (batch freshly promoted to running).
            batch = ScheduleBatch(
                reqs=[req_ready, req_first],
                tree_cache=cache,
                req_to_token_pool=cache.req_to_token_pool,
                token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                forward_mode=ForwardMode.EXTEND,
            )
            free = cache.token_to_kv_pool_allocator.free_swa_segment

            # req_ready has 71 tokens past window (< 128 interval -> 64 aligned);
            # reclaim bypasses the interval for req_ready while sparing req_first.
            self.assertTrue(batch.reclaim_swa_for_decode())
            free.assert_called_once()
            self.assertTrue(torch.equal(free.call_args.args[0], torch.arange(64)))
            self.assertEqual(req_ready.kv.get_evicted_seqlen("swa"), 64)
            self.assertEqual(req_first.kv.get_evicted_seqlen("swa"), 0)

            # With only a decode_batch_idx == 0 request, nothing may be reclaimed.
            free.reset_mock()
            batch_first = ScheduleBatch(
                reqs=[req_first],
                tree_cache=cache,
                req_to_token_pool=cache.req_to_token_pool,
                token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
                forward_mode=ForwardMode.DECODE,
            )
            self.assertFalse(batch_first.reclaim_swa_for_decode())
            free.assert_not_called()

    @staticmethod
    def _make_real_swa_env(
        *, num_rows: int, row_width: int, full_cap: int, swa_cap: int, window: int
    ):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        req_pool = ReqToTokenPool(
            size=num_rows, row_width=row_width, device="cpu", enable_memory_saver=False
        )
        kv_pool = SWAKVPool(
            size=full_cap,
            size_swa=swa_cap,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=1,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cpu",
            token_to_kv_pool_class=MHATokenToKVPool,
            enable_memory_saver=False,
        )
        alloc = SWATokenToKVPoolAllocator(
            size=full_cap,
            size_swa=swa_cap,
            page_size=1,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        cache = _DisabledRealSwaCache(req_pool, alloc, window=window, page_size=1)
        return req_pool, alloc, cache

    def test_update_running_batch_reclaims_swa_before_retract_decode(self):
        # When SWA is full and the lone running request (decode_batch_idx >= 1)
        # still holds out-of-window prefill SWA rows, update_running_batch must
        # retire them before check_decode_mem triggers retract_decode / OOM abort.
        from sglang.srt.managers.scheduler import Scheduler

        req_pool, alloc, cache = self._make_real_swa_env(
            num_rows=4, row_width=1024, full_cap=2000, swa_cap=300, window=127
        )

        # Allocate all 300 SWA slots to one running request at decode_batch_idx=1.
        locs = alloc.alloc(300)
        self.assertEqual(alloc.swa_available_size(), 0)
        req_pool.req_to_token[0, :300] = locs
        req = SimpleNamespace(
            rid="req-0",
            seqlen=300,
            decode_batch_idx=1,
            beam_group=None,
            kv=ReqKvInfo(req_pool_idx=0, kv_committed_len=300, kv_allocated_len=300),
            finished=lambda: False,
        )
        batch = ScheduleBatch(
            reqs=[req],
            tree_cache=cache,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=alloc,
            forward_mode=ForwardMode.DECODE,
        )
        batch.filter_batch = Mock()
        batch.retract_decode = Mock(side_effect=AssertionError("must not retract"))
        batch.prepare_for_decode = Mock()

        sched = SimpleNamespace(
            uocr_runtime=None,
            decode_offload_manager=None,
            token_to_kv_pool_allocator=alloc,
            tree_cache=cache,
            request_retirer=None,
            _reqs_finishing_inflight=lambda b: [],
            new_token_ratio_tracker=SimpleNamespace(current=0.7, decay_step=Mock()),
        )
        with published_topology(device="cpu"):
            result = Scheduler.update_running_batch(sched, batch)

        self.assertIs(result, batch)
        batch.retract_decode.assert_not_called()
        batch.prepare_for_decode.assert_called_once()
        # 300 - 1 - 127 = 172 out-of-window SWA rows retired.
        self.assertEqual(alloc.swa_available_size(), 172)

    def test_hybrid_swa_tight_cap_completes_without_oom_abort(self):
        # End-to-end CPU regression for #54466: with --max-running-requests
        # tight and radix cache disabled, compute_swa_request_cap sizes the SWA
        # pool for 1 active chunked prefill + num_reqs windows. Reserving
        # running decode tokens in SWAPrefillBudget and reclaiming SWA before
        # retraction lets all requests finish with zero OOM aborts/retractions.
        from sglang.srt.managers.req import Req
        from sglang.srt.managers.schedule_policy import PrefillAdder
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.mem_cache.allocation import alloc_for_decode, alloc_for_extend
        from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap
        from sglang.srt.sampling.sampling_params import SamplingParams

        cases = [
            (4, 512, 127, 10, 2000, 10),
            (2, 4096, 127, 6, 5000, 10),
        ]
        for num_reqs, chunk, window, n_prompts, prompt_len, max_new in cases:
            with (
                self.subTest(num_reqs=num_reqs, chunk=chunk),
                published_topology(
                    device="cpu",
                    chunked_prefill_size=chunk,
                    page_size=1,
                    disable_overlap_schedule=False,
                ),
                envs.SGLANG_SWA_EVICTION_INTERVAL.override(128),
                envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(False),
            ):
                swa_cap = compute_swa_request_cap(
                    page_size=1,
                    window=window,
                    attn_dp_size=1,
                    max_running_requests=num_reqs,
                )
                req_pool, alloc, cache = self._make_real_swa_env(
                    num_rows=num_reqs + 2,
                    row_width=prompt_len + max_new + 64,
                    full_cap=num_reqs * (prompt_len + max_new + 64) * 2,
                    swa_cap=swa_cap,
                    window=window,
                )

                waiting = []
                for i in range(n_prompts):
                    r = Req(
                        rid=f"req-{i}",
                        origin_input_text="",
                        origin_input_ids=[1] * prompt_len,
                        sampling_params=SamplingParams(max_new_tokens=max_new),
                    )
                    r.full_untruncated_fill_ids = r.origin_input_ids
                    waiting.append(r)

                running = ScheduleBatch(
                    reqs=[],
                    req_to_token_pool=req_pool,
                    token_to_kv_pool_allocator=alloc,
                    tree_cache=cache,
                    forward_mode=ForwardMode.DECODE,
                    enable_overlap=True,
                    device="cpu",
                    model_config=SimpleNamespace(is_encoder_decoder=False),
                )
                running.filter_batch = Mock()
                running.retract_decode = Mock(
                    side_effect=AssertionError("unexpected retract_decode")
                )

                def _prepare_decode(batch=running):
                    batch.seq_lens_cpu = torch.tensor(
                        [r.kv.kv_committed_len for r in batch.reqs], dtype=torch.int64
                    )
                    batch.seq_lens = batch.seq_lens_cpu
                    batch.req_pool_indices = torch.tensor(
                        [r.kv.req_pool_idx for r in batch.reqs], dtype=torch.int64
                    )
                    alloc_for_decode(batch, token_per_req=1)
                    for req in batch.reqs:
                        req.decode_batch_idx += 1
                        req.output_ids.append(1)

                running.prepare_for_decode = _prepare_decode
                sched = SimpleNamespace(
                    uocr_runtime=None,
                    decode_offload_manager=None,
                    token_to_kv_pool_allocator=alloc,
                    tree_cache=cache,
                    request_retirer=None,
                    _reqs_finishing_inflight=lambda b: [],
                    new_token_ratio_tracker=SimpleNamespace(
                        current=0.7, decay_step=Mock()
                    ),
                )

                chunked_req = None
                completed = 0
                for _ in range(2000):
                    if not waiting and chunked_req is None and not running.reqs:
                        break

                    # Free finished running requests.
                    still_running = []
                    for r in running.reqs:
                        if len(r.output_ids) >= max_new:
                            row = req_pool.req_to_token[
                                r.kv.req_pool_idx, : r.kv.kv_allocated_len
                            ]
                            ev = r.kv.get_evicted_seqlen("swa")
                            alloc.free_group_begin()
                            if ev > 0:
                                alloc.free_full(row[:ev])
                            alloc.free(row[ev:])
                            alloc.free_group_end()
                            req_pool.free(r)
                            completed += 1
                        else:
                            still_running.append(r)
                    running.reqs = still_running

                    # Prefill admission via real PrefillAdder + SWAPrefillBudget.
                    adder = PrefillAdder(
                        page_size=1,
                        tree_cache=cache,
                        token_to_kv_pool_allocator=alloc,
                        running_batch=running,
                        new_token_ratio=0.7,
                        rem_input_tokens=chunk,
                        rem_chunk_tokens=chunk,
                    )
                    next_chunked = None
                    if chunked_req is not None:
                        chunked_req.prefix_len = chunked_req.kv.kv_committed_len
                        next_chunked = adder.add_chunked_req(chunked_req)
                    if (
                        next_chunked is None
                        and waiting
                        and len(running.reqs) + len(adder.can_run_list) < num_reqs
                    ):
                        r = waiting[0]
                        r.prefix_len = 0
                        r.last_node = None
                        adder.add_one_req(
                            r, has_chunked_req=False, truncation_align_size=None
                        )
                        if r in adder.can_run_list:
                            waiting.pop(0)
                            next_chunked = adder.new_chunked_req

                    if adder.can_run_list:
                        chunked_req = next_chunked
                        pb = ScheduleBatch(
                            reqs=list(adder.can_run_list),
                            req_to_token_pool=req_pool,
                            token_to_kv_pool_allocator=alloc,
                            tree_cache=cache,
                            forward_mode=ForwardMode.EXTEND,
                            enable_overlap=True,
                            device="cpu",
                        )
                        pb.prefix_lens = [r.prefix_len for r in pb.reqs]
                        pb.extend_lens = [r.extend_len for r in pb.reqs]
                        pb.extend_num_tokens = sum(pb.extend_lens)
                        pb.seq_lens_cpu = torch.tensor(
                            [
                                r.prefix_len + el
                                for r, el in zip(pb.reqs, pb.extend_lens)
                            ],
                            dtype=torch.int64,
                        )
                        pb.seq_lens = pb.seq_lens_cpu
                        alloc_for_extend(pb)
                        for r, el in zip(pb.reqs, pb.extend_lens):
                            r.extend_batch_idx += 1
                            r.prefix_len += el
                            if r is not chunked_req:
                                r.extend_end = None
                                r.output_ids.append(1)
                                running.reqs.append(r)
                    elif running.reqs:
                        Scheduler.update_running_batch(sched, running)

                self.assertEqual(completed, n_prompts)
                self.assertEqual(alloc.swa_available_size(), swa_cap)


if __name__ == "__main__":
    unittest.main()
