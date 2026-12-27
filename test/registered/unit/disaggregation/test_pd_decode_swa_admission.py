"""Unit tests for bounded sliding-window admission accounting in PD decode."""

from __future__ import annotations

import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.srt.disaggregation.decode import (
    CLIP_MAX_NEW_TOKEN,
    DecodePreallocQueue,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc.demand import (
    decode_window_cap,
    decode_window_peak_tokens,
)
from sglang.srt.mem_cache.kv.storage import window_tail_len
from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.common import ceil_align
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StubWindowAllocator(BaseTokenToKVPoolAllocator):
    """Minimal separate-buffer hybrid full+window allocator for CPU admission tests."""

    def __init__(
        self,
        *,
        full_capacity: int,
        window_capacities: dict[str, int],
        page_size: int = 64,
        full_available: int | None = None,
        window_available: dict[str, int] | None = None,
    ) -> None:
        self.page_size = page_size
        self.size = full_capacity
        self._full_available = (
            full_capacity if full_available is None else full_available
        )
        self._window_capacities = dict(window_capacities)
        self._window_available = (
            dict(window_capacities)
            if window_available is None
            else dict(window_available)
        )
        self._size_swa = next(iter(window_capacities.values()), 0)
        self.state = None
        self.request_allocators = ()

    @property
    def size_swa(self) -> int:
        return self._size_swa

    def window_pool_names(self) -> tuple[str, ...]:
        return tuple(self._window_capacities.keys())

    def sub_pool_roles(self):
        return ("full", self.window_pool_names(), None)

    def full_available_size(self) -> int:
        return self._full_available

    def available_size(self) -> int:
        return self._full_available

    def window_available_size(self, sub_pool: str) -> int:
        return self._window_available[sub_pool]

    def window_capacity_and_available(self, sub_pool: str) -> tuple[int, int]:
        return self._window_capacities[sub_pool], self._window_available[sub_pool]

    def alloc_extend_swa_tail(self, *args, **kwargs):
        raise NotImplementedError

    def alloc(self, need_size: int):
        raise NotImplementedError

    def free(self, free_index):
        raise NotImplementedError

    def clear(self):
        self._full_available = self.size_full
        self._window_available = dict(self._window_capacities)

    def take_prealloc(self, full_tokens: int, window_tokens: dict[str, int]) -> None:
        self._full_available -= full_tokens
        for name, tokens in window_tokens.items():
            self._window_available[name] -= tokens

    def release_prealloc(self, full_tokens: int, window_tokens: dict[str, int]) -> None:
        self._full_available += full_tokens
        for name, tokens in window_tokens.items():
            self._window_available[name] += tokens


class _StubStorage:
    def __init__(self, retained: dict[str, int], page_size: int) -> None:
        self._retained = dict(retained)
        self._page_size = page_size

    def retained_window_lengths(self) -> dict[str, int]:
        return dict(self._retained)

    def window_tails(
        self, seq_len: int, *, keep_insert_boundary: bool
    ) -> dict[str, int]:
        return {
            name: window_tail_len(
                seq_len,
                window,
                self._page_size,
                keep_insert_boundary=keep_insert_boundary,
            )
            for name, window in self._retained.items()
        }


class _StubTreeCache:
    def __init__(
        self,
        *,
        full_evictable: int = 0,
        window_evictable: dict[str, int] | None = None,
        checkpoint_interval: int = 0,
        reprefill_tail_tokens: int = 0,
        reprefill_tail_fn=None,
    ) -> None:
        self._full_evictable = full_evictable
        self._window_evictable = dict(window_evictable or {})
        self._checkpoint_interval = checkpoint_interval
        self._reprefill_tail_tokens = reprefill_tail_tokens
        self._reprefill_tail_fn = reprefill_tail_fn

    def full_evictable_size(self) -> int:
        return self._full_evictable

    def evictable_size(self) -> int:
        return self._full_evictable

    def window_evictable_size(self, sub_pool: str) -> int:
        return self._window_evictable.get(sub_pool, 0)

    def window_checkpoint_interval(self) -> int:
        return self._checkpoint_interval

    def window_reprefill_tail_tokens(self, req=None) -> int:
        if self._reprefill_tail_fn is not None:
            return self._reprefill_tail_fn(req)
        return self._reprefill_tail_tokens


def _make_req(
    rid: str,
    *,
    prompt_len: int = 200,
    max_new_tokens: int = 32768,
    output_len: int = 0,
    kv_allocated_len: int = 0,
    cache_protected_len: int = 0,
    evicted_seqlens: dict[str, int] | None = None,
) -> SimpleNamespace:
    kv = ReqKvInfo()
    kv.kv_allocated_len = kv_allocated_len
    kv.cache_protected_len = cache_protected_len
    for name, cursor in (evicted_seqlens or {}).items():
        kv.set_evicted_seqlen(name, cursor)
    req = SimpleNamespace(
        rid=rid,
        origin_input_ids=[1] * prompt_len,
        output_ids=[2] * output_len,
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        kv=kv,
        is_retracted=False,
        lock=None,
        finished_reason=None,
        return_logprob=False,
    )
    req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
    return req


def _make_queue(
    *,
    full_capacity: int = 1_000_000,
    window_capacities: dict[str, int] | None = None,
    retained: dict[str, int] | None = None,
    page_size: int = 64,
    num_reserved_decode_tokens: int = 512,
    running_reqs: list | None = None,
    transfer_reqs: list | None = None,
    waiting_reqs: list | None = None,
    retracted_reqs: list | None = None,
    prebuilt_reqs: list | None = None,
    tree_cache: _StubTreeCache | None = None,
    uses_swa_tail: bool = True,
    count_from_zero: bool = False,
) -> tuple[DecodePreallocQueue, _StubWindowAllocator]:
    window_caps = {"swa": 4736} if window_capacities is None else window_capacities
    retained_map = {"swa": 128} if retained is None else retained
    allocator = _StubWindowAllocator(
        full_capacity=full_capacity,
        window_capacities=window_caps,
        page_size=page_size,
    )
    storage = _StubStorage(retained_map, page_size)
    cache = tree_cache if tree_cache is not None else _StubTreeCache()

    last_batch = None
    if prebuilt_reqs is not None:
        last_batch = SimpleNamespace(
            reqs=list(prebuilt_reqs),
            forward_mode=SimpleNamespace(is_prebuilt=lambda: True),
        )

    class _AdmissionQueue(DecodePreallocQueue):
        def __init__(self):
            self.token_to_kv_pool_allocator = allocator
            self.token_to_kv_pool = SimpleNamespace()
            self.req_to_token_pool = SimpleNamespace(
                holds_state_slots=False,
                available_size=lambda: 16,
            )
            self.tree_cache = cache
            self.num_reserved_decode_tokens = num_reserved_decode_tokens
            self.retracted_queue = list(retracted_reqs or [])
            self.transfer_queue = SimpleNamespace(
                queue=SimpleNamespace(items=lambda: list(transfer_reqs or []))
            )
            self.scheduler = SimpleNamespace(
                running_batch=SimpleNamespace(reqs=list(running_reqs or [])),
                waiting_queue=list(waiting_reqs or []),
                last_batch=last_batch,
                enable_hisparse=False,
                tp_worker=SimpleNamespace(is_hybrid_swa=True),
            )
            self._host_staged_admission_stats = None
            self._storage = lambda: storage
            self._uses_swa_tail_prealloc = lambda: uses_swa_tail
            self._uses_swa_reservation = lambda: True
            self._admits_on_prefill_budget = lambda: count_from_zero

    return _AdmissionQueue(), allocator


def _install_ctx(
    stack: ExitStack,
    *,
    page_size: int = 64,
    disable_radix_cache: bool = True,
    disaggregation_decode_enable_radix_cache: bool = False,
    max_running_requests: int = 48,
    speculative_algorithm: str | None = "EAGLE",
    speculative_num_steps: int | None = 3,
    speculative_eagle_topk: int | None = 1,
    speculative_num_draft_tokens: int | None = 4,
    disaggregation_decode_extra_slots: int = 0,
):
    override = get_context().override_server_args(
        disaggregation_mode="decode",
        page_size=page_size,
        disable_radix_cache=disable_radix_cache,
        disaggregation_decode_enable_radix_cache=(
            disaggregation_decode_enable_radix_cache
        ),
        max_running_requests=max_running_requests,
        speculative_algorithm=speculative_algorithm,
        speculative_num_steps=speculative_num_steps,
        speculative_eagle_topk=speculative_eagle_topk,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        disaggregation_decode_extra_slots=disaggregation_decode_extra_slots,
    )
    override.install()
    stack.callback(override.restore)


def _window_budgets(queue: DecodePreallocQueue, **kwargs):
    """The per-window preallocation budgets the admission check reads."""
    return queue._admission_budget(**kwargs).window_tokens


def _try_admit_one(
    queue: DecodePreallocQueue,
    allocator: _StubWindowAllocator,
    req: SimpleNamespace,
    *,
    extra_reserved_reqs: int = 0,
) -> bool:
    """Run the exact PD decode prealloc admission check and debit physical rows."""
    retractable_tokens = sum(
        len(r.origin_input_ids) + len(r.output_ids)
        for r in queue.scheduler.running_batch.reqs
    )
    retractable_window_tokens = queue._running_window_retractable_tokens()
    budget = queue._admission_budget(
        count_retracted=True,
        retractable_tokens=retractable_tokens,
        retractable_window_tokens=retractable_window_tokens,
        extra_reserved_reqs=extra_reserved_reqs,
    )
    fill_len = len(req.origin_input_ids)
    alloc_full = ceil_align(fill_len, allocator.page_size)
    full_admission = queue._required_admission_tokens(
        req, alloc_full, 0, retractable_tokens
    )
    window_admission = (
        queue._window_admission_tokens(req, retractable_window_tokens)
        if queue._uses_swa_tail_prealloc()
        else None
    )
    demand = queue._prealloc_demand(
        req,
        full_admission,
        reserved=True,
        state_slots=0,
        window_tokens=window_admission,
    )
    if not queue._prealloc_reservation_fits(demand, budget=budget):
        return False

    tails = queue._window_tails(fill_len)
    take_windows = {
        name: ceil_align(tail, allocator.page_size) for name, tail in tails.items()
    }
    allocator.take_prealloc(alloc_full, take_windows)
    req.kv.kv_allocated_len = alloc_full
    for name, tail in tails.items():
        req.kv.set_evicted_seqlen(name, fill_len - tail)
    return True


class TestDecodeWindowPeakTokens(CustomTestCase):
    def test_decode_window_cap_always_fits_inside_swa_request_cap(self):
        """Algebraic invariant: decode_window_cap <= compute_swa_request_cap's
        per-request budget across windows, page sizes, eviction intervals, and
        speculative algorithms (non-spec, EAGLE, DFlash)."""
        configs = (
            ("none", None, None, None, None, 0),
            ("eagle_314", "EAGLE", 3, 1, 4, 0),
            ("eagle_516", "EAGLE", 5, 1, 6, 0),
            ("dflash_h4", "DFLASH", 1, 1, 16, 4),
        )
        for label, algo, steps, topk, draft, hpages in configs:
            for window in (32, 64, 128, 256, 512, 8192):
                for page_size in (1, 16, 64):
                    for interval in (1, 16, 128):
                        with self.subTest(
                            spec=label,
                            window=window,
                            page_size=page_size,
                            interval=interval,
                        ):
                            with ExitStack() as stack:
                                _install_ctx(
                                    stack,
                                    page_size=page_size,
                                    speculative_algorithm=algo,
                                    speculative_num_steps=steps,
                                    speculative_eagle_topk=topk,
                                    speculative_num_draft_tokens=draft,
                                    max_running_requests=4,
                                    disaggregation_decode_extra_slots=0,
                                )
                                stack.enter_context(
                                    patch(
                                        "sglang.srt.environ.envs.SGLANG_SWA_EVICTION_INTERVAL.get",
                                        return_value=interval,
                                    )
                                )
                                stack.enter_context(
                                    patch(
                                        "sglang.srt.environ.envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.get",
                                        return_value=hpages,
                                    )
                                )
                                from sglang.srt.mem_cache.allocation_sizing import (
                                    get_spec_decode_headroom,
                                )
                                from sglang.srt.mem_cache.kv.alloc.demand import (
                                    window_retirement,
                                )

                                ret = window_retirement(shares_prefixes=False)
                                headroom = get_spec_decode_headroom(page_size)
                                cap = decode_window_cap(
                                    window,
                                    page_size,
                                    eviction_interval=ret.eviction_interval,
                                    decode_retire_lag=ret.decode_retire_lag,
                                    headroom=headroom,
                                    shares_prefixes=False,
                                )
                                pool_cap_one = ceil_align(
                                    compute_swa_request_cap(
                                        page_size=page_size,
                                        window=window,
                                        attn_dp_size=4,
                                        max_running_requests=4,
                                    ),
                                    page_size,
                                )
                                self.assertLessEqual(cap, pool_cap_one)

    def test_unbounded_zero_short_large_and_checkpoint_cases(self):
        # Unbounded windows preserve tail + max_new_tokens.
        self.assertEqual(
            decode_window_peak_tokens(
                200, 4096, window=None, page_size=64, eviction_interval=128
            ),
            4296,
        )
        self.assertEqual(
            decode_window_peak_tokens(
                200, 4096, window=0, page_size=64, eviction_interval=128
            ),
            4296,
        )
        # max_new_tokens == 0 only holds the initial page-aligned tail.
        self.assertEqual(
            decode_window_peak_tokens(
                130,
                0,
                window=128,
                page_size=64,
                eviction_interval=128,
                decode_retire_lag=8,
                headroom=256,
            ),
            192,
        )
        # Small max_new_tokens stays below own_cap.
        self.assertEqual(
            decode_window_peak_tokens(
                64,
                1,
                window=128,
                page_size=64,
                eviction_interval=128,
                decode_retire_lag=8,
            ),
            128,
        )
        # Large max_new_tokens is capped at own_cap (320 for W=128, P=64, ahead=8).
        self.assertEqual(
            decode_window_peak_tokens(
                191,
                4096,
                window=128,
                page_size=64,
                eviction_interval=128,
                decode_retire_lag=8,
            ),
            320,
        )
        # Large window (> CLIP_MAX_NEW_TOKEN) keeps its full cap.
        self.assertEqual(
            decode_window_cap(
                8192,
                64,
                eviction_interval=128,
                decode_retire_lag=8,
            ),
            8384,
        )
        # State checkpointing adds a page for swa_retain_floor.
        self.assertEqual(
            decode_window_cap(
                128,
                64,
                eviction_interval=128,
                checkpoint_interval=128,
                decode_retire_lag=8,
                shares_prefixes=True,
            ),
            384,
        )
        with self.assertRaises(ValueError):
            decode_window_cap(0, 64, eviction_interval=128)
        with self.assertRaises(ValueError):
            decode_window_cap(128, 64, eviction_interval=0)


class TestPDDecodeSWAAdmission(CustomTestCase):
    def test_swa_request_cap_pool_admits_all_12_concurrent_requests(self):
        """BUG REGRESSION. Under SWARequestCapPoolConfigurator (W=128, P=64,
        N=12/DP rank, EAGLE 3/1/4, E=0 -> 4,736 rows) and max_new_tokens=32768,
        all 12 concurrent requests must admit instead of stalling at 5."""
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=True,
                max_running_requests=48,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
                disaggregation_decode_extra_slots=0,
            )
            swa_cap = ceil_align(
                compute_swa_request_cap(
                    page_size=64,
                    window=128,
                    attn_dp_size=4,
                    max_running_requests=48,
                ),
                64,
            )
            self.assertEqual(swa_cap, 4736)

            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": swa_cap},
                retained={"swa": 128},
                page_size=64,
                num_reserved_decode_tokens=512,
            )

            admitted = []
            for idx in range(12):
                req = _make_req(
                    f"r{idx}",
                    prompt_len=200 + (idx % 3) * 17,
                    max_new_tokens=32768,
                )
                ok = _try_admit_one(queue, allocator, req)
                self.assertTrue(ok, f"request {idx} stalled in prealloc admission")
                admitted.append(req)
                queue.scheduler.running_batch.reqs.append(req)

            self.assertEqual(len(admitted), 12)
            # Even after all 11 running requests reach their peak live window
            # (320 rows each = 3,520), the 12th request still fits cleanly.
            queue2, alloc2 = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": swa_cap},
                retained={"swa": 128},
                page_size=64,
                num_reserved_decode_tokens=512,
            )
            for idx in range(11):
                r = _make_req(
                    f"peak{idx}",
                    prompt_len=256,
                    max_new_tokens=32768,
                    output_len=1000,
                    kv_allocated_len=1280,
                    evicted_seqlens={"swa": 960},
                )
                alloc2.take_prealloc(1280, {"swa": 320})
                queue2.scheduler.running_batch.reqs.append(r)
            req12 = _make_req("peak11", prompt_len=200, max_new_tokens=32768)
            self.assertTrue(_try_admit_one(queue2, alloc2, req12))

    def test_small_pool_empty_first_and_all_8_requests_admit(self):
        """BUG REGRESSION. With global_max=32 / DP4 / E=0 (N=8 -> 3,136 rows),
        even the first request on an empty pool previously failed admission
        because tail + CLIP_MAX_NEW_TOKEN (4,288) > 3,136."""
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=True,
                max_running_requests=32,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
                disaggregation_decode_extra_slots=0,
            )
            swa_cap = ceil_align(
                compute_swa_request_cap(
                    page_size=64,
                    window=128,
                    attn_dp_size=4,
                    max_running_requests=32,
                ),
                64,
            )
            self.assertEqual(swa_cap, 3136)

            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": swa_cap},
                retained={"swa": 128},
                page_size=64,
            )
            for idx in range(8):
                req = _make_req(f"small{idx}", prompt_len=250, max_new_tokens=32768)
                self.assertTrue(
                    _try_admit_one(queue, allocator, req),
                    f"request {idx} rejected on {swa_cap}-row pool",
                )
                queue.scheduler.running_batch.reqs.append(req)

    def test_tight_pool_rejects_over_admission_to_prevent_oom(self):
        """Physical OOM-safety invariant: a 1,500-row SWA pool with 320-row
        per-request decode cap admits floor(1500 / 320) = 4 requests and
        rejects the 5th until a running request finishes."""
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=True,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
            )
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 1500},
                retained={"swa": 128},
                page_size=64,
                num_reserved_decode_tokens=512,
            )
            running = []
            for idx in range(4):
                req = _make_req(f"fit{idx}", prompt_len=200, max_new_tokens=32768)
                self.assertTrue(_try_admit_one(queue, allocator, req))
                running.append(req)
                queue.scheduler.running_batch.reqs.append(req)

            # 5th request would need 5 * 320 = 1,600 > 1,500 rows: must wait.
            req5 = _make_req("overflow", prompt_len=200, max_new_tokens=32768)
            self.assertFalse(_try_admit_one(queue, allocator, req5))

            # Once one request finishes and frees its rows, the 5th fits.
            done = queue.scheduler.running_batch.reqs.pop(0)
            allocator.release_prealloc(done.kv.kv_allocated_len, {"swa": 192})
            self.assertTrue(_try_admit_one(queue, allocator, req5))

    def test_retractable_credit_excludes_retired_and_tree_owned_rows(self):
        """A long-decoding request that retired 3,264 rows only frees its 256
        live private rows on retraction, never tail + len(output_ids)."""
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=True,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
            )
            long_running = _make_req(
                "long0",
                prompt_len=512,
                output_len=3000,
                max_new_tokens=32768,
                kv_allocated_len=3520,
                evicted_seqlens={"swa": 3264},
            )
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 448},
                retained={"swa": 128},
                page_size=64,
                running_reqs=[long_running],
                num_reserved_decode_tokens=0,
            )
            allocator.take_prealloc(3520, {"swa": 256})

            # Exact live private rows: 3520 - 3264 = 256 (not 128 + 3000 = 3128).
            self.assertEqual(queue._window_retractable_lens(long_running), {"swa": 256})
            self.assertEqual(queue._running_window_retractable_tokens(), {"swa": 256})

            # Pool has 448 - 256 = 192 free rows; running req still needs
            # 320 - 256 = 64 rows -> budget is 192 - 64 = 128 < 192 tail.
            # Must reject incoming request (old inflated credit 3128 would admit!).
            incoming = _make_req("inc", prompt_len=200, max_new_tokens=32768)
            self.assertFalse(_try_admit_one(queue, allocator, incoming))

        # Under shares_prefixes=True with 100% L1 prefix hit, tree-owned rows
        # are already counted via tree_cache.window_evictable_size, so private
        # retractable credit must be 0 (no double-counting).
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=False,
                disaggregation_decode_enable_radix_cache=True,
            )
            prefix_hit_req = _make_req(
                "hit0",
                prompt_len=512,
                output_len=0,
                max_new_tokens=32768,
                kv_allocated_len=512,
                cache_protected_len=512,
                evicted_seqlens={"swa": 320},
            )
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 4736},
                retained={"swa": 128},
                page_size=64,
                running_reqs=[prefix_hit_req],
                tree_cache=_StubTreeCache(window_evictable={"swa": 192}),
            )
            # The 192 evictable tree rows are physically held in the allocator.
            allocator.take_prealloc(512, {"swa": 192})
            self.assertEqual(queue._window_retractable_lens(prefix_hit_req), {"swa": 0})
            budgets = _window_budgets(
                queue,
                retractable_tokens=512,
                retractable_window_tokens={"swa": 0},
                count_retracted=True,
            )
            # reach = (4736 - 192) + 192 = 4736, used = 192 - 192 = 0,
            # need_single_req = 320 - 0 = 320, growth = 1*320 - 0 = 320.
            self.assertEqual(budgets["swa"], 4736 - 320)

    def test_shares_prefixes_dflash_nonspec_and_full_kv_unchanged(self):
        # 1) shares_prefixes=True caps incoming reservation at bounded peak (320)
        # instead of ceil(tail) + num_reserved_decode_tokens (192 + 512 = 704).
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=False,
                disaggregation_decode_enable_radix_cache=True,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
            )
            queue, _ = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 4736},
                retained={"swa": 128},
                page_size=64,
                num_reserved_decode_tokens=512,
            )
            req = _make_req("rx", prompt_len=200, max_new_tokens=32768)
            self.assertEqual(queue._window_admission_tokens(req, {}), {"swa": 320})

        # 2) DFlash includes speculative headroom pages in peak and admission.
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=True,
                max_running_requests=32,
                speculative_algorithm="DFLASH",
                speculative_num_steps=1,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=16,
                disaggregation_decode_extra_slots=0,
            )
            stack.enter_context(
                patch(
                    "sglang.srt.environ.envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.get",
                    return_value=4,
                )
            )
            dflash_cap = ceil_align(
                compute_swa_request_cap(
                    page_size=64,
                    window=128,
                    attn_dp_size=4,
                    max_running_requests=32,
                ),
                64,
            )
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": dflash_cap},
                retained={"swa": 128},
                page_size=64,
            )
            first = _make_req("df0", prompt_len=200, max_new_tokens=32768)
            # own_cap = ceil64(256 - 1 + 33) + 256 = 576.
            self.assertEqual(queue._window_admission_tokens(first, {}), {"swa": 576})
            for idx in range(8):
                r = _make_req(f"df_{idx}", prompt_len=200, max_new_tokens=32768)
                self.assertTrue(_try_admit_one(queue, allocator, r))
                queue.scheduler.running_batch.reqs.append(r)

        # 3) Non-speculative on minimal N=1 pool (384 rows).
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=True,
                max_running_requests=4,
                speculative_algorithm=None,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
                disaggregation_decode_extra_slots=0,
            )
            min_cap = ceil_align(
                compute_swa_request_cap(
                    page_size=64,
                    window=128,
                    attn_dp_size=4,
                    max_running_requests=4,
                ),
                64,
            )
            self.assertEqual(min_cap, 384)
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": min_cap},
                retained={"swa": 128},
                page_size=64,
            )
            req = _make_req("ns0", prompt_len=200, max_new_tokens=32768)
            self.assertTrue(_try_admit_one(queue, allocator, req))

        # 4) Full-KV admission accounting remains strictly unchanged (still gates
        # large max_new_tokens against the full pool).
        with ExitStack() as stack:
            _install_ctx(stack, page_size=64, disable_radix_cache=True)
            queue, allocator = _make_queue(
                full_capacity=2000,
                window_capacities={"swa": 4736},
                retained={"swa": 128},
                page_size=64,
            )
            req = _make_req("full_gate", prompt_len=200, max_new_tokens=32768)
            self.assertEqual(
                queue._required_admission_tokens(req, 256, 0, 0),
                200 + CLIP_MAX_NEW_TOKEN,
            )
            self.assertFalse(_try_admit_one(queue, allocator, req))

    def test_prebuilt_combined_growth_shared_memory_and_swa_req_ring(self):
        # 1) Combined active + prebuilt growth is not undercounted when both > 0.
        with ExitStack() as stack:
            _install_ctx(stack, page_size=64, disable_radix_cache=True)
            running = [
                _make_req(
                    f"run{i}",
                    prompt_len=200,
                    kv_allocated_len=256,
                    evicted_seqlens={"swa": 64},
                )
                for i in range(4)
            ]
            prebuilt = [_make_req(f"pre{i}", prompt_len=200) for i in range(2)]
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 4736},
                retained={"swa": 128},
                page_size=64,
                running_reqs=running,
                prebuilt_reqs=prebuilt,
            )
            # 6 requests total (4 active + 2 prebuilt), each holding 192 rows ->
            # used = 1,152, avail = 3,584, combined remaining growth = 6*320 - 1152 = 768.
            allocator.take_prealloc(6 * 256, {"swa": 6 * 192})
            budgets = _window_budgets(
                queue,
                retractable_tokens=4 * 200,
                retractable_window_tokens=queue._running_window_retractable_tokens(),
                count_retracted=True,
            )
            self.assertEqual(budgets["swa"], 4736 - 6 * 320)

        # 2) count_from_zero (unified shared memory) produces bounded negative
        # reservation (never inflated by CLIP_MAX_NEW_TOKEN=4096).
        with ExitStack() as stack:
            _install_ctx(stack, page_size=64, disable_radix_cache=True)
            running = [
                _make_req(
                    "u0",
                    prompt_len=200,
                    max_new_tokens=32768,
                    kv_allocated_len=256,
                    evicted_seqlens={"swa": 64},
                )
            ]
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 4736},
                retained={"swa": 128},
                page_size=64,
                running_reqs=running,
                count_from_zero=True,
            )
            allocator.held_units = lambda _name: 192
            # Shared memory prices the reservation beside each request, so the
            # pending hold is the whole budget; used = held 192 - 0 evictable.
            _, pending = queue._pending_reservations(
                {"swa": 192},
                count_retracted=True,
                retractable_tokens=200,
                retractable_window_tokens={"swa": 192},
                extra_reserved_reqs=0,
                restore_tokens=0,
            )
            # Only 320 - 192 = 128 pending rows reserved (not 4096!).
            self.assertEqual(pending["swa"], 128)

        # 3) Per-request SWA ring (is_swa_req_ring) uses exact _swa_ring_cost.
        with ExitStack() as stack:
            _install_ctx(stack, page_size=64, disable_radix_cache=True)
            ring_alloc = MagicMock(spec=SWATokenToKVPoolAllocator)
            ring_alloc.swa_req_ring = True
            ring_alloc._swa_ring_cost = 128
            ring_alloc.page_size = 64
            ring_alloc.window_pool_names.return_value = ("swa",)
            ring_alloc.window_capacity_and_available.return_value = (128 * 8, 128 * 7)
            ring_alloc.request_allocators = ()
            ring_alloc.state = None

            running_req = _make_req(
                "ring0", prompt_len=200, output_len=2000, max_new_tokens=32768
            )
            queue, _ = _make_queue(
                window_capacities={"swa": 128 * 8},
                retained={"swa": 128},
                page_size=64,
                running_reqs=[running_req],
            )
            queue.token_to_kv_pool_allocator = ring_alloc
            self.assertEqual(queue._window_retractable_lens(running_req), {"swa": 128})
            incoming = _make_req("ring1", prompt_len=200, max_new_tokens=32768)
            self.assertEqual(
                queue._window_admission_tokens(incoming, {"swa": 128}), {"swa": 128}
            )
            budgets = _window_budgets(
                queue,
                retractable_tokens=2200,
                retractable_window_tokens={"swa": 128},
                count_retracted=True,
            )
            self.assertEqual(budgets["swa"], 128 * 7)

    def test_move_resumed_and_host_staged_use_bounded_window_demand(self):
        """Retracted resume (`move_resumed`) and host-staged admission both
        price bounded window demand instead of unbounded/zeroed reservations."""
        with ExitStack() as stack:
            _install_ctx(stack, page_size=64, disable_radix_cache=True)
            resumed_req = _make_req(
                "ret0", prompt_len=200, output_len=100, max_new_tokens=32768
            )
            resumed_req.is_retracted = True
            queue, _ = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 1500},
                retained={"swa": 128},
                page_size=64,
                retracted_reqs=[resumed_req],
            )
            # Remaining max_new_tokens = 32668 -> capped to 320.
            self.assertEqual(
                queue._window_admission_tokens(resumed_req, None), {"swa": 320}
            )
            # If only 1 token remains to decode, demand is smaller than 320.
            almost_done = _make_req(
                "ret1", prompt_len=64, output_len=9, max_new_tokens=10
            )
            self.assertEqual(
                queue._window_admission_tokens(almost_done, None), {"swa": 128}
            )
            # Host-staged admission passes window_tokens=bounded_demand.
            captured = {}

            def _capture_admit(req, demand, **kwargs):
                captured["demand"] = demand
                return False

            queue._admit_preallocation = _capture_admit
            queue._pre_alloc = MagicMock()
            decode_req = SimpleNamespace(
                req=_make_req("hs0", prompt_len=200, max_new_tokens=32768),
                host_staged=True,
            )
            self.assertFalse(queue.allocate_host_staged(decode_req))
            self.assertEqual(captured["demand"].window_tokens, {"swa": 320})

    def test_multi_window_and_page_size_1_bounded_accounting(self):
        # 1) Multiple window sub-pools each price their own retention length.
        with ExitStack() as stack:
            _install_ctx(stack, page_size=64, disable_radix_cache=True)
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"win_128": 4736, "win_64": 3840},
                retained={"win_128": 128, "win_64": 64},
                page_size=64,
            )
            req = _make_req("mw0", prompt_len=200, max_new_tokens=32768)
            self.assertEqual(
                queue._window_admission_tokens(req, {}),
                {"win_128": 320, "win_64": 256},
            )
            self.assertTrue(_try_admit_one(queue, allocator, req))

        # 2) page_size=1 (no tail prealloc) running request that has already
        # retired its prompt does not reserve phantom prompt rows.
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=1,
                disable_radix_cache=True,
                speculative_algorithm=None,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            )
            retired_running = _make_req(
                "p1_0",
                prompt_len=2000,
                output_len=1000,
                max_new_tokens=32768,
                kv_allocated_len=3000,
                evicted_seqlens={"swa": 2743},
            )
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 4096},
                retained={"swa": 128},
                page_size=1,
                running_reqs=[retired_running],
                uses_swa_tail=False,
            )
            allocator.take_prealloc(3000, {"swa": 257})
            self.assertEqual(
                queue._window_retractable_lens(retired_running), {"swa": 257}
            )
            budgets = _window_budgets(
                queue,
                retractable_tokens=3000,
                retractable_window_tokens={"swa": 257},
                count_retracted=True,
            )
            # own_cap = 128 + 128 - 1 + 2 = 257; live = 257 -> 0 extra needed!
            self.assertEqual(budgets["swa"], 4096 - 257)

    def test_forward_cadence_retirement_matches_real_retire_window_rows_peak(self):
        """BUG REGRESSION (P1-1). Under forward-cadence retirement
        (`windows_retire_by_forward`), the peak cap must cover the post-retire
        page-floor residue plus a full forward interval of speculative commits
        (and optional checkpoint lag), matching real `retire_window_rows` +
        `decode_alloc_targets` execution."""
        import torch

        from sglang.srt.mem_cache.allocation_sizing import decode_alloc_targets
        from sglang.srt.mem_cache.kv.advance import retire_window_rows

        def _simulate_real_forward_peak(
            *,
            window: int,
            page_size: int,
            fwd_interval: int,
            per_forward: int,
            prompt_len: int,
            shares_prefixes: bool = False,
            checkpoint_interval: int = 0,
            reprefill_tail: int = 0,
            num_steps: int = 320,
        ) -> int:
            kv = ReqKvInfo()
            kv.req_pool_idx = 0
            tail = window_tail_len(
                prompt_len, window, page_size, keep_insert_boundary=shares_prefixes
            )
            kv.kv_allocated_len = ceil_align(prompt_len, page_size)
            kv.kv_committed_len = prompt_len
            kv.set_evicted_seqlen("swa", prompt_len - tail)
            req = SimpleNamespace(kv=kv)
            req_pool = SimpleNamespace(
                req_to_token=torch.zeros((1, 16384), dtype=torch.int32)
            )
            alloc_stub = SimpleNamespace(
                page_size=page_size,
                free_swa_segment=lambda *_args, **_kwargs: None,
            )
            peak_live = kv.kv_allocated_len - kv.get_evicted_seqlen("swa")
            for step in range(num_steps):
                if step >= 1 and step % fwd_interval == 0:
                    frontier = kv.kv_committed_len - 1
                    retain_floor = None
                    if checkpoint_interval > 0 and shares_prefixes:
                        ckpt = (frontier // checkpoint_interval) * checkpoint_interval
                        retain_floor = ckpt - window
                    retire_window_rows(
                        req,
                        frontier,
                        sliding_window_size=window,
                        page_size=page_size,
                        req_to_token_pool=req_pool,
                        token_to_kv_pool_allocator=alloc_stub,
                        supports_prefix_sharing=shares_prefixes,
                        retain_floor=retain_floor,
                        eviction_interval=1,
                        window_sub_pool="swa",
                        reprefill_tail_tokens=reprefill_tail,
                    )
                _, targets, _ = decode_alloc_targets([req], page_size=page_size)
                kv.kv_allocated_len = targets[0]
                live = kv.kv_allocated_len - kv.get_evicted_seqlen("swa")
                peak_live = max(peak_live, live)
                kv.kv_committed_len += per_forward
            return peak_live

        cases = (
            # (W, P, steps, draft, fwd_interval, shares, ckpt, replay, expected_peak)
            (128, 64, 3, 4, 16, False, 0, 0, 320),
            (128, 64, 3, 4, 128, False, 0, 0, 768),
            (128, 64, 5, 6, 128, False, 0, 0, 1024),
            (128, 64, 3, 4, 16, True, 0, 128, 448),
            (128, 64, 3, 4, 16, True, 256, 0, 512),
        )
        for (
            window,
            page_size,
            steps,
            draft,
            fwd_interval,
            shares,
            ckpt,
            replay,
            expected_min_peak,
        ) in cases:
            with self.subTest(
                window=window,
                draft=draft,
                fwd_interval=fwd_interval,
                shares=shares,
                ckpt=ckpt,
                replay=replay,
            ):
                with ExitStack() as stack:
                    _install_ctx(
                        stack,
                        page_size=page_size,
                        disable_radix_cache=not shares,
                        disaggregation_decode_enable_radix_cache=shares,
                        speculative_algorithm="EAGLE",
                        speculative_num_steps=steps,
                        speculative_eagle_topk=1,
                        speculative_num_draft_tokens=draft,
                    )
                    stack.enter_context(
                        patch(
                            "sglang.srt.environ.envs.SGLANG_SWA_EVICTION_INTERVAL.get",
                            return_value=fwd_interval,
                        )
                    )
                    stack.enter_context(
                        patch(
                            "sglang.srt.mem_cache.kv.alloc.demand.windows_retire_by_forward",
                            return_value=True,
                        )
                    )
                    real_peak = _simulate_real_forward_peak(
                        window=window,
                        page_size=page_size,
                        fwd_interval=fwd_interval,
                        per_forward=draft,
                        prompt_len=63,
                        shares_prefixes=shares,
                        checkpoint_interval=ckpt,
                        reprefill_tail=replay,
                    )
                    self.assertGreaterEqual(real_peak, expected_min_peak)

                    queue, allocator = _make_queue(
                        full_capacity=200_000,
                        window_capacities={"swa": real_peak - page_size},
                        retained={"swa": window},
                        page_size=page_size,
                        tree_cache=_StubTreeCache(
                            checkpoint_interval=ckpt,
                            reprefill_tail_tokens=replay,
                        ),
                    )
                    req = _make_req("fwd0", prompt_len=63, max_new_tokens=32768)
                    admitted_demand = queue._window_admission_tokens(req, {})["swa"]
                    self.assertGreaterEqual(admitted_demand, real_peak)
                    # A pool smaller than the real peak must reject admission.
                    self.assertFalse(_try_admit_one(queue, allocator, req))

    def test_replay_retention_included_in_peak_admission_and_session_exception(self):
        """BUG REGRESSION (P1-2). Prefix-cache replay retention
        (`window_reprefill_tail_tokens`) must be included in incoming, active,
        and ceiling bounds while preserving per-request session exceptions."""
        for window, replay, expected_peak in ((128, 128, 384), (256, 256, 640)):
            with self.subTest(window=window, replay=replay):
                with ExitStack() as stack:
                    _install_ctx(
                        stack,
                        page_size=64,
                        disable_radix_cache=False,
                        disaggregation_decode_enable_radix_cache=True,
                        speculative_algorithm=None,
                        speculative_num_steps=None,
                        speculative_eagle_topk=None,
                        speculative_num_draft_tokens=None,
                    )
                    session_req = _make_req(
                        "sess0", prompt_len=200, max_new_tokens=32768
                    )
                    normal_req = _make_req(
                        "norm0", prompt_len=200, max_new_tokens=32768
                    )
                    cache = _StubTreeCache(
                        reprefill_tail_fn=lambda r: 0 if r is session_req else replay,
                    )
                    queue, allocator = _make_queue(
                        full_capacity=200_000,
                        window_capacities={"swa": expected_peak - 64},
                        retained={"swa": window},
                        page_size=64,
                        num_reserved_decode_tokens=0,
                        tree_cache=cache,
                    )
                    # Normal request requires replay-adjusted peak and is rejected
                    # on a pool 1 page smaller than the real peak.
                    self.assertEqual(
                        queue._window_admission_tokens(normal_req, {}),
                        {"swa": expected_peak},
                    )
                    self.assertFalse(_try_admit_one(queue, allocator, normal_req))
                    # Session request borrowing its own record has replay=0.
                    self.assertLess(
                        queue._window_admission_tokens(session_req, {})["swa"],
                        expected_peak,
                    )

    def test_zero_reservation_protects_transfers_waiting_prebuilt_and_retracted(self):
        """BUG REGRESSION (P2-1 & retracted parity). Even with
        `num_reserved_decode_tokens=0`, finite-window admission must reserve
        bounded growth for admitted transfer/waiting/prebuilt requests and match
        `_retracted_token_counts` to `move_resumed` demand."""
        with ExitStack() as stack:
            _install_ctx(stack, page_size=64, disable_radix_cache=True)
            # Tight 448-row pool: 1 request (peak=320) fits, 2 requests
            # (simultaneous peak=640) must NOT both admit into transfer_queue.
            queue, allocator = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 448},
                retained={"swa": 128},
                page_size=64,
                num_reserved_decode_tokens=0,
            )
            req1 = _make_req("t1", prompt_len=94, max_new_tokens=32768)
            self.assertTrue(_try_admit_one(queue, allocator, req1))
            transfer_entry = SimpleNamespace(req=req1, host_staged=False)
            queue.transfer_queue = SimpleNamespace(
                queue=SimpleNamespace(items=lambda: [transfer_entry])
            )
            req2 = _make_req("t2", prompt_len=94, max_new_tokens=32768)
            self.assertFalse(_try_admit_one(queue, allocator, req2))

            # Same protection when req1 is in waiting_queue or prebuilt last_batch.
            queue.transfer_queue = SimpleNamespace(
                queue=SimpleNamespace(items=lambda: [])
            )
            queue.scheduler.waiting_queue = [req1]
            self.assertFalse(_try_admit_one(queue, allocator, req2))

            queue.scheduler.waiting_queue = []
            queue.scheduler.last_batch = SimpleNamespace(
                reqs=[req1],
                forward_mode=SimpleNamespace(is_prebuilt=lambda: True),
            )
            self.assertFalse(_try_admit_one(queue, allocator, req2))

            # Retracted reservation matches resume demand (320 == 320).
            retracted = _make_req(
                "ret_eq", prompt_len=200, output_len=10, max_new_tokens=32768
            )
            queue.retracted_queue = [retracted]
            _, retracted_win = queue._retracted_token_counts()
            self.assertEqual(
                retracted_win, queue._window_admission_tokens(retracted, None)
            )

    def test_ceiling_check_aligns_with_bounded_window_demand(self):
        """BUG REGRESSION (P2-2). `_check_if_req_exceed_kv_capacity` must accept
        prefix-sharing requests whose bounded window demand fits (320 <= 384)
        and reject replay-retention requests whose peak exceeds capacity."""
        # 1) Prefix sharing enabled, reservation=512, pool=384, W=128 -> fits!
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=False,
                disaggregation_decode_enable_radix_cache=True,
                speculative_algorithm=None,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            )
            queue, _ = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 384},
                retained={"swa": 128},
                page_size=64,
                num_reserved_decode_tokens=512,
            )
            queue.max_total_num_tokens = 200_000
            queue.request_retirer = MagicMock()
            req = _make_req("ceil_ok", prompt_len=200, max_new_tokens=32768)
            self.assertFalse(queue._check_if_req_exceed_kv_capacity(req))
            queue.request_retirer.retire_unadmitted.assert_not_called()

        # 2) Replay retention W=256/replay=256 -> peak 640 > 576 pool -> rejects!
        with ExitStack() as stack:
            _install_ctx(
                stack,
                page_size=64,
                disable_radix_cache=False,
                disaggregation_decode_enable_radix_cache=True,
                speculative_algorithm=None,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            )
            queue, _ = _make_queue(
                full_capacity=200_000,
                window_capacities={"swa": 576},
                retained={"swa": 256},
                page_size=64,
                num_reserved_decode_tokens=0,
                tree_cache=_StubTreeCache(reprefill_tail_tokens=256),
            )
            queue.max_total_num_tokens = 200_000
            queue.request_retirer = MagicMock()
            req = _make_req("ceil_big", prompt_len=200, max_new_tokens=32768)
            self.assertTrue(queue._check_if_req_exceed_kv_capacity(req))
            queue.request_retirer.retire_unadmitted.assert_called_once_with(req)

    def test_large_finite_window_not_underpriced_by_full_kv_clip_horizon(self):
        """BUG REGRESSION (R2 P1). Finite sliding windows at or above
        CLIP_MAX_NEW_TOKEN (4096, 8192) must price against actual remaining
        output bounded by decode_window_cap rather than truncating to 4096."""
        for window, pool_too_small, expected_peak in (
            (4096, 4224, 4288),
            (8192, 4608, 8384),
        ):
            with self.subTest(window=window):
                with ExitStack() as stack:
                    _install_ctx(
                        stack,
                        page_size=64,
                        disable_radix_cache=True,
                        speculative_algorithm="EAGLE",
                        speculative_num_steps=3,
                        speculative_eagle_topk=1,
                        speculative_num_draft_tokens=4,
                    )
                    queue, allocator = _make_queue(
                        full_capacity=200_000,
                        window_capacities={"swa": pool_too_small},
                        retained={"swa": window},
                        page_size=64,
                        num_reserved_decode_tokens=0,
                    )
                    queue.max_total_num_tokens = 200_000
                    queue.request_retirer = MagicMock()
                    req = _make_req("large_w", prompt_len=94, max_new_tokens=32768)
                    self.assertEqual(
                        queue._window_admission_tokens(req, {}),
                        {"swa": expected_peak},
                    )
                    self.assertFalse(_try_admit_one(queue, allocator, req))
                    self.assertTrue(queue._check_if_req_exceed_kv_capacity(req))

                    # Short max_new_tokens still prices below the full cap.
                    short_req = _make_req("short_w", prompt_len=94, max_new_tokens=100)
                    self.assertEqual(
                        queue._window_admission_tokens(short_req, {}),
                        {"swa": 256},
                    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
