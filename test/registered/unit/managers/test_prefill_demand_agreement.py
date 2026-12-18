"""Every site that prices a request under unified memory (clip, admission, shape
check, commitment, load-back, decode ceiling) builds its demand the same way."""

import itertools
import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.scheduler_components.prefill_admission import (
    PrefillAdder,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefResult,
    IncLockRefResult,
    TreeLock,
)
from sglang.srt.mem_cache.capacity import create_prefill_budget
from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    KVDemand,
    WindowRetirement,
    demand_inputs,
    largest_fitting_chunk,
    request_demand,
)
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    StateGeometry,
    WindowLayers,
    WindowLifetime,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    FusedDraftPlacement,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_test_unified_pools,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Window rows retire at once here; the scheduler's window retirement is
# priced in test_request_demand.py.
RETIRE_AT_ONCE = dict(prefill_retire_lag=0, eviction_interval=1)


def setUpModule():
    for target in (
        "sglang.srt.mem_cache.prefill_budget.window_retirement",
        "sglang.srt.managers.scheduler.window_retirement",
    ):
        patcher = patch(target, return_value=WindowRetirement(0, 0, 1))
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


_DENSE = MHAGeometry(
    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
)
_STATE = StateGeometry(
    conv_state_shapes=((3, 8),),
    conv_dtype=torch.bfloat16,
    temporal_state_shape=(1, 4, 8),
    temporal_dtype=torch.float32,
)


def _window_pool(total_bytes):
    """A FULL and one window pool of page 4 whose window the cache builder
    binds to 8 tokens, sized by bytes."""
    setup_allocator_context()
    return build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=4,
        start_layer=0,
        end_layer=2,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        total_bytes=total_bytes,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
    ).token_to_kv_pool_allocator


def _draft_window(window):
    """A fused draft whose window layers get a band of their own."""
    return FusedDraftPlacement.from_counts(
        counts={"draft_swa": [1]},
        geometries={
            "draft_swa": MHAGeometry(
                head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
            )
        },
        lifetimes={"draft_swa": WindowLifetime(window=window)},
    )


def _storage(
    *,
    windows=(),
    state=False,
    full_tokens=64,
    window_tokens=64,
    fused_draft=None,
    page_size=4,
):
    """A storage of ``page_size`` (4): one FULL layer, a layer per window length (None
    for one the model does not state), with ``state`` two state layers, and
    a ``fused_draft``'s bands."""
    setup_allocator_context()
    layer = 1
    groups = []
    for window in windows:
        groups.append(WindowLayers(layer_ids=(layer,), geometry=_DENSE, window=window))
        layer += 1
    state_layers = (layer, layer + 1) if state else ()
    decls = kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=_DENSE,
        windows=groups,
        state_layer_ids=state_layers,
        state_geometry=_STATE if state else None,
        checkpoint_interval=4 if state else None,
    )
    plan = plan_kv_storage(decls, page_size=page_size, fused_draft=fused_draft)
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=full_tokens,
            window_tokens=window_tokens,
            state_slots=4 if state else 0,
            max_running_requests=3,
            context_len=256,
            req_to_token_row_width=256,
            alignment=1,
        ),
    )
    return build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=layer + (2 if state else 0),
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=3,
            lazy_compaction=True,
            state_cache_params=SimpleNamespace(layers=state_layers),
        ),
    )


def _tree_cache(window=8):
    tree = MagicMock()
    tree.full_evictable_size.return_value = 0
    tree.window_evictable_size.return_value = 0
    tree.evictable_size.return_value = 0
    tree.supports_mamba.return_value = False
    tree.supports_prefix_sharing.return_value = False
    tree.window_checkpoint_interval.return_value = 0
    tree.window_reprefill_tail_tokens.return_value = 0
    tree.sliding_window_size = window
    tree.window_retain_size.side_effect = lambda component: window
    tree.disable = False
    tree.inc_lock_ref.return_value = IncLockRefResult()
    tree.dec_lock_ref.return_value = DecLockRefResult()
    tree.lock.side_effect = lambda node: TreeLock(
        node, tree.inc_lock_ref(node).to_dec_params()
    )
    tree.unlock.side_effect = lambda lock: (
        lock is not None and tree.dec_lock_ref(lock.node, lock.receipt)
    )
    tree.buffer_pipeline = None
    tree.transfers_in_flight.return_value = False
    return tree


def _req(rid, prompt, max_new_tokens=4):
    req = MagicMock(spec=Req)
    req.kv = ReqKvInfo()
    req.bidir_prefix_len = -1
    req.rid = rid
    req.cache_request_handle = CacheRequestHandle(rid, 0)
    req.priority = 0
    req.prefix_len = 0
    type(req).extend_len = Req.extend_len
    req.extend_end = None
    req.full_untruncated_fill_ids = list(range(prompt))
    req.output_ids = []
    req.sampling_params = SimpleNamespace(
        max_new_tokens=max_new_tokens, ignore_eos=False
    )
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
    req.last_node = MagicMock()
    req.beam_group = None
    req.session = None
    return req


class _AdderCase(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.tree = _tree_cache()

    def _adder(self, allocator, *, chunk=16):
        batch = MagicMock()
        batch.reqs = []
        return PrefillAdder(
            page_size=4,
            tree_cache=self.tree,
            token_to_kv_pool_allocator=allocator,
            running_batch=batch,
            new_token_ratio=1.0,
            rem_input_tokens=10000,
            rem_chunk_tokens=chunk,
        )

    def _write_chunk(self, allocator, req, held):
        """What the chunk's forward and its cache insert leave held: its rows,
        less the window rows that fell out of the 8-token window."""
        rows = allocator.alloc(req.extend_end - req.prefix_len)
        self.assertIsNotNone(rows)
        held = torch.cat([held, rows])
        (window,) = allocator.window_pool_names()
        out_of_window = len(held) - 8
        if out_of_window > 0:
            allocator.free_window(window, held[:out_of_window])
        req.prefix_len = req.extend_end
        return held

    def _runs_alone(self, allocator, prompt, max_new, *, ignore_eos=False):
        """Whether a lone request runs every chunk of its prompt."""
        req = _req("lone", prompt, max_new_tokens=max_new)
        req.sampling_params.ignore_eos = ignore_eos
        req.origin_input_ids = list(range(prompt))
        adder = self._adder(allocator)
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        if adder.can_run_list != [req]:
            return False
        held = self._write_chunk(allocator, req, torch.empty(0, dtype=torch.int64))
        if adder.new_chunked_req is not req:
            return True
        for _ in range(prompt):
            adder = self._adder(allocator)
            if adder.add_chunked_req(req, adder.chunk_budget(req)) is None:
                self._write_chunk(allocator, req, held)
                return True
            if req.extend_end <= req.prefix_len:
                return False
            held = self._write_chunk(allocator, req, held)
        return False


class TestPurposeTable(CustomTestCase):
    def test_inputs_differ_only_by_the_table(self):
        long = 10**7
        common = dict(
            windows={"window_8": 8}, page_size=4, chunk_limit=16, **RETIRE_AT_ONCE
        )
        ceiling = demand_inputs(DemandPurpose.CEILING, 40, long, **common)
        admit = demand_inputs(DemandPurpose.ADMIT, 40, long, **common)
        # The ceiling prices the whole decode; admission an estimate of it.
        self.assertEqual(ceiling.max_new_tokens, long)
        self.assertLess(admit.max_new_tokens, long)
        # Same chunk, windows, rounding page and new window otherwise.
        self.assertEqual(
            demand_inputs(DemandPurpose.CEILING, 40, 4, **common).demand(),
            demand_inputs(DemandPurpose.ADMIT, 40, 4, **common).demand(),
        )
        # The ceiling prices an empty pool, which caches nothing.
        with self.assertRaises(ValueError):
            demand_inputs(DemandPurpose.CEILING, 40, 4, cached_tokens=8, **common)

    def test_one_new_window_definition(self):
        common = dict(
            windows={"window_8": 8}, page_size=4, chunk_limit=16, **RETIRE_AT_ONCE
        )

        def window(**kwargs):
            demand = demand_inputs(DemandPurpose.ADMIT, 64, 0, **common, **kwargs)
            return demand.demand().window_tokens["window_8"]

        # Between its chunks a request with nothing cached keeps a window of
        # its own beside the next chunk; a cached prefix already holds part
        # of it, which it is not charged again.
        self.assertGreaterEqual(window(), 8 + 16)
        self.assertEqual(window() - window(cached_tokens=4), 4)

    def test_chunk_search_helpers(self):
        self.assertEqual(largest_fitting_chunk(lambda c: c <= 10, 16, 4), 8)
        self.assertEqual(largest_fitting_chunk(lambda c: False, 16, 4), 0)


class TestAdmission(_AdderCase):
    # 144 token rows, a window row costing as much as a token row.
    POOL_BYTES = 4736

    def _finish(self, allocator, req, held, *, chunk):
        """Run ``req``'s chunks after its first alone; whether it finishes."""
        held = self._write_chunk(allocator, req, held)
        if self.adder.new_chunked_req is not req:
            return True
        for _ in range(len(req.full_untruncated_fill_ids)):
            adder = self._adder(allocator, chunk=chunk)
            if adder.add_chunked_req(req, adder.chunk_budget(req)) is None:
                self._write_chunk(allocator, req, held)
                return True
            if req.extend_end <= req.prefix_len:
                return False
            held = self._write_chunk(allocator, req, held)
        return False

    def test_the_empty_pool_check_prices_the_cached_prefix(self):
        """BUG REGRESSION. A lone request with a locked cached prefix must be
        admitted at a smaller chunk, not wait forever on its own prefix."""
        allocator = _window_pool(self.POOL_BYTES)
        self.assertEqual(allocator.size_full, 144)
        (window,) = allocator.window_pool_names()
        prefix = allocator.alloc(64)
        allocator.free_window(window, prefix[:-8])
        req = _req("cached", 104, max_new_tokens=4)
        req.prefix_len = 64
        self.adder = self._adder(allocator, chunk=32)

        self.adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)

        self.assertEqual(self.adder.can_run_list, [req])
        self.assertLess(req.extend_end - req.prefix_len, 32)
        self.assertTrue(self._finish(allocator, req, prefix[-8:], chunk=32))

    def test_ignore_eos_admission_selects_the_chunk_as_every_admission(self):
        """An ignore-EOS request on a window pool selects, runs and commits
        its chunk as any admission does."""
        commitments = {}
        for ignore_eos in (False, True):
            with self.subTest(ignore_eos=ignore_eos):
                allocator = _window_pool(self.POOL_BYTES)
                self.tree.disable = ignore_eos
                req = _req("lone", 100, max_new_tokens=4)
                req.sampling_params.ignore_eos = ignore_eos
                req.origin_input_ids = list(range(100))
                self.adder = self._adder(allocator, chunk=32)

                self.adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )

                self.assertEqual(self.adder.can_run_list, [req])
                budget = self.adder.memory_budget
                commitments[ignore_eos] = (
                    req.extend_end,
                    budget.total_offset,
                    dict(budget.window_offsets),
                )
                self.assertTrue(
                    self._finish(
                        allocator, req, torch.empty(0, dtype=torch.int64), chunk=32
                    )
                )
        self.assertEqual(commitments[True], commitments[False])


class TestMemoryClip(_AdderCase):
    def test_clip_agrees_with_a_lone_request(self):
        """The clip passes a prompt iff an empty pool admits it at the smallest
        chunk, and a lone request it passes runs to its last chunk."""
        for lag, interval in ((0, 1), (16, 8)):
            accepted = refused = 0
            with patch(
                "sglang.srt.mem_cache.prefill_budget.window_retirement",
                return_value=WindowRetirement(lag, 0, interval),
            ):
                for prompt in range(8, 400, 12):
                    allocator = _window_pool(4096)
                    limit = allocator.max_new_tokens_for_memory(
                        prompt,
                        64,
                        token_capacity=allocator.size_full,
                        sliding_window_size=8,
                        chunk_size=16,
                        prefill_retire_lag=lag,
                        eviction_interval=interval,
                    )
                    adder = self._adder(allocator)
                    admitted_whole = adder.memory_budget._admits(
                        adder.memory_budget.request_demand(
                            prompt,
                            0,
                            chunk_limit=4,
                            extra_tokens=adder.per_req_token_overhead - 4,
                        ),
                        empty_pool=True,
                    )
                    with self.subTest(lag=lag, prompt=prompt, limit=limit):
                        self.assertEqual(limit is not None, admitted_whole)
                        if limit is None:
                            refused += 1
                        else:
                            accepted += 1
                            for ignore_eos in (False, True):
                                self.assertTrue(
                                    self._runs_alone(
                                        _window_pool(4096),
                                        prompt,
                                        limit,
                                        ignore_eos=ignore_eos,
                                    )
                                )
            self.assertGreater(accepted, 0)
            self.assertGreater(refused, 0)

    def test_clip_answers_as_a_fresh_pool(self):
        """The clip prices an empty pool: over randomized questions, repeated
        and with memory taken between them, each answer equals a fresh
        pool's."""
        rng = random.Random(0)
        allocator = _window_pool(4096)
        questions = [
            dict(
                input_tokens=rng.choice((8, 40, 96, 200, 400)),
                max_new_tokens=rng.choice((0, 4, 64, 600)),
                token_capacity=10**6,
                sliding_window_size=8,
                chunk_size=rng.choice((None, 16)),
                chunk_align=rng.choice((None, 8)),
                prefill_retire_lag=rng.choice((0, 16)),
                eviction_interval=rng.choice((1, 8)),
                checkpoint_interval=rng.choice((0, 4)),
                decode_retire_lag=rng.choice((0, 1)),
            )
            for _ in range(24)
        ]
        held = []
        for question in rng.choices(questions, k=96):
            answer = allocator.max_new_tokens_for_memory(**question)
            fresh = _window_pool(4096).max_new_tokens_for_memory(**question)
            self.assertEqual(answer, fresh, question)
            if (tokens := allocator.alloc(4)) is not None:
                held.append(tokens)
        for tokens in held:
            allocator.free(tokens)

    def test_clip_prices_stated_windows_before_retention_binds(self):
        """BUG REGRESSION. Before retention binds, a window that states its own
        length (a draft's) is priced by it, as after binding."""
        storage = _storage(windows=(None, 8), full_tokens=128, window_tokens=128)
        allocator = storage.allocator
        self.assertIsNone(allocator.retained_windows)
        kwargs = dict(token_capacity=10**6, sliding_window_size=32)
        before = [
            allocator.max_new_tokens_for_memory(
                prompt, 200, chunk_size=chunk, **kwargs, **RETIRE_AT_ONCE
            )
            for prompt, chunk in itertools.product((8, 40, 96), (None, 16))
        ]
        storage.bind_window_retention(32, None)
        after = [
            allocator.max_new_tokens_for_memory(
                prompt, 200, chunk_size=chunk, **kwargs, **RETIRE_AT_ONCE
            )
            for prompt, chunk in itertools.product((8, 40, 96), (None, 16))
        ]
        self.assertEqual(before, after)

    def test_clip_prices_a_draft_window_by_its_own_length(self):
        """A draft's only window (a target of FULL and state layers) is priced by
        its own length, never the target model's window parameter."""
        only = _storage(state=True, fused_draft=_draft_window(8)).allocator
        self.assertEqual(only._ceiling_windows(63), {"draft_swa": 8})
        # Before retention binds, the stated length still wins; once bound, the
        # retained length does.
        with patch.object(only, "retained_windows", None):
            self.assertEqual(only._ceiling_windows(63), {"draft_swa": 8})
        with patch.object(only, "retained_windows", {"draft_swa": 16}):
            self.assertEqual(only._ceiling_windows(63), {"draft_swa": 16})
        kwargs = dict(token_capacity=64, sliding_window_size=63, chunk_size=None)
        own = only.max_new_tokens_for_memory(16, 100, **kwargs, **RETIRE_AT_ONCE)
        with patch.object(only, "retained_windows", {"draft_swa": 63}):
            target = only.max_new_tokens_for_memory(16, 100, **kwargs, **RETIRE_AT_ONCE)
        self.assertIsNotNone(own)
        self.assertGreater(own, target or 0)


class TestHostHitChargedAlike(CustomTestCase):
    """BUG REGRESSION. Admission and the shape check charge host-hit rows alike
    (page-ceiled with the extend): admission passes nothing the check refuses."""

    def test_both_checks_agree_on_every_fill(self):
        for extend, host_hit in ((15, 2), (4, 10), (1, 14), (8, 8), (20, 12)):
            with self.subTest(extend=extend, host_hit=host_hit):
                self._check_every_fill(extend, host_hit)

    def _check_every_fill(self, extend, host_hit):
        from sglang.srt.mem_cache.capacity import create_prefill_budget

        setup_allocator_context()
        allocator = build_unified_bundle(
            UnifiedGeometry(
                chain="full",
                full_layer_ids=(0,),
                page_size=16,
                full_tokens=256,
                context_len=256,
            )
        ).token_to_kv_pool_allocator
        cache = SimpleNamespace(
            sliding_window_size=None,
            full_evictable_size=lambda: 0,
            supports_mamba=lambda: False,
            supports_prefix_sharing=lambda: True,
            window_checkpoint_interval=lambda: 0,
            window_reprefill_tail_tokens=lambda req=None: 0,
            transfers_in_flight=lambda: False,
        )
        page, max_new = 16, 4
        tree = _tree_cache(window=None)
        tree.supports_prefix_sharing.return_value = True
        overhead = page
        verdicts = set()
        held = []
        while True:
            budget = create_prefill_budget(allocator, cache)
            admitted, _ = budget.check_prefill(
                extend_input_len=extend,
                total_tokens=extend + host_hit + max_new + overhead,
                max_new_tokens=max_new,
                input_tokens=extend + host_hit,
                chunk_limit=None,
                host_hit_tokens=host_hit,
            )
            fits = budget.can_allocate_prefill(
                paged_input=budget.ceil_paged_tokens(host_hit + extend) + overhead,
                extend_input_len=extend,
                max_new_tokens=max_new,
                chunk_limit=None,
                cached_tokens=host_hit,
            )
            with self.subTest(available=allocator.full_available_size()):
                self.assertEqual(admitted, fits)
                req = _req("host", extend + host_hit, max_new_tokens=max_new)
                req.host_hit_length = host_hit
                adder = PrefillAdder(
                    page_size=page,
                    tree_cache=tree,
                    token_to_kv_pool_allocator=allocator,
                    running_batch=SimpleNamespace(reqs=[]),
                    new_token_ratio=1.0,
                    rem_input_tokens=10000,
                    rem_chunk_tokens=None,
                )
                # The adder's own shape check admits exactly what admission did.
                with patch.object(adder, "_commit_prefill_admission") as commit:
                    adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                self.assertEqual(commit.called, admitted)
            verdicts.add(admitted)
            ids = allocator.alloc(page)
            if ids is None:
                break
            held.append(ids)
        self.assertEqual(verdicts, {True, False})


class TestDecodeCeiling(CustomTestCase):
    def _queue(self, storage):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.token_to_kv_pool_allocator = storage.allocator
        queue.req_to_token_pool = storage.requests
        queue.num_reserved_decode_tokens = 0
        queue.max_total_num_tokens = 10**6
        queue._uses_swa_tail_prealloc = lambda: False
        queue.scheduler = SimpleNamespace(
            enable_hisparse=False,
            output_streamer=MagicMock(),
        )
        queue.request_retirer = MagicMock()
        return queue

    def test_handoff_and_resume_share_one_decode_endpoint(self):
        storage = _storage(windows=(7,), full_tokens=128, window_tokens=64)
        queue = self._queue(storage)
        queue.pp_size = 1
        queue.tree_cache = _tree_cache(window=7)
        queue._uses_swa_tail_prealloc = lambda: True
        queue._use_decode_demand = queue._supports_decode_demand()
        self.assertTrue(queue._use_decode_demand)
        queue.tree_cache.supports_prefix_sharing.return_value = True
        self.assertFalse(queue._supports_decode_demand())
        queue.tree_cache.supports_prefix_sharing.return_value = False
        window = storage.allocator.target_window_pool()
        req = _req("resume", 17, max_new_tokens=31)
        req.origin_input_ids = list(range(17))
        with patch(
            "sglang.srt.mem_cache.prefill_budget.window_retirement",
            return_value=WindowRetirement(0, 1, 8, shares_prefixes=False),
        ):
            budget = create_prefill_budget(storage.allocator, queue.tree_cache)
            target = request_demand(
                17,
                31,
                windows={window: 7},
                page_size=4,
                prefill_retire_lag=0,
                decode_retire_lag=1,
                eviction_interval=8,
                shares_prefixes=False,
                decode_only=True,
            )
            self.assertEqual(target.full_tokens, 48)
            self.assertEqual(target.window_tokens[window], 20)
            for outputs in (0, 1, 2, 4, 5, 16, 30):
                req.output_ids = list(range(outputs))
                self.assertFalse(queue._check_if_req_exceed_kv_capacity(req))
                self.assertEqual(queue._decode_reservation(budget, req, 0), target)
            req.output_ids = []
            for limit in (0, 1):
                req.sampling_params.max_new_tokens = limit
                take = queue._decode_reservation(budget, req, 0)
                self.assertEqual(take, KVDemand(20, {window: 12}))

    def test_device_prefix_and_restore_are_each_counted_once(self):
        from sglang.srt.disaggregation.decode import DecodeRequest
        from sglang.srt.disaggregation.decode_hicache_mixin import DecodePrefixMatch
        from sglang.srt.managers.scheduler_components.request_list import ListKind
        from sglang.test.scheduler_test_utils import decode_queue

        storage = _storage(state=True)
        queue = self._queue(storage)
        queue.tree_cache = _tree_cache()
        queue.scheduler.enable_decode_hicache = True
        queue.scheduler.running_batch = SimpleNamespace(reqs=[])
        queue.scheduler.last_batch = None
        queue.scheduler.waiting_queue = []
        queue.retracted_queue = []
        req = _req("prefix", 12, max_new_tokens=12)
        req.origin_input_ids = list(range(12))
        req.owner_list = None
        item = DecodeRequest(req=req, kv_receiver=MagicMock())
        item.prefix_match = DecodePrefixMatch(torch.arange(4), 4, 0, None)
        queue.transfer_queue = SimpleNamespace(
            queue=decode_queue(ListKind.PD_RECEIVING, [item])
        )
        budget = create_prefill_budget(storage.allocator, queue.tree_cache)
        self.assertEqual(
            queue._decode_reservation(budget, req, 0, prefix_len=4).full_tokens, 20
        )
        req.kv.req_pool_idx = 0
        req.kv.allocate_prealloc(12)

        def remaining():
            return queue._decode_budget(count_retracted=True).total_offset

        # Four restore rows are still due alongside twelve decode rows.
        self.assertEqual(remaining(), 16)
        item.hicache_restore_lock = object()
        self.assertEqual(remaining(), 12)
        req.output_ids = [1]
        self.assertEqual(remaining(), 12)

    def test_running_reservations_preserve_uncapped_completion(self):
        storage = _storage(state=True)
        tree = _tree_cache()
        first, second = [_req(str(i), 8, max_new_tokens=8193) for i in range(2)]
        for req in (first, second):
            req.origin_input_ids = list(range(8))
            req.output_ids = [1]
            req.kv.allocate_prealloc(8)
            req.sampling_params.min_new_tokens = 0

        def held(ratio):
            budget = create_prefill_budget(storage.allocator, tree)
            budget.reserve_running_decode([first, second], ratio)
            return budget.total_offset

        # One survivor can use the eight rows held by the other request.
        self.assertEqual(held(0.25), 8196 - 8)
        second.kv.protect_prefix(8)
        self.assertEqual(held(0.25), 8196)
        self.assertEqual(held(None), 2 * 8196)
        first.sampling_params.ignore_eos = True
        second.sampling_params.min_new_tokens = 8193
        self.assertEqual(held(0.25), 2 * 8196)

    def test_ceiling_prices_the_state_slots_a_request_takes(self):
        """BUG REGRESSION. The decode ceiling prices a fresh request's state slots,
        so a request no empty pool can hold is refused, not queued forever."""
        storage = _storage(state=True, full_tokens=64)
        allocator = storage.allocator
        queue = self._queue(storage)
        fresh = allocator.state.fresh_request_slots(storage.requests)
        self.assertGreater(fresh, 0)
        owner_pages = allocator.full_attn_allocator.ids.num_virtual_ids
        tight = next(
            (
                tokens
                for tokens in range(4, owner_pages * 4 + 4, 4)
                if allocator.prealloc_ceiling_fits(KVDemand(tokens, {}, 0))
                and not allocator.prealloc_ceiling_fits(KVDemand(tokens, {}, fresh))
            ),
            None,
        )
        self.assertIsNotNone(tight, "no length fits without its state but not with")
        req = SimpleNamespace(
            rid="tight",
            origin_input_ids=[0] * tight,
            output_ids=[],
            return_logprob=False,
        )
        with patch("sglang.srt.disaggregation.decode.prepare_abort"):
            self.assertTrue(queue._check_if_req_exceed_kv_capacity(req))
        req.origin_input_ids = [0] * (tight - 4)
        with patch("sglang.srt.disaggregation.decode.prepare_abort"):
            self.assertFalse(queue._check_if_req_exceed_kv_capacity(req))


if __name__ == "__main__":
    unittest.main()
