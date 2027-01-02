"""CPU-only unit tests for --hybrid-cache-checkpoints-level."""

import itertools
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.mamba_utils import SnapshotGrid
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH, FINISH_MATCHED_TOKEN
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.prefill_checkpoint import prepare_checkpoint
from sglang.srt.mem_cache.prefill_match import (
    MatchScope,
    PendingStateInit,
    take_pending_state_init,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows, kv_storage_of
from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentDeviceSlot
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    _verify_commit_step_indices,
    prepare_mamba_track_for_verify,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_cache_linker_utils import _InMemoryUnifiedCacheLinker

register_cpu_ci(est_time=17, suite="base-a-test-cpu")

PROMPT = list(range(1, 17))


def _build(
    level,
    components=(ComponentType.FULL, ComponentType.MAMBA),
    page_size=4,
    enable_mamba_extra_buffer=True,
    **kwargs,
):
    cfg = CacheConfig(
        page_size=page_size,
        components=components,
        enable_mamba_extra_buffer=enable_mamba_extra_buffer,
        kv_size=64,
        max_context_len=64,
        mamba_cache_size=8,
        hybrid_cache_checkpoints_level=level,
        **kwargs,
    )
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device",
        return_value="cpu",
    ):
        return build_fixture(cfg, mamba_cache_chunk_size=4)


def _running_req(cache, allocator, pool, up_to, prompt=PROMPT, *, rid="running"):
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    req.kv.kv_committed_len = len(prompt)
    req.kv.kv_allocated_len = len(prompt)
    req.kv.cache_protected_len = 0
    if cache.enable_mamba_extra_buffer:
        req.kv.mamba_last_track_seqlen = up_to
    pool.write(
        (req.kv.req_pool_idx, slice(0, len(prompt))),
        allocator.alloc(len(prompt)),
    )
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.extend_end = up_to
    return req


def _cached_len(cache, tokens):
    return cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", tokens)))
    ).device_prefix_len


class TestRequestEndCheckpoints(CustomTestCase):
    def test_layer_wise_short_extend_keeps_loaded_state(self):
        """Short single- or multi-chunk extends must preserve a loaded prefix on device."""
        for lazy, landed, chunk_limit in itertools.product(
            (False, True), (False, True), (None, 1)
        ):
            with self.subTest(lazy=lazy, landed=landed, chunk_limit=chunk_limit):
                cache, allocator, pool = _build(
                    2, page_size=1, enable_mamba_extra_buffer_lazy=lazy
                )
                linker = _InMemoryUnifiedCacheLinker()
                linker.load_landed = landed
                cache.init_cache_linker(linker)
                self.addCleanup(cache.linker.close)
                prefix = RadixKey(array("q", PROMPT[:12]))
                hashes = get_storage_hash_str(prefix, page_size=cache.page_size)
                linker.stored_keys[PoolName.KV].update(hashes)
                linker.stored_keys[PoolName.MAMBA].add(hashes[-1])
                req = Req(
                    rid="restore",
                    origin_input_text="",
                    origin_input_ids=array("q", PROMPT[:14]),
                    sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
                )
                with get_context().override_server_args(
                    mamba_radix_cache_strategy=(
                        "extra_buffer_lazy" if lazy else "extra_buffer"
                    ),
                    _mamba_cache_chunk_size=4,
                    mamba_track_interval=32,
                    hybrid_cache_checkpoints_level=2,
                ):
                    req.init_next_round_input(cache)
                    state = pool.mamba_pool.mamba_cache.temporal
                    continued = False
                    while True:
                        adder = PrefillAdder(
                            page_size=cache.page_size,
                            tree_cache=cache,
                            token_to_kv_pool_allocator=allocator,
                            running_batch=None,
                            estimator=DecodeTokenEstimator.fixed(1.0),
                            rem_input_tokens=64,
                            rem_chunk_tokens=chunk_limit,
                        )
                        if continued:
                            adder.add_chunked_req(req, adder.chunk_budget(req))
                        else:
                            adder.add_one_req(
                                req, has_chunked_req=False, truncation_align_size=None
                            )
                            self.assertEqual(req.prefix_len, len(prefix))
                        is_final = req.extend_is_final
                        batch = ScheduleBatch(
                            reqs=[req],
                            tree_cache=cache,
                            req_to_token_pool=pool,
                            token_to_kv_pool_allocator=allocator,
                            device=pool.device,
                            model_config=SimpleNamespace(
                                hf_text_config=SimpleNamespace(mamba_chunk_size=4),
                                vocab_size=128,
                                is_encoder_decoder=False,
                            ),
                        )
                        if not continued:
                            self.assertGreaterEqual(cache.ready_to_load_host_cache(), 0)
                        batch.prepare_for_extend()

                        if not continued:
                            state[:, req.kv.mamba_pool_idx] = len(prefix)
                        if batch.pending_state_init.cow_sources is not None:
                            allocator.state.copy(
                                batch.pending_state_init.cow_sources,
                                batch.pending_state_init.cow_destinations,
                            )
                        state[:, req.kv.mamba_pool_idx] = req.extend_end

                        if not continued:
                            failed = cache.finish_external_linker_loads([req])
                            self.assertEqual(failed, [] if landed else [req])
                            if failed:
                                break
                        if is_final:
                            break
                        checkpoint_kv_cache(req, cache)
                        continued = True

                    self.assertEqual(_cached_len(cache, PROMPT), 0)
                    if landed:
                        self.assertEqual(req.extend_end, 14)
                        req.output_ids.append(99)
                        req.finished_reason = FINISH_LENGTH(length=1)
                    release_kv_cache(req, cache, checkpoint=True)
                    match = cache.match_prefix(MatchPrefixParams(key=prefix))
                    self.assertEqual(
                        match.device_prefix_len, len(prefix) if landed else 0
                    )
                    if landed:
                        slot = cache.tree_core.get_component_device_value(
                            match.best_match_node, ComponentType.MAMBA
                        )
                        self.assertTrue((state[:, slot] == len(prefix)).all())
                    self.assertFalse(linker.offload_calls)
                    cache.sanity_check()

    def test_layer_wise_short_extend_retract_resets_offload_skip(self):
        """Retracting after a short linker extend must not suppress offload on recompute."""
        cache, allocator, pool = _build(2, page_size=1)
        linker = _InMemoryUnifiedCacheLinker()
        cache.init_cache_linker(linker)
        self.addCleanup(cache.linker.close)
        prefix = RadixKey(array("q", PROMPT[:12]))
        hashes = get_storage_hash_str(prefix, page_size=cache.page_size)
        linker.stored_keys[PoolName.KV].update(hashes)
        linker.stored_keys[PoolName.MAMBA].add(hashes[-1])
        req = Req(
            rid="retract-skip",
            origin_input_text="",
            origin_input_ids=array("q", PROMPT[:14]),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=4),
        )
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer",
            _mamba_cache_chunk_size=4,
            mamba_track_interval=32,
            hybrid_cache_checkpoints_level=2,
        ):
            req.init_next_round_input(cache)
            adder = PrefillAdder(
                page_size=cache.page_size,
                tree_cache=cache,
                token_to_kv_pool_allocator=allocator,
                running_batch=None,
                estimator=DecodeTokenEstimator.fixed(1.0),
                rem_input_tokens=64,
                rem_chunk_tokens=None,
            )
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
            self.assertEqual(req.prefix_len, len(prefix))
            batch = ScheduleBatch(
                reqs=[req],
                tree_cache=cache,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                device=pool.device,
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(mamba_chunk_size=4),
                    vocab_size=128,
                    is_encoder_decoder=False,
                ),
            )
            self.assertGreaterEqual(cache.ready_to_load_host_cache(), 0)
            batch.prepare_for_extend()
            self.assertEqual(req.kv.linker_loaded_prefix_len, len(prefix))
            self.assertEqual(cache.finish_external_linker_loads([req]), [])

            # Retract before finish, then drop the prefix from the external store.
            release_kv_cache(req, cache, checkpoint=False)
            req.reset_for_retract()
            self.assertEqual(req.kv.linker_loaded_prefix_len, 0)
            self.assertEqual(req.kv.mamba_linker_prefix_len, 0)
            self.assertEqual(_cached_len(cache, PROMPT), 0)
            linker.stored_keys.clear()

            # Recompute from scratch; the rebuilt prefix must offload in full.
            req.init_next_round_input(cache)
            adder = PrefillAdder(
                page_size=cache.page_size,
                tree_cache=cache,
                token_to_kv_pool_allocator=allocator,
                running_batch=None,
                estimator=DecodeTokenEstimator.fixed(1.0),
                rem_input_tokens=64,
                rem_chunk_tokens=None,
            )
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
            self.assertEqual(req.prefix_len, 0)
            batch = ScheduleBatch(
                reqs=[req],
                tree_cache=cache,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                device=pool.device,
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(mamba_chunk_size=4),
                    vocab_size=128,
                    is_encoder_decoder=False,
                ),
            )
            batch.prepare_for_extend()
            self.assertEqual(req.kv.mamba_last_track_seqlen, len(prefix))
            req.output_ids.append(99)
            req.finished_reason = FINISH_LENGTH(length=1)
            release_kv_cache(req, cache, checkpoint=True)

            self.assertEqual(len(linker.offload_calls), 1)
            by_pool = {t.name: t for t in linker.offload_calls[0]}
            self.assertEqual(len(by_pool[PoolName.KV].keys), len(prefix))
            self.assertIn(PoolName.MAMBA, by_pool)
            cache.sanity_check()

    def test_discard_prefill_match_clears_mamba_linker_prefix_len(self):
        cache, _, _ = _build(2, page_size=1)
        req = Req(
            rid="discard-linker",
            origin_input_text="",
            origin_input_ids=array("q", PROMPT[:14]),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.kv.mamba_linker_prefix_len = 12
        scope = MatchScope(previous_kv=req.kv, had_state_slot=False)
        cache.discard_prefill_match(req, scope)
        self.assertEqual(req.kv.mamba_linker_prefix_len, 0)

    def test_branch_prefill_keeps_tail_after_short_decode(self):
        """A branch must not consume the only snapshot of a short response's
        prompt, leaving the next turn to recompute beyond the branch."""
        shapes = [
            (prompt_len, chunk_limit, None)
            for prompt_len, chunk_limit in itertools.product((15, 16), (None, 64, 12))
        ] + [(16, 64, 16)]
        for level, lazy, (prompt_len, chunk_limit, alignment) in itertools.product(
            (2, 3), (False, True), shapes
        ):
            with self.subTest(
                level=level,
                lazy=lazy,
                prompt_len=prompt_len,
                chunk_limit=chunk_limit,
                alignment=alignment,
            ):
                cache, allocator, pool = _build(
                    level, enable_mamba_extra_buffer_lazy=lazy
                )
                req = _running_req(cache, allocator, pool, up_to=0)
                req.origin_input_ids = array("q", PROMPT[:prompt_len])
                req.refresh_fill_ids()
                req.mamba_branching_seqlen = 8
                req.kv.mamba_last_track_seqlen = None
                with get_context().override_server_args(
                    mamba_radix_cache_strategy=(
                        "extra_buffer_lazy" if lazy else "extra_buffer"
                    ),
                    _mamba_cache_chunk_size=4,
                    mamba_track_interval=32,
                    hybrid_cache_checkpoints_level=level,
                ):
                    continued = False
                    for _ in range(4):
                        adder = PrefillAdder(
                            page_size=4,
                            tree_cache=cache,
                            token_to_kv_pool_allocator=allocator,
                            running_batch=None,
                            estimator=DecodeTokenEstimator.fixed(1.0),
                            rem_input_tokens=64,
                            rem_chunk_tokens=chunk_limit,
                        )
                        if continued:
                            adder.add_chunked_req(req, adder.chunk_budget(req))
                        else:
                            adder.add_one_req(
                                req,
                                has_chunked_req=False,
                                truncation_align_size=alignment,
                            )
                        self.assertIn(req, adder.can_run_list)
                        prepare_checkpoint(
                            req,
                            tree_page=cache.page_size,
                            snapshots=SnapshotGrid(4),
                            pool=pool,
                            allocator=allocator,
                        )
                        req.kv.kv_committed_len = req.extend_end
                        cache.checkpoint(req, up_to=req.extend_end)
                        req.prefix_len = req.extend_end
                        if req.extend_end == prompt_len:
                            break
                        continued = True
                    self.assertEqual(req.extend_end, prompt_len)
                    # Finish before another decode tracking boundary is reached.
                    req.output_ids.append(99)
                    req.refresh_fill_ids()
                    req.finished_reason = FINISH_LENGTH(length=1)
                    cache.checkpoint(req, up_to=prompt_len)
                    self.assertEqual(
                        _cached_len(cache, PROMPT[:prompt_len]), prompt_len // 4 * 4
                    )
                    self.assertEqual(
                        _cached_len(cache, PROMPT[:8] + [999]),
                        8 if alignment is None else 0,
                    )
                    cache.unlock(req.lock)
                    cache.sanity_check()

    def test_level3_publishes_running_checkpoint(self):
        cache, allocator, pool = _build(3)
        req = _running_req(cache, allocator, pool, up_to=8)
        cache.checkpoint(req, up_to=8)
        self.assertEqual(_cached_len(cache, PROMPT), 8)
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_level2_defers_running_checkpoint_until_finish(self):
        cache, allocator, pool = _build(2)
        req = _running_req(cache, allocator, pool, up_to=8)
        free_slots = pool.mamba_allocator.available_size()
        cache.checkpoint(req, up_to=8)
        self.assertEqual(_cached_len(cache, PROMPT), 0)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 8)
        self.assertEqual(pool.mamba_allocator.available_size(), free_slots)
        self.assertIsNone(req.lock)
        cache.sanity_check()

        req.finished_reason = FINISH_LENGTH(length=0)
        cache.checkpoint(req, up_to=len(PROMPT))
        self.assertEqual(_cached_len(cache, PROMPT), 8)
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_level2_publishes_branching_point(self):
        """Both strategies publish at the state boundary, not a later token depth."""
        for extra_buffer in (False, True):
            for branching_seqlen in (8, 12):
                with self.subTest(
                    extra_buffer=extra_buffer, branching_seqlen=branching_seqlen
                ):
                    cache, allocator, pool = _build(
                        2, page_size=1, enable_mamba_extra_buffer=extra_buffer
                    )
                    req = _running_req(cache, allocator, pool, up_to=8)
                    req.mamba_branching_seqlen = branching_seqlen
                    if not extra_buffer:
                        self.assertIsNone(req.kv.mamba_last_track_seqlen)
                    cache.checkpoint(req, up_to=12 if extra_buffer else 8)
                    self.assertEqual(
                        _cached_len(cache, PROMPT),
                        8 if branching_seqlen == 8 else 0,
                    )
                    cache.unlock(req.lock)
                    cache.sanity_check()

    def test_level2_publishes_complete_prompt_on_prefill_worker(self):
        cache, allocator, pool = _build(2)
        with get_disagg().override(disaggregation_mode="prefill"):
            partial = _running_req(cache, allocator, pool, up_to=8)
            cache.checkpoint(partial, up_to=8)
            self.assertEqual(_cached_len(cache, PROMPT), 0)

            req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
            cache.checkpoint(req, up_to=len(PROMPT))
        self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_deferred_frees_hold_a_trimmed_state_not_a_duplicate_checkpoint(self):
        """A prefill checkpoint whose frees are deferred (its last chunk may still
        be on the wire) frees a duplicate checkpoint slot at once, and holds the
        older state its path cap trims until the deferred frees apply."""
        for extra_buffer in (False, True):
            for later_turn in (False, True):
                with self.subTest(extra_buffer=extra_buffer, later_turn=later_turn):
                    cache, allocator, pool = _build(
                        2,
                        page_size=1,
                        enable_mamba_extra_buffer=extra_buffer,
                        hybrid_cache_checkpoint_policy="decode",
                    )
                    prompt = PROMPT + list(range(17, 33)) if later_turn else PROMPT
                    held = []
                    with get_disagg().override(disaggregation_mode="prefill"):
                        first = _running_req(cache, allocator, pool, len(PROMPT))
                        cache.checkpoint(first, up_to=len(PROMPT))
                        cache.unlock(first.lock)
                        req = _running_req(cache, allocator, pool, len(prompt), prompt)
                        free_slots = pool.mamba_allocator.available_size()
                        with cache.defer_device_frees(held):
                            cache.checkpoint(req, up_to=len(prompt))
                    self.assertEqual(_cached_len(cache, prompt), len(prompt))
                    held_states = [
                        action
                        for action in held
                        if isinstance(action, FreeComponentDeviceSlot)
                    ]
                    # The later turn's state took a slot; the trimmed one is not back.
                    self.assertEqual(len(held_states), int(later_turn))
                    self.assertEqual(
                        pool.mamba_allocator.available_size(),
                        free_slots - int(later_turn),
                    )
                    cache.apply_deferred_frees(held)
                    self.assertEqual(pool.mamba_allocator.available_size(), free_slots)
                    cache.unlock(req.lock)
                    cache.sanity_check()

    def test_level2_checkpoints_a_streaming_turn_that_shares_its_history(self):
        """A streaming turn's finish inserts nothing, so a deferred checkpoint
        would never reach the tree."""
        cache, allocator, pool = _build(2)
        req = _running_req(cache, allocator, pool, up_to=8)
        req.shares_history = True
        cache.checkpoint(req, up_to=8)
        self.assertEqual(_cached_len(cache, PROMPT), 8)
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_level2_keeps_every_chunk_with_sliding_window(self):
        cache, allocator, pool = _build(
            2,
            components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
            page_size=1,
            sliding_window_size=4,
        )
        req = _running_req(cache, allocator, pool, up_to=8)
        cache.checkpoint(req, up_to=8)
        self.assertEqual(_cached_len(cache, PROMPT), 8)
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_level2_preserves_unaligned_branching_checkpoint_on_finish(self):
        cache, allocator, pool = _build(2, page_size=1, enable_mamba_extra_buffer=True)
        shared = [1, 2, 3, 4, 5, 6]  # 6 % 4 == 2 -> branching depth 4
        t0 = shared + [101, 102, 103, 104, 105, 106]
        t1 = shared + [201, 202, 203, 204, 205, 206]
        t1_ext = t1 + [207, 208, 209, 210]
        t2 = shared + [301, 302, 303, 304, 305, 306]

        req0 = _running_req(cache, allocator, pool, up_to=12, prompt=t0, rid="r0")
        req0.finished_reason = FINISH_LENGTH(length=0)
        cache.checkpoint(req0, up_to=12)
        cache.unlock(req0.lock)

        m1 = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", t1))))
        self.assertEqual(m1.mamba_branching_seqlen, 4)

        req1 = _running_req(cache, allocator, pool, up_to=4, prompt=t1, rid="r1")
        req1.mamba_branching_seqlen = m1.mamba_branching_seqlen
        cache.checkpoint(req1, up_to=12)

        req1.kv.mamba_last_track_seqlen = 12
        req1.finished_reason = FINISH_LENGTH(length=0)
        cache.checkpoint(req1, up_to=12)
        cache.unlock(req1.lock)

        # Follow up on t1 after req1 unlocks so eviction runs with the depth-4
        # branching checkpoint unlocked.
        req1_followup = _running_req(
            cache, allocator, pool, up_to=16, prompt=t1_ext, rid="r1_followup"
        )
        req1_followup.finished_reason = FINISH_LENGTH(length=0)
        cache.checkpoint(req1_followup, up_to=16)
        cache.unlock(req1_followup.lock)

        self.assertEqual(_cached_len(cache, t2), 4)
        cache.sanity_check()


# The decode checkpoint grid is lcm(chunk, page, interval) = the interval. It is
# twice the default draft width, just small enough to allow overlap.
SPEC_PAGE = 4
SPEC_GRID = 8
SPEC_DRAFT = 4
# (level, strategy, overlap): lazy tracking runs with the overlap scheduler only.
SPEC_CONFIGS = tuple(
    (level, strategy, overlap)
    for level in (2, 3)
    for strategy, overlap in (
        ("extra_buffer", True),
        ("extra_buffer", False),
        ("extra_buffer_lazy", True),
    )
)


class _SpecRequest:
    """One request driven through the real tracking code: the prompt's checkpoint,
    spec verifies, and a stop inside the last accepted run. ``written`` models the
    device: how many tokens the state in each tracking slot has consumed."""

    def __init__(self, level, strategy, overlap, prompt_len, policy="both"):
        self.lazy = strategy == "extra_buffer_lazy"
        self.overlap = overlap
        cfg = CacheConfig(
            page_size=SPEC_PAGE,
            components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=True,
            enable_mamba_extra_buffer_lazy=self.lazy,
            enable_overlap_schedule=overlap,
            kv_size=256,
            max_context_len=128,
            mamba_cache_size=8,
            hybrid_cache_checkpoints_level=level,
            hybrid_cache_checkpoint_policy=policy,
        )
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            self.cache, self.allocator, self.pool = build_fixture(
                cfg, mamba_cache_chunk_size=SPEC_PAGE
            )
        self.storage = kv_storage_of(self.pool, self.allocator)
        self.written = {}
        self.next_token = 1000
        self.prompt = list(range(1, prompt_len + 1))
        sampling_params = SamplingParams(temperature=0, max_new_tokens=1000)
        sampling_params.normalize(None)
        req = Req(
            rid="spec",
            origin_input_text="",
            origin_input_ids=array("q", self.prompt),
            sampling_params=sampling_params,
        )
        acquire_rows(self.pool, self.pool.state, [req])
        req.output_ids = array("q")
        self._take_kv(req, 0, prompt_len)
        req.kv.cache_protected_len = 0
        req.last_node = self.cache.root_node_handle()
        req.lock = None
        req.extend_end = prompt_len
        self.req = req
        self.processor = SchedulerBatchResultProcessor(
            is_generation=True,
            model_config=SimpleNamespace(
                think_end_ids=None, self_opened_think_start_ids=None
            ),
            token_to_kv_pool_allocator=MagicMock(),
            tree_cache=self.cache,
            hisparse_coordinator=None,
            beam_coordinator=MagicMock(),
            request_retirer=release_only_retirer(tree_cache=self.cache),
            req_to_token_pool=None,
            kv_weight_version_tracker=None,
            decode_offload_manager=None,
            metrics_collector=None,
            metrics_reporter=MagicMock(),
            tp_worker=SimpleNamespace(),
            spec_worker=None,
            logprob_result_processor=None,
            output_streamer=MagicMock(),
            abort_request=lambda *args, **kwargs: None,
            still_in_batch=lambda req: True,
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        )

    def _take_kv(self, req, start, num_tokens):
        self.pool.write(
            (req.kv.req_pool_idx, slice(start, start + num_tokens)),
            self.allocator.alloc(num_tokens),
        )
        req.kv.kv_committed_len = start + num_tokens
        req.kv.kv_allocated_len = start + num_tokens

    def _slot(self, position):
        return int(self.req.kv.mamba_ping_pong_track_buffer[position])

    def prefill(self):
        req = self.req
        take_pending_state_init([req], previous=PendingStateInit())
        boundary = len(self.prompt) // SPEC_GRID * SPEC_GRID
        position = req.kv.mamba_next_track_idx
        self.storage.advance(
            req,
            tracking=TrackingAdvance(
                boundary=boundary,
                last_position=position,
                next_position=position
                if self.lazy
                else self.pool.get_mamba_ping_pong_other_idx(position),
            ),
        )
        self.written[self._slot(position)] = boundary
        # The token the prefill samples has no KV yet.
        req.output_ids.append(999)
        req.refresh_fill_ids()
        self.cache.checkpoint(req, up_to=len(self.prompt))

    def launch(self, device_seq_len, accept_len):
        """Launch a verify: pick the slot its boundary crossing writes."""
        batch = ScheduleBatch(reqs=[self.req])
        batch.req_to_token_pool = self.pool
        batch.token_to_kv_pool_allocator = self.allocator
        batch.tree_cache = self.cache
        batch.req_pool_indices = torch.tensor([self.req.kv.req_pool_idx])
        batch.seq_lens = torch.tensor([device_seq_len])
        batch.spec_algorithm = SpeculativeAlgorithm.DFLASH
        with patch(
            "sglang.srt.speculative.spec_utils.spec_prepare_for_decode",
            lambda batch: None,
        ):
            batch.prepare_for_decode()
        with Scheduler._forward_isolation(self.scheduler, batch, overlap=self.overlap):
            prepare_mamba_track_for_verify(batch)
            self.commit(batch, accept_len)
        return batch

    def commit(self, batch, accept_len):
        """The verify's state commit, with the index math the forward uses."""
        accept_index = torch.full((1, SPEC_DRAFT), -1)
        accept_index[0, :accept_len] = torch.arange(accept_len)
        _, steps = _verify_commit_step_indices(
            batch=batch,
            accept_index=accept_index,
            accept_lens=torch.tensor([accept_len]),
            draft_token_num=SPEC_DRAFT,
        )
        if steps is None:
            return
        slot = int(batch.mamba_track_indices[0])
        # Slot 0 is the reserved sink a no-slot plan writes.
        if int(steps[0]) >= 0 and slot > 0:
            self.written[slot] = int(batch.seq_lens[0]) + int(steps[0]) + 1

    def process(self, batch, accept_len, stop_at=None):
        """The result path: commit the whole accepted run, finish on a stop at
        ``stop_at`` inside it, and let the result handler track the boundary and
        release a finished request into the tree."""
        req = self.req
        tokens = list(range(self.next_token, self.next_token + accept_len))
        self.next_token += accept_len
        self._take_kv(req, req.kv.kv_committed_len, accept_len)
        req.output_ids.extend(tokens)
        if stop_at is not None:
            req.finished_reason = FINISH_MATCHED_TOKEN(matched=tokens[stop_at])
            req.finished_len = len(req.output_ids) - accept_len + stop_at + 1
        result = GenerationBatchResult(
            next_token_ids=torch.tensor(tokens),
            accept_lens=torch.tensor([accept_len]),
            speculative_num_draft_tokens=SPEC_DRAFT,
        )
        result.num_correct_drafts_per_req_cpu = [accept_len - 1]
        result.num_non_draft_tokens_per_req = 1
        self.processor._handle_finish_state_updated_req(
            req, batch, result, 0, None, accept_len
        )

    def run(self, accept_lens, stop_at):
        self.prefill()
        device_seq_len = len(self.prompt)
        self.scheduler = SimpleNamespace(
            record_batch_in_overlap=lambda batch: None,
            require_mlp_sync=False,
            is_mixed_chunk=False,
        )
        batch = self.launch(device_seq_len, accept_lens[0])
        for step, accept_len in enumerate(accept_lens):
            device_seq_len += accept_len
            last = step == len(accept_lens) - 1
            next_len = SPEC_DRAFT if last else accept_lens[step + 1]
            in_flight = None
            if self.overlap and not Scheduler.should_process_last_batch_early(
                self.scheduler, batch
            ):
                in_flight = self.launch(device_seq_len, next_len)
            self.process(batch.copy(), accept_len, stop_at if last else None)
            if last:
                return
            batch = in_flight or self.launch(device_seq_len, next_len)

    def tree_states(self):
        """(key length, tokens the slot's state consumed) for each state on the
        request's path, deepest first."""
        tokens = self.prompt + list(self.req.output_ids)
        states = []
        end = len(tokens)
        while end > 0:
            match = self.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", tokens[:end])))
            )
            if match.device_prefix_len == 0:
                break
            slot = self.cache.tree_core.get_component_device_value(
                match.best_match_node, ComponentType.MAMBA
            )
            states.append(
                (match.device_prefix_len, self.written.get(int(slot.reshape(-1)[0])))
            )
            end = match.device_prefix_len - 1
        return states


def _spec_request_states(
    level,
    strategy,
    overlap,
    prompt_len,
    accept_lens,
    stop_at,
    *,
    strip_thinking=False,
    policy="both",
):
    case = _SpecRequest(level, strategy, overlap, prompt_len, policy=policy)
    if strip_thinking:
        case.req.reasoning_tokens = 1
    with get_context().override_server_args(
        mamba_radix_cache_strategy=strategy,
        mamba_track_interval=SPEC_GRID,
        _mamba_cache_chunk_size=SPEC_PAGE,
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=SPEC_DRAFT,
        disable_overlap_schedule=not overlap,
        hybrid_cache_checkpoints_level=level,
        strip_thinking_cache=strip_thinking,
        hybrid_cache_checkpoint_policy=policy,
    ):
        case.run(accept_lens, stop_at)
    return case.tree_states()


class TestSpecDecodeRequestEndState(CustomTestCase):
    """Level 2 keeps the prompt's checkpoint in the request through every verify
    until it finishes, and a stop inside a verify's accepted run finishes it
    mid-run. A state the tree keeps under one length but written at another
    resumes the next turn from the wrong state, with no error."""

    def _process_early(
        self, algorithm, width, *, mode=ForwardMode.IDLE, sync=False, tracks=True
    ):
        sched = SimpleNamespace(require_mlp_sync=sync, is_mixed_chunk=False)
        batch = ScheduleBatch(
            reqs=[],
            tree_cache=SimpleNamespace(page_size=64),
            token_to_kv_pool_allocator=SimpleNamespace(
                state=SimpleNamespace(tracks_decode_state=tracks)
            ),
            spec_algorithm=algorithm,
            forward_mode=mode,
        )
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                mamba_track_interval=64,
                _mamba_cache_chunk_size=64,
                speculative_algorithm=algorithm.name,
                speculative_num_draft_tokens=width,
            ),
            patch(
                "sglang.srt.managers.scheduler.envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get",
                return_value=False,
            ),
        ):
            return Scheduler.should_process_last_batch_early(sched, batch)

    def test_overlap_bound_includes_the_root_and_idle_ranks(self):
        # A pair of windows spanning exactly one grid can cross only once.
        for algorithm, width, early in (
            (SpeculativeAlgorithm.DFLASH, 32, False),
            (SpeculativeAlgorithm.DFLASH, 33, True),
            (SpeculativeAlgorithm.UNO, 31, False),
            (SpeculativeAlgorithm.UNO, 32, True),
        ):
            with self.subTest(algorithm=algorithm, width=width):
                self.assertEqual(self._process_early(algorithm, width), early)

    def test_wide_verify_sync_depends_on_the_pool_even_after_prefill(self):
        modes = (ForwardMode.IDLE, ForwardMode.EXTEND, ForwardMode.DECODE)
        for mode, sync, tracks in itertools.product(
            modes, (False, True), (False, True)
        ):
            with self.subTest(mode=mode, tracks=tracks, sync=sync):
                early = self._process_early(
                    SpeculativeAlgorithm.DFLASH, 33, mode=mode, sync=sync, tracks=tracks
                )
                self.assertEqual(early, tracks)

    def test_overlap_uses_the_largest_possible_verify(self):
        for bound, early in ((32, False), (33, True), (None, True)):
            with (
                self.subTest(bound=bound),
                patch(
                    "sglang.srt.speculative.verify_progress.max_speculative_num_draft_tokens",
                    return_value=bound,
                ),
            ):
                self.assertEqual(
                    self._process_early(SpeculativeAlgorithm.EAGLE, 4), early
                )

    def test_consecutive_verify_crossings_preserve_the_stop_checkpoint(self):
        """A later verify must not overwrite a pending write or move its key."""
        for strategy in ("extra_buffer", "extra_buffer_lazy"):
            with self.subTest(strategy=strategy), patch(__name__ + ".SPEC_DRAFT", 5):
                # 15 -> 20 -> 24 can cross two grids on successive verifies.
                for runs, expected in (((5,), 16), ((5, 4), 24)):
                    states = _spec_request_states(
                        2, strategy, True, 15, runs, runs[-1] - 1, policy="decode"
                    )
                    if strategy == "extra_buffer_lazy":
                        # Lazy finish donates the previous, unmodified keep slot.
                        expected -= SPEC_GRID
                    self.assertEqual(states, [(expected, expected)])

    def test_in_flight_verify_preserves_the_prompt_checkpoint(self):
        # 11 -> 15 -> 19 publishes 16 after the prompt checkpoint at 8.
        # While processing the stop at 20, the next verify can already write 24.
        states = _spec_request_states(
            2,
            "extra_buffer",
            True,
            11,
            (4, 4, 1),
            0,
            strip_thinking=True,
            policy="decode",
        )
        self.assertEqual(states, [(8, 8)])

    def test_streaming_turn_resumes_past_the_prompt_cap(self):
        """Preserving the prompt checkpoint at 8 used to strand the session at 16."""
        case = _SpecRequest(2, "extra_buffer", True, 11)
        session = Session(128, streaming=True)
        case.req.session = session
        case.req.reasoning_tokens = 1
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=SPEC_GRID,
            _mamba_cache_chunk_size=SPEC_PAGE,
            speculative_algorithm="DFLASH",
            speculative_num_draft_tokens=SPEC_DRAFT,
            disable_overlap_schedule=False,
            hybrid_cache_checkpoints_level=2,
            strip_thinking_cache=True,
        ):
            case.cache.maybe_hand_to_session(case.req)
            case.run((4, 4, 4, 4), stop_at=2)
            # The turn ends at 27. The next turn copies the state at 24.
            tokens = case.req.origin_input_ids + case.req.output_ids
            turn = Req("next", None, tokens, SamplingParams(), session=session)
            match = case.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(tokens), req=turn, cow_mamba=True)
            )
            self.assertEqual(match.device_prefix_len, 24)
            self.assertEqual(case.written[turn.kv.mamba_cow_src_index.item()], 24)

    def test_every_kept_state_holds_its_key(self):
        for level, strategy, overlap in SPEC_CONFIGS:
            with self.subTest(level=level, strategy=strategy, overlap=overlap):
                for prompt_len, accept_lens in itertools.product(
                    (5, 8, 11), itertools.product((1, 3, 4), repeat=3)
                ):
                    for stop_at in range(accept_lens[-1]):
                        states = _spec_request_states(
                            level, strategy, overlap, prompt_len, accept_lens, stop_at
                        )
                        wrong = [(key, got) for key, got in states if key != got]
                        self.assertFalse(
                            wrong, f"{prompt_len=} {accept_lens=} {stop_at=}: {wrong}"
                        )

    def test_level2_short_answer_keeps_the_prompt_state(self):
        # Prompt end 8 is tracked; three verifies reach 14, short of 16.
        for strategy, overlap in (("extra_buffer", True), ("extra_buffer_lazy", True)):
            with self.subTest(strategy=strategy):
                states = _spec_request_states(2, strategy, overlap, 11, (1, 1, 1), 0)
                self.assertEqual(states, [(8, 8)])

    def test_level2_finish_keeps_selected_states(self):
        for policy, expected in (
            ("both", [(16, 16), (8, 8)]),
            ("prefill", [(8, 8)]),
            ("decode", [(16, 16)]),
        ):
            for strategy in ("extra_buffer", "extra_buffer_lazy"):
                with self.subTest(strategy=strategy, policy=policy):
                    states = _spec_request_states(
                        2, strategy, True, 11, (4, 4, 1), 0, policy=policy
                    )
                    self.assertEqual(states, expected)

    def test_level3_finish_adds_the_latest_decode_state(self):
        # The prefill donated the prompt's state at 8; the finish adds the state the
        # second verify tracked at 16 and keeps both on the path.
        for strategy, overlap in (
            ("extra_buffer", True),
            ("extra_buffer", False),
            ("extra_buffer_lazy", True),
        ):
            with self.subTest(strategy=strategy, overlap=overlap):
                states = _spec_request_states(3, strategy, overlap, 11, (4, 4, 1), 0)
                self.assertEqual(states, [(16, 16), (8, 8)])

    def test_level2_stop_before_the_crossing_falls_back_to_the_prompt_state(self):
        # The second verify runs 13 -> 17 past 16, but the stop at its first token
        # leaves a 15-token key: the finish keeps the prompt's state at 8.
        states = _spec_request_states(
            2, "extra_buffer", True, 11, (2, 4), 0, policy="decode"
        )
        self.assertEqual(states, [(8, 8)])


class TestTargetedPrefixCheckpoints(CustomTestCase):
    def _run_prefill_and_finish(
        self,
        cache,
        allocator,
        pool,
        tokens,
        *,
        rid,
        level,
        lazy,
        chunk_limit,
        prefix_checkpoint_len,
    ):
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        req = _running_req(cache, allocator, pool, up_to=0, prompt=tokens, rid=rid)
        req.prefix_checkpoint_len = prefix_checkpoint_len
        req.kv.mamba_last_track_seqlen = None
        req.prefix_len = match.device_prefix_len
        req.kv.cache_protected_len = match.device_prefix_len
        req.last_node = match.last_device_node
        req.lock = cache.lock(match.last_device_node)
        req.mamba_branching_seqlen = match.mamba_branching_seqlen

        with get_context().override_server_args(
            mamba_radix_cache_strategy=(
                "extra_buffer_lazy" if lazy else "extra_buffer"
            ),
            _mamba_cache_chunk_size=4,
            mamba_track_interval=32,
            hybrid_cache_checkpoints_level=level,
        ):
            continued = False
            for _ in range(8):
                adder = PrefillAdder(
                    page_size=cache.page_size,
                    tree_cache=cache,
                    token_to_kv_pool_allocator=allocator,
                    running_batch=None,
                    estimator=DecodeTokenEstimator.fixed(1.0),
                    rem_input_tokens=64,
                    rem_chunk_tokens=chunk_limit,
                )
                if continued:
                    adder.add_chunked_req(req, adder.chunk_budget(req))
                else:
                    adder.add_one_req(
                        req, has_chunked_req=False, truncation_align_size=None
                    )
                self.assertIn(req, adder.can_run_list)
                prepare_checkpoint(
                    req,
                    tree_page=cache.page_size,
                    snapshots=SnapshotGrid(4),
                    pool=pool,
                    allocator=allocator,
                    allow_tail_skip=not cache.is_swa_enabled,
                )
                req.kv.kv_committed_len = req.extend_end
                cache.checkpoint(req, up_to=req.extend_end)
                req.prefix_len = req.extend_end
                if req.extend_end == len(tokens):
                    break
                continued = True
            self.assertEqual(req.extend_end, len(tokens))
            req.output_ids.append(999)
            req.refresh_fill_ids()
            req.finished_reason = FINISH_LENGTH(length=1)
            cache.checkpoint(req, up_to=len(tokens))
            cache.unlock(req.lock)
        return req

    def test_level2_targeted_checkpoint_publishes_and_reuses_on_changed_tail(self):
        shared = list(range(1, 9))
        prompt_a = shared + list(range(101, 109))
        prompt_b = shared + list(range(201, 209))
        prompt_c = shared + list(range(301, 309))

        for lazy, chunk_limit in itertools.product((False, True), (64, 12, 8)):
            with self.subTest(lazy=lazy, chunk_limit=chunk_limit):
                cache, allocator, pool = _build(2, enable_mamba_extra_buffer_lazy=lazy)
                req_a = self._run_prefill_and_finish(
                    cache,
                    allocator,
                    pool,
                    prompt_a,
                    rid="req_a",
                    level=2,
                    lazy=lazy,
                    chunk_limit=chunk_limit,
                    prefix_checkpoint_len=10,  # floors to grid 8
                )
                self.assertTrue(req_a.prefix_checkpoint_published)
                # Targeted prefix at 8 is published immediately; volatile tail at 16 is skipped.
                self.assertEqual(_cached_len(cache, prompt_a), 8)
                self.assertEqual(_cached_len(cache, prompt_b), 8)

                # Follow-up request with changed tail hits depth 8 on entry and skips its own tail.
                self._run_prefill_and_finish(
                    cache,
                    allocator,
                    pool,
                    prompt_b,
                    rid="req_b",
                    level=2,
                    lazy=lazy,
                    chunk_limit=chunk_limit,
                    prefix_checkpoint_len=10,
                )
                self.assertEqual(_cached_len(cache, prompt_b), 8)
                self.assertEqual(_cached_len(cache, prompt_c), 8)
                cache.sanity_check()

    def test_level3_and_swa_preserve_tail_with_targeted_hint(self):
        shared = list(range(1, 9))
        prompt_a = shared + list(range(101, 109))
        prompt_b = shared + list(range(201, 209))

        # Level 3 keeps both the targeted prefix at 8 and the prompt tail at 16.
        for lazy in (False, True):
            with self.subTest(mode="level3", lazy=lazy):
                cache, allocator, pool = _build(3, enable_mamba_extra_buffer_lazy=lazy)
                self._run_prefill_and_finish(
                    cache,
                    allocator,
                    pool,
                    prompt_a,
                    rid="req_l3",
                    level=3,
                    lazy=lazy,
                    chunk_limit=12,
                    prefix_checkpoint_len=8,
                )
                self.assertEqual(_cached_len(cache, prompt_a), 16)
                self.assertEqual(_cached_len(cache, prompt_b), 8)
                cache.sanity_check()

        # Under SWA, allow_tail_skip is False so the tail is preserved even at level 2.
        cache, allocator, pool = _build(
            2,
            components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
            page_size=1,
            sliding_window_size=4,
        )
        self._run_prefill_and_finish(
            cache,
            allocator,
            pool,
            prompt_a,
            rid="req_swa",
            level=2,
            lazy=False,
            chunk_limit=12,
            prefix_checkpoint_len=8,
        )
        self.assertEqual(_cached_len(cache, prompt_a), 16)
        cache.sanity_check()

    def test_level2_targeted_checkpoint_skips_decode_tail_tracking(self):
        for level, expected_states in ((2, [(8, 8)]), (3, [(16, 16), (8, 8)])):
            for strategy in ("extra_buffer", "extra_buffer_lazy"):
                with self.subTest(level=level, strategy=strategy):
                    case = _SpecRequest(level, strategy, True, 11)
                    case.req.prefix_checkpoint_len = 8
                    with get_context().override_server_args(
                        mamba_radix_cache_strategy=strategy,
                        mamba_track_interval=SPEC_GRID,
                        _mamba_cache_chunk_size=SPEC_PAGE,
                        speculative_algorithm="DFLASH",
                        speculative_num_draft_tokens=SPEC_DRAFT,
                        disable_overlap_schedule=False,
                        hybrid_cache_checkpoints_level=level,
                    ):
                        case.run((4, 4, 1), 0)
                    self.assertEqual(case.tree_states(), expected_states)
                    case.cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
