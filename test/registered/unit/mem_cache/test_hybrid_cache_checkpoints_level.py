"""CPU tests for hybrid cache checkpoint levels and retention policies."""

import itertools
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH, FINISH_MATCHED_TOKEN
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    get_batch_result_processor_class,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows, kv_storage_of
from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentDeviceSlot
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_context, get_disagg, get_exec, get_serving
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_utils import (
    _verify_commit_step_indices,
    prepare_mamba_track_for_verify,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=17, suite="base-a-test-cpu")

PROMPT = list(range(1, 17))


def _build(
    level,
    components=(ComponentType.FULL, ComponentType.MAMBA),
    page_size=4,
    enable_mamba_extra_buffer=True,
    tree_core_backend=None,
    enable_session_radix_cache=False,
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
        return build_fixture(
            cfg,
            mamba_cache_chunk_size=4,
            tree_core_backend=tree_core_backend,
            enable_session_radix_cache=enable_session_radix_cache,
        )


def _running_req(cache, allocator, pool, up_to, prompt=PROMPT, rid="running"):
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
                batch = ScheduleBatch(reqs=[req])
                batch.tree_cache = cache
                batch.req_to_token_pool = pool
                batch.token_to_kv_pool_allocator = allocator
                batch.model_config = SimpleNamespace(
                    hf_text_config=SimpleNamespace(mamba_chunk_size=4)
                )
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
                            new_token_ratio=1.0,
                            rem_input_tokens=64,
                            rem_chunk_tokens=chunk_limit,
                        )
                        if continued:
                            adder.add_chunked_req(req)
                        else:
                            adder.add_one_req(
                                req,
                                has_chunked_req=False,
                                truncation_align_size=alignment,
                            )
                        self.assertIn(req, adder.can_run_list)
                        batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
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

    def test_level2_publishes_complete_prompt_by_policy(self):
        for policy in ("both", "prefill", "decode"):
            with self.subTest(policy=policy):
                cache, allocator, pool = _build(
                    2, hybrid_cache_checkpoint_policy=policy
                )
                partial = _running_req(cache, allocator, pool, up_to=8)
                cache.checkpoint(partial, up_to=8)
                self.assertEqual(_cached_len(cache, PROMPT), 0)

                req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
                cache.checkpoint(req, up_to=len(PROMPT))
                if policy == "decode":
                    self.assertEqual(_cached_len(cache, PROMPT), 0)
                    self.assertIsNone(req.lock)
                    self.assertEqual(req.kv.mamba_last_track_seqlen, len(PROMPT))
                else:
                    self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))
                    cache.unlock(req.lock)
                cache.sanity_check()

    def test_level2_reuse_after_release(self):
        """Rewrites and continuations can reuse the latest turn without
        accumulating earlier states on an unbranched path."""
        tokens = list(range(1, 21))
        for policy, extra_buffer, quantized in itertools.product(
            ("both", "prefill", "decode"), (False, True), (False, True)
        ):
            with self.subTest(
                policy=policy, extra_buffer=extra_buffer, quantized=quantized
            ):
                cache, allocator, pool = _build(
                    2,
                    page_size=1,
                    enable_mamba_extra_buffer=extra_buffer,
                    enable_int8_mamba_checkpoint=quantized,
                    int8_mamba_ckpt_size=2 if quantized else None,
                    hybrid_cache_checkpoint_policy=policy,
                )
                slots = pool.mamba_allocator.available_size()
                free_kv = allocator.available_size()
                previous = 0
                for start in (8, 16):
                    end = start + 4
                    prompt = tokens[:start]
                    self.assertEqual(_cached_len(cache, prompt), previous)
                    req = _running_req(
                        cache, allocator, pool, up_to=start, prompt=prompt
                    )
                    cache.checkpoint(req, up_to=start)
                    pool.write(
                        (req.kv.req_pool_idx, slice(start, end)), allocator.alloc(4)
                    )
                    req.kv.set_row_len(end)
                    if extra_buffer:
                        req.kv.mamba_last_track_seqlen = end
                    req.output_ids.extend(tokens[start:end])
                    req.finished_reason = FINISH_LENGTH(length=4)
                    release_kv_cache(req, cache, checkpoint=True)

                    rewrite = start if policy != "decode" else 0
                    continuation = end if policy != "prefill" else start
                    self.assertEqual(_cached_len(cache, prompt + [999]), rewrite)
                    self.assertEqual(
                        _cached_len(cache, tokens[:end] + [999]), continuation
                    )
                    retained = 2 if policy == "both" else 1
                    self.assertEqual(cache.mamba_evictable_size(), retained)
                    self.assertEqual(
                        pool.mamba_allocator.available_size(),
                        slots if quantized else slots - retained,
                    )
                    self.assertEqual(allocator.available_size(), free_kv - continuation)
                    cache.sanity_check()
                    previous = continuation

    def test_level2_pd_decode_prebuilt_publishes_no_prompt_end(self):
        """A prebuilt PD decode request receives live state without a snapshot.
        The prefill worker publishes the prompt end."""
        cache, allocator, pool = _build(2)
        with get_disagg().override(disaggregation_mode="decode"):
            req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
            req.kv.mamba_last_track_seqlen = None
            checkpoint_kv_cache(req, cache)
        self.assertEqual(_cached_len(cache, PROMPT), 0)
        self.assertIsNone(req.lock)
        self.assertEqual(req.prefix_len, len(PROMPT))
        cache.sanity_check()

    def test_prompt_only_resume_does_not_publish_a_later_live_state(self):
        """A resumed decode row already includes output that the prompt key omits."""
        cache, allocator, pool = _build(2, page_size=1, enable_mamba_extra_buffer=False)
        req = _running_req(cache, allocator, pool, up_to=24)
        req.output_ids.extend(range(100, 109))
        req.refresh_fill_ids()
        pool.write((req.kv.req_pool_idx, slice(16, 24)), allocator.alloc(8))
        req.kv.set_row_len(24)
        with get_disagg().override(
            disaggregation_mode="decode",
            disaggregation_decode_radix_cache_prompt_only=True,
        ):
            checkpoint_kv_cache(req, cache)
            self.assertEqual(_cached_len(cache, PROMPT), 0)
            req.finished_reason = FINISH_LENGTH(length=9)
            release_kv_cache(req, cache, checkpoint=True)
        self.assertEqual(_cached_len(cache, PROMPT), 0)
        cache.sanity_check()

    def test_stripping_thinking_preserves_the_published_prompt(self):
        """A pending replay step must not shorten the already clipped prompt key."""
        cache, allocator, pool = _build(2, page_size=1, enable_mamba_extra_buffer=False)
        req = _running_req(cache, allocator, pool, up_to=16)
        req.output_ids.append(99)
        checkpoint_kv_cache(req, cache)
        pool.write((req.kv.req_pool_idx, 16), allocator.alloc(1)[0])
        req.kv.set_row_len(17)
        req.output_ids.append(100)
        req.reasoning_tokens = 1
        req.finished_reason = FINISH_LENGTH(length=2)
        slot = req.kv.mamba_pool_idx
        cursor = torch.zeros(pool.state.pool.size + 1, dtype=torch.int32)
        pool.state.pool.replayssm_write_pos = cursor
        cursor[slot] = 1
        with get_serving().override(strip_thinking_cache=True):
            release_kv_cache(req, cache, checkpoint=True)
        self.assertEqual(cursor[slot].item(), 0)
        self.assertEqual(_cached_len(cache, PROMPT + [99]), 16)
        cache.sanity_check()

    def test_prefill_only_session_keeps_eviction_priority(self):
        """Skipping the decode checkpoint must still protect the active session."""
        cache, allocator, pool = _build(
            2,
            page_size=1,
            enable_mamba_extra_buffer=False,
            hybrid_cache_checkpoint_policy="prefill",
            enable_session_radix_cache=True,
            tree_core_backend="python",
        )
        req = _running_req(cache, allocator, pool, up_to=16)
        req.session_id = "live"
        req.session_generation = cache.ensure_session_generation(req.session_id)
        checkpoint_kv_cache(req, cache)
        pool.write((req.kv.req_pool_idx, 16), allocator.alloc(1)[0])
        req.kv.set_row_len(17)
        req.output_ids.extend([99, 100])
        req.finished_reason = FINISH_LENGTH(length=2)
        release_kv_cache(req, cache, checkpoint=True)

        other = list(range(100, 116))
        req = _running_req(cache, allocator, pool, up_to=16, prompt=other)
        req.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(req, cache, checkpoint=True)
        cache.evict(EvictParams(mamba_num=1))
        self.assertEqual(_cached_len(cache, PROMPT), 16)
        self.assertEqual(_cached_len(cache, other), 0)
        cache.sanity_check()

    def test_level2_prompt_end_without_a_free_state_slot_publishes_at_finish(self):
        """If no slot is free at prefill, a short answer can still publish
        the prompt state at finish."""
        cache, allocator, pool = _build(2)
        req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
        held = pool.mamba_allocator.alloc(pool.mamba_allocator.available_size())
        cache.checkpoint(req, up_to=len(PROMPT))
        self.assertEqual(_cached_len(cache, PROMPT), 0)
        self.assertEqual(req.kv.mamba_last_track_seqlen, len(PROMPT))
        pool.mamba_allocator.free(held)

        req.finished_reason = FINISH_LENGTH(length=0)
        cache.checkpoint(req, up_to=len(PROMPT))
        self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_finishes_when_its_checkpoint_holds_the_only_int8_slot(self):
        """Finishing a short reply with a full int8 pool must preserve the
        prompt checkpoint whether or not the request still holds its lock."""
        for level, extra_buffer, skip_decode_lock in itertools.product(
            (2, 3), (False, True), (False, True)
        ):
            with (
                self.subTest(
                    level=level,
                    extra_buffer=extra_buffer,
                    skip_decode_lock=skip_decode_lock,
                ),
                envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.override(skip_decode_lock),
            ):
                cache, allocator, pool = _build(
                    level,
                    page_size=1,
                    enable_mamba_extra_buffer=extra_buffer,
                    enable_int8_mamba_checkpoint=True,
                    int8_mamba_ckpt_size=1,
                )
                req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
                cache.checkpoint(req, up_to=len(PROMPT))
                self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))

                req.finished_reason = FINISH_LENGTH(length=0)
                cache.checkpoint(req, up_to=len(PROMPT))
                self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))
                cache.unlock(req.lock)
                cache.sanity_check()

    def test_duplicate_prompt_does_not_evict_an_unrelated_checkpoint(self):
        """Two requests admitted together need just one copy of their prompt."""
        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                cache, allocator, pool = _build(
                    2,
                    enable_int8_mamba_checkpoint=quantized,
                    int8_mamba_ckpt_size=2 if quantized else None,
                )
                other = list(range(100, 116))
                req = _running_req(cache, allocator, pool, up_to=16, prompt=other)
                req.finished_reason = FINISH_LENGTH(length=0)
                release_kv_cache(req, cache, checkpoint=True)

                # Each overlapping request holds a working slot and two snapshots.
                reqs = [
                    _running_req(cache, allocator, pool, up_to=16, rid=rid)
                    for rid in ("a", "b")
                ]
                with cache.lease_checkpoint_state_slots(reqs):
                    for req in reqs:
                        checkpoint_kv_cache(req, cache)
                for req in reqs:
                    release_kv_cache(req, cache, checkpoint=False)
                self.assertEqual(_cached_len(cache, other), 16)
                self.assertEqual(_cached_len(cache, PROMPT), 16)
                cache.sanity_check()

    def test_finish_reusing_its_int8_checkpoint_refreshes_it(self):
        """A short answer must refresh its reused int8 state so an older
        session gets evicted first when the pool fills."""
        prompts = {
            rid: [base + i for i in range(1, 9)]
            for rid, base in (("a", 0), ("b", 100), ("c", 200), ("d", 300))
        }
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                cache, allocator, pool = _build(
                    3,
                    page_size=1,
                    tree_core_backend=backend,
                    enable_int8_mamba_checkpoint=True,
                    int8_mamba_ckpt_size=3,
                )
                reqs = {}

                def publish(rid):
                    req = _running_req(
                        cache, allocator, pool, up_to=4, prompt=prompts[rid], rid=rid
                    )
                    cache.checkpoint(req, up_to=4)
                    reqs[rid] = req

                def finish(rid):
                    req = reqs[rid]
                    req.finished_reason = FINISH_LENGTH(length=0)
                    cache.checkpoint(req, up_to=len(prompts[rid]))
                    cache.unlock(req.lock)

                publish("a")
                publish("b")
                finish("b")
                finish("a")
                publish("c")
                publish("d")
                self.assertEqual(_cached_len(cache, prompts["a"]), 4)
                self.assertEqual(_cached_len(cache, prompts["b"]), 0)
                for rid in ("c", "d"):
                    cache.unlock(reqs[rid].lock)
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


# The decode checkpoint grid is lcm(chunk, page, interval) = the interval. It is
# twice the draft length so two verifies in a row never both cross a boundary,
# as with a served model, whose grid is at least the 64-token FLA chunk.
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

    def _make_processor(self):
        return get_batch_result_processor_class()(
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
            draft_worker=None,
            model_worker=SimpleNamespace(),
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
        """Track the aligned prompt boundary and publish it per cache policy."""
        req = self.req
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

    def plan(self, device_seq_len):
        """Launch a verify: pick the slot its boundary crossing writes."""
        batch = ScheduleBatch(reqs=[self.req])
        batch.req_to_token_pool = self.pool
        batch.token_to_kv_pool_allocator = self.allocator
        batch.tree_cache = self.cache
        batch.req_pool_indices = torch.tensor([self.req.kv.req_pool_idx])
        batch.seq_lens = torch.tensor([device_seq_len])
        batch.mamba_track_mask_cpu = None
        batch.spec_algorithm = SimpleNamespace(
            is_none=lambda: False, is_dflash=lambda: False
        )
        if self.lazy and get_exec().mamba.enable_mamba_decode_tracking:
            batch.mamba_lazy_spec_prepare(SPEC_GRID, SPEC_DRAFT)
        prepare_mamba_track_for_verify(batch)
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
        self.processor = self._make_processor()
        self.prefill()
        device_seq_len = len(self.prompt)
        batch = self.plan(device_seq_len)
        for step, accept_len in enumerate(accept_lens):
            self.commit(batch, accept_len)
            device_seq_len += accept_len
            last = step == len(accept_lens) - 1
            # The overlap scheduler launches the next verify before this result.
            in_flight = self.plan(device_seq_len) if self.overlap else None
            self.process(batch, accept_len, stop_at if last else None)
            if last:
                if in_flight is not None:
                    # It still runs for the finished request.
                    self.commit(in_flight, SPEC_DRAFT)
                return
            batch = in_flight or self.plan(device_seq_len)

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
    level, strategy, overlap, prompt_len, accept_lens, stop_at, policy="both"
):
    req = _SpecRequest(level, strategy, overlap, prompt_len, policy)
    with get_context().override_server_args(
        mamba_radix_cache_strategy=strategy,
        mamba_track_interval=SPEC_GRID,
        _mamba_cache_chunk_size=SPEC_PAGE,
        speculative_algorithm="EAGLE",
        speculative_num_draft_tokens=SPEC_DRAFT,
        disable_overlap_schedule=not overlap,
        hybrid_cache_checkpoints_level=level,
        hybrid_cache_checkpoint_policy=policy,
    ):
        req.run(accept_lens, stop_at)
    return req.tree_states()


class TestSpecDecodeRequestEndState(CustomTestCase):
    """A speculative stop can precede the last accepted token. Every retained
    state must match the length of its key, including after a rollback."""

    def test_every_kept_state_holds_its_key(self):
        configs = [
            (level, strategy, overlap, policy)
            for level, strategy, overlap in SPEC_CONFIGS
            for policy in (("both", "prefill", "decode") if level == 2 else ("both",))
        ]
        for level, strategy, overlap, policy in configs:
            with self.subTest(
                level=level, strategy=strategy, overlap=overlap, policy=policy
            ):
                for prompt_len, accept_lens in itertools.product(
                    (5, 8, 11), itertools.product((1, 3, 4), repeat=3)
                ):
                    for stop_at in range(accept_lens[-1]):
                        states = _spec_request_states(
                            level,
                            strategy,
                            overlap,
                            prompt_len,
                            accept_lens,
                            stop_at,
                            policy,
                        )
                        wrong = [(key, got) for key, got in states if key != got]
                        self.assertFalse(
                            wrong, f"{prompt_len=} {accept_lens=} {stop_at=}: {wrong}"
                        )

    def test_level2_short_answer_keeps_the_prompt_state(self):
        # Prompt end 8 is tracked; three verifies reach 14, short of 16.
        for strategy, policy in itertools.product(
            ("extra_buffer", "extra_buffer_lazy"), ("both", "prefill", "decode")
        ):
            with self.subTest(strategy=strategy, policy=policy):
                states = _spec_request_states(
                    2, strategy, True, 11, (1, 1, 1), 0, policy
                )
                self.assertEqual(states, [(8, 8)])

    def test_level2_default_keeps_both_boundaries(self):
        """Crossing a decode boundary must not discard the prompt checkpoint
        needed by a subsequent request that rewrites the answer."""
        for strategy, overlap in (
            ("extra_buffer", True),
            ("extra_buffer", False),
            ("extra_buffer_lazy", True),
        ):
            with (
                self.subTest(strategy=strategy, overlap=overlap),
                envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.override(True),
            ):
                states = _spec_request_states(2, strategy, overlap, 11, (4, 4, 1), 0)
                self.assertEqual(states, [(16, 16), (8, 8)])

    def test_level2_single_endpoint_policies(self):
        for strategy, policy in itertools.product(
            ("extra_buffer", "extra_buffer_lazy"), ("prefill", "decode")
        ):
            with self.subTest(strategy=strategy, policy=policy):
                states = _spec_request_states(
                    2, strategy, True, 11, (4, 4, 1), 0, policy
                )
                self.assertEqual(
                    states, [(8, 8)] if policy == "prefill" else [(16, 16)]
                )

    def test_prefill_policy_retries_a_deferred_prompt_after_verify(self):
        """When the pool is full, crossing a decode boundary must preserve
        the only copy of the prompt for publication at finish."""
        case = _SpecRequest(2, "extra_buffer", True, 11, "prefill")
        slots = case.pool.mamba_allocator
        held = slots.alloc(slots.available_size())
        with get_context().override_server_args(
            hybrid_cache_checkpoint_policy="prefill",
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=SPEC_GRID,
            _mamba_cache_chunk_size=SPEC_PAGE,
            speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=SPEC_DRAFT,
            disable_overlap_schedule=False,
        ):
            case.run((2, 4, 1), 0)
        slots.free(held)
        self.assertEqual(case.tree_states(), [(8, 8)])
        case.cache.sanity_check()

    def test_level3_finish_adds_the_latest_decode_state(self):
        # The prefill donated the prompt's state at 8; the finish adds the state the
        # second verify tracked at 16 and keeps both on the path.
        for strategy, overlap in (
            ("extra_buffer", True),
            ("extra_buffer", False),
            ("extra_buffer_lazy", True),
        ):
            with self.subTest(strategy=strategy, overlap=overlap):
                # The level 2 prefill policy cannot suppress a level 3 decode state.
                states = _spec_request_states(
                    3, strategy, overlap, 11, (4, 4, 1), 0, "prefill"
                )
                self.assertEqual(states, [(16, 16), (8, 8)])

    def test_level2_stop_before_the_crossing_falls_back_to_the_prompt_state(self):
        # The second verify runs 13 -> 17 past 16, but the stop at its first token
        # leaves a 15-token key: the finish keeps the prompt's state at 8.
        for policy in ("both", "prefill", "decode"):
            with self.subTest(policy=policy):
                states = _spec_request_states(
                    2, "extra_buffer", True, 11, (2, 4), 0, policy
                )
                self.assertEqual(states, [(8, 8)])


if __name__ == "__main__":
    unittest.main()
