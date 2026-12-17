"""CPU-only unit tests for --hybrid-cache-checkpoints-level."""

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
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows, kv_storage_of
from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentDeviceSlot
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_context, get_disagg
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
            cfg, mamba_cache_chunk_size=4, tree_core_backend=tree_core_backend
        )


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
                            adder.add_chunked_req(req, adder.chunk_budget(req))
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
                    cache.checkpoint(req, up_to=16 if extra_buffer else 8)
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

    def test_level2_publishes_complete_prompt_only_when_enabled(self):
        """A multi-turn conversation's next turn resumes from the previous prompt's
        end. An aggregated worker publishes that state while the request runs only
        with --enable-hybrid-cache-prompt-end-checkpoint; without it the state
        waits for the request's finish."""
        for prompt_end in (False, True):
            with self.subTest(prompt_end=prompt_end):
                cache, allocator, pool = _build(
                    2, enable_hybrid_cache_prompt_end_checkpoint=prompt_end
                )
                partial = _running_req(cache, allocator, pool, up_to=8)
                cache.checkpoint(partial, up_to=8)
                self.assertEqual(_cached_len(cache, PROMPT), 0)

                req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
                cache.checkpoint(req, up_to=len(PROMPT))
                self.assertEqual(
                    _cached_len(cache, PROMPT), len(PROMPT) if prompt_end else 0
                )
                if prompt_end:
                    cache.unlock(req.lock)
                else:
                    self.assertIsNone(req.lock)
                    self.assertEqual(req.kv.mamba_last_track_seqlen, len(PROMPT))
                cache.sanity_check()

    def test_strip_thinking_finish_preserves_prompt_with_replay_lag(self):
        """A stripped finish must not subtract decode lag from the protected prompt."""
        cache, allocator, pool = _build(
            2, page_size=1, enable_mamba_extra_buffer=False, strip_thinking_cache=True
        )
        req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
        cache.checkpoint(req, up_to=len(PROMPT))
        self.assertEqual(req.kv.cache_protected_len, len(PROMPT))

        req.kv.kv_committed_len += 1
        req.reasoning_tokens = 1
        req.finished_reason = FINISH_LENGTH(length=1)
        with (
            get_context().override_server_args(strip_thinking_cache=True),
            patch.object(type(cache.kv_storage()), "settle_replay", return_value=1),
        ):
            cache.checkpoint(req, up_to=req.owned_kv_len())
        self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_strip_thinking_publishes_the_prompt_end_on_a_unified_server(self):
        """Under --strip-thinking-cache a finish keeps only the prompt, so a unified
        server publishes the prompt end while it runs; a PD decode worker does not."""
        for mode, published in (("null", True), ("decode", False)):
            with self.subTest(mode=mode):
                cache, allocator, pool = _build(
                    2, strip_thinking_cache=True, disaggregation_mode=mode
                )
                req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
                cache.checkpoint(req, up_to=len(PROMPT))
                self.assertEqual(
                    _cached_len(cache, PROMPT), len(PROMPT) if published else 0
                )
                if published:
                    cache.unlock(req.lock)
                cache.sanity_check()

    def test_level2_pd_decode_prebuilt_publishes_no_prompt_end(self):
        """With the prompt-end checkpoint on, a PD decode worker's prebuilt request
        still publishes nothing: it receives the prompt's live state but no
        tracked snapshot of it. The prefill worker publishes the prompt end."""
        cache, allocator, pool = _build(
            2, enable_hybrid_cache_prompt_end_checkpoint=True
        )
        with get_disagg().override(disaggregation_mode="decode"):
            req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
            req.kv.mamba_last_track_seqlen = None
            checkpoint_kv_cache(req, cache)
        self.assertEqual(_cached_len(cache, PROMPT), 0)
        self.assertIsNone(req.lock)
        self.assertEqual(req.prefix_len, len(PROMPT))
        cache.sanity_check()

    def test_level2_prompt_end_without_a_free_state_slot_publishes_at_finish(self):
        """With the prompt-end checkpoint on, a prompt end that finds no free
        state slot keeps its state, so a short answer that tracks nothing new
        still caches the prompt."""
        cache, allocator, pool = _build(
            2, enable_hybrid_cache_prompt_end_checkpoint=True
        )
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
        """A request whose running checkpoint (the prompt end at level 2 with the
        option, a chunk at level 3) holds the only int8 slot still finishes, and
        the tree keeps that checkpoint. With the decode lock skipped that
        checkpoint is evictable; an extra-buffer finish with no new snapshot
        reuses it rather than evicting it to store the untracked buffer."""
        for (level, prompt_end), extra_buffer, skip_decode_lock in itertools.product(
            ((2, True), (3, False)), (False, True), (False, True)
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
                    enable_hybrid_cache_prompt_end_checkpoint=prompt_end,
                )
                req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
                cache.checkpoint(req, up_to=len(PROMPT))
                self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))

                req.finished_reason = FINISH_LENGTH(length=0)
                cache.checkpoint(req, up_to=len(PROMPT))
                self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))
                cache.unlock(req.lock)
                cache.sanity_check()

    def test_finish_reusing_its_int8_checkpoint_refreshes_it(self):
        """A finish with no new snapshot reuses its int8 checkpoint and refreshes
        it, as an insert of that state would, so a full pool next evicts the
        checkpoint of a request that finished before it."""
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

    def test_level2_default_defers_before_reading_lengths(self):
        """With the prompt-end checkpoint off, an aggregated worker defers a
        checkpoint off its branching point before it reads the request's prompt
        or completed length."""
        cache, _, _ = _build(2)
        mamba = cache.components[ComponentType.MAMBA]
        req = SimpleNamespace(mamba_branching_seqlen=None, shares_history=False)
        self.assertTrue(mamba._defers_checkpoint(req, len(PROMPT), len(PROMPT)))

    def test_deferred_frees_hold_a_trimmed_state_not_a_duplicate_checkpoint(self):
        """A prefill checkpoint whose frees are deferred (its last chunk may still
        be on the wire) frees a duplicate checkpoint slot at once, and holds the
        older state its path cap trims until the deferred frees apply."""
        for extra_buffer in (False, True):
            for later_turn in (False, True):
                with self.subTest(extra_buffer=extra_buffer, later_turn=later_turn):
                    cache, allocator, pool = _build(
                        2, page_size=1, enable_mamba_extra_buffer=extra_buffer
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

    def __init__(self, level, strategy, overlap, prompt_len, prompt_end=False):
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
            enable_hybrid_cache_prompt_end_checkpoint=prompt_end,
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
        """Track the prompt's aligned end as ScheduleBatch's extend does, then cache
        the request as the prefill result does: level 3 donates the state, level 2
        keeps it in the request."""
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
        if self.lazy:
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
    level, strategy, overlap, prompt_len, accept_lens, stop_at, prompt_end=False
):
    req = _SpecRequest(level, strategy, overlap, prompt_len, prompt_end)
    with get_context().override_server_args(
        mamba_radix_cache_strategy=strategy,
        mamba_track_interval=SPEC_GRID,
        _mamba_cache_chunk_size=SPEC_PAGE,
        speculative_algorithm="EAGLE",
        speculative_num_draft_tokens=SPEC_DRAFT,
        disable_overlap_schedule=not overlap,
        hybrid_cache_checkpoints_level=level,
    ):
        req.run(accept_lens, stop_at)
    return req.tree_states()


class TestSpecDecodeRequestEndState(CustomTestCase):
    """Level 2 keeps the prompt's checkpoint in the request through every verify
    until it finishes, and a stop inside a verify's accepted run finishes it
    mid-run. A state the tree keeps under one length but written at another
    resumes the next turn from the wrong state, with no error."""

    def test_every_kept_state_holds_its_key(self):
        configs = [config + (False,) for config in SPEC_CONFIGS] + [
            config + (True,) for config in SPEC_CONFIGS if config[0] == 2
        ]
        for level, strategy, overlap, prompt_end in configs:
            with self.subTest(
                level=level, strategy=strategy, overlap=overlap, prompt_end=prompt_end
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
                            prompt_end,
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

    def test_level2_finish_keeps_the_latest_decode_state(self):
        # The second verify runs 15 -> 19 past 16; the finish keeps that state
        # and drops the prompt's at 8 (one state per path).
        for strategy in ("extra_buffer", "extra_buffer_lazy"):
            with self.subTest(strategy=strategy):
                states = _spec_request_states(2, strategy, True, 11, (4, 4, 1), 0)
                self.assertEqual(states, [(16, 16)])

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

    def test_level2_prompt_end_checkpoint_keeps_the_prompt_state(self):
        # With the prompt-end checkpoint on, the prefill publishes the prompt's
        # state at 8 and the finish adds the state the second verify tracked at
        # 16, as at level 3.
        for strategy, overlap in (
            ("extra_buffer", True),
            ("extra_buffer", False),
            ("extra_buffer_lazy", True),
        ):
            with self.subTest(strategy=strategy, overlap=overlap):
                states = _spec_request_states(
                    2, strategy, overlap, 11, (4, 4, 1), 0, prompt_end=True
                )
                self.assertEqual(states, [(16, 16), (8, 8)])

    def test_level2_stop_before_the_crossing_falls_back_to_the_prompt_state(self):
        # The second verify runs 13 -> 17 past 16, but the stop at its first token
        # leaves a 15-token key: the finish keeps the prompt's state at 8.
        states = _spec_request_states(2, "extra_buffer", True, 11, (2, 4), 0)
        self.assertEqual(states, [(8, 8)])


if __name__ == "__main__":
    unittest.main()
