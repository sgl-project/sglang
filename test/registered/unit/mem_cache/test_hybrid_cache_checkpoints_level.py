"""CPU-only unit tests for --hybrid-cache-checkpoints-level."""

import itertools
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sglang.srt.configs.mamba_utils import SnapshotGrid
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH, FINISH_MATCHED_TOKEN
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, match_kv_cache
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.prefill_checkpoint import prepare_checkpoint
from sglang.srt.mem_cache.prefill_match import (
    PendingStateInit,
    PrefixMatchMode,
    take_pending_state_init,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows, kv_storage_of
from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentDeviceSlot
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    mamba_checkpoint_grid,
    mamba_track_grid,
)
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

    def test_level2_publishes_the_prompt_end(self):
        """The next turn of a chat diverges where this prompt ends whenever the
        template does not replay the generated turn."""
        cache, allocator, pool = _build(2)
        partial = _running_req(cache, allocator, pool, up_to=8)
        cache.checkpoint(partial, up_to=8)
        self.assertEqual(_cached_len(cache, PROMPT), 0)

        req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
        cache.checkpoint(req, up_to=len(PROMPT))
        self.assertEqual(_cached_len(cache, PROMPT), len(PROMPT))
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_level2_defers_a_decode_checkpoint(self):
        cache, allocator, pool = _build(2)
        req = _running_req(cache, allocator, pool, up_to=len(PROMPT))
        req.output_ids = array("q", range(100, 108))
        req.refresh_fill_ids()
        req.kv.mamba_last_track_seqlen = len(PROMPT) + 4
        cache.checkpoint(req, up_to=len(PROMPT) + 8)
        self.assertEqual(_cached_len(cache, PROMPT), 0)
        self.assertEqual(req.kv.mamba_last_track_seqlen, len(PROMPT) + 4)
        cache.sanity_check()

    def test_level2_reuses_the_checkpoint_before_a_grid_aligned_prompt_end(self):
        """Changing a grid-aligned prompt's last token still reuses its prefix."""
        cache, allocator, pool = _build(2)
        req = _running_req(cache, allocator, pool, up_to=12)
        cache.checkpoint(req, up_to=len(PROMPT))
        follow_up = PROMPT[:-1] + [100]
        self.assertEqual(_cached_len(cache, follow_up), 12)
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_single_grid_tail_reuses_the_previous_chunks_checkpoint(self):
        """A final one-grid prefill chunk must not discard the resumable state."""
        cache, allocator, pool = _build(2)
        req = _running_req(cache, allocator, pool, up_to=12)
        req.kv.mamba_last_track_seqlen = None

        def prepare():
            prepare_checkpoint(
                req,
                tree_page=cache.page_size,
                snapshots=SnapshotGrid(4),
                pool=pool,
                allocator=allocator,
            )

        req.prefix_len = 0
        prepare()
        cache.checkpoint(req, up_to=12)
        self.assertEqual(_cached_len(cache, PROMPT), 0)
        req.prefix_len = 12
        req.extend_end = len(PROMPT)
        prepare()
        cache.checkpoint(req, up_to=len(PROMPT))
        self.assertEqual(_cached_len(cache, PROMPT[:-1] + [100]), 12)
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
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
                        2, page_size=1, enable_mamba_extra_buffer=extra_buffer
                    )
                    # One state per path, so the later turn trims the first.
                    cache.components[ComponentType.MAMBA].mamba_max_states_per_path = 1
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

    def __init__(self, level, strategy, overlap, prompt_len):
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
        take_pending_state_init([req], previous=PendingStateInit())
        boundary = len(self.prompt) // SPEC_GRID * SPEC_GRID
        position = req.kv.mamba_next_track_idx
        self.storage.advance(
            req,
            tracking=TrackingAdvance(
                boundary=boundary,
                last_position=position,
                next_position=(
                    position
                    if self.lazy
                    else self.pool.get_mamba_ping_pong_other_idx(position)
                ),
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
        batch.spec_info = SimpleNamespace(prepare_for_decode=lambda batch: None)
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
    level, strategy, overlap, prompt_len, accept_lens, stop_at, *, strip_thinking=False
):
    case = _SpecRequest(level, strategy, overlap, prompt_len)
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
    ):
        case.run(accept_lens, stop_at)
    return case.tree_states()


class TestSpecDecodeRequestEndState(CustomTestCase):
    """Level 2 keeps each decode checkpoint in the request through every verify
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
                        2, strategy, True, 15, runs, runs[-1] - 1
                    )
                    if strategy == "extra_buffer_lazy":
                        # Lazy finish donates the previous, unmodified keep slot.
                        expected -= SPEC_GRID
                    self.assertEqual(states, [(expected, expected)])

    def test_in_flight_verify_preserves_the_prompt_checkpoint(self):
        # 11 -> 15 -> 19 publishes 16 after the prompt checkpoint at 8.
        # While processing the stop at 20, the next verify can already write 24.
        states = _spec_request_states(
            2, "extra_buffer", True, 11, (4, 4, 1), 0, strip_thinking=True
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

    def test_level2_finish_adds_the_latest_decode_state(self):
        # The prefill published the prompt's state at 8; the second verify runs
        # 15 -> 19 past 16 and the finish adds that state. The prompt's stays for
        # a next turn that does not replay the answer.
        for strategy in ("extra_buffer", "extra_buffer_lazy"):
            with self.subTest(strategy=strategy):
                states = _spec_request_states(2, strategy, True, 11, (4, 4, 1), 0)
                self.assertEqual(states, [(16, 16), (8, 8)])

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
        states = _spec_request_states(2, "extra_buffer", True, 11, (2, 4), 0)
        self.assertEqual(states, [(8, 8)])


class _DecodeSessionDriver:
    """Drives real match_kv_cache, prefill checkpointing, prepare_for_decode,
    _handle_finish_state_updated_req and release_kv_cache on CPU for multi-turn
    and branching requests without mocks around the cache or tracking logic."""

    def __init__(
        self,
        *,
        level=2,
        strategy="extra_buffer",
        overlap=True,
        page_size=512,
        mamba_cache_chunk_size=64,
        mamba_track_interval=256,
        kv_size=16384,
        max_context_len=8192,
        mamba_cache_size=16,
        skip_decode_lock=False,
        mamba_max_states_per_path=None,
    ):
        self.level = level
        self.strategy = strategy
        self.lazy = strategy == "extra_buffer_lazy"
        self.overlap = overlap
        self.page_size = page_size
        self.mamba_cache_chunk_size = mamba_cache_chunk_size
        self.mamba_track_interval = mamba_track_interval
        self.skip_decode_lock = skip_decode_lock
        self.mamba_max_states_per_path = mamba_max_states_per_path
        cfg = CacheConfig(
            page_size=page_size,
            components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=True,
            enable_mamba_extra_buffer_lazy=self.lazy,
            enable_overlap_schedule=overlap,
            kv_size=kv_size,
            max_context_len=max_context_len,
            mamba_cache_size=mamba_cache_size,
            hybrid_cache_checkpoints_level=level,
        )
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            self.cache, self.allocator, self.pool = build_fixture(
                cfg, mamba_cache_chunk_size=mamba_cache_chunk_size
            )
        if mamba_max_states_per_path is not None:
            self.cache.components[
                ComponentType.MAMBA
            ].mamba_max_states_per_path = mamba_max_states_per_path
        self.storage = kv_storage_of(self.pool, self.allocator)
        self.initial_mamba_free = self.pool.mamba_allocator.available_size()
        self.initial_kv_free = self.allocator.available_size()
        self.written = {}
        self._req_counter = 0
        self._next_output_token = 100_000
        self.processor = SchedulerBatchResultProcessor(
            is_generation=True,
            model_config=SimpleNamespace(
                think_end_ids=None, self_opened_think_start_ids=None
            ),
            token_to_kv_pool_allocator=self.allocator,
            tree_cache=self.cache,
            hisparse_coordinator=None,
            beam_coordinator=MagicMock(),
            request_retirer=release_only_retirer(tree_cache=self.cache),
            req_to_token_pool=self.pool,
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

    def _context_overrides(self):
        return (
            get_context().override_server_args(
                mamba_radix_cache_strategy=self.strategy,
                mamba_track_interval=self.mamba_track_interval,
                _mamba_cache_chunk_size=self.mamba_cache_chunk_size,
                disable_overlap_schedule=not self.overlap,
                hybrid_cache_checkpoints_level=self.level,
                mamba_max_states_per_path=self.mamba_max_states_per_path,
            ),
            envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.override(self.skip_decode_lock),
        )

    def _alloc_kv(self, req, start, num_tokens):
        if num_tokens <= 0:
            return
        locs = self.allocator.alloc(num_tokens)
        assert locs is not None, f"KV allocator exhausted for {num_tokens} tokens"
        self.pool.write((req.kv.req_pool_idx, slice(start, start + num_tokens)), locs)
        req.kv.kv_committed_len = start + num_tokens
        req.kv.kv_allocated_len = start + num_tokens

    def _alloc_one_decode_token(self, batch):
        req = batch.reqs[0]
        pos = req.kv.kv_committed_len
        loc = self.allocator.alloc(1)
        assert loc is not None, "KV allocator exhausted during decode"
        self.pool.write((req.kv.req_pool_idx, slice(pos, pos + 1)), loc)
        req.kv.allocate_decode(1)
        return loc

    def _step_decode_batch(self, batch):
        with (
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_decode",
                side_effect=lambda b, token_per_req=1: self._alloc_one_decode_token(b),
            ),
            patch.object(torch.Tensor, "pin_memory", lambda t: t),
        ):
            batch.prepare_for_decode()
        if batch.mamba_track_mask is not None and batch.mamba_track_mask[0]:
            slot = int(batch.mamba_track_indices[0])
            if slot > 0:
                self.written[slot] = int(batch.seq_lens_cpu[0])
        return batch.copy()

    def run_request(self, prompt_tokens, output_tokens, *, prefill_chunk_size=None):
        """Run one request through match -> prefill -> decode -> finish.

        Returns (matched_prefix_len, full_tokens, prefill_intermediate_hits).
        """
        assert output_tokens >= 1
        self._req_counter += 1
        prompt = list(prompt_tokens)
        sampling_params = SamplingParams(temperature=0, max_new_tokens=output_tokens)
        sampling_params.normalize(None)
        req = Req(
            rid=f"req-{self._req_counter}",
            origin_input_text="",
            origin_input_ids=array("q", prompt),
            sampling_params=sampling_params,
        )

        ctx_args, ctx_env = self._context_overrides()
        with ctx_args, ctx_env:
            match = match_kv_cache(req, self.cache, match_mode=PrefixMatchMode.PREFILL)
            matched_len = match.device_prefix_len
            skip_lock = (ComponentType.MAMBA,) if self.skip_decode_lock else ()
            req.lock = self.cache.lock(
                match.last_device_node, skip_lock_components=skip_lock
            )
            acquire_rows(self.pool, self.pool.state, [req])
            if matched_len > 0:
                prefix_kv = self.cache.path_device_indices(match.last_device_node)
                self.pool.write((req.kv.req_pool_idx, slice(0, matched_len)), prefix_kv)
                req.kv.protect_prefix(matched_len)
                req.kv.set_row_len(matched_len)

            # Prefill in one or multiple chunks.
            chunk_size = prefill_chunk_size or len(prompt)
            grid = mamba_checkpoint_grid(self.cache.page_size)
            pos = matched_len
            prefill_intermediate_hits = []
            while pos < len(prompt):
                chunk_end = min(pos + chunk_size, len(prompt))
                self._alloc_kv(req, pos, chunk_end - pos)
                req.extend_end = chunk_end
                req.refresh_fill_ids()
                boundary = (chunk_end // grid) * grid
                if (
                    boundary > pos
                    and (boundary - pos) % self.mamba_cache_chunk_size == 0
                ):
                    track_pos = req.kv.mamba_next_track_idx
                    self.storage.advance(
                        req,
                        tracking=TrackingAdvance(
                            boundary=boundary,
                            last_position=track_pos,
                            next_position=(
                                track_pos
                                if self.lazy
                                else self.pool.get_mamba_ping_pong_other_idx(track_pos)
                            ),
                        ),
                    )
                    slot = int(req.kv.mamba_ping_pong_track_buffer[track_pos])
                    self.written[slot] = boundary
                is_last_chunk = chunk_end == len(prompt)
                if not is_last_chunk:
                    checkpoint_kv_cache(req, self.cache)
                    prefill_intermediate_hits.append(_cached_len(self.cache, prompt))
                else:
                    first_tok = self._next_output_token
                    self._next_output_token += 1
                    req.output_ids.append(first_tok)
                    req.refresh_fill_ids()
                    if output_tokens == 1:
                        req.finished_reason = FINISH_LENGTH(length=1)
                        self.processor.request_retirer.release(req, checkpoint=True)
                        self.cache.sanity_check()
                        return (
                            matched_len,
                            prompt + list(req.output_ids),
                            prefill_intermediate_hits,
                        )
                    checkpoint_kv_cache(req, self.cache)
                pos = chunk_end

            # Decode steps for remaining output_tokens - 1 tokens.
            batch = ScheduleBatch(reqs=[req])
            batch.req_to_token_pool = self.pool
            batch.token_to_kv_pool_allocator = self.allocator
            batch.tree_cache = self.cache
            batch.device = "cpu"
            batch.model_config = SimpleNamespace(is_encoder_decoder=False)
            batch.enable_overlap = self.overlap
            batch.spec_algorithm = SimpleNamespace(is_none=lambda: True)
            batch.hisparse_coordinator = None
            batch.req_pool_indices = torch.tensor(
                [req.kv.req_pool_idx], dtype=torch.int64
            )
            batch.req_pool_indices_cpu = [req.kv.req_pool_idx]
            batch.seq_lens = torch.tensor([len(prompt)], dtype=torch.int64)
            batch.seq_lens_cpu = torch.tensor([len(prompt)], dtype=torch.int64)
            batch.orig_seq_lens = torch.tensor([len(prompt)], dtype=torch.int32)

            num_decode_steps = output_tokens - 1
            pending_snapshot = self._step_decode_batch(batch)
            for step in range(num_decode_steps):
                is_last_step = step == num_decode_steps - 1
                next_snapshot = (
                    self._step_decode_batch(batch)
                    if self.overlap and not is_last_step
                    else None
                )
                tok = self._next_output_token
                self._next_output_token += 1
                req.output_ids.append(tok)
                if is_last_step:
                    req.finished_reason = FINISH_LENGTH(length=len(req.output_ids))
                result = GenerationBatchResult(
                    logits_output=SimpleNamespace(
                        hidden_states=None,
                        customized_info=None,
                        sampling_mask_output=None,
                    ),
                    next_token_ids=[tok],
                    speculative_num_draft_tokens=0,
                )
                self.processor._handle_finish_state_updated_req(
                    req, pending_snapshot, result, 0, None
                )
                if not is_last_step:
                    pending_snapshot = (
                        next_snapshot
                        if next_snapshot is not None
                        else self._step_decode_batch(batch)
                    )

            self.cache.sanity_check()
            return (
                matched_len,
                prompt + list(req.output_ids),
                prefill_intermediate_hits,
            )

    def path_states(self, tokens):
        """Return [(key_len, written_len)] along ``tokens``, deepest first."""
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

    def assert_no_slot_leaks(self, test_case: unittest.TestCase):
        self.cache.sanity_check()
        self.cache.evict(
            EvictParams(
                num_tokens=self.initial_kv_free * 2,
                mamba_num=self.initial_mamba_free * 2,
            )
        )
        self.cache.sanity_check()
        test_case.assertEqual(
            self.pool.mamba_allocator.available_size(), self.initial_mamba_free
        )
        test_case.assertEqual(self.allocator.available_size(), self.initial_kv_free)


class TestPromptCheckpointAcrossDecodeBoundaries(CustomTestCase):
    """Level 2 must retain both the prompt-end and latest decode checkpoints
    (including under SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 and across multi-turn
    continuations), and preserve the tracking state on slot exhaustion at
    prefill completion."""

    def test_level2_default_path_state_cap_is_two(self):
        from sglang.srt.arg_groups.overrides import mamba_path_state_cap_of
        from sglang.srt.server_args import ServerArgs

        cache_l2, _, _ = _build(2)
        self.assertEqual(
            cache_l2.components[ComponentType.MAMBA].mamba_max_states_per_path, 2
        )
        override_args = ServerArgs(
            model_path="dummy",
            hybrid_cache_checkpoints_level=2,
            mamba_max_states_per_path=1,
        )
        self.assertEqual(mamba_path_state_cap_of(override_args), 1)
        cache_l3, _, _ = _build(3)
        self.assertEqual(
            cache_l3.components[ComponentType.MAMBA].mamba_max_states_per_path, -1
        )

    def test_cross_single_and_multi_512_boundaries_preserves_repeat_and_fork_hit(self):
        # page_size=512 (e.g. DCP-widened page) with mamba_track_interval=256 yields
        # a 512-token track grid. Crossing 0, 1, or 3 boundaries must preserve the
        # prompt-end checkpoint at 1024 while keeping the latest decode checkpoint,
        # including under SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1.
        prompt = list(range(1, 1301))  # 1300 tokens -> prefill boundary at 1024
        for strategy, overlap, skip_lock in (
            ("extra_buffer", True, False),
            ("extra_buffer", True, True),
            ("extra_buffer", False, False),
            ("extra_buffer_lazy", True, False),
            ("extra_buffer_lazy", True, True),
        ):
            for output_tokens, expected_tail in (
                (100, 1024),  # stays below 1536 (0 crossings)
                (300, 1536),  # crosses 1536 (1 crossing)
                (1300, 2560),  # crosses 1536, 2048, 2560 (3 crossings)
            ):
                with self.subTest(
                    strategy=strategy,
                    overlap=overlap,
                    skip_lock=skip_lock,
                    output_tokens=output_tokens,
                ):
                    driver = _DecodeSessionDriver(
                        level=2,
                        strategy=strategy,
                        overlap=overlap,
                        page_size=512,
                        mamba_cache_chunk_size=64,
                        mamba_track_interval=256,
                        skip_decode_lock=skip_lock,
                    )
                    m1, seq1, _ = driver.run_request(prompt, output_tokens)
                    self.assertEqual(m1, 0)

                    # Identical retry (max match P - 1 = 1299) hits 1024, never 0.
                    m_repeat, _, _ = driver.run_request(prompt, 10)
                    self.assertEqual(
                        m_repeat, 1024, "identical retry lost prompt checkpoint"
                    )

                    # Prompt-end fork (shares full prompt, diverges at P) hits 1024.
                    fork_prompt = prompt + list(range(500_000, 500_200))
                    m_fork, _, _ = driver.run_request(fork_prompt, 10)
                    self.assertEqual(
                        m_fork, 1024, "prompt-end fork lost prompt checkpoint"
                    )

                    # Multi-turn continuation past the decode tail still hits expected_tail.
                    cont_prompt = seq1 + list(range(600_000, 600_100))
                    m_cont, _, _ = driver.run_request(cont_prompt, 10)
                    self.assertEqual(m_cont, expected_tail)

                    states = driver.path_states(seq1)
                    for key_len, written_len in states:
                        self.assertEqual(key_len, written_len)
                    if expected_tail == 1024:
                        self.assertEqual(states, [(1024, 1024)])
                    else:
                        self.assertEqual(
                            states, [(expected_tail, expected_tail), (1024, 1024)]
                        )

                    driver.assert_no_slot_leaks(self)

    def test_different_track_intervals_preserve_prompt_checkpoint_on_page_size_1(self):
        # Covers standard page_size=1 with varied mamba_track_interval (64, 128, 256).
        for interval in (64, 128, 256):
            prompt = list(range(1, 3 * interval))  # 1 token short of 3 * interval
            expected_prompt_ckpt = ((len(prompt)) // 64) * 64
            with self.subTest(interval=interval):
                driver = _DecodeSessionDriver(
                    level=2,
                    strategy="extra_buffer",
                    overlap=True,
                    page_size=1,
                    mamba_cache_chunk_size=64,
                    mamba_track_interval=interval,
                    kv_size=4096,
                    max_context_len=2048,
                )
                with driver._context_overrides()[0]:
                    self.assertEqual(mamba_track_grid(1), interval)
                _, seq1, _ = driver.run_request(prompt, output_tokens=2 * interval + 5)
                expected_tail = ((len(seq1) - 1) // interval) * interval
                self.assertEqual(
                    driver.path_states(seq1),
                    [
                        (expected_tail, expected_tail),
                        (expected_prompt_ckpt, expected_prompt_ckpt),
                    ],
                )
                m_repeat, _, _ = driver.run_request(prompt, output_tokens=2)
                self.assertEqual(m_repeat, expected_prompt_ckpt)
                driver.assert_no_slot_leaks(self)

    def test_multi_turn_linear_continuation_keeps_path_states_bounded_and_forkable(
        self,
    ):
        # Five linear turns, including one turn whose new user delta is smaller than
        # the 512-token grid (relying on the prior turn's decode checkpoint as its
        # prompt anchor). Path occupancy must stay <= 2 states, every turn must hit
        # the previous decode tail, and retrying the latest turn must hit its prompt
        # anchor rather than falling back to 0.
        for skip_lock in (False, True):
            with self.subTest(skip_lock=skip_lock):
                driver = _DecodeSessionDriver(
                    level=2,
                    strategy="extra_buffer",
                    overlap=True,
                    page_size=512,
                    mamba_cache_chunk_size=64,
                    mamba_track_interval=256,
                    kv_size=32768,
                    max_context_len=16384,
                    mamba_cache_size=16,
                    skip_decode_lock=skip_lock,
                )
                turn_deltas = [
                    (700, 700),  # Turn 1: P=700 (ckpt 512), L=1400 (tail 1024)
                    (200, 700),  # Turn 2: P=1600 (delta<512 past 1024, anchor 1536)
                    (
                        50,
                        600,
                    ),  # Turn 3: P=2350 (no new 512 boundary past 2048! anchor stays 2048)
                    (600, 700),  # Turn 4: crosses new prefill + decode boundaries
                    (120, 700),  # Turn 5: small delta + multi-boundary decode
                ]
                history = []
                prev_tail = 0
                tok_base = 10_000
                for turn_idx, (user_delta, out_len) in enumerate(turn_deltas):
                    prompt = history + list(range(tok_base, tok_base + user_delta))
                    tok_base += user_delta + 100
                    matched, seq, _ = driver.run_request(prompt, out_len)
                    self.assertEqual(
                        matched, prev_tail, f"turn {turn_idx} continuation hit"
                    )
                    states = driver.path_states(seq)
                    self.assertLessEqual(
                        len(states), 2, f"turn {turn_idx} exceeded path cap: {states}"
                    )
                    for key_len, written_len in states:
                        self.assertEqual(key_len, written_len)

                    # Verify retrying or forking at the current turn's prompt hits > 0.
                    expected_anchor = (len(prompt) // 512) * 512
                    probe_match = _cached_len(driver.cache, prompt[:-1])
                    self.assertEqual(
                        probe_match,
                        expected_anchor,
                        f"turn {turn_idx} retry lost prompt checkpoint",
                    )

                    prev_tail = ((len(seq) - 1) // 512) * 512
                    history = seq

                driver.assert_no_slot_leaks(self)

    def test_multi_branch_forks_keep_shared_prompt_checkpoint_protected(self):
        # Multiple sibling branches forked at the same prompt end must all hit the
        # prompt checkpoint even after earlier siblings decode across boundaries.
        driver = _DecodeSessionDriver(
            level=2,
            strategy="extra_buffer",
            overlap=True,
            page_size=512,
            mamba_cache_chunk_size=64,
            mamba_track_interval=256,
            kv_size=32768,
            max_context_len=8192,
            mamba_cache_size=16,
        )
        prompt = list(range(1, 1201))  # prompt-end checkpoint at 1024
        m0, _, _ = driver.run_request(prompt, output_tokens=1100)
        self.assertEqual(m0, 0)

        for branch_idx in range(3):
            branch_prompt = prompt + list(
                range(700_000 + branch_idx * 1000, 700_000 + branch_idx * 1000 + 300)
            )
            matched, seq, _ = driver.run_request(branch_prompt, output_tokens=700)
            self.assertEqual(matched, 1024, f"branch {branch_idx} missed prompt ckpt")
            for key_len, written_len in driver.path_states(seq):
                self.assertEqual(key_len, written_len)

        driver.assert_no_slot_leaks(self)

    def test_upstream_fork_with_skip_decode_lock_cap_tradeoff(self):
        # When an upstream fork checkpoint (at 1024) sits above a request's prompt
        # end (1536) and decode tail (2560):
        # - Under default decode locking, cap=2 retains 1536 (locked during finish).
        # - Under SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1, the fork node counts toward
        #   holders but is protected from pruning, so cap=2 prunes unlocked 1536
        #   and retry falls back to 1024; explicit cap=3 retains all three.
        shared_sys = list(range(1, 1025))
        req_a = shared_sys + list(range(200_000, 200_600))
        req_b = shared_sys + list(range(300_000, 300_600))
        req_c = shared_sys + list(range(400_000, 400_700))

        cases = (
            (False, None, [(2560, 2560), (1536, 1536), (1024, 1024)], 1536),
            (True, None, [(2560, 2560), (1024, 1024)], 1024),
            (True, 3, [(2560, 2560), (1536, 1536), (1024, 1024)], 1536),
        )
        for skip_lock, cap_override, expected_states, expected_retry in cases:
            with self.subTest(skip_lock=skip_lock, cap_override=cap_override):
                driver = _DecodeSessionDriver(
                    level=2,
                    strategy="extra_buffer",
                    overlap=True,
                    page_size=512,
                    mamba_cache_chunk_size=64,
                    mamba_track_interval=256,
                    kv_size=32768,
                    max_context_len=8192,
                    mamba_cache_size=32,
                    skip_decode_lock=skip_lock,
                    mamba_max_states_per_path=cap_override,
                )
                driver.run_request(req_a, output_tokens=10)
                driver.run_request(req_b, output_tokens=10, prefill_chunk_size=1024)
                _, seq_c, _ = driver.run_request(req_c, output_tokens=1300)
                self.assertEqual(driver.path_states(seq_c), expected_states)
                m_retry, _, _ = driver.run_request(req_c, output_tokens=5)
                self.assertEqual(m_retry, expected_retry)
                driver.assert_no_slot_leaks(self)

    def test_chunked_prefill_still_defers_intermediate_chunks_at_level2(self):
        # Intermediate prefill chunks must stay deferred at level 2; only the final
        # chunk publishes the prompt-end checkpoint (including when the last chunk
        # itself is shorter than the checkpoint grid).
        driver = _DecodeSessionDriver(
            level=2,
            strategy="extra_buffer",
            overlap=True,
            page_size=512,
            mamba_cache_chunk_size=64,
            mamba_track_interval=256,
        )
        prompt = list(
            range(1, 1801)
        )  # 3 chunks of 512 + tail chunk of 264 -> ckpt 1536
        _, seq, intermediate_hits = driver.run_request(
            prompt, output_tokens=700, prefill_chunk_size=512
        )
        self.assertEqual(intermediate_hits, [0, 0, 0])
        self.assertEqual(driver.path_states(seq), [(2048, 2048), (1536, 1536)])
        m_repeat, _, _ = driver.run_request(prompt, output_tokens=5)
        self.assertEqual(m_repeat, 1536)
        driver.assert_no_slot_leaks(self)

    def test_slot_exhaustion_at_prefill_end_preserves_tracking_checkpoint_for_finish(
        self,
    ):
        # When no replacement state slot is free at prefill end, the checkpoint
        # stays in the request's tracking buffer instead of being cleared.
        cache, allocator, pool = _build(2, page_size=4, enable_mamba_extra_buffer=True)
        req = _running_req(cache, allocator, pool, up_to=12)
        req.extend_end = len(PROMPT)
        # Drain all remaining Mamba slots so _try_alloc_mamba_slot returns None.
        drained = []
        while (slot := pool.mamba_allocator.alloc(1)) is not None:
            drained.append(slot)
        try:
            cache.checkpoint(req, up_to=len(PROMPT))
            self.assertEqual(_cached_len(cache, PROMPT), 0)
            self.assertEqual(req.kv.mamba_last_track_seqlen, 12)

            req.finished_reason = FINISH_LENGTH(length=0)
            cache.checkpoint(req, up_to=len(PROMPT))
            self.assertEqual(_cached_len(cache, PROMPT), 12)
            cache.unlock(req.lock)
        finally:
            for slot in drained:
                pool.mamba_allocator.free(slot)
        cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
