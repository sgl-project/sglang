import unittest
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocation import alloc_tracking_slots
from sglang.srt.mem_cache.decode_tracking import (
    DecodeBoundaries,
    DecodeTracking,
    plan_verify_tracking,
    prepare_decode_tracking,
    prepare_verify_tracking,
    resolve_verify_track_indices,
    settle_decode_tracking,
)
from sglang.srt.mem_cache.kv.advance import (
    advance_tracking,
    retire_window_rows,
    tracking_up_to,
)
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN
from sglang.srt.mem_cache.kv.track_slots import StateTrackMetadata
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.verify_progress import VerifyProgress
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


# The decode checkpoint grid is lcm(mamba_cache_chunk_size, tree page,
# interval); keeping all three equal leaves it at the interval under test.
TRACK_INTERVAL = 4
# Shorter than the interval, so the window behind a checkpoint an interval
# back keeps rows the request's own window does not.
WINDOW = 2


def _retired_up_to(req: Req, frontier: int) -> int:
    """Where window retirement at ``frontier`` frees the request's rows up to,
    keeping the window behind its latest checkpoint as the tree asks
    (`UnifiedRadixCache.swa_retain_floor`)."""
    req.kv.req_pool_idx = 0
    retire_window_rows(
        req,
        frontier,
        window_sub_pool="swa",
        sliding_window_size=WINDOW,
        page_size=1,
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.arange(frontier).reshape(1, -1)
        ),
        token_to_kv_pool_allocator=None,
        retain_floor=UnifiedRadixCache.swa_retain_floor(
            SimpleNamespace(is_mamba_enabled=True), req, window=WINDOW
        ),
        free_segment=lambda slots, start_pos: None,
    )
    return req.kv.get_evicted_seqlen("swa")


def _make_batch() -> tuple[Req, ScheduleBatch]:
    sampling_params = SamplingParams(max_new_tokens=32)
    sampling_params.normalize(None)
    req = Req(
        rid="req",
        origin_input_text="",
        origin_input_ids=array("q", [1, 2]),
        sampling_params=sampling_params,
        vocab_size=128,
    )
    req.output_ids.append(3)
    req.kv.kv_committed_len = 2

    batch = ScheduleBatch(reqs=[req])
    batch.token_to_kv_pool_allocator = SimpleNamespace(
        storage=None, state=SimpleNamespace(tracks_decode_state=True)
    )
    batch.tree_cache = SimpleNamespace(
        page_size=TRACK_INTERVAL, supports_mamba=lambda: False
    )
    batch.device = "cpu"
    batch.model_config = SimpleNamespace(is_encoder_decoder=False)
    batch.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    batch.hisparse_coordinator = None
    batch.seq_lens = torch.tensor([2], dtype=torch.int64)
    batch.seq_lens_cpu = torch.tensor([2], dtype=torch.int64)
    batch.orig_seq_lens = torch.tensor([2], dtype=torch.int32)
    return req, batch


def _make_processor() -> SchedulerBatchResultProcessor:
    metrics_reporter = MagicMock()
    metrics_reporter.num_generated_tokens = 0
    metrics_reporter.forward_ct_decode = 0
    return SchedulerBatchResultProcessor(
        is_generation=True,
        model_config=SimpleNamespace(
            think_end_ids=None,
            think_end_lookahead_id=None,
            self_opened_think_start_ids=None,
            think_start_ids=None,
            think_implicit_end_ids=None,
            request_selectable_think_end_id_sequences=None,
        ),
        token_to_kv_pool_allocator=MagicMock(),
        tree_cache=SimpleNamespace(
            page_size=TRACK_INTERVAL,
            window_slots=lambda: (ComponentType.SWA,),
            lease_checkpoint_state_slots=lambda reqs: nullcontext(),
            supports_swa=lambda: False,
            supports_prefix_sharing=lambda: False,
        ),
        hisparse_coordinator=None,
        beam_coordinator=MagicMock(),
        request_retirer=release_only_retirer(
            tree_cache=SimpleNamespace(page_size=TRACK_INTERVAL)
        ),
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=metrics_reporter,
        draft_worker=None,
        model_worker=MagicMock(),
        logprob_result_processor=None,
        output_streamer=MagicMock(),
        abort_request=lambda *args, **kwargs: None,
        still_in_batch=lambda req: True,
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
    )


def _make_result():
    return GenerationBatchResult(
        logits_output=SimpleNamespace(
            hidden_states=None, customized_info=None, sampling_mask_output=None
        ),
        next_token_ids=[4],
        speculative_num_draft_tokens=0,
    )


class TestMambaDecodeTrackingPolicy(unittest.TestCase):
    def test_first_decode_on_boundary_survives_an_inflight_second_write(self):
        """A stop just before the second crossing must donate the first state."""
        req, batch = _make_batch()
        req.origin_input_ids = array("q", [1, 2, 3])
        req.sampling_params.stop_token_ids = {7}
        req.kv.kv_committed_len = req.kv.kv_allocated_len = 3
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([10, 11])
        req.kv.mamba_ping_pong_empty = [False, False]
        req.kv.mamba_last_track_idx = 1
        req.kv.mamba_next_track_idx = 0
        batch.req_to_token_pool = SimpleNamespace(
            req_index_to_mamba_ping_pong_track_buffer_mapping=torch.tensor([[10, 11]]),
            get_mamba_ping_pong_other_idx=lambda pos: 1 - pos,
            get_mamba_ping_pong_keep_idx=lambda r: r.kv.mamba_last_track_idx,
        )
        batch.req_pool_indices = torch.tensor([0])
        batch.seq_lens = batch.seq_lens_cpu = batch.orig_seq_lens = torch.tensor([3])
        processor = _make_processor()
        processor.tree_cache.req_to_token_pool = batch.req_to_token_pool
        written = {}
        donated = []

        def release(req, checkpoint):
            self.assertTrue(checkpoint)
            depth, pos = MambaComponent._select_finished_checkpoint(
                SimpleNamespace(cache=processor.tree_cache), req, req.owned_kv_len()
            )
            slot = int(req.kv.mamba_ping_pong_track_buffer[pos])
            donated.append((depth, written[slot]))

        def allocate(batch, token_per_req):
            req.kv.allocate_decode(token_per_req)
            return torch.tensor([3])

        object.__setattr__(
            processor, "request_retirer", SimpleNamespace(release=release)
        )
        pending = None
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                disable_overlap_schedule=False,
                mamba_track_interval=TRACK_INTERVAL,
                _mamba_cache_chunk_size=TRACK_INTERVAL,
            ),
            patch("sglang.srt.managers.schedule_batch.alloc_for_decode", allocate),
            patch.object(torch.Tensor, "pin_memory", lambda self: self),
        ):
            for depth in range(4, 9):
                batch.prepare_for_decode()
                if batch.mamba_track_mask[0]:
                    written[int(batch.mamba_track_indices[0])] = depth
                if pending is not None:
                    result = _make_result()
                    if depth == 8:
                        result.next_token_ids = [7]
                    processor.process_batch_result_decode(pending, result)
                pending = batch.copy()
        self.assertEqual(donated, [(4, 4)])

    def test_result_copy_publishes_the_completed_slot_after_another_launch(self):
        req, batch = _make_batch()
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([10, 11])
        req.kv.mamba_next_track_idx = 0
        batch.req_to_token_pool = SimpleNamespace(
            get_mamba_ping_pong_other_idx=lambda pos: 1 - pos
        )
        req.decode_batch_idx = 3
        batch.decode_tracking = DecodeTracking(
            (0,), DecodeBoundaries((True,), (3,), lazy=False)
        )
        launched = batch.copy()
        self.assertIs(launched.decode_tracking, batch.decode_tracking)
        req.decode_batch_idx += 1
        req.kv.kv_committed_len = TRACK_INTERVAL + 1
        req.output_ids = [3] * (TRACK_INTERVAL + 1 - len(req.origin_input_ids))
        req.kv.mamba_next_track_idx = 1
        batch.filter_batch(keep_indices=[])
        self.assertIsNone(batch.decode_tracking)
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=TRACK_INTERVAL,
            _mamba_cache_chunk_size=TRACK_INTERVAL,
        ):
            settle_decode_tracking(batch.tree_cache, req, launched, 0, verify=None)
        self.assertEqual(req.kv.mamba_last_track_seqlen, TRACK_INTERVAL)
        self.assertEqual(req.kv.mamba_last_track_idx, 0)
        self.assertEqual(req.kv.mamba_next_track_idx, 1)

    def test_bidir_rows_are_checked_only_on_boundary_steps(self):
        req, batch = _make_batch()
        batch.has_bidir_reqs = True
        batch.req_to_token_pool = SimpleNamespace(
            req_index_to_mamba_ping_pong_track_buffer_mapping=torch.tensor([[10, 11]])
        )
        batch.req_pool_indices = torch.tensor([0])
        req.kv.mamba_next_track_idx = 0
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                mamba_track_interval=TRACK_INTERVAL,
                _mamba_cache_chunk_size=TRACK_INTERVAL,
            ),
            patch.object(torch.Tensor, "pin_memory", lambda self: self),
        ):
            # Non-boundary steps must skip the prefix comparison.
            for length, prefix, expected in (
                (2, object(), False),
                (TRACK_INTERVAL, 1, False),
                (TRACK_INTERVAL, -1, True),
            ):
                with self.subTest(length=length, expected=expected):
                    batch.seq_lens_cpu.fill_(length)
                    req.bidir_prefix_len = prefix
                    plan, metadata = prepare_decode_tracking(batch)
                    self.assertEqual(plan.boundaries.mask, (expected,))
                    self.assertEqual(metadata.mask.tolist(), [expected])

    def test_prefill_extra_buffer_remains_enabled_when_decode_tracking_is_disabled(
        self,
    ) -> None:
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer",
            disable_mamba_decode_tracking=True,
        ):
            self.assertTrue(get_exec().mamba.enable_mamba_extra_buffer)
            self.assertFalse(get_exec().mamba.enable_mamba_decode_tracking)

    def test_first_decode_preserves_prompt_checkpoint(self):
        req, batch = _make_batch()
        # Reuse the prefill batch intact, including its tracked device row.
        batch.state_track_metadata = StateTrackMetadata(
            indices=torch.tensor([4]),
            mask=torch.tensor([True]),
            seqlens=torch.tensor([TRACK_INTERVAL]),
            mask_cpu=[True],
            seqlens_cpu=[TRACK_INTERVAL],
        )
        prefill = batch.copy()
        self.assertIs(prefill.state_track_metadata, batch.state_track_metadata)
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([4])
        req.kv.mamba_last_track_seqlen = TRACK_INTERVAL
        result = _make_result()

        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                disable_mamba_decode_tracking=True,
            ),
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_decode",
                return_value=torch.tensor([3]),
            ),
        ):
            processor = _make_processor()
            batch.prepare_for_decode()
            self.assertEqual(prefill.mamba_track_seqlens_cpu, [TRACK_INTERVAL])
            self.assertIsNone(batch.mamba_track_seqlens_cpu)
            self.assertIsNone(batch.mamba_prefill_track_mask_cpu)
            self.assertIsNone(batch.mamba_track_mask)
            self.assertIsNone(batch.mamba_track_indices)
            self.assertIsNone(batch.mamba_track_seqlens)
            processor.process_batch_result_decode(batch, result)
            self.assertIsNone(batch.decode_tracking)

        self.assertEqual(req.output_ids[-1], 4)
        self.assertEqual(req.kv.mamba_last_track_seqlen, TRACK_INTERVAL)


class TestMambaPrevTrackSeqlen(unittest.TestCase):
    def _with_previous_checkpoint(self):
        req, batch = _make_batch()
        req.origin_input_ids = array("q", range(4))
        req.kv.kv_committed_len = 12
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([10, 11])
        req.kv.mamba_ping_pong_empty = [False, False]
        req.kv.mamba_last_track_idx = 1
        req.kv.mamba_next_track_idx = 0
        req.kv.mamba_prev_track_seqlen = 4
        req.kv.mamba_last_track_seqlen = 8
        batch.req_pool_indices = torch.tensor([0])
        batch.seq_lens_cpu.fill_(12)
        batch.req_to_token_pool = SimpleNamespace(
            req_index_to_mamba_ping_pong_track_buffer_mapping=torch.tensor([[10, 11]]),
            get_mamba_ping_pong_other_idx=lambda pos: 1 - pos,
            get_mamba_ping_pong_keep_idx=lambda r: r.kv.mamba_last_track_idx,
            mamba_ping_pong_track_buffer_size=2,
        )
        batch.tree_cache.req_to_token_pool = batch.req_to_token_pool
        batch.tree_cache.is_session_owned = lambda row: False
        return req, batch

    def test_grammar_cannot_keep_a_depth_overwritten_by_verify(self):
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=TRACK_INTERVAL,
            _mamba_cache_chunk_size=TRACK_INTERVAL,
            disable_overlap_schedule=True,
        ):
            req, batch = self._with_previous_checkpoint()
            req.kv.mamba_ping_pong_track_buffer = torch.tensor([10])
            req.kv.mamba_ping_pong_empty = [False]
            req.kv.mamba_last_track_idx = req.kv.mamba_next_track_idx = 0
            req.kv.mamba_last_track_seqlen = TRACK_INTERVAL
            req.kv.mamba_prev_track_seqlen = None
            batch.decode_tracking = DecodeTracking((0,))
            stop = 2 * TRACK_INTERVAL
            req.finished_reason = FINISH_LENGTH(length=1)
            self.assertFalse(
                settle_decode_tracking(
                    batch.tree_cache,
                    req,
                    batch,
                    0,
                    verify=VerifyProgress(
                        start=stop - 2, end=stop - 1, device_end=stop
                    ),
                )
            )
            self.assertIsNone(req.kv.mamba_last_track_seqlen)

    def test_decode_reserves_the_slot_before_finish_or_session_trim(self):
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                mamba_track_interval=TRACK_INTERVAL,
                _mamba_cache_chunk_size=TRACK_INTERVAL,
                strip_thinking_cache=True,
            ),
            patch.object(torch.Tensor, "pin_memory", lambda self: self),
        ):
            for capped, window in ((True, False), (True, True), (False, False)):
                with self.subTest(capped=capped, window=window):
                    req, batch = self._with_previous_checkpoint()
                    req.reasoning_tokens = int(capped)
                    batch.tree_cache.window_slots = lambda: (
                        (ComponentType.SWA,) if window else ()
                    )
                    batch.decode_tracking, batch.state_track_metadata = (
                        prepare_decode_tracking(batch)
                    )
                    write = window or not capped
                    self.assertEqual(batch.decode_tracking.boundaries.mask, (write,))
                    self.assertEqual(batch.mamba_track_mask.tolist(), [write])
                    # Both consumers can run before this launch settles.
                    selected = MambaComponent._select_finished_checkpoint(
                        SimpleNamespace(cache=batch.tree_cache), req, 4
                    )
                    self.assertEqual(selected, None if write else (4, 0))
                    trim = tracking_up_to(batch.req_to_token_pool, req.kv, 4)
                    self.assertEqual(trim.boundary, None if write else 4)

    def test_streaming_turn_claims_the_next_slot_despite_the_prompt_cap(self):
        """A session can reuse a later checkpoint even if the tree cannot."""
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                mamba_track_interval=TRACK_INTERVAL,
                _mamba_cache_chunk_size=TRACK_INTERVAL,
                strip_thinking_cache=True,
            ),
            patch.object(torch.Tensor, "pin_memory", lambda self: self),
        ):
            for verify in (False, True):
                with self.subTest(verify=verify):
                    req, batch = self._with_previous_checkpoint()
                    req.shares_history = True
                    req.reasoning_tokens = 1
                    batch.tree_cache.is_session_owned = lambda row: row is req
                    batch.tree_cache.window_slots = lambda: ()
                    if verify:
                        batch.decode_tracking = prepare_verify_tracking(
                            batch, max_span=2
                        )
                    else:
                        batch.decode_tracking, batch.state_track_metadata = (
                            prepare_decode_tracking(batch)
                        )
                        self.assertEqual(batch.decode_tracking.boundaries.mask, (True,))
                    self.assertEqual(batch.decode_tracking.positions, (0,))
                    self.assertIsNone(req.kv.mamba_prev_track_seqlen)
                    self.assertEqual(req.kv.mamba_last_track_seqlen, 8)

    def test_prompt_only_verify_keeps_the_only_reusable_slot(self):
        req, batch = self._with_previous_checkpoint()
        batch.tree_cache.window_slots = lambda: ()
        with get_context().override_server_args(
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_decode_radix_cache_prompt_only=True,
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=TRACK_INTERVAL,
            _mamba_cache_chunk_size=TRACK_INTERVAL,
        ):
            batch.decode_tracking = prepare_verify_tracking(batch, max_span=None)
            self.assertEqual(batch.decode_tracking.positions, (-1,))
            self.assertEqual(req.kv.mamba_prev_track_seqlen, 4)
            self.assertEqual(req.kv.mamba_next_track_idx, 0)

    def test_verify_reserves_only_a_reachable_checkpoint(self):
        req, batch = self._with_previous_checkpoint()
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer",
            mamba_track_interval=TRACK_INTERVAL,
            _mamba_cache_chunk_size=TRACK_INTERVAL,
        ):
            batch.decode_tracking = prepare_verify_tracking(batch, max_span=1)
            self.assertEqual(req.kv.mamba_prev_track_seqlen, 4)
            batch.decode_tracking = prepare_verify_tracking(batch, max_span=2)
            self.assertEqual(batch.decode_tracking.positions, (0,))
            self.assertIsNone(req.kv.mamba_prev_track_seqlen)
            self.assertEqual(req.kv.mamba_last_track_seqlen, 8)

    def test_flip_names_the_checkpoint_in_the_other_slot(self):
        req, batch = _make_batch()
        processor = _make_processor()
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([10, 11])
        req.kv.mamba_ping_pong_empty = [False, False]
        req.kv.mamba_next_track_idx = 0
        req.kv.mamba_last_track_idx = 1
        batch.spec_algorithm = SimpleNamespace(is_none=lambda: False)
        batch.req_to_token_pool = SimpleNamespace(
            get_mamba_ping_pong_other_idx=lambda idx: 1 - idx
        )
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                mamba_track_interval=TRACK_INTERVAL,
                _mamba_cache_chunk_size=TRACK_INTERVAL,
            ),
        ):
            result = _make_result()
            result.num_correct_drafts_per_req_cpu = [1]
            for depth in (TRACK_INTERVAL, 2 * TRACK_INTERVAL):
                batch.decode_tracking = DecodeTracking((req.kv.mamba_next_track_idx,))
                req.output_ids = [3] * (depth + 1 - len(req.origin_input_ids))
                settle_decode_tracking(
                    processor.tree_cache,
                    req,
                    batch,
                    0,
                    verify=VerifyProgress.from_result(req, result, 0),
                )
                if depth == TRACK_INTERVAL:
                    self.assertIsNone(req.kv.mamba_prev_track_seqlen)
                    self.assertEqual(req.kv.mamba_next_track_idx, 1)
        self.assertEqual(req.kv.mamba_next_track_idx, 0)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 2 * TRACK_INTERVAL)
        self.assertEqual(req.kv.mamba_prev_track_seqlen, TRACK_INTERVAL)


class TestMambaFreedTrackIndicesCPU(unittest.TestCase):
    def test_freed_rows_are_inert_and_live_rows_preserve_mapping(self):
        for positions, expected in ((None, [0, 11]), ([1, 1], [0, 12])):
            with self.subTest(positions=positions):
                mapping = torch.tensor([[7, 8], [11, 12]], dtype=torch.int64)
                batch = SimpleNamespace(
                    reqs=[
                        SimpleNamespace(kv=SimpleNamespace(mamba_next_track_idx=p))
                        for p in (None, 0)
                    ],
                    req_pool_indices=torch.arange(2),
                    req_to_token_pool=SimpleNamespace(
                        req_index_to_mamba_ping_pong_track_buffer_mapping=mapping
                    ),
                )
                indices = resolve_verify_track_indices(batch, positions)
                self.assertEqual(indices.tolist(), expected)

    def test_rows_planned_at_minus_one_point_at_the_reserved_slot(self):
        mapping = torch.tensor([[7, 8], [11, 12]], dtype=torch.int64)
        batch = SimpleNamespace(
            reqs=[
                SimpleNamespace(kv=SimpleNamespace(mamba_next_track_idx=0))
                for _ in range(2)
            ],
            req_pool_indices=torch.arange(2),
            req_to_token_pool=SimpleNamespace(
                req_index_to_mamba_ping_pong_track_buffer_mapping=mapping
            ),
        )
        indices = resolve_verify_track_indices(batch, [1, 0])
        self.assertEqual(indices.tolist(), [8, 11])
        indices = resolve_verify_track_indices(batch, [1, -1])
        self.assertEqual(indices.tolist(), [8, 0])


def _lazy_tracking(**options):
    return get_context().override_server_args(
        mamba_radix_cache_strategy="extra_buffer_lazy",
        mamba_track_interval=TRACK_INTERVAL,
        _mamba_cache_chunk_size=TRACK_INTERVAL,
        **options,
    )


class TestMambaLazyBoundaryWithoutSlot(unittest.TestCase):
    """A lazy boundary evicts for its second slot first; if it still gets none
    it skips its snapshot and the keep slot is never written."""

    @staticmethod
    def _make_lazy_batch(took: bool) -> tuple[Req, ScheduleBatch]:
        req, batch = _make_batch()
        req.kv.mamba_ping_pong_track_buffer = torch.tensor([10, -1])
        req.kv.mamba_ping_pong_empty = [False, True]
        req.kv.mamba_next_track_idx = 0
        req.kv.mamba_last_track_idx = 0
        req.kv.mamba_last_track_seqlen = TRACK_INTERVAL
        req.kv.kv_committed_len = 2 * TRACK_INTERVAL - 1
        batch.seq_lens = torch.tensor([2 * TRACK_INTERVAL - 1], dtype=torch.int64)
        batch.seq_lens_cpu = batch.seq_lens.clone()
        batch.req_to_token_pool = None
        storage = SimpleNamespace(take_tracking_slot=lambda req, position: took)
        storage.advance = lambda req, tracking: advance_tracking(storage, req, tracking)
        batch.token_to_kv_pool_allocator = SimpleNamespace(
            storage=storage,
            state=SimpleNamespace(
                slots=SimpleNamespace(slots_fit=lambda count: count <= int(took)),
                tracks_decode_state=True,
            ),
        )
        return req, batch

    @staticmethod
    def _prepare_decode(batch: ScheduleBatch) -> None:
        with (
            _lazy_tracking(),
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_decode",
                return_value=torch.tensor([3], dtype=torch.int64),
            ),
            patch(
                "sglang.srt.mem_cache.decode_tracking.resolve_request_track_slots",
                side_effect=lambda pool, rows, reqs: SimpleNamespace(
                    positions=[req.kv.mamba_next_track_idx for req in reqs],
                    indices=None,
                ),
            ),
            patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor),
        ):
            batch.prepare_for_decode()

    def test_decode_boundary_clears_its_track_mask_bit(self):
        for took in (True, False):
            with self.subTest(took=took):
                req, batch = self._make_lazy_batch(took)
                self._prepare_decode(batch)
                self.assertEqual(batch.decode_tracking.boundaries.mask, (took,))
                self.assertEqual(batch.mamba_track_mask.tolist(), [took])
                self.assertEqual(req.kv.mamba_next_track_idx, 1 if took else 0)
                self.assertEqual(req.kv.mamba_last_track_seqlen, TRACK_INTERVAL)

    def test_a_boundary_without_a_second_slot_drops_the_checkpoint(self):
        """The boundary wrote no snapshot, so its result drops the checkpoint
        an interval back and retirement keeps only the window."""
        req, batch = self._make_lazy_batch(took=False)
        self._prepare_decode(batch)
        # _prepare_decode patches out alloc_for_decode, which commits the row.
        req.kv.allocate_decode(1)
        with _lazy_tracking():
            _make_processor().process_batch_result_decode(batch, _make_result())
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
        self.assertEqual(
            _retired_up_to(req, 2 * TRACK_INTERVAL), 2 * TRACK_INTERVAL - WINDOW
        )

    def test_spec_crossing_plans_no_write_and_drops_the_checkpoint(self):
        req, batch = self._make_lazy_batch(took=False)
        batch.decode_tracking = plan_verify_tracking(batch, TRACK_INTERVAL, max_span=2)
        self.assertEqual(batch.decode_tracking.positions, (-1,))

        batch.spec_algorithm = SimpleNamespace(is_none=lambda: False)
        req.output_ids = [3] * (2 * TRACK_INTERVAL + 1 - len(req.origin_input_ids))
        result = _make_result()
        result.num_correct_drafts_per_req_cpu = [1]
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer_lazy",
            mamba_track_interval=TRACK_INTERVAL,
            _mamba_cache_chunk_size=TRACK_INTERVAL,
        ):
            settle_decode_tracking(
                _make_processor().tree_cache,
                req,
                batch,
                0,
                verify=VerifyProgress.from_result(req, result, 0),
            )
        self.assertEqual(req.kv.mamba_ping_pong_track_buffer.tolist(), [10, -1])
        self.assertEqual(req.kv.mamba_next_track_idx, 0)
        self.assertEqual(req.kv.mamba_last_track_idx, 0)
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
        self.assertEqual(
            _retired_up_to(req, 2 * TRACK_INTERVAL), 2 * TRACK_INTERVAL - WINDOW
        )

    def test_finished_verify_requires_an_intact_keep_slot(self):
        with get_context().override_server_args(
            mamba_radix_cache_strategy="extra_buffer_lazy",
            mamba_track_interval=TRACK_INTERVAL,
            _mamba_cache_chunk_size=TRACK_INTERVAL,
        ):
            for position, expected in (
                (None, False),
                (0, False),
                (-1, True),
                (1, True),
            ):
                with self.subTest(position=position):
                    req, batch = self._make_lazy_batch(took=False)
                    if position == 1:
                        req.kv.mamba_ping_pong_track_buffer = torch.tensor([10, 11])
                        req.kv.mamba_ping_pong_empty = [False, False]
                    req.finished_reason = FINISH_LENGTH(length=1)
                    batch.decode_tracking = (
                        None if position is None else DecodeTracking((position,))
                    )
                    checkpoint = settle_decode_tracking(
                        batch.tree_cache,
                        req,
                        batch,
                        0,
                        verify=VerifyProgress(
                            start=2 * TRACK_INTERVAL - 1,
                            end=2 * TRACK_INTERVAL,
                            device_end=2 * TRACK_INTERVAL,
                        ),
                    )
                    self.assertEqual(checkpoint, expected)
                    self.assertEqual(req.skip_radix_cache_insert, not expected)

    def test_eviction_frees_the_slot_before_skipping(self):
        for spec in (False, True):
            with self.subTest(spec=spec):
                req, batch = self._make_lazy_batch(took=False)
                free_slots = []
                evicted = []
                allocator = batch.token_to_kv_pool_allocator
                allocator.storage.take_tracking_slot = lambda req, position: bool(
                    free_slots and free_slots.pop()
                )
                allocator.state.slots.slots_fit = lambda count: count <= len(free_slots)
                batch.tree_cache = SimpleNamespace(
                    page_size=TRACK_INTERVAL,
                    supports_mamba=lambda: True,
                    evict_for_alloc=lambda demand: (
                        evicted.append(demand.state_slots),
                        free_slots.extend([True] * demand.state_slots),
                    ),
                )
                if spec:
                    batch.decode_tracking = plan_verify_tracking(
                        batch, TRACK_INTERVAL, max_span=2
                    )
                    self.assertEqual(batch.decode_tracking.positions, (1,))
                else:
                    self._prepare_decode(batch)
                    self.assertEqual(batch.decode_tracking.boundaries.mask, (True,))
                    self.assertEqual(req.kv.mamba_next_track_idx, 1)
                self.assertEqual(evicted, [1])


class TestMambaMixedDecodeRowAtBoundary(unittest.TestCase):
    """A decode row of a mixed forward is not tracked (`mix_with_running`), so
    a track boundary it reaches writes no snapshot."""

    @staticmethod
    def _mixed_batch(req, decode):
        batch = ScheduleBatch(
            reqs=[req],
            forward_mode=ForwardMode.MIXED,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            token_to_kv_pool_allocator=decode.token_to_kv_pool_allocator,
        )
        batch.decoding_reqs = [req]
        # The decode row's one new row reaches the boundary.
        batch.prefix_lens = [2 * TRACK_INTERVAL - 1]
        batch.extend_lens = [1]
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor([4]),
        )
        return batch, result

    def test_the_boundary_drops_the_checkpoint(self):
        req, decode = TestMambaLazyBoundaryWithoutSlot._make_lazy_batch(took=False)
        batch, result = self._mixed_batch(req, decode)
        with _lazy_tracking():
            _make_processor().process_batch_result_prefill(batch, result)
        self.assertIsNone(req.kv.mamba_last_track_seqlen)
        self.assertEqual(
            _retired_up_to(req, 2 * TRACK_INTERVAL), 2 * TRACK_INTERVAL - WINDOW
        )

    def test_without_decode_tracking_the_prompt_checkpoint_stays(self):
        req, decode = TestMambaLazyBoundaryWithoutSlot._make_lazy_batch(took=False)
        checkpoint = req.kv.mamba_last_track_seqlen
        batch, result = self._mixed_batch(req, decode)
        with _lazy_tracking(disable_mamba_decode_tracking=True):
            processor = _make_processor()
            processor.process_batch_result_prefill(batch, result)
        self.assertEqual(req.kv.mamba_last_track_seqlen, checkpoint)


class _StatePoolCache:
    """A cache with a separate state pool whose `evict_for_alloc` evicts the
    shortfall by the real `UnifiedRadixCache.evict_pool_shortfalls`."""

    evict_pool_shortfalls = UnifiedRadixCache.evict_pool_shortfalls
    _demand_by_type = UnifiedRadixCache._demand_by_type

    def __init__(self, free_slots, cached):
        self.free_slots = free_slots
        self.cached = cached
        self.evicted = []
        self.tree_components = (BASE_COMPONENT_TYPE, ComponentType.MAMBA)

    def supports_mamba(self):
        return True

    def slot_id(self, kind):
        if kind is TREE_TOKEN:
            return BASE_COMPONENT_TYPE
        return ComponentType.MAMBA if kind is TREE_STATE else None

    def _window_sub_pools_by_slot(self):
        return {}

    def _pool_available(self, component_type):
        if component_type == ComponentType.MAMBA:
            return len(self.free_slots)
        return 1 << 20

    def _evict(self, params, *, demand):
        n = min(params.mamba_num, self.cached)
        self.cached -= n
        self.evicted.append(n)
        self.free_slots.extend([True] * n)

    def evict_for_alloc(self, demand):
        return self.evict_pool_shortfalls(demand)


class TestTrackingSlotsAskTheWholeDemand(unittest.TestCase):
    def test_some_slots_free_evicts_only_the_shortfall_and_takes_all(self):
        """With two of four slots free, reclaim is asked for all four, evicts
        the two missing, and every candidate gets a slot."""
        free_slots = [True, True]
        cache = _StatePoolCache(free_slots, cached=8)
        storage = SimpleNamespace(
            take_tracking_slot=lambda req, pos: bool(free_slots and free_slots.pop())
        )
        state = SimpleNamespace(
            slots=SimpleNamespace(slots_fit=lambda count: count <= len(free_slots))
        )
        candidates = [(object(), i) for i in range(4)]
        taken = alloc_tracking_slots(storage, state, candidates, cache)
        self.assertEqual(cache.evicted, [2])
        self.assertEqual(taken, [True, True, True, True])


if __name__ == "__main__":
    unittest.main()
