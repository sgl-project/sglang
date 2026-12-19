"""The donated mamba checkpoint depth must land on the tree page.

DCP widens the tree page past the mamba chunk grid. A checkpoint picked on the
finer grid names a depth no radix node can carry, so it gets attached to the
preceding node and a later request resumes from a state that already covers
tokens past that node. The same happens when the depth is measured from a
prefix that a chunked prefill left on the scheduler page but off the widened
tree page: 64 + 512 = 576 is no 512-page boundary, and the finished request
then frees two kv-row segments that share the page holding 576.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import torch

from sglang.kernels.ops.mamba.sconv_tracking import (
    exact_track_seqlen,
    track_window_ends,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    _MambaRadixCacheV2TrackEntry,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import (
    PrefillAdder,
    mamba_prefill_chunk_grid,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import (
    ServerArgs,
    set_global_server_args_for_scheduler,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CHUNK = 64


def _prepare_extend(
    *,
    tree_page: int,
    prefix_len: int,
    extend_len: int,
    dcp_enabled: bool = False,
    next_idx: int = 0,
    share_history: bool = False,
    prompt_len: int | None = None,
    output_len: int = 0,
    branching_seqlen: int | None = None,
    bidir_prefix_len: int = -1,
    enable_storage: bool = False,
    host_memory_mode: str = "cache",
    supports_swa: bool = False,
) -> tuple[_MambaRadixCacheV2TrackEntry, Req]:
    """Run one extend through the tracker; return its track entry and the request."""
    server_args = ServerArgs(model_path="dummy", page_size=CHUNK)
    # The property would otherwise load the HF config for the dummy model.
    server_args._mamba_cache_chunk_size = CHUNK
    set_global_server_args_for_scheduler(server_args)

    sampling_params = SamplingParams(max_new_tokens=1)
    sampling_params.normalize(None)
    total_prompt_len = prefix_len + extend_len if prompt_len is None else prompt_len
    req = Req(
        rid="req",
        origin_input_text="",
        origin_input_ids=array("q", [1] * total_prompt_len),
        sampling_params=sampling_params,
        vocab_size=128,
    )
    req.output_ids = [1] * output_len
    req.full_untruncated_fill_ids = array("q", [1] * (total_prompt_len + output_len))
    req.prefix_len = prefix_len
    req.extend_end = prefix_len + extend_len
    req.kv.mamba_next_track_idx = next_idx
    req.mamba_branching_seqlen = branching_seqlen
    req.bidir_prefix_len = bidir_prefix_len
    req.shares_history = share_history

    batch = ScheduleBatch(reqs=[req])
    batch.token_to_kv_pool_allocator = SimpleNamespace(storage=None)
    batch.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(mamba_chunk_size=CHUNK)
    )
    batch.tree_cache = SimpleNamespace(
        page_size=tree_page,
        enable_storage=enable_storage,
        host_memory_mode=host_memory_mode,
        supports_swa=lambda: supports_swa,
    )
    batch.req_to_token_pool = MagicMock()
    batch.req_to_token_pool.get_mamba_ping_pong_other_idx.return_value = 1 - next_idx

    with patch(
        "sglang.srt.managers.schedule_batch.get_parallel",
        return_value=SimpleNamespace(dcp_enabled=dcp_enabled),
    ):
        entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
    return entry, req


def _track_seqlen(**kwargs) -> int | None:
    """The donated depth of one extend, or None when it donates no checkpoint."""
    entry, req = _prepare_extend(**kwargs)
    if not entry.track_mask:
        assert req.kv.mamba_last_track_seqlen is None
        return None
    return req.kv.mamba_last_track_seqlen


class TestMambaCheckpointDepth(unittest.TestCase):
    def test_widened_tree_page_moves_the_donated_depth_onto_it(self):
        # 4066 tokens past a 16384 prefix: the chunk grid would stop at 20416,
        # which a 256-token page cannot name.
        depth = _track_seqlen(
            tree_page=256,
            prefix_len=16384,
            extend_len=4066,
            dcp_enabled=True,
        )
        self.assertEqual(depth % 256, 0)
        self.assertEqual(depth, 20224)

    def test_dcp_depth_satisfies_tree_page_and_snapshot_grids(self):
        # (tree_page, prefix_len, extend_len) -> donated depth, or None when no
        # prefix-relative kernel snapshot lands on an absolute tree page.
        for tree_page, prefix_len, extend_len, expected in (
            (512, 64, 540, 512),
            (512, 448, 128, 512),
            (512, 64, 400, None),
            (512, 37, 540, None),
        ):
            with self.subTest(prefix_len=prefix_len, extend_len=extend_len):
                self.assertEqual(
                    _track_seqlen(
                        tree_page=tree_page,
                        prefix_len=prefix_len,
                        extend_len=extend_len,
                        dcp_enabled=True,
                    ),
                    expected,
                )


class TestChunkedPrefillStaysOnTheChunkGrid(unittest.TestCase):
    """The scheduler side of the same constraint.

    `test_dcp_depth_satisfies_tree_page_and_snapshot_grids` shows a prefix of
    37 donates nothing. A prefix only reaches 37 because a prefill chunk was
    cut there, and every later chunk of that request inherits the offset, so
    one unaligned cut costs the request every checkpoint it would ever donate.
    """

    def _adder(self, grid: int = CHUNK, *, strict: bool = False) -> PrefillAdder:
        adder = object.__new__(PrefillAdder)
        adder.mamba_chunk_grid = grid
        adder.strict_chunk_grid = strict
        adder.windows_retire_behind_checkpoints = strict
        return adder

    def _floor(self, trunc_len: int, remaining: int, grid: int = CHUNK) -> int:
        return self._adder(grid).floor_chunked_tokens(trunc_len, remaining)

    def test_a_cut_is_rounded_down_onto_the_grid(self):
        self.assertEqual(self._floor(100, 8192), 64)
        self.assertEqual(self._floor(8010, 100000), 8000)

    def test_the_chunk_that_finishes_the_request_may_stop_anywhere(self):
        self.assertEqual(self._floor(37, 37), 37)

    def test_a_cut_shorter_than_the_grid_still_makes_progress(self):
        # Rounding to zero would stall the request forever; the donation is
        # the cheaper thing to lose.
        self.assertEqual(self._floor(40, 8192), 40)

    def _published_grid(self, *, dcp_size: int, strategy: str = "extra_buffer") -> int:
        with get_context().override_server_args(
            disable_radix_cache=False,
            mamba_radix_cache_strategy=strategy,
            dcp_size=dcp_size,
            _mamba_cache_chunk_size=CHUNK,
        ):
            return mamba_prefill_chunk_grid()

    def test_dcp_extra_buffer_uses_the_chunk_grid(self):
        self.assertEqual(self._published_grid(dcp_size=2), CHUNK)
        self.assertEqual(
            self._floor(100, 8192, grid=self._published_grid(dcp_size=2)), 64
        )

    def test_dcp_folds_the_chunk_into_truncation_alignment(self):
        scheduler = object.__new__(Scheduler)
        scheduler.truncation_align_size = 48
        with get_context().override_server_args(
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer",
            dcp_size=2,
            _mamba_cache_chunk_size=CHUNK,
        ):
            scheduler.init_mamba_truncation_align()
        self.assertEqual(scheduler.truncation_align_size, 192)

    def test_deterministic_inference_cuts_mamba_prefill_on_the_chunk_grid(self):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        tree = create_autospec(UnifiedRadixCache, instance=True)
        tree.supports_mamba.return_value = True
        for strategy in ("extra_buffer", "no_buffer"):
            with get_context().override_server_args(
                disable_radix_cache=False,
                mamba_radix_cache_strategy=strategy,
                dcp_size=1,
                enable_deterministic_inference=True,
                _mamba_cache_chunk_size=CHUNK,
            ):
                self.assertEqual(mamba_prefill_chunk_grid(tree), CHUNK)

    def _window_tree(self, *, windows=(("swa", 512),), checkpoints=256):
        # Specced to the real cache: the grid asks only what it defines.
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        tree = create_autospec(UnifiedRadixCache, instance=True)
        tree.page_size = CHUNK
        tree.window_sub_pools.return_value = windows
        tree.window_checkpoint_interval.return_value = checkpoints
        return tree

    def _unified_grid(self, tree, *, unified=True):
        with get_context().override_server_args(
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer",
            dcp_size=1,
            enable_unified_memory=unified,
            _mamba_cache_chunk_size=CHUNK,
        ):
            return mamba_prefill_chunk_grid(tree)

    def test_unified_windows_behind_checkpoints_cut_on_the_grid(self):
        # A prefill retires its window rows behind its latest checkpoint, and
        # a chunk shorter than the grid takes none, so every cut lands on it.
        self.assertEqual(self._unified_grid(self._window_tree()), CHUNK)
        # No windows, no checkpoints (no prefix sharing), or no unified
        # memory: the cut stays where the budget put it.
        self.assertEqual(self._unified_grid(self._window_tree(windows=())), 1)
        self.assertEqual(self._unified_grid(self._window_tree(checkpoints=0)), 1)
        self.assertEqual(self._unified_grid(self._window_tree(), unified=False), 1)
        self.assertEqual(self._unified_grid(None), 1)

    def test_a_chunk_below_the_checkpoint_grid_is_refused_at_startup(self):
        scheduler = object.__new__(Scheduler)
        scheduler.truncation_align_size = None
        scheduler.tree_cache = self._window_tree()
        scheduler.chunked_prefill_size = CHUNK // 2
        with get_context().override_server_args(
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer",
            dcp_size=1,
            enable_unified_memory=True,
            _mamba_cache_chunk_size=CHUNK,
        ):
            scheduler.init_mamba_truncation_align()
            self.assertEqual(scheduler.truncation_align_size, CHUNK)
            with self.assertRaisesRegex(ValueError, "checkpoint grid"):
                scheduler.check_truncation_align_fits_chunk()

    def test_a_continuation_never_runs_below_a_strict_grid(self):
        """REGRESSION: where windows retire only behind checkpoints, a pass's
        runtime limits (here a shortest-prefill reservation) must not cut a
        continuing request below the checkpoint grid, nor starve it there."""
        from sglang.srt.managers.schedule_batch import prefill_checkpoint_boundary
        from sglang.srt.managers.schedule_policies.planner import (
            ForcedChunkSkip,
            SchedulePlanner,
        )
        from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
            ShortestPrefillFirstRanker,
        )

        # The chunk reservation reads the encoder replay flag.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        planner = object.__new__(SchedulePlanner)
        planner.tree_cache = SimpleNamespace(staged_storage_prefix_end=lambda handle: 0)
        planner.ranker = ShortestPrefillFirstRanker(planner.tree_cache, 0.0)
        planner._forced_skip = ForcedChunkSkip(0.0)
        adder = self._adder(strict=True)
        prompt, prefix, chunks = 4096, 0, []
        while prefix < prompt:
            chunked = SimpleNamespace(
                full_untruncated_fill_ids=[0] * prompt,
                prefix_len=prefix,
                arrival_processed_tokens=0,
            )
            arrival = SimpleNamespace(
                origin_input_ids=[0] * 32,
                output_ids=[],
                num_matched_prefix_tokens=0,
                cache_request_handle=None,
                arrival_processed_tokens=0,
            )
            chunk_tokens = planner.next_chunk_tokens(
                chunked, [arrival], 64, 16, processed_tokens=0
            )
            self.assertEqual(chunk_tokens, 32)
            remaining = prompt - prefix
            limit = adder.grid_continuation_limit(chunk_tokens, remaining)
            chunk = adder.floor_chunked_tokens(min(remaining, limit), remaining)
            chunks.append(chunk)
            prefix += chunk
        self.assertEqual(set(chunks), {64})
        self.assertTrue(
            all(
                prefill_checkpoint_boundary(i * 64, 64, CHUNK) is not None
                for i in range(len(chunks))
            )
        )
        # The last chunk may be shorter; without the strict grid the cut stays.
        self.assertEqual(adder.grid_continuation_limit(32, 40), 40)
        self.assertEqual(self._adder().grid_continuation_limit(32, 4096), 32)

    def test_every_chunk_of_a_cut_up_request_can_still_donate(self):
        # Walk a 100k prompt through chunks the scheduler cut to whatever the
        # shared prefill budget had left, and check each one donates.
        prefix_len, total = 0, 100_000
        for budget in (8192, 5000, 8192, 3333, 8192, 777):
            trunc_len = self._floor(budget, total - prefix_len)
            self.assertIsNotNone(
                _track_seqlen(
                    tree_page=256,
                    prefix_len=prefix_len,
                    extend_len=trunc_len,
                    dcp_enabled=True,
                ),
                f"no donation at {prefix_len=} {trunc_len=}",
            )
            prefix_len += trunc_len


class TestStreamingTurnSharesOnThePageGrid(unittest.TestCase):
    """A turn that publishes its session's KV starts off the page grid, so it
    saves its state at the last page boundary the extend crosses, exactly."""

    def test_a_turn_off_the_grid_tracks_the_last_page_boundary_exactly(self):
        # Tokens 300..879 on a 256-token page: the boundary is 768.
        entry, req = _prepare_extend(
            tree_page=256, prefix_len=300, extend_len=579, share_history=True
        )
        self.assertTrue(entry.track_mask)
        self.assertEqual(entry.track_seqlen, exact_track_seqlen(768))
        self.assertEqual(entry.track_seqlen, -770)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 768)

    def test_a_boundary_less_than_a_state_chunk_into_the_extend_tracks_nothing(self):
        # 500..570 crosses 512 only 12 tokens in: the conv state there is not
        # inside the extend.
        self.assertIsNone(
            _track_seqlen(
                tree_page=256, prefix_len=500, extend_len=70, share_history=True
            )
        )

    def test_a_tracked_window_ends_at_the_last_chunk_or_the_exact_depth(self):
        # Rows: on the chunk grid, tracks nothing, grid with a prefix, exact depth.
        ends = track_window_ends(
            track_seqlens=torch.tensor([200, -1, 879, exact_track_seqlen(768)]),
            prefix_lens=torch.tensor([0, 1000, 300, 300]),
            chunk_size=CHUNK,
        )
        self.assertEqual(ends.tolist(), [192, -1024, 576, 468])


class TestMambaTrackPosition(unittest.TestCase):
    def test_track_position_is_taken_before_the_ping_pong_swap(self):
        # prepare_for_extend gathers the slot id at this position; the read it
        # replaced took buffer[mamba_next_track_idx] before the boundary swap.
        for next_idx in (0, 1):
            with self.subTest(next_idx=next_idx):
                entry, req = _prepare_extend(
                    tree_page=CHUNK, prefix_len=0, extend_len=96, next_idx=next_idx
                )
                self.assertTrue(entry.track_mask)
                self.assertEqual(entry.track_position, next_idx)
                self.assertEqual(req.kv.mamba_next_track_idx, 1 - next_idx)


class TestHiCacheBufferOnlyNearTailCheckpoint(unittest.TestCase):
    """Under HiCache buffer_only external storage, a grid-aligned final extend
    steps back one checkpoint grid so identical-prompt cold reloads stay within
    the input_len - 1 reuse cap."""

    def test_final_grid_aligned_extend_steps_back_one_grid(self):
        entry, req = _prepare_extend(
            tree_page=1,
            prefix_len=28672,
            extend_len=4096,
            enable_storage=True,
            host_memory_mode="buffer_only",
        )
        self.assertTrue(entry.track_mask)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 32704)
        # _force_track_h adds 1 so SSM reads intermediate h while conv floors
        # back to the exact same 32704 boundary (4032 tokens into the extend).
        self.assertEqual(entry.track_seqlen, 32705)
        ends = track_window_ends(
            track_seqlens=torch.tensor([entry.track_seqlen]),
            prefix_lens=torch.tensor([28672]),
            chunk_size=CHUNK,
        )
        self.assertEqual(ends.tolist(), [4032])

    def test_second_wave_single_grid_final_extend_preserves_prompt_end(self):
        # Resuming from 32704 to 32768 leaves no strictly interior grid point,
        # so the second wave naturally preserves the prompt-end 32768 state.
        entry, req = _prepare_extend(
            tree_page=1,
            prefix_len=32704,
            extend_len=64,
            enable_storage=True,
            host_memory_mode="buffer_only",
        )
        self.assertTrue(entry.track_mask)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 32768)
        self.assertEqual(entry.track_seqlen, 32768)

    def test_coarser_tree_page_steps_back_by_checkpoint_grid(self):
        entry, req = _prepare_extend(
            tree_page=128,
            prefix_len=28672,
            extend_len=4096,
            enable_storage=True,
            host_memory_mode="buffer_only",
        )
        self.assertTrue(entry.track_mask)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 32640)
        self.assertEqual(entry.track_seqlen, 32641)

    def test_unchanged_for_intermediate_chunk_and_unaligned_prompt(self):
        # Intermediate chunk of a longer prompt stays on its chunk boundary.
        self.assertEqual(
            _track_seqlen(
                tree_page=1,
                prefix_len=0,
                extend_len=4096,
                prompt_len=32768,
                enable_storage=True,
                host_memory_mode="buffer_only",
            ),
            4096,
        )
        # Non-grid-aligned prompt already has 32768 <= input_len - 1.
        self.assertEqual(
            _track_seqlen(
                tree_page=1,
                prefix_len=28672,
                extend_len=4098,
                enable_storage=True,
                host_memory_mode="buffer_only",
            ),
            32768,
        )

    def test_unchanged_outside_buffer_only_storage_or_with_guards(self):
        cases = [
            dict(enable_storage=False, host_memory_mode="buffer_only"),
            dict(enable_storage=True, host_memory_mode="cache"),
            dict(
                enable_storage=True,
                host_memory_mode="buffer_only",
                bidir_prefix_len=32768,
            ),
            dict(
                enable_storage=True,
                host_memory_mode="buffer_only",
                supports_swa=True,
            ),
        ]
        for kwargs in cases:
            with self.subTest(**kwargs):
                self.assertEqual(
                    _track_seqlen(
                        tree_page=1, prefix_len=28672, extend_len=4096, **kwargs
                    ),
                    32768,
                )

    def test_branch_checkpoint_takes_precedence(self):
        entry, req = _prepare_extend(
            tree_page=1,
            prefix_len=28672,
            extend_len=4096,
            prompt_len=32768,
            output_len=64,
            branching_seqlen=30016,
            enable_storage=True,
            host_memory_mode="buffer_only",
        )
        self.assertTrue(entry.track_mask)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 30016)
        self.assertEqual(entry.track_seqlen, 30017)


if __name__ == "__main__":
    unittest.main()
