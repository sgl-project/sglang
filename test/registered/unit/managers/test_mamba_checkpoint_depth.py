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
from sglang.srt.configs.mamba_utils import SnapshotGrid
from sglang.srt.layers.attention.mamba.prefill_track_metadata import (
    build_prefill_track_metadata,
    build_prefill_track_plan,
    encode_track_seqlen,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.prefill_checkpoint import (
    PrefillCheckpoint,
    prepare_checkpoint,
    prepare_prefill_checkpoints,
)
from sglang.srt.mem_cache.prefill_plan import (
    GridPolicy,
    PrefillCuts,
    prefill_alignment,
)
from sglang.srt.mem_cache.unified_cache.components.mamba import (
    branching_checkpoint_depth,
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
    level: int = 3,
    is_swa: bool = False,
    disaggregation_mode: str | None = None,
    previous_track_seqlen: int | None = None,
    next_idx: int = 0,
    share_history: bool = False,
    branch: int | None = None,
    remaining: int = 0,
    state_chunk_size: int = CHUNK,
    cache_chunk_size: int = CHUNK,
) -> tuple[PrefillCheckpoint, Req]:
    """Run one extend through the tracker; return its track entry and the request."""
    server_args = ServerArgs(
        model_path="dummy",
        page_size=CHUNK,
        hybrid_cache_checkpoints_level=level,
        disaggregation_mode=disaggregation_mode,
    )
    # The property would otherwise load the HF config for the dummy model.
    server_args._mamba_cache_chunk_size = cache_chunk_size
    set_global_server_args_for_scheduler(server_args)

    sampling_params = SamplingParams(max_new_tokens=1)
    sampling_params.normalize(None)
    req = Req(
        rid="req",
        origin_input_text="",
        origin_input_ids=array("q", [1] * (prefix_len + extend_len + remaining)),
        sampling_params=sampling_params,
        vocab_size=128,
    )
    req.prefix_len = prefix_len
    req.extend_end = prefix_len + extend_len
    req.kv.mamba_next_track_idx = next_idx
    req.kv.mamba_last_track_seqlen = previous_track_seqlen
    req.kv.mamba_last_track_idx = 1 - next_idx
    req.refresh_fill_ids()
    req.mamba_branching_seqlen = branch
    req.shares_history = share_history

    pool = MagicMock()
    pool.get_mamba_ping_pong_other_idx.return_value = 1 - next_idx
    with patch(
        "sglang.srt.mem_cache.prefill_checkpoint.get_parallel",
        return_value=SimpleNamespace(dcp_enabled=dcp_enabled),
    ):
        entry = prepare_checkpoint(
            req,
            tree_page=tree_page,
            is_swa=is_swa,
            snapshots=SnapshotGrid(state_chunk_size),
            pool=pool,
            allocator=SimpleNamespace(storage=None),
        )
    return entry, req


def _track_seqlen(**kwargs) -> int | None:
    """The donated depth of one extend, or None when it donates no checkpoint."""
    entry, req = _prepare_extend(**kwargs)
    if entry.depth is None:
        assert req.kv.mamba_last_track_seqlen is None
        return None
    return req.kv.mamba_last_track_seqlen


class TestMambaCheckpointDepth(unittest.TestCase):
    def test_single_grid_tail_preserves_the_previous_chunks_checkpoint(self):
        """The final chunk must not overwrite the only state shared by the next turn."""
        for page, dcp in ((64, False), (256, True)):
            with self.subTest(page=page, dcp=dcp):
                entry, req = _prepare_extend(
                    tree_page=page,
                    prefix_len=20480,
                    extend_len=page,
                    level=2,
                    dcp_enabled=dcp,
                    previous_track_seqlen=20480,
                )
                self.assertIsNone(entry.depth)
                self.assertEqual(req.kv.mamba_last_track_seqlen, 20480)
                self.assertEqual(req.kv.mamba_last_track_idx, 1)
                self.assertEqual(req.kv.mamba_next_track_idx, 0)
        for overrides in (
            {"level": 3},
            {"is_swa": True},
            {"disaggregation_mode": "prefill"},
            {"previous_track_seqlen": 20416},
        ):
            with self.subTest(overrides=overrides):
                args = dict(
                    tree_page=64,
                    prefix_len=20480,
                    extend_len=64,
                    level=2,
                    previous_track_seqlen=20480,
                )
                args.update(overrides)
                entry, req = _prepare_extend(**args)
                self.assertIsNotNone(entry.depth)
                self.assertEqual(req.kv.mamba_last_track_seqlen, 20544)

    def test_grid_aligned_prompt_keeps_a_state_before_its_last_token(self):
        """A chat template changes the prompt's last token on the next turn;
        a state at the full prompt length cannot serve that shared prefix."""
        for page, dcp, expected in ((64, False, 20416), (256, True, 20224)):
            with self.subTest(page=page, dcp=dcp):
                entry, req = _prepare_extend(
                    tree_page=page,
                    prefix_len=16384,
                    extend_len=4096,
                    level=2,
                    dcp_enabled=dcp,
                )
                self.assertIsNotNone(entry.depth)
                self.assertEqual(req.kv.mamba_last_track_seqlen, expected)
                self.assertEqual(
                    encode_track_seqlen(entry, req, snapshots=SnapshotGrid(CHUNK)),
                    expected + 1,
                )

    def test_prompt_end_shift_preserves_other_checkpoint_contracts(self):
        cases = (
            ({"level": 3}, 20480),
            ({"is_swa": True}, 20480),
            ({"disaggregation_mode": "prefill"}, 20480),
            ({"remaining": 4096}, 20480),
            ({"extend_len": 64}, 16448),
            ({"branch": 18432, "remaining": 64}, 18432),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                args = dict(tree_page=64, prefix_len=16384, extend_len=4096, level=2)
                args.update(overrides)
                self.assertEqual(_track_seqlen(**args), expected)

    def test_donated_depth_matches_the_selected_state(self):
        # A fork displaces the tail only if another checkpoint fits.
        # The final state and an interior snapshot can have the same depth.
        branch = branching_checkpoint_depth(192, 0, 128)
        for extend, rest, depth, wire, source in (
            (256, 0, 256, 256, None),
            (320, 127, 256, 257, 4),
            (320, 128, 128, 129, 2),
        ):
            with self.subTest(extend=extend, rest=rest):
                row, req = _prepare_extend(
                    tree_page=128,
                    prefix_len=0,
                    extend_len=extend,
                    branch=branch,
                    remaining=rest,
                )
                self.assertEqual(req.kv.mamba_last_track_seqlen, depth)
                length = encode_track_seqlen(row, req, snapshots=SnapshotGrid(CHUNK))
                self.assertEqual(length, wire)
                plan = build_prefill_track_plan(
                    [True], [length], [extend], [0], CHUNK, mamba2=False
                )
                self.assertEqual(plan.final_rows, [0] if source is None else [])
                self.assertEqual(plan.h_src, [] if source is None else [source])

    def test_branch_after_unaligned_row_uses_the_flat_mamba2_offset(self):
        branch = branching_checkpoint_depth(576, 0, 512)
        row, req = _prepare_extend(
            tree_page=512,
            prefix_len=0,
            extend_len=1280,
            branch=branch,
            remaining=512,
            state_chunk_size=256,
            cache_chunk_size=256,
        )
        self.assertEqual(req.kv.mamba_last_track_seqlen, 512)
        length = encode_track_seqlen(row, req, snapshots=SnapshotGrid(256))
        self.assertEqual(length, 513)
        plan = build_prefill_track_plan(
            [False, True], [-1, length], [37, 1280], [0, 0], 256, mamba2=True
        )
        self.assertEqual(plan.recompute_rows, [1])
        self.assertEqual(plan.recompute_end_locs, [37 + 512])
        self.assertEqual(plan.h_src, [])

    def test_same_depth_selects_different_rows_for_different_model_chunks(self):
        # The 512-token tree page ends 128 tokens before the extend does.
        # Only a 256-token state chunk leaves that page as the last snapshot.
        for chunk, wire in ((64, 577), (256, 704)):
            with (
                self.subTest(chunk=chunk),
                get_context().override_server_args(
                    disable_radix_cache=False,
                    mamba_radix_cache_strategy="extra_buffer",
                    _mamba_cache_chunk_size=CHUNK,
                ),
            ):
                req = Req("r", None, array("q", [1] * 704), SamplingParams())
                req.prefix_len = 64
                req.extend_end = 704
                req.kv.mamba_next_track_idx = 0
                batch = prepare_prefill_checkpoints(
                    [req],
                    tree_cache=SimpleNamespace(
                        page_size=512, supports_swa=lambda: False
                    ),
                    model_config=SimpleNamespace(
                        hf_text_config=SimpleNamespace(mamba_chunk_size=chunk)
                    ),
                    pool=SimpleNamespace(get_mamba_ping_pong_other_idx=lambda i: 1 - i),
                    allocator=SimpleNamespace(storage=None),
                )
                self.assertEqual(batch.rows[0].depth, 576)
                metadata = build_prefill_track_metadata(
                    batch, [req], torch.device("cpu"), indices=torch.tensor([0])
                )
                self.assertEqual(metadata.seqlens_cpu, [wire])
                self.assertEqual(metadata.seqlens.tolist(), [wire])

    def test_branch_in_partial_state_chunk(self):
        """Synthetic fork below the tree grid exercises the selector's open
        upper bound independently of the tree's branch rounding."""
        for remaining, expected in ((511, 512), (512, 576)):
            with self.subTest(remaining=remaining):
                row, req = _prepare_extend(
                    tree_page=512,
                    prefix_len=0,
                    extend_len=640,
                    branch=576,
                    remaining=remaining,
                    state_chunk_size=256,
                )
                self.assertEqual(row.depth, expected)
                self.assertEqual(req.kv.mamba_last_track_seqlen, expected)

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

    def _floor(self, trunc_len: int, remaining: int, grid: int = CHUNK) -> int:
        return PrefillCuts(page_size=CHUNK, grid=grid).continuation_length(
            trunc_len, remaining
        )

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
            return prefill_alignment(None, 1)

    def test_dcp_extra_buffer_uses_the_chunk_grid(self):
        self.assertEqual(self._published_grid(dcp_size=2), CHUNK)
        self.assertEqual(
            self._floor(100, 8192, grid=self._published_grid(dcp_size=2)), 64
        )

    def test_dcp_folds_the_chunk_into_truncation_alignment(self):
        scheduler = object.__new__(Scheduler)
        scheduler.tree_cache = None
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
                self.assertEqual(prefill_alignment(tree, 1), CHUNK)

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
            return prefill_alignment(tree, 1)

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

    def test_checkpoint_grid_priority_with_deterministic_prefill(self):
        tree = self._window_tree()
        tree.page_size = 4 * CHUNK
        tree.supports_mamba.return_value = True
        tree.disable = False
        # A relative checkpoint lets the window retire. With DCP the tree
        # page is absolute, but deterministic kernels still need a whole chunk.
        for dcp, deterministic, grid, policy in (
            (1, True, tree.page_size, GridPolicy.RESERVE_ONE),
            (2, True, CHUNK, GridPolicy.REQUIRED),
            (2, False, CHUNK, GridPolicy.PREFERRED),
        ):
            with (
                self.subTest(dcp=dcp, deterministic=deterministic),
                get_context().override_server_args(
                    disable_radix_cache=False,
                    mamba_radix_cache_strategy="extra_buffer",
                    dcp_size=dcp,
                    enable_unified_memory=True,
                    enable_deterministic_inference=deterministic,
                    _mamba_cache_chunk_size=CHUNK,
                ),
            ):
                cuts = PrefillCuts.for_cache(tree, page_size=CHUNK, exact_fill=False)
                self.assertEqual(prefill_alignment(tree, 1), grid)
                self.assertEqual((cuts.grid, cuts.policy), (grid, policy))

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
        from sglang.srt.managers.schedule_policies.planner import (
            ForcedChunkSkip,
            SchedulePlanner,
        )
        from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
            ShortestPrefillFirstRanker,
        )
        from sglang.srt.mem_cache.prefill_checkpoint import prefill_checkpoint_boundary

        # The chunk reservation reads the encoder replay flag.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        planner = object.__new__(SchedulePlanner)
        planner.tree_cache = SimpleNamespace(staged_storage_prefix_end=lambda handle: 0)
        planner.ranker = ShortestPrefillFirstRanker(planner.tree_cache, 0.0)
        planner._forced_skip = ForcedChunkSkip(0.0)
        cuts = PrefillCuts(page_size=CHUNK, grid=CHUNK, policy=GridPolicy.RESERVE_ONE)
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
            limit = cuts.continuation_limit(
                chunked,
                remaining=remaining,
                available=64,
                requested=chunk_tokens,
                alignment=None,
            )
            chunk = cuts.continuation_length(limit, remaining)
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
        chunked.prefix_len = prompt - 40
        self.assertEqual(
            cuts.continuation_limit(
                chunked, remaining=40, available=64, requested=32, alignment=None
            ),
            40,
        )
        self.assertEqual(
            PrefillCuts(page_size=CHUNK).continuation_limit(
                chunked, remaining=4096, available=64, requested=32, alignment=None
            ),
            32,
        )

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
        self.assertIsNotNone(entry.depth)
        wire = encode_track_seqlen(entry, req, snapshots=SnapshotGrid(CHUNK))
        self.assertEqual(wire, exact_track_seqlen(768))
        self.assertEqual(entry.depth, 768)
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
                self.assertIsNotNone(entry.depth)
                self.assertEqual(entry.position, next_idx)
                self.assertEqual(req.kv.mamba_next_track_idx, 1 - next_idx)


if __name__ == "__main__":
    unittest.main()
