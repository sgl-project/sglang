"""Unit tests for the DP-attention MLP-sync pad/unpad round-trip.

``prepare_mlp_sync_batch`` pads per-request tensors (positions / seq_lens /
req_pool_indices) by appending dummy rows after the real ones so all DP ranks
agree on tensor shapes. ``post_forward_mlp_sync_batch`` must slice them back so
post-forward consumers — seeded sampling (which asserts positions rows ==
sampling rows), ngram token-table updates — never see the padding.

Pure dataclass logic — CPU only.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers import dp_attention
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.moe import mega_moe_flydsl
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.managers.scheduler_components.dp_attn import MLPSyncBatchInfo
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
    EAGLEDraftExtendCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _mock_model_runner(seq_len_fill_value: int = 1) -> MagicMock:
    runner = MagicMock()
    runner.attn_backend.get_cuda_graph_seq_len_fill_value.return_value = (
        seq_len_fill_value
    )
    return runner


def _logits_output(num_rows: int) -> SimpleNamespace:
    return SimpleNamespace(
        next_token_logits=torch.randn(num_rows, 16),
        hidden_states=None,
        mm_input_embeds=None,
    )


class TestMlpSyncPadUnpad(CustomTestCase):
    def test_idle_rank_does_not_index_dummy_last_token(self):
        # MLP-sync turns an idle rank into a dummy zero-token EXTEND batch.
        empty = torch.empty(0, dtype=torch.int64)
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=empty,
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([0]),
            out_cache_loc=empty,
            seq_lens_sum=0,
            positions=empty,
            extend_seq_lens=torch.tensor([0]),
            extend_seq_lens_cpu=[0],
            _original_forward_mode=ForwardMode.IDLE,
            _original_batch_size=0,
        )
        hidden = torch.empty(0, 4)
        pruned, *_ = LogitsProcessor._get_pruned_states(
            None, hidden, None, None, LogitsMetadata.from_forward_batch(batch)
        )
        self.assertEqual(pruned.shape, (0, 4))
        # Attention and MLP execution still use the padded mode.
        self.assertEqual(batch.forward_mode, ForwardMode.EXTEND)

    def test_init_mlp_sync_metadata_scales_speculative_request_width(self):
        spec_info = SimpleNamespace(
            num_tokens_per_req=4,
            num_tokens_for_logprob_per_req=2,
        )
        fb = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            input_ids=torch.arange(8),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([5, 6]),
            out_cache_loc=torch.arange(8),
            seq_lens_sum=11,
            positions=torch.arange(8),
            spec_info=spec_info,
        )
        batch = SimpleNamespace(
            global_num_tokens=[2, 0, 3],
            global_num_tokens_for_logprob=[2, 0, 3],
            can_run_decode_cuda_graph=True,
            can_run_dp_draft_cuda_graph=False,
            dp_spec_prefill_coordination_applied=False,
        )

        fb.init_mlp_sync_metadata(batch, torch.device("cpu"))

        self.assertEqual(fb.original_global_num_tokens_cpu, [2, 0, 3])
        self.assertEqual(fb.global_num_tokens_cpu, [8, 0, 12])
        self.assertEqual(fb.global_num_tokens_for_logprob_cpu, [4, 0, 6])
        torch.testing.assert_close(fb.global_num_tokens_gpu, torch.tensor([8, 0, 12]))
        torch.testing.assert_close(
            fb.global_num_tokens_for_logprob_gpu, torch.tensor([4, 0, 6])
        )
        self.assertTrue(fb.can_run_decode_cuda_graph)
        self.assertFalse(fb.can_run_dp_draft_cuda_graph)

    def test_draft_graph_gate_has_an_independent_dp_vote(self):
        sync_info = MLPSyncBatchInfo(
            num_dp_ranks=1,
            tp_size=1,
            cp_size=1,
            num_tokens=1,
            num_tokens_for_logprob=1,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=False,
            can_run_prefill_cuda_graph=False,
            is_extend_in_batch=False,
            local_can_run_tbo=True,
            local_forward_mode=ForwardMode.DECODE.value,
            prefill_cuda_graph_max_prefix_len=128,
        )

        local = sync_info._get_local_tensor(device="cpu")
        fallback = sync_info._get_fallback_tensor(device="cpu")

        self.assertEqual(local[2].item(), 1)
        self.assertEqual(local[7].item(), 128)
        self.assertEqual(local[8].item(), 0)
        # Idle/inactive ranks stay permissive; an active incompatible rank wins
        # through the all-gathered min reduction.
        self.assertEqual(fallback[7].item(), 0)
        self.assertEqual(fallback[8].item(), 1)

    def test_draft_only_gate_does_not_disable_draft_extend_graph(self):
        draft_runner = object.__new__(EAGLEDraftCudaGraphRunner)
        draft_extend_runner = object.__new__(EAGLEDraftExtendCudaGraphRunner)
        for runner in (draft_runner, draft_extend_runner):
            runner.require_mlp_tp_gather = False
            runner.require_mlp_sync = True
            runner.disable_padding = False
            runner.captured_req_width = 1
            runner.max_bs = 8

        forward_batch = SimpleNamespace(
            spec_info=SimpleNamespace(num_tokens_per_req=1),
            batch_size=1,
            seq_lens=torch.ones(1),
            can_run_decode_cuda_graph=True,
            can_run_dp_draft_cuda_graph=False,
        )

        self.assertFalse(draft_runner.can_run_graph(forward_batch))
        self.assertTrue(draft_extend_runner.can_run_graph(forward_batch))

    def test_dp_cuda_graph_batch_size_uses_raw_request_counts(self):
        fb = SimpleNamespace(original_global_num_tokens_cpu=[3, 11, 7])
        self.assertEqual(DecodeCudaGraphRunner._max_dp_batch_size(fb), 11)

        fb.original_global_num_tokens_cpu = None
        with self.assertRaisesRegex(RuntimeError, "raw per-rank request counts"):
            DecodeCudaGraphRunner._max_dp_batch_size(fb)

    def test_decode_post_forward_unpads_per_request_tensors(self):
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=3,
            input_ids=torch.tensor([11, 12, 13]),
            req_pool_indices=torch.tensor([5, 6, 7]),
            seq_lens=torch.tensor([7, 8, 9]),
            out_cache_loc=torch.tensor([0, 1, 2]),
            seq_lens_sum=24,
            positions=torch.tensor([6, 7, 8]),
            seq_lens_cpu=torch.tensor([7, 8, 9]),
            lora_ids=[None, None, None],
        )
        # Mirror the decode arm of prepare_mlp_sync_batch: record the original
        # batch size, adopt the synced (padded) one, then pad the inputs.
        padded = 5
        fb._original_batch_size = fb.batch_size
        fb.batch_size = padded
        fb._pad_inputs_to_size(_mock_model_runner(), num_tokens=padded, bs=padded)

        # Padding appends dummy rows after the real ones.
        self.assertEqual(fb.positions.shape[0], padded)
        self.assertEqual(fb.seq_lens.shape[0], padded)
        self.assertEqual(fb.req_pool_indices.shape[0], padded)
        torch.testing.assert_close(fb.positions[:3], torch.tensor([6, 7, 8]))

        logits_output = _logits_output(padded)
        fb.post_forward_mlp_sync_batch(logits_output)

        self.assertEqual(fb.batch_size, 3)
        torch.testing.assert_close(fb.positions, torch.tensor([6, 7, 8]))
        torch.testing.assert_close(fb.seq_lens, torch.tensor([7, 8, 9]))
        torch.testing.assert_close(fb.req_pool_indices, torch.tensor([5, 6, 7]))
        torch.testing.assert_close(fb.seq_lens_cpu, torch.tensor([7, 8, 9]))
        self.assertEqual(logits_output.next_token_logits.shape[0], 3)
        # Seeded sampling asserts positions rows == sampled (real) rows.
        self.assertEqual(fb.positions.shape[0], fb.batch_size)

    def test_tbo_decode_child_pads_its_requests_with_its_tokens(self):
        """An extend child keeps its requests."""
        for mode, bs in ((ForwardMode.DECODE, 2), (ForwardMode.EXTEND, 1)):
            with self.subTest(mode=mode):
                fb = ForwardBatch(
                    forward_mode=mode,
                    batch_size=1,
                    input_ids=torch.tensor([11]),
                    req_pool_indices=torch.tensor([5]),
                    seq_lens=torch.tensor([7]),
                    out_cache_loc=torch.tensor([3]),
                    seq_lens_sum=7,
                    positions=torch.tensor([6]),
                    seq_lens_cpu=torch.tensor([7]),
                )
                fb.tbo_padded_len = 2
                fb._pad_tbo_child_inputs(_mock_model_runner())

                self.assertEqual(fb.input_ids.shape[0], 2)
                self.assertEqual(fb.out_cache_loc.shape[0], 2)
                self.assertEqual(fb.batch_size, bs)
                self.assertEqual(fb.req_pool_indices.shape[0], bs)
                self.assertEqual(fb.seq_lens.shape[0], bs)

    def test_extend_post_forward_unpads_positions(self):
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=torch.arange(7),
            req_pool_indices=torch.tensor([1, 2]),
            seq_lens=torch.tensor([3, 4]),
            out_cache_loc=torch.arange(7),
            seq_lens_sum=7,
            positions=torch.tensor([0, 1, 2, 0, 1, 2, 3]),
            seq_lens_cpu=torch.tensor([3, 4]),
            lora_ids=[None, None],
        )
        # Extend keeps batch_size; only token-level tensors get padded.
        fb._original_batch_size = fb.batch_size
        fb._pad_inputs_to_size(_mock_model_runner(), num_tokens=10, bs=2)

        self.assertEqual(fb.positions.shape[0], 10)

        logits_output = _logits_output(10)
        fb.post_forward_mlp_sync_batch(logits_output)

        torch.testing.assert_close(fb.positions, torch.tensor([0, 1, 2, 0, 1, 2, 3]))
        torch.testing.assert_close(fb.seq_lens, torch.tensor([3, 4]))
        # sample() derives prefill sampling positions from seq_lens - 1, so the
        # row count must match the real request count.
        self.assertEqual((fb.seq_lens - 1).shape[0], fb.batch_size)

    def test_extend_post_forward_drops_bucket_rows_of_full_hidden_states(self):
        """A chunked prefill padded to a DP-wide prefill-graph bucket returns only
        its real token rows: an EAGLE draft re-pads them to its own, smaller width."""
        real, bucket, prefix = 29, 48, 640
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(real),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([prefix + real]),
            out_cache_loc=torch.arange(real),
            seq_lens_sum=prefix + real,
            positions=torch.arange(prefix, prefix + real),
            seq_lens_cpu=torch.tensor([prefix + real]),
            lora_ids=[None],
        )
        fb._original_batch_size = fb.batch_size
        fb._pad_inputs_to_size(_mock_model_runner(), num_tokens=bucket, bs=1)

        hidden = torch.randn(bucket, 8)
        mm_input_embeds = torch.randn(bucket, 8)
        logits_output = SimpleNamespace(
            next_token_logits=torch.randn(1, 16),
            hidden_states=hidden,
            last_hidden_states=None,
            mm_input_embeds=mm_input_embeds,
        )
        fb.post_forward_mlp_sync_batch(logits_output)

        torch.testing.assert_close(logits_output.hidden_states, hidden[:real])
        torch.testing.assert_close(
            logits_output.mm_input_embeds, mm_input_embeds[:real]
        )
        self.assertEqual(logits_output.next_token_logits.shape[0], 1)

    def test_draft_extend_dummy_request_pads_cpu_and_gpu_lens(self):
        spec_info = MagicMock()
        spec_info.num_tokens_per_req = 4
        spec_info.is_draft_input.return_value = False
        fb = ForwardBatch(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            batch_size=1,
            input_ids=torch.empty(0, dtype=torch.int64),
            req_pool_indices=torch.empty(0, dtype=torch.int64),
            seq_lens=torch.empty(0, dtype=torch.int64),
            seq_lens_sum=0,
            out_cache_loc=torch.empty(0, dtype=torch.int64),
            positions=torch.empty(0, dtype=torch.int64),
            seq_lens_cpu=torch.empty(0, dtype=torch.int64),
            extend_seq_lens=torch.empty(0, dtype=torch.int32),
            extend_prefix_lens=torch.empty(0, dtype=torch.int64),
            extend_seq_lens_cpu=[],
            extend_prefix_lens_cpu=[],
            extend_logprob_start_lens_cpu=[],
            spec_info=spec_info,
        )

        fb._pad_inputs_to_size(_mock_model_runner(), num_tokens=4, bs=1)

        torch.testing.assert_close(
            fb.extend_seq_lens, torch.tensor([4], dtype=torch.int32)
        )
        torch.testing.assert_close(fb.extend_prefix_lens, torch.tensor([0]))
        self.assertEqual(fb.extend_seq_lens_cpu, [4])
        self.assertEqual(fb.extend_prefix_lens_cpu, [0])
        self.assertEqual(fb.extend_logprob_start_lens_cpu, [0])

    def test_padding_leaves_lists_held_by_pre_planned_metadata_intact(self):
        """Padding must not grow host lists that metadata planned before it holds."""
        spec_info = MagicMock()
        spec_info.num_tokens_per_req = 2
        spec_info.is_draft_input.return_value = False
        planned_seq_lens = [2, 2]
        planned_prefix_lens = [5, 6]
        planned_logprob_start_lens = [0, 0]
        fb = ForwardBatch(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            batch_size=2,
            input_ids=torch.arange(4),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([7, 8]),
            seq_lens_sum=15,
            out_cache_loc=torch.arange(4),
            positions=torch.arange(4),
            seq_lens_cpu=torch.tensor([7, 8]),
            extend_seq_lens=torch.tensor([2, 2], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([5, 6]),
            extend_seq_lens_cpu=planned_seq_lens,
            extend_prefix_lens_cpu=planned_prefix_lens,
            extend_logprob_start_lens_cpu=planned_logprob_start_lens,
            spec_info=spec_info,
        )

        fb._pad_inputs_to_size(_mock_model_runner(), num_tokens=6, bs=3)

        self.assertEqual(fb.extend_seq_lens_cpu, [2, 2, 2])
        self.assertEqual(planned_seq_lens, [2, 2])
        self.assertEqual(planned_prefix_lens, [5, 6])
        self.assertEqual(planned_logprob_start_lens, [0, 0])


class TestDraftScopeMlpSync(CustomTestCase):
    SLOT = 2
    HIDDEN = 8

    def setUp(self):
        override = get_context().override_server_args(
            tp_size=4,
            attn_dp_size=4,
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[])),
        )
        override.install()
        self.addCleanup(override.restore)

    def _sync_in_draft_scope(self, global_num_tokens):
        num_tokens = global_num_tokens[self.SLOT]
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(num_tokens),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([num_tokens]),
            out_cache_loc=torch.arange(num_tokens),
            seq_lens_sum=num_tokens,
            positions=torch.arange(num_tokens),
            seq_lens_cpu=torch.tensor([num_tokens]),
            mm_input_embeds=torch.ones(num_tokens, self.HIDDEN),
            is_extend_in_batch=True,
            global_num_tokens_cpu=list(global_num_tokens),
            global_num_tokens_for_logprob_cpu=list(global_num_tokens),
            global_num_tokens_gpu=torch.zeros(
                len(global_num_tokens), dtype=torch.int32
            ),
        )
        runner = _mock_model_runner()
        runner.attn_backend.get_cpu_graph_seq_len_fill_value.return_value = 1
        runner.is_draft_worker = True
        runner.attn_tp_sequence_sharded.return_value = False
        draft_group = GroupCoordinator.__new__(GroupCoordinator)
        draft_group.world_size = 1
        draft_group.rank_in_group = 0
        with (
            get_flags().dp.override(enabled=True),
            get_parallel().override(
                tp_rank=self.SLOT, attn_tp_rank=0, attn_dp_rank=self.SLOT
            ),
            patch.object(parallel_state, "_TP", draft_group),
            # CPU runners have no driver to pin the synced token counts with.
            patch("sglang.srt.model_executor.forward_batch_info._is_cpu", True),
            parallel_state.patch_tensor_parallel_group(
                draft_group, owns_attention=True
            ),
        ):
            fb.prepare_mlp_sync_batch(runner)
        return fb

    def _assert_token_rows(self, fb, rows):
        self.assertEqual(fb.input_ids.shape[0], rows)
        self.assertEqual(fb.positions.shape[0], rows)
        self.assertEqual(tuple(fb.mm_input_embeds.shape), (rows, self.HIDDEN))

    def test_extend_keeps_its_own_rank_count(self):
        """A draft extend pads to its own DP rank's token count, not rank 0's."""
        fb = self._sync_in_draft_scope([9, 5, 6, 4])
        self.assertEqual(fb.global_num_tokens_cpu, [9, 5, 6, 4])
        self._assert_token_rows(fb, rows=6)

    def test_max_len_extend_pads_mm_input_embeds(self):
        """A MAX_LEN-padded extend pads mm_input_embeds along with input_ids."""
        with get_flags().dp.override(max_len_with_idle=True):
            fb = self._sync_in_draft_scope([9, 0, 6, 4])
        self.assertEqual(fb.global_num_tokens_cpu, [9, 9, 9, 9])
        self._assert_token_rows(fb, rows=9)
        torch.testing.assert_close(fb.mm_input_embeds[6:], torch.zeros(3, self.HIDDEN))


class _RoutedMegaMoE:
    """The part of aiter's MegaMoEV2 that marks it as routing per call."""

    def forward(self, x, weights, ids, *, slice_output=True, max_tokens=None):
        raise NotImplementedError


class TestAiterMegaMoEPrefillGraphBucket(CustomTestCase):
    """An aiter MegaMoEv2 prefill graph bakes the route of its bucket's rows:
    small-input up to 512 rows, large-input above. Every DP rank of a step must
    therefore replay one bucket, or the ranks enter one call on different routes."""

    BUCKETS = [256, 512, 1024]
    MTPR = 16384

    def setUp(self):
        override = get_context().override_server_args(
            tp_size=2,
            attn_dp_size=2,
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=self.BUCKETS)),
        )
        override.install()
        self.addCleanup(override.restore)

    def _sync(self, counts, rank, *, aiter_v2=True):
        """DP rank ``rank``'s batch after the MLP sync of a prefill step."""
        rows = counts[rank]
        bs = 1 if rows else 0
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND if rows else ForwardMode.IDLE,
            batch_size=bs,
            input_ids=torch.arange(rows),
            req_pool_indices=torch.arange(bs),
            seq_lens=torch.full((bs,), rows),
            orig_seq_lens=torch.full((bs,), rows),
            out_cache_loc=torch.arange(rows),
            seq_lens_sum=rows,
            positions=torch.arange(rows),
            seq_lens_cpu=torch.full((bs,), rows),
            extend_seq_lens=torch.full((bs,), rows, dtype=torch.int32),
            extend_prefix_lens=torch.zeros(bs, dtype=torch.int64),
            extend_seq_lens_cpu=[rows] * bs,
            extend_prefix_lens_cpu=[0] * bs,
            extend_logprob_start_lens_cpu=[0] * bs,
            is_extend_in_batch=True,
            can_run_dp_prefill_cuda_graph=True,
            global_num_tokens_cpu=list(counts),
            global_num_tokens_for_logprob_cpu=[max(n, 1) for n in counts],
            global_num_tokens_gpu=torch.zeros(len(counts), dtype=torch.int32),
            global_num_token_non_padded_cpu=rows,
        )
        runner = _mock_model_runner()
        runner.attn_backend.get_cpu_graph_seq_len_fill_value.return_value = 1
        runner.attn_backend.late_layer_num_tokens.return_value = None
        runner.is_draft_worker = False
        runner.attn_tp_sequence_sharded.return_value = False
        group = GroupCoordinator.__new__(GroupCoordinator)
        group.world_size = 1
        group.rank_in_group = 0
        group.ca_comm = None
        with (
            get_flags().dp.override(
                enabled=True, buffer_hidden_size=8, buffer_dtype=torch.bfloat16
            ),
            get_parallel().override(tp_rank=rank, attn_tp_rank=0, attn_dp_rank=rank),
            patch.object(parallel_state, "_TP", group),
            patch("sglang.srt.model_executor.forward_batch_info._is_cpu", True),
            patch(
                "sglang.srt.model_executor.forward_batch_info.mambaish_config",
                return_value=None,
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.MEGAMOE,
            ),
            patch.object(dp_attention, "_is_hip", aiter_v2),
            patch.object(dp_attention, "_is_gfx1250", False),
            parallel_state.patch_tensor_parallel_group(group, owns_attention=True),
        ):
            fb.prepare_mlp_sync_batch(runner)
        return fb

    def _graph_bucket(self, fb):
        """The prefill graph this rank replays for its padded rows."""
        return PrefillCudaGraphRunner._pad_to_bucket(
            fb.input_ids.shape[0], self.BUCKETS
        )

    def _baked_bound(self, bucket):
        """The row bound MegaMoEv2 planned its route from when ``bucket`` was
        captured, on the DP counts of the capture batch."""
        with (
            patch.object(
                mega_moe_flydsl, "get_dp_global_num_tokens", lambda: [bucket] * 2
            ),
            patch.object(mega_moe_flydsl, "is_dsa_enable_prefill_cp", lambda: False),
        ):
            return mega_moe_flydsl._row_bound_kwargs(
                _RoutedMegaMoE(), bucket, self.MTPR
            )["max_tokens"]

    def test_ranks_of_uneven_prefills_replay_the_widest_ranks_bucket(self):
        # Their own buckets, 256 and 1024, bake small-input and large-input.
        ranks = [self._sync([256, 1024], rank) for rank in range(2)]
        for fb in ranks:
            self.assertTrue(fb.dp_padding_mode.is_max_len())
            self.assertEqual(fb.global_num_tokens_cpu, [1024, 1024])
            self.assertEqual(fb.input_ids.shape[0], 1024)
            self.assertEqual(self._baked_bound(self._graph_bucket(fb)), 1024)
        # The narrow rank's padding stays masked out of the routing.
        self.assertEqual(ranks[0].global_num_token_non_padded_cpu, 256)

    def test_an_idle_rank_replays_the_prefilling_ranks_bucket(self):
        idle, prefilling = (self._sync([0, 1024], rank) for rank in range(2))
        for fb in (idle, prefilling):
            self.assertEqual(fb.global_num_tokens_cpu, [1024, 1024])
            self.assertEqual(self._graph_bucket(fb), 1024)
        # The idle rank carries a fabricated extend whose rows are all masked.
        self.assertEqual(idle.forward_mode, ForwardMode.EXTEND)
        self.assertEqual(idle.logical_forward_mode, ForwardMode.EXTEND)
        self.assertEqual(idle.input_ids.shape[0], 1024)
        self.assertEqual(idle.global_num_token_non_padded_cpu, 0)

    def test_an_idle_rank_kept_at_zero_rows_leaves_the_step_eager(self):
        with patch.dict(
            "os.environ", {"SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER": "1"}
        ):
            ranks = [self._sync([0, 1024], rank) for rank in range(2)]
        for fb in ranks:
            # Every rank reads the zero and refuses the graph (_has_inactive_dp_rank).
            self.assertEqual(fb.global_num_tokens_cpu, [0, 1024])
        self.assertEqual(ranks[0].forward_mode, ForwardMode.IDLE)

    def test_a_megamoe_without_routes_keeps_per_rank_buckets(self):
        ranks = [self._sync([256, 1024], rank, aiter_v2=False) for rank in range(2)]
        self.assertEqual([fb.global_num_tokens_cpu for fb in ranks], [[256, 1024]] * 2)
        self.assertEqual([self._graph_bucket(fb) for fb in ranks], [256, 1024])


if __name__ == "__main__":
    unittest.main()
