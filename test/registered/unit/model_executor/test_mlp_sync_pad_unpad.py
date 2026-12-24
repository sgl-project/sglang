"""Unit tests for the DP-attention MLP-sync pad/unpad round-trip.

``prepare_mlp_sync_batch`` pads per-request tensors (positions / seq_lens /
req_pool_indices) by appending dummy rows after the real ones so all DP ranks
agree on tensor shapes. ``post_forward_mlp_sync_batch`` must slice them back so
post-forward consumers — seeded sampling (which asserts positions rows ==
sampling rows), ngram token-table updates — never see the padding.

Pure dataclass logic — CPU only.
"""

import contextlib
import unittest
from types import MethodType, SimpleNamespace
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
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
    def test_equal_size_padding_borrows_input(self):
        """An already-sized input keeps its storage, including strided views."""
        inputs = (
            torch.empty(0, 3, dtype=torch.int64),
            torch.arange(6, dtype=torch.int32),
            torch.arange(30, dtype=torch.float32).reshape(5, 6)[1:, ::2],
        )
        for tensor in inputs:
            for value in (0, 7):
                with self.subTest(
                    shape=tensor.shape, stride=tensor.stride(), value=value
                ):
                    result = ForwardBatch._pad_tensor_to_size(
                        None, tensor, tensor.shape[0], value=value
                    )
                    self.assertIs(result, tensor)

    def test_real_padding_allocates_and_preserves_input(self):
        """Borrowing the no-op path must not alias a genuinely padded output."""
        tensor = torch.arange(30, dtype=torch.float32).reshape(5, 6)[1:, ::2]
        original = tensor.clone()
        for value in (0, 7):
            with self.subTest(value=value):
                result = ForwardBatch._pad_tensor_to_size(None, tensor, 7, value=value)
                torch.testing.assert_close(result[:4], original)
                torch.testing.assert_close(result[4:], tensor.new_full((3, 3), value))
                self.assertEqual(result.dtype, tensor.dtype)
                self.assertEqual(result.device, tensor.device)
                result[0, 0] = -1
                torch.testing.assert_close(tensor, original)

    def test_equal_size_pad_unpad_does_not_mutate_borrowed_inputs(self):
        """The forward round-trip leaves scheduler-owned tensor values intact."""
        inputs = {
            "input_ids": torch.tensor([11, 12, 13]),
            "req_pool_indices": torch.tensor([5, 6, 7]),
            "seq_lens": torch.tensor([7, 8, 9]),
            "out_cache_loc": torch.tensor([0, 1, 2]),
            "positions": torch.tensor([6, 7, 8]),
            "seq_lens_cpu": torch.tensor([7, 8, 9]),
        }
        originals = {name: tensor.clone() for name, tensor in inputs.items()}
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=3,
            seq_lens_sum=24,
            lora_ids=[None, None, None],
            **inputs,
        )
        fb._original_batch_size = fb.batch_size
        fb._pad_inputs_to_size(_mock_model_runner(), num_tokens=3, bs=3)
        for name, tensor in inputs.items():
            self.assertIs(getattr(fb, name), tensor)
        fb.post_forward_mlp_sync_batch(_logits_output(3))
        for name, tensor in inputs.items():
            torch.testing.assert_close(tensor, originals[name])
            torch.testing.assert_close(getattr(fb, name), originals[name])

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
        self.assertIsNone(fb.global_num_tokens_gpu)
        self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)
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

    def test_draft_extend_unpad_accepts_a_depth_without_hidden_states(self):
        """The last chain MTP depth captures no hidden states; unpadding must still
        slice its logits instead of indexing the missing states."""
        spec_info = SimpleNamespace(
            num_tokens_per_req=4,
            spec_input_type=SpecInputType.EAGLE_DRAFT_EXTEND,
            hidden_states=None,
        )
        fb = ForwardBatch(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            batch_size=2,
            input_ids=torch.arange(8),
            req_pool_indices=torch.tensor([1, 2]),
            seq_lens=torch.tensor([5, 6]),
            out_cache_loc=torch.arange(8),
            seq_lens_sum=11,
            positions=torch.arange(8),
            spec_info=spec_info,
        )
        logits_output = _logits_output(16)
        fb.post_forward_mlp_sync_batch(logits_output)
        self.assertEqual(logits_output.next_token_logits.shape[0], 8)
        self.assertIsNone(logits_output.hidden_states)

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
        group = SimpleNamespace(world_size=1, rank_in_group=0, ca_comm=None)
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


class TestLazyMlpSyncGpuTransfers(CustomTestCase):
    """GPU token-count tensors are deferred until eager prep or dp_real_rows."""

    def setUp(self):
        override = get_context().override_server_args(
            tp_size=4,
            attn_dp_size=4,
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[])),
        )
        override.install()
        self.addCleanup(override.restore)

    @staticmethod
    def _make_batch(
        global_num_tokens,
        global_num_tokens_for_logprob=None,
        *,
        draft_global_num_tokens=None,
        draft_global_num_tokens_for_logprob=None,
        coordination_applied: bool = False,
        coordination_prefills=None,
        can_run_decode_cuda_graph: bool = True,
        can_run_dp_draft_cuda_graph: bool = True,
    ) -> SimpleNamespace:
        if global_num_tokens_for_logprob is None and global_num_tokens is not None:
            global_num_tokens_for_logprob = list(global_num_tokens)
        return SimpleNamespace(
            global_num_tokens=global_num_tokens,
            global_num_tokens_for_logprob=global_num_tokens_for_logprob,
            draft_global_num_tokens=draft_global_num_tokens,
            draft_global_num_tokens_for_logprob=draft_global_num_tokens_for_logprob,
            dp_spec_prefill_coordination_applied=coordination_applied,
            dp_spec_prefill_coordination_prefills=coordination_prefills,
            can_run_decode_cuda_graph=can_run_decode_cuda_graph,
            can_run_dp_draft_cuda_graph=can_run_dp_draft_cuda_graph,
        )

    @staticmethod
    def _make_fb(
        num_tokens: int = 2,
        *,
        forward_mode: ForwardMode = ForwardMode.DECODE,
        spec_info=None,
        is_extend_in_batch: bool = False,
    ) -> ForwardBatch:
        return ForwardBatch(
            forward_mode=forward_mode,
            batch_size=num_tokens,
            input_ids=torch.arange(num_tokens, dtype=torch.int64),
            req_pool_indices=torch.arange(num_tokens, dtype=torch.int64),
            seq_lens=torch.full((num_tokens,), 4, dtype=torch.int64),
            out_cache_loc=torch.arange(num_tokens, dtype=torch.int64),
            seq_lens_sum=4 * num_tokens,
            positions=torch.arange(num_tokens, dtype=torch.int64),
            seq_lens_cpu=torch.full((num_tokens,), 4, dtype=torch.int64),
            spec_info=spec_info,
            is_extend_in_batch=is_extend_in_batch,
        )

    def test_init_mlp_sync_metadata_is_host_only_without_allocations(self):
        cases = [
            (
                "decode_dp",
                None,
                self._make_batch([3, 0, 2, 1], [3, 0, 2, 1]),
                False,
                [3, 0, 2, 1],
                [3, 0, 2, 1],
            ),
            (
                "spec_scaled",
                SimpleNamespace(num_tokens_per_req=4, num_tokens_for_logprob_per_req=2),
                self._make_batch([2, 0, 3], [2, 0, 3]),
                False,
                [8, 0, 12],
                [4, 0, 6],
            ),
            (
                "spec_coordinated",
                SimpleNamespace(num_tokens_per_req=4, num_tokens_for_logprob_per_req=2),
                self._make_batch(
                    [8, 0, 12],
                    [4, 0, 6],
                    coordination_applied=True,
                    coordination_prefills=[True, False, False],
                ),
                False,
                [8, 0, 12],
                [4, 0, 6],
            ),
            (
                "draft_worker_counts",
                None,
                self._make_batch(
                    [2, 1],
                    [2, 1],
                    draft_global_num_tokens=[6, 3],
                    draft_global_num_tokens_for_logprob=[2, 1],
                ),
                True,
                [6, 3],
                [2, 1],
            ),
            (
                "draft_worker_logprob_counts_without_draft_global_num_tokens",
                None,
                self._make_batch(
                    [1024, 1024],
                    [1, 1024],
                    draft_global_num_tokens=None,
                    draft_global_num_tokens_for_logprob=[1, 1],
                ),
                True,
                [1024, 1024],
                [1, 1],
            ),
            (
                "target_worker_keeps_prompt_logprob_counts",
                None,
                self._make_batch(
                    [1024, 1024],
                    [1, 1024],
                    draft_global_num_tokens=None,
                    draft_global_num_tokens_for_logprob=[1, 1],
                ),
                False,
                [1024, 1024],
                [1, 1024],
            ),
            (
                "no_dp_counts",
                None,
                self._make_batch(None, None),
                False,
                None,
                None,
            ),
        ]

        def _forbid(*_args, **_kwargs):
            raise AssertionError("init_mlp_sync_metadata must not allocate or transfer")

        for name, spec_info, batch, is_draft, exp_gnt, exp_lp in cases:
            with self.subTest(name=name):
                fb = self._make_fb(spec_info=spec_info)
                if exp_gnt is not None:
                    # Stale GPU counts must be cleared when re-initializing.
                    fb.global_num_tokens_gpu = torch.zeros(1, dtype=torch.int64)
                    fb.global_num_tokens_for_logprob_gpu = torch.zeros(
                        1, dtype=torch.int64
                    )
                with (
                    patch("torch.tensor", side_effect=_forbid),
                    patch("torch.empty", side_effect=_forbid),
                    patch(
                        "sglang.srt.model_executor.forward_batch_info.write_host_ints",
                        side_effect=_forbid,
                    ),
                ):
                    fb.init_mlp_sync_metadata(batch, "cuda", is_draft_worker=is_draft)
                self.assertEqual(fb.global_num_tokens_cpu, exp_gnt)
                self.assertEqual(fb.global_num_tokens_for_logprob_cpu, exp_lp)
                self.assertIsNone(fb.global_num_tokens_gpu)
                self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)

    def _run_prepare(
        self,
        fb: ForwardBatch,
        *,
        kernel_writes: bool = False,
        skip_dp_pad_rows: bool = False,
    ) -> list[tuple[tuple[torch.Tensor, ...], tuple[list[int], ...]]]:
        runner = _mock_model_runner()
        runner.attn_backend.get_cpu_graph_seq_len_fill_value.return_value = 1
        runner.is_draft_worker = False
        runner.attn_tp_sequence_sharded.return_value = False
        tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        recorded: list[tuple[tuple[torch.Tensor, ...], tuple[list[int], ...]]] = []

        def _fake_write_host_ints(dsts, vals):
            recorded.append((dsts, tuple(list(v) for v in vals)))
            for dst, row in zip(dsts, vals, strict=True):
                dst.copy_(torch.tensor(row, dtype=dst.dtype, device=dst.device))

        with (
            get_flags().dp.override(enabled=True, max_len_with_idle=True),
            get_parallel().override(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0),
            patch.object(parallel_state, "_TP", tp_group),
            patch("sglang.srt.model_executor.forward_batch_info._is_cpu", True),
            patch(
                "sglang.srt.model_executor.forward_batch_info._kernel_writes_metadata",
                return_value=kernel_writes,
            ),
            patch(
                "sglang.srt.model_executor.forward_batch_info.write_host_ints",
                side_effect=_fake_write_host_ints,
            ),
            patch(
                "sglang.srt.model_executor.forward_batch_info._dp_tp_moe_skips_pad_rows",
                return_value=skip_dp_pad_rows,
            ),
            patch(
                "sglang.srt.model_executor.forward_batch_info._model_skips_dp_pad_rows",
                return_value=skip_dp_pad_rows,
            ),
        ):
            fb.prepare_mlp_sync_batch(runner)
        return recorded

    def test_prepare_mlp_sync_batch_lazily_materializes_gpu_counts(self):
        for kernel_writes, skip_dp_pad_rows in (
            (False, False),
            (True, False),
            (True, True),
        ):
            with self.subTest(
                kernel_writes=kernel_writes, skip_dp_pad_rows=skip_dp_pad_rows
            ):
                fb = self._make_fb(num_tokens=2, forward_mode=ForwardMode.DECODE)
                batch = self._make_batch([2, 0, 4, 3], [2, 0, 1, 1])
                fb.init_mlp_sync_metadata(batch, torch.device("cpu"))
                self.assertIsNone(fb.global_num_tokens_gpu)
                self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)

                writes = self._run_prepare(
                    fb,
                    kernel_writes=kernel_writes,
                    skip_dp_pad_rows=skip_dp_pad_rows,
                )

                self.assertEqual(fb.global_num_tokens_cpu, [4, 4, 4, 4])
                self.assertEqual(fb.global_num_tokens_gpu.tolist(), [4, 4, 4, 4])
                self.assertEqual(
                    fb.global_num_tokens_for_logprob_gpu.tolist(), [2, 0, 1, 1]
                )
                if skip_dp_pad_rows:
                    self.assertEqual(fb.dp_real_rows_gpu.tolist(), [2, 0, 4, 3])
                else:
                    self.assertIsNone(fb.dp_real_rows_gpu)
                if kernel_writes:
                    # Single batched write_host_ints launch covers all tensors.
                    self.assertEqual(len(writes), 1)
                    expected_n = 3 if skip_dp_pad_rows else 2
                    self.assertEqual(len(writes[0][0]), expected_n)
                else:
                    self.assertEqual(writes, [])

    def test_prepare_mlp_sync_batch_reuses_preallocated_tensors(self):
        fb = self._make_fb(num_tokens=2, forward_mode=ForwardMode.DECODE)
        fb.init_mlp_sync_metadata(
            self._make_batch([2, 4, 0, 3], [1, 2, 0, 1]), torch.device("cpu")
        )
        existing_gnt = torch.zeros(4, dtype=torch.int32)
        existing_lp = torch.tensor([1, 2, 0, 1], dtype=torch.int64)
        fb.global_num_tokens_gpu = existing_gnt
        fb.global_num_tokens_for_logprob_gpu = existing_lp

        writes = self._run_prepare(fb, kernel_writes=True, skip_dp_pad_rows=False)

        self.assertIs(fb.global_num_tokens_gpu, existing_gnt)
        self.assertIs(fb.global_num_tokens_for_logprob_gpu, existing_lp)
        self.assertEqual(fb.global_num_tokens_gpu.tolist(), [4, 4, 4, 4])
        # Only global_num_tokens_gpu needs updating when logprob tensor exists.
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0][0], (existing_gnt,))

    def test_set_dp_real_rows_handles_none_cpu_gpu_and_mismatch(self):
        # dp_real_rows=None is a zero-allocation no-op.
        runner_none = SimpleNamespace(dp_real_rows=None)
        fb = self._make_fb(num_tokens=2)
        fb.init_mlp_sync_metadata(self._make_batch([2, 0, 1]), torch.device("cpu"))
        with (
            patch(
                "torch.tensor",
                side_effect=AssertionError("dp_real_rows=None must not allocate"),
            ),
            patch(
                "sglang.srt.model_executor.forward_batch_info.write_host_ints",
                side_effect=AssertionError("dp_real_rows=None must not launch"),
            ),
        ):
            DecodeCudaGraphRunner._set_dp_real_rows(runner_none, fb)

        # dp_real_rows present writes directly from global_num_tokens_cpu
        # without materializing global_num_tokens*_gpu.
        for kernel_writes in (False, True):
            with self.subTest(kernel_writes=kernel_writes):
                runner = SimpleNamespace(dp_real_rows=torch.zeros(3, dtype=torch.int64))
                fb = self._make_fb(num_tokens=2)
                fb.init_mlp_sync_metadata(
                    self._make_batch([2, 0, 3], [2, 0, 1]), torch.device("cpu")
                )
                calls = []

                def _fake_write(dsts, vals):
                    calls.append((dsts, vals))
                    for dst, row in zip(dsts, vals, strict=True):
                        dst.copy_(torch.tensor(row, dtype=dst.dtype))

                with (
                    patch(
                        "sglang.srt.model_executor.forward_batch_info._kernel_writes_metadata",
                        return_value=kernel_writes,
                    ),
                    patch(
                        "sglang.srt.model_executor.forward_batch_info.write_host_ints",
                        side_effect=_fake_write,
                    ),
                ):
                    DecodeCudaGraphRunner._set_dp_real_rows(runner, fb)
                self.assertEqual(runner.dp_real_rows.tolist(), [2, 0, 3])
                self.assertIsNone(fb.global_num_tokens_gpu)
                self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)
                self.assertEqual(len(calls), 1 if kernel_writes else 0)

        # Missing or length-mismatched CPU counts fall back to int64.max.
        runner = SimpleNamespace(dp_real_rows=torch.zeros(3, dtype=torch.int64))
        fb_mismatch = self._make_fb(num_tokens=2)
        fb_mismatch.global_num_tokens_cpu = [2, 1]
        DecodeCudaGraphRunner._set_dp_real_rows(runner, fb_mismatch)
        self.assertEqual(
            runner.dp_real_rows.tolist(), [torch.iinfo(torch.int64).max] * 3
        )

        # Pre-populated global_num_tokens_gpu continues to work directly.
        fb_pre = self._make_fb(num_tokens=2)
        fb_pre.global_num_tokens_gpu = torch.tensor([1, 2, 3], dtype=torch.int64)
        DecodeCudaGraphRunner._set_dp_real_rows(runner, fb_pre)
        self.assertEqual(runner.dp_real_rows.tolist(), [1, 2, 3])

    def test_model_runner_forward_raw_skips_gpu_counts_on_decode_graph_only(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        for can_run in (True, False):
            with self.subTest(can_run=can_run):
                fb = self._make_fb(num_tokens=2, forward_mode=ForwardMode.DECODE)
                fb.init_mlp_sync_metadata(
                    self._make_batch([2, 0, 4, 3], [2, 0, 1, 1]), torch.device("cpu")
                )
                seen_gpu_counts = []

                # A stand-in with the attributes _forward_raw and its eager
                # prep read; the production methods run unbound / bound to it.
                runner = SimpleNamespace(
                    device="cuda",
                    model=SimpleNamespace(),
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(
                            architectures=None,
                            get_text_config=lambda: SimpleNamespace(architectures=None),
                        ),
                        linear_attn_registry_result=None,
                    ),
                    model_context=contextlib.nullcontext,
                    attn_backend=None,
                    hisparse_coordinator=None,
                    uocr_greedy_graph=None,
                    lora_manager=None,
                    prefill_cuda_graph_runner=None,
                    pp_group=SimpleNamespace(is_last_rank=False),
                    is_draft_worker=False,
                    attn_tp_sequence_sharded=lambda _n: False,
                    _maybe_execute_deferred_mamba_cow_and_clear=lambda _fb: None,
                )
                runner._prepare_eager_forward_batch = MethodType(
                    ModelRunner._prepare_eager_forward_batch, runner
                )

                def _graph_execute(batch, pp_proxy_tensors=None):
                    seen_gpu_counts.append(
                        (
                            batch.global_num_tokens_gpu,
                            batch.global_num_tokens_for_logprob_gpu,
                        )
                    )
                    return SimpleNamespace()

                def _eager_execute(batch, pp_proxy_tensors=None):
                    seen_gpu_counts.append(
                        (
                            batch.global_num_tokens_gpu.tolist(),
                            batch.global_num_tokens_for_logprob_gpu.tolist(),
                        )
                    )
                    return SimpleNamespace()

                runner.decode_cuda_graph_runner = SimpleNamespace(
                    can_run_graph=lambda _fb: can_run,
                    execute=_graph_execute,
                )
                runner.eager_runner = SimpleNamespace(execute=_eager_execute)

                tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
                runner.attn_backend = SimpleNamespace(
                    get_cuda_graph_seq_len_fill_value=lambda: 1,
                    get_cpu_graph_seq_len_fill_value=lambda: 1,
                )

                with (
                    get_flags().dp.override(enabled=True, max_len_with_idle=True),
                    get_parallel().override(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0),
                    patch.object(parallel_state, "_TP", tp_group),
                    patch("sglang.srt.model_executor.forward_batch_info._is_cpu", True),
                    patch(
                        "sglang.srt.model_executor.model_runner.get_global_dwdp_manager",
                        return_value=None,
                    ),
                ):
                    out = ModelRunner._forward_raw(runner, fb, None)

                self.assertEqual(out.can_run_graph, can_run)
                if can_run:
                    self.assertEqual(seen_gpu_counts, [(None, None)])
                    self.assertIsNone(fb.global_num_tokens_gpu)
                    self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)
                else:
                    self.assertEqual(seen_gpu_counts, [([4, 4, 4, 4], [2, 0, 1, 1])])
                    self.assertEqual(fb.global_num_tokens_gpu.tolist(), [4, 4, 4, 4])
                    self.assertEqual(
                        fb.global_num_tokens_for_logprob_gpu.tolist(), [2, 0, 1, 1]
                    )


class TestDraftWorkerLogprobGuards(CustomTestCase):
    def test_gather_dp_attn_hidden_states_rejects_under_sized_local_rows(self):
        from sglang.srt.layers import logits_processor as lp_mod

        proc = SimpleNamespace(do_tensor_parallel_all_gather_dp_attn=True)
        local_hidden = torch.zeros((1, 16), dtype=torch.bfloat16)

        bad_meta = SimpleNamespace(
            global_num_tokens_for_logprob_cpu=[1, 1024],
            compute_dp_attention_metadata=MagicMock(),
            gathered_buffer=torch.zeros((1025, 16), dtype=torch.bfloat16),
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
        )
        with (
            patch.object(lp_mod, "dp_slot_in", return_value=1),
            self.assertRaisesRegex(AssertionError, "DP logits row count mismatch"),
        ):
            lp_mod.LogitsProcessor._gather_dp_attn_hidden_states(
                proc, local_hidden, bad_meta
            )
        bad_meta.compute_dp_attention_metadata.assert_not_called()

        ok_meta = SimpleNamespace(
            global_num_tokens_for_logprob_cpu=[1, 1],
            compute_dp_attention_metadata=MagicMock(),
            gathered_buffer=torch.zeros((2, 16), dtype=torch.bfloat16),
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
        )
        with (
            patch.object(lp_mod, "dp_slot_in", return_value=1),
            patch.object(lp_mod, "dp_gather_replicate") as mock_gather,
        ):
            gathered, local = lp_mod.LogitsProcessor._gather_dp_attn_hidden_states(
                proc, local_hidden, ok_meta
            )
        self.assertIs(gathered, ok_meta.gathered_buffer)
        self.assertIs(local, local_hidden)
        mock_gather.assert_called_once_with(
            ok_meta.gathered_buffer, local_hidden, ok_meta
        )

    def test_split_prefill_batch_for_draft_updates_draft_logprob_counts(self):
        from sglang.srt.speculative.eagle_utils import split_prefill_draft_extend

        batch = SimpleNamespace(
            input_ids=torch.arange(6, dtype=torch.int64),
            out_cache_loc=torch.arange(6, dtype=torch.int64),
            prefix_lens=[0, 2],
            extend_lens=[4, 2],
            extend_num_tokens=6,
            seq_lens=torch.tensor([4, 4], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([4, 4], dtype=torch.int64),
            seq_lens_sum=8,
            return_logprob=True,
            extend_input_logprob_token_ids=torch.arange(6),
            global_num_tokens=[6, 6],
            global_num_tokens_for_logprob=[6, 6],
            draft_global_num_tokens=None,
            draft_global_num_tokens_for_logprob=[2, 2],
        )
        kv_batch, last_batch, _, _ = split_prefill_draft_extend(
            batch, tail_tokens=torch.tensor([10, 11], dtype=torch.int64)
        )
        for sub_batch in (kv_batch, last_batch):
            self.assertFalse(sub_batch.return_logprob)
            self.assertIsNone(sub_batch.extend_input_logprob_token_ids)
            self.assertEqual(sub_batch.global_num_tokens_for_logprob, [2])
            self.assertEqual(sub_batch.draft_global_num_tokens_for_logprob, [2])


if __name__ == "__main__":
    unittest.main()
