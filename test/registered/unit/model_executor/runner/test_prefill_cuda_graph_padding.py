import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as runner_module
from sglang.srt.layers import dp_attention
from sglang.srt.layers.dp_attention import note_rank_barrier_in_prefill_graph
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.managers.scheduler_components.dp_attn import (
    _local_prefill_cuda_graph_vote,
)
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner_utils.forward_batch import set_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPrefillCudaGraphPadding(CustomTestCase):
    def _make_runner(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner.enable_lora = False
        runner._capture_chunked_prefix = False
        runner.prefill_backend_name = Backend.TC_PIECEWISE
        runner.prefer_eager_mixed_prefill = False
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.capture_num_tokens = [4, 16]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.max_num_tokens = 16
        return runner

    def _make_forward_batch(self, num_tokens, mode=ForwardMode.EXTEND):
        return SimpleNamespace(
            batch_size=1,
            input_embeds=None,
            replace_embeds=None,
            mm_inputs=None,
            contains_mm_inputs=lambda: False,
            forward_mode=mode,
            global_forward_mode=None,
            _original_forward_mode=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_num_tokens_cpu=None,
            return_logprob=False,
            input_ids=list(range(num_tokens)),
            extend_prefix_lens_cpu=[0],
            seq_lens_cpu=torch.tensor([num_tokens], dtype=torch.int64),
            seq_lens=torch.tensor([num_tokens], dtype=torch.int64),
            bidir_blocks=None,
        )

    def test_rejects_more_than_two_x_token_padding(self):
        runner = self._make_runner()

        self.assertFalse(runner.can_run_graph(self._make_forward_batch(5)))

    def test_accepts_two_x_token_padding(self):
        runner = self._make_runner()

        self.assertTrue(runner.can_run_graph(self._make_forward_batch(8)))

    def test_mixed_batch_uses_scoped_runner_policy(self):
        runner = self._make_runner()
        batch = self._make_forward_batch(8, mode=ForwardMode.MIXED)

        self.assertTrue(runner.can_run_graph(batch))
        runner.prefer_eager_mixed_prefill = True
        self.assertFalse(runner.can_run_graph(batch))

    @contextmanager
    def _megamoe_no_prefill_cp(
        self, graph_has_dp_gather=False, *, hip=False, gfx1250=False
    ):
        """MegaMoE without prefill CP: aiter MegaMoEv2 on ``hip`` without
        ``gfx1250``, MegaMoEGfx1250 with both, the CUDA one otherwise."""
        with (
            mock.patch.object(
                forward_batch_info,
                "get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(prefill_graph_has_dp_gather=graph_has_dp_gather)
                ),
            ),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.MEGAMOE,
            ),
            mock.patch(
                "sglang.srt.layers.attention.dsa.utils.is_dsa_enable_prefill_cp",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.layers.cp.utils.is_mla_cp_enabled",
                return_value=False,
            ),
            mock.patch.object(dp_attention, "_is_hip", hip),
            mock.patch.object(dp_attention, "_is_gfx1250", gfx1250),
        ):
            yield

    def test_megamoe_idle_rank_replays_after_rank_barrier_capture(self):
        """An idle DP rank must not force every rank eager once the graphs hold
        rank-barrier breaks; those breaks capture only on steps every rank reaches."""
        runner = self._make_runner()
        with (
            self._megamoe_no_prefill_cp(),
            get_flags().dp.override(
                capturing_prefill_graph=True,
                prefill_graph_shape_has_rank_barrier=False,
            ),
        ):
            note_rank_barrier_in_prefill_graph()
            self.assertFalse(
                runner._has_inactive_dp_rank(
                    SimpleNamespace(global_num_tokens_cpu=[8, 0])
                )
            )

    def test_aiter_megamoe_v2_ranks_share_one_prefill_bucket(self):
        """An aiter MegaMoEv2 prefill graph bakes the route of its bucket's rows,
        so ranks replaying their own buckets would enter one call on different
        routes. Its ranks share a bucket, and a step with an idle rank that kept
        zero rows runs eagerly on every rank."""
        runner = self._make_runner()
        idle_step = SimpleNamespace(global_num_tokens_cpu=[8, 0])
        for hip, gfx1250, per_rank_buckets in (
            (True, False, False),
            # MegaMoEGfx1250 and the CUDA MegaMoE plan no route.
            (True, True, True),
            (False, False, True),
        ):
            with (
                self.subTest(hip=hip, gfx1250=gfx1250),
                self._megamoe_no_prefill_cp(hip=hip, gfx1250=gfx1250),
            ):
                self.assertIs(
                    forward_batch_info.prefill_graph_tolerates_sum_len(),
                    per_rank_buckets,
                )
                self.assertIs(
                    runner._has_inactive_dp_rank(idle_step), not per_rank_buckets
                )

    def test_rejects_context_above_fixed_maximum(self):
        runner = self._make_runner()
        runner.max_context_size = 700

        much_shorter = self._make_forward_batch(4)
        much_shorter.seq_lens_cpu.fill_(200)
        self.assertTrue(runner.can_run_graph(much_shorter))

        uncovered = self._make_forward_batch(4)
        uncovered.seq_lens_cpu.fill_(701)
        self.assertFalse(runner.can_run_graph(uncovered))

    def test_sequence_bound_votes_eager_for_active_and_idle_dp_ranks(self):
        runner = self._make_runner()
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.max_seq_len = 16384
        for context_len, expected in ((16384, True), (17000, False)):
            with self.subTest(context_len=context_len):
                active = self._make_forward_batch(4)
                active.seq_lens_cpu.fill_(context_len)
                schedule_batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=lambda: 1,
                    extend_num_tokens=4,
                    input_embeds=None,
                    replace_embeds=None,
                    prefix_lens=[context_len - 4],
                    return_logprob=False,
                    multimodal_inputs=None,
                    seq_lens_cpu=active.seq_lens_cpu,
                    reqs=[],
                    has_bidir_reqs=False,
                )
                votes = [
                    _local_prefill_cuda_graph_vote(
                        local_batch=batch,
                        num_tokens=4,
                        prefill_graph_runner=runner,
                        coordinated_prefill=True,
                        breakable_prefill=True,
                        spec_algorithm=None,
                        model_config=None,
                    )
                    for batch in (schedule_batch, None)
                ]
                self.assertEqual(votes, [expected, True])
                # The padded idle request fits; it must still honor the vote.
                idle = self._make_forward_batch(4)
                for batch in (active, idle):
                    batch.global_num_tokens_cpu = [4, 4]
                    batch.can_run_dp_prefill_cuda_graph = all(votes)
                    self.assertEqual(runner.can_run_graph(batch), expected)

    def test_context_and_sequence_bounds_both_apply(self):
        runner = self._make_runner()
        for context_limit, sequence_limit in ((700, 900), (900, 700)):
            with self.subTest(context=context_limit, sequence=sequence_limit):
                runner.max_context_size = context_limit
                runner.max_seq_len = sequence_limit
                batch = self._make_forward_batch(4)
                batch.seq_lens_cpu.fill_(700)
                self.assertTrue(runner.can_run_graph(batch))
                batch.seq_lens_cpu.fill_(701)
                self.assertFalse(runner.can_run_graph(batch))


class TestPrefillGraphRankBarrierBreaks(CustomTestCase):
    """Breaks that capture behind TP-group barriers live only in shapes at or
    above a token threshold; under MegaMoE each DP rank replays its own bucket."""

    _SHAPES = [512, 1024, 2048, 4096, 8192, 16384]
    _BARRIER_SHAPES = frozenset({2048, 4096, 8192, 16384})

    def _make_runner(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.capture_num_tokens = self._SHAPES
        runner.enable_cp_bcg_capture = False
        runner._capture_chunked_prefix = False
        runner._rank_barrier_shapes = frozenset()
        return runner

    def test_step_lets_breaks_capture_only_when_every_rank_reaches_them(self):
        """A rank whose bucket is below the threshold keeps those breaks inline and
        never reaches their barriers; letting the others capture hung the step."""
        runner = self._make_runner()
        runner._rank_barrier_shapes = self._BARRIER_SHAPES
        for counts, expected in (
            ([8000, 50, 3000, 16384], False),
            ([8000, 2000, 3000, 16384], True),
            ([8000, 0, 3000, 4096], False),
            ([8000, 1024, 3000, 4096], False),
        ):
            with self.subTest(counts=counts):
                batch = SimpleNamespace(global_num_tokens_cpu=counts, input_ids=[])
                self.assertIs(runner._every_rank_reaches_rank_barrier(batch), expected)
        runner._rank_barrier_shapes = frozenset()
        batch = SimpleNamespace(global_num_tokens_cpu=[8000] * 4, input_ids=[])
        self.assertFalse(runner._every_rank_reaches_rank_barrier(batch))

    def test_capture_notes_rank_barriers_per_shape(self):
        """Shapes capture largest first, so a barrier noted by a large shape must
        not mark the smaller shapes captured after it."""
        runner = self._make_runner()

        def capture_one_shape(num_tokens, prefix_num_chunks=0):
            if num_tokens >= 2048:
                note_rank_barrier_in_prefill_graph()

        runner.capture_one_shape = capture_one_shape
        with get_flags().dp.override(
            capturing_prefill_graph=True,
            prefill_graph_shape_has_rank_barrier=False,
        ):
            for num_tokens in reversed(self._SHAPES):
                runner._capture_shape(num_tokens)
        self.assertEqual(runner._rank_barrier_shapes, self._BARRIER_SHAPES)

    def test_startup_prime_runs_with_every_rank_reaching_the_breaks(self):
        """The prime is the startup step on which every rank's breaks capture
        together; without the flag they would skip capture and leave it to serving."""
        runner = self._make_runner()
        runner.use_captured_attn_metadata = True
        runner.device_module = mock.Mock()
        runner.backend = SimpleNamespace(replay_session=nullcontext)
        runner.model_runner = SimpleNamespace(model=SimpleNamespace())
        forward_batch = SimpleNamespace(
            lora_ids=None,
            moe_num_token_non_padded=lambda: None,
            moe_dp_real_rows=lambda: None,
        )
        runner.capture_prepare = mock.Mock(return_value=(forward_batch, mock.Mock()))
        seen = []
        runner._run_forward = mock.Mock(
            side_effect=lambda batch, num_tokens: seen.append(
                get_flags().dp.every_rank_reaches_rank_barrier
            )
        )
        parallel = SimpleNamespace(tp_group=mock.Mock(), tp_rank=1)
        with mock.patch.object(runner_module, "get_parallel", return_value=parallel):
            runner._prime_rank_barrier_breaks()
            runner._run_forward.assert_not_called()
            runner._rank_barrier_shapes = self._BARRIER_SHAPES
            runner._prime_rank_barrier_breaks()
        self.assertEqual(seen, [True])
        self.assertIn(runner.capture_prepare.call_args.args[0], self._BARRIER_SHAPES)
        self.assertFalse(get_flags().dp.every_rank_reaches_rank_barrier)


class TestMaterializesDummyExtendNoHostSync(CustomTestCase):
    """An idle DP rank materializing a MAX_LEN dummy extend must not call
    ``torch.tensor(..., device=dev)``, whose pageable H2D copy triggers
    ``cudaStreamSynchronize`` and breaks overlap scheduling."""

    def test_idle_dummy_extend_uses_device_full_not_host_tensor(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch = forward_batch_info.ForwardBatch(
            forward_mode=ForwardMode.IDLE,
            batch_size=0,
            input_ids=torch.empty(0, dtype=torch.int64, device=dev),
            req_pool_indices=torch.empty(0, dtype=torch.int64, device=dev),
            seq_lens=torch.empty(0, dtype=torch.int32, device=dev),
            orig_seq_lens=torch.empty(0, dtype=torch.int32, device=dev),
            seq_lens_cpu=torch.empty(0, dtype=torch.int32),
            out_cache_loc=torch.empty(0, dtype=torch.int64, device=dev),
            seq_lens_sum=0,
            positions=torch.empty(0, dtype=torch.int64, device=dev),
            is_extend_in_batch=True,
            can_run_dp_prefill_cuda_graph=True,
            global_num_tokens_cpu=[0, 4096],
            global_num_tokens_for_logprob_cpu=[0, 1],
            global_num_tokens_gpu=torch.zeros(2, dtype=torch.int64, device=dev),
            global_num_token_non_padded=torch.zeros((), dtype=torch.int32, device=dev),
            global_num_token_non_padded_cpu=0,
        )
        prefill_runner = SimpleNamespace(
            can_replay_dp_padding=lambda logical_counts, bucket_tokens: True,
        )
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(),
            is_draft_worker=False,
            prefill_cuda_graph_runner=prefill_runner,
            attn_tp_sequence_sharded=lambda n: False,
            attn_backend=SimpleNamespace(
                get_cpu_graph_seq_len_fill_value=lambda: 0,
                get_cuda_graph_seq_len_fill_value=lambda: 0,
                late_layer_num_tokens=lambda fb: None,
            ),
        )
        device_tensor_calls = []
        orig_tensor = torch.tensor

        def spy_tensor(*args, **kwargs):
            target = kwargs.get("device")
            if target is not None and torch.device(target).type != "cpu":
                device_tensor_calls.append((args, kwargs))
            return orig_tensor(*args, **kwargs)

        flags_ctx = mock.patch.object(
            forward_batch_info,
            "get_flags",
            return_value=SimpleNamespace(
                dp=SimpleNamespace(
                    prefill_graph_has_dp_gather=True,
                    max_len_with_idle=False,
                )
            ),
        )
        exec_ctx = mock.patch.object(
            forward_batch_info,
            "get_exec",
            return_value=SimpleNamespace(
                graph=SimpleNamespace(
                    cuda_graph_config=SimpleNamespace(
                        prefill=SimpleNamespace(bs=[512, 4096])
                    )
                )
            ),
        )
        parallel = SimpleNamespace(
            attn_tp_size=1,
            attn_dp_size=2,
            attn_dp_rank=0,
            num_dp_ranks=2,
            attn_dp_enabled=True,
            tp_size=2,
            tp_rank=0,
            ep_join_rank_offset=0,
        )
        with (
            flags_ctx,
            exec_ctx,
            mock.patch.object(
                forward_batch_info, "get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(
                        use_world_group_for_gather=False,
                        joiner_skip_all_gather=False,
                        scoped_gather_slot=None,
                        max_len_with_idle=False,
                    )
                ),
            ),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.MEGAMOE,
            ),
            mock.patch.object(
                forward_batch_info, "_kernel_writes_metadata", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "is_pin_memory_available", return_value=False
            ),
            mock.patch.object(
                forward_batch_info, "_dspark_fixed_block_alignment", return_value=None
            ),
            mock.patch.object(
                forward_batch_info,
                "_elastic_should_preserve_local_token_counts",
                return_value=False,
            ),
            mock.patch.object(forward_batch_info, "mambaish_config", return_value=None),
            mock.patch.object(
                forward_batch_info, "set_dp_buffer_len_from_batch", lambda fb: None
            ),
            mock.patch.object(
                forward_batch_info, "set_is_extend_in_batch", lambda flag: None
            ),
            mock.patch(
                "sglang.srt.batch_overlap.two_batch_overlap.TboForwardBatchPreparer.prepare",
                lambda **kwargs: None,
            ),
            mock.patch.object(torch, "tensor", side_effect=spy_tensor),
        ):
            batch.prepare_mlp_sync_batch(model_runner)

        self.assertEqual(device_tensor_calls, [])
        self.assertEqual(batch.forward_mode, ForwardMode.EXTEND)
        self.assertEqual(batch._original_forward_mode, ForwardMode.IDLE)
        self.assertEqual(batch.batch_size, 1)
        self.assertEqual(batch.extend_seq_lens.tolist(), [4096])
        self.assertEqual(batch.seq_lens.tolist(), [4096])
        self.assertEqual(batch.orig_seq_lens.tolist(), [4096])
        self.assertEqual(batch.extend_seq_lens_cpu, [4096])
        self.assertEqual(batch.extend_prefix_lens_cpu, [0])
        self.assertEqual(batch.global_num_token_non_padded.item(), 0)
        self.assertEqual(batch.global_num_token_non_padded_cpu, 0)


class TestPrefillGraphEagerAttentionTail(CustomTestCase):
    ROWS, WIDTH = 16, 2

    @staticmethod
    def _poison(rows, width):
        v = torch.tensor([float("nan"), float("inf"), 1e30])
        return v.repeat((rows * width + 2) // 3)[: rows * width].view(rows, width)

    @staticmethod
    def _expected(rows, width):
        return torch.arange(1.0, rows + 1).unsqueeze(1).expand(rows, width)

    def _batch(self, tokens, cp_metadata=None):
        return SimpleNamespace(
            global_num_token_non_padded_cpu=tokens,
            mha_return_lse=False,
            _attn_output=None,
            out_cache_loc=torch.arange(self.ROWS),
            positions=torch.arange(self.ROWS),
            attn_cp_metadata=cp_metadata,
        )

    def _run(self, batch, *, raw, zero_tail=True, idx_w=None):
        out = self._poison(self.ROWS, self.WIDTH)
        idx = None if idx_w is None else self._poison(self.ROWS, idx_w)
        seen = []

        def forward(q, k, v, layer, fb, save_kv_cache, **kwargs):
            seen.append(len(fb.out_cache_loc))
            res = self._expected(q.shape[0], self.WIDTH).to(q.dtype)
            if idx_w is None:
                return res
            return self._expected(q.shape[0], idx_w).to(q.dtype), res

        q, kv = (
            torch.zeros((self.ROWS, self.WIDTH)),
            torch.zeros((self.ROWS, 1, self.WIDTH)),
        )
        scope = prefill_graph_scope(
            full_graph=False, raw_num_tokens=raw, zero_padded_tail=zero_tail
        )
        patch = mock.patch(
            "sglang.srt.layers.radix_attention.get_attn_backend",
            return_value=SimpleNamespace(forward=forward),
        )
        with set_forward_batch(batch), scope, patch:
            RadixAttention(1, self.WIDTH, 1.0, 1, 0)._eager_attention(
                q, kv, kv, out, True, idx_output=idx
            )
        return out, idx, seen

    def _check_tail(self, buf, keep):
        torch.testing.assert_close(
            buf[:keep], self._expected(keep, buf.shape[1]), rtol=0, atol=0
        )
        self.assertEqual(int(torch.count_nonzero(buf[keep:])), 0)

    def test_tail_zeroing_bounds_and_dual_output(self):
        for raw, keep in ((None, 5), (self.ROWS, 5), (4, 4)):
            with self.subTest(raw=raw):
                batch = self._batch(5)
                out, idx, seen = self._run(batch, raw=raw, idx_w=3)
                self.assertEqual((seen, len(batch.out_cache_loc)), ([5], self.ROWS))
                self._check_tail(out, keep)
                self._check_tail(idx, keep)

    def test_cp_local_rows_bound_tail(self):
        with get_parallel().override(attn_cp_rank=0, attn_cp_size=2):
            cp = SimpleNamespace(per_rank_logical_token=[3, 3], graph_num_tokens=8)
            out, _, seen = self._run(self._batch(6, cp), raw=self.ROWS)
        self.assertEqual(seen, [6])
        self._check_tail(out, 3)

    def test_zero_padded_tail_toggle(self):
        out, idx, _ = self._run(self._batch(5), raw=self.ROWS, zero_tail=False, idx_w=3)
        torch.testing.assert_close(
            out[:5], self._expected(5, self.WIDTH), rtol=0, atol=0
        )
        for buf, w in ((out, self.WIDTH), (idx, 3)):
            torch.testing.assert_close(
                buf[5:], self._poison(self.ROWS, w)[5:], rtol=0, atol=0, equal_nan=True
            )

    def test_dp_padded_load_batch_zeroes_unwritten_tail(self):
        slots = {
            k: SimpleNamespace(slice_for=lambda _b, n: torch.arange(n))
            for k in ("input_ids", "positions", "out_cache_loc")
        }
        runner = TestPrefillCudaGraphPadding()._make_runner()
        runner.enable_cp_bcg_capture = runner.capture_return_pooled_hidden_states = (
            False
        )
        runner._is_breakable_backend = True
        runner._prefill_static_buffers = runner.static_draft_hidden_states = None
        runner._next_token_logits_buffer = lambda _r: None
        runner._prefill_logits_buffer_rows = lambda _b: 1
        runner._prepare_forward_metadata_for_replay = lambda *_a: None
        runner.model_runner = SimpleNamespace(
            attn_tp_sequence_sharded=lambda _: False,
            prepare_dummy_forward_batch=lambda fb: fb,
            runner_ids=None,
        )
        runner.buffer_registry = SimpleNamespace(
            fill_from=lambda *_a, **_kw: None,
            has_slot=slots.__contains__,
            get_slot=slots.__getitem__,
        )
        ids = torch.arange(self.ROWS)
        dp_batch = forward_batch_info.ForwardBatch(
            ForwardMode.EXTEND,
            1,
            ids,
            torch.zeros(1, dtype=torch.int64),
            torch.tensor([9], dtype=torch.int32),
            ids,
            9,
            positions=ids,
            global_num_token_non_padded_cpu=9,
            iteration_ids=SimpleNamespace(bind_replay=lambda *_a, **_kw: None),
        )
        static_batch, _ = runner.load_batch(dp_batch)
        self.assertEqual(
            (runner.raw_num_tokens, static_batch.global_num_token_non_padded_cpu),
            (self.ROWS, 9),
        )
        out, _, seen = self._run(static_batch, raw=runner.raw_num_tokens)
        self.assertEqual(seen, [9])
        self._check_tail(out, 9)


if __name__ == "__main__":
    unittest.main()
