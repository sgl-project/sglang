"""Decoder SWA bounded replay under the prefill-CP breakable CUDA graph."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    LateLayerTail,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.layers.cp import bcg as bcg_pkg
from sglang.srt.layers.cp.bcg.bcg import PrefillCPBCGInput, execute_prefill_cp_bcg
from sglang.srt.layers.cp.bcg.dsv4_bcg import DSV4CPBCGInput
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_interfaces import CPBoundedTailLogits
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    enable_breakable_cuda_graph,
    get_breakable_capture_recorder,
    is_in_breakable_cuda_graph,
    suspend_breakable_cuda_graph,
    use_breakable_capture_recorder,
)
from sglang.srt.models import deepseek_v4, deepseek_v4_mhc, deepseek_v4_replay_tail
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

BCG = "sglang.srt.layers.cp.bcg.bcg"
MODEL = "sglang.srt.models.deepseek_v4"


def _hook_cfg(*, backend, strategy="interleave"):
    return NS(
        enable_encoder_swa_bounded_replay=False,
        dsv4_attn_backend="auto",
        cuda_graph_config=NS(prefill=NS(backend=backend)),
        enable_hisparse=False,
        enable_two_batch_overlap=False,
        pp_size=1,
        speculative_algorithm=None,
        disaggregation_mode="null",
        enable_decoder_swa_bounded_replay=True,
        enable_prefill_cp=True,
        cp_strategy=strategy,
        attn_cp_size=4,
        enable_lora=False,
        lora_paths=None,
    )


class TestAdmission(CustomTestCase):
    def test_hook_admits_cuda_interleave_breakable_only(self):
        cases = (
            (Backend.DISABLED, True, "interleave", True),
            (Backend.BREAKABLE, True, "interleave", True),
            (Backend.FULL, True, "interleave", False),
            (Backend.BREAKABLE, False, "interleave", False),
            (Backend.BREAKABLE, True, "zigzag", False),
        )
        for backend, is_cuda, strategy, admitted in cases:
            with (
                self.subTest(backend=backend, is_cuda=is_cuda, strategy=strategy),
                mock.patch.object(
                    deepseek_v4_hook,
                    "resolving_view",
                    return_value=_hook_cfg(backend=backend, strategy=strategy),
                ),
                mock.patch.object(
                    deepseek_v4_hook,
                    "model_config_of",
                    return_value=NS(hf_config=NS(model_type="deepseek_v41")),
                ),
                mock.patch(
                    "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                    return_value=False,
                ),
                mock.patch.object(
                    deepseek_v4_hook, "attn_dp_enabled_of", return_value=False
                ),
                mock.patch.object(
                    deepseek_v4_hook,
                    "get_platform",
                    return_value=NS(is_cuda=is_cuda, is_hip=not is_cuda),
                ),
            ):
                if admitted:
                    deepseek_v4_hook.validate_deepseek_v41_features(object())
                else:
                    with self.assertRaisesRegex(ValueError, "cannot be combined"):
                        deepseek_v4_hook.validate_deepseek_v41_features(object())

    def test_cp_bcg_follows_the_adapter_bounded_replay_capability(self):
        class Capable:
            supports_decoder_bounded_replay = True

            @staticmethod
            def supports(server_args):
                return True

        class Incapable(Capable):
            supports_decoder_bounded_replay = False

        self.assertFalse(PrefillCPBCGInput.supports_decoder_bounded_replay)
        self.assertTrue(DSV4CPBCGInput.supports_decoder_bounded_replay)
        for bounded in (False, True):
            cfg = NS(
                enable_prefill_cp=True,
                tp_size=4,
                cp_strategy="interleave",
                enable_decoder_swa_bounded_replay=bounded,
            )
            for adapter, expected in ((Capable, True), (Incapable, not bounded)):
                with (
                    self.subTest(bounded=bounded, adapter=adapter.__name__),
                    mock.patch.object(bcg_pkg, "resolving_view", return_value=cfg),
                    mock.patch.object(
                        bcg_pkg, "resolved_view", return_value=NS(attn_cp_size=4)
                    ),
                    mock.patch.object(
                        bcg_pkg,
                        "attention_backends_of",
                        return_value=("dsv4", None),
                    ),
                    mock.patch.object(
                        bcg_pkg, "get_cp_bcg_input_type", return_value=adapter
                    ),
                ):
                    self.assertEqual(
                        bcg_pkg.supports_prefill_cp_bcg(object()), expected
                    )


class TestBackend(CustomTestCase):
    def _backend(self):
        backend = DeepseekV4AttnBackend.__new__(DeepseekV4AttnBackend)
        backend.enable_decoder_swa_bounded_replay = True
        backend.model_runner = NS(spec_algorithm=NS(is_dspark=lambda: False))
        return backend

    def test_cp_skips_the_in_graph_tail_capacity(self):
        backend = self._backend()
        backend._prefill_graph_seq_limit = lambda: None
        backend._prefill_graph_fits_late_tail = mock.Mock(return_value=False)
        batch = NS(seq_lens_cpu=torch.tensor([9000]), extend_seq_lens_cpu=[9000])
        with mock.patch.object(
            deepseek_v4_backend, "late_layer_whole_extend", return_value=None
        ):
            for outside, expected in ((False, False), (True, True)):
                with self.subTest(tail_outside_prefill_graph=outside):
                    backend.tail_outside_prefill_graph = outside
                    self.assertEqual(
                        backend.can_run_prefill_cuda_graph(batch), expected
                    )
            self.assertTrue(backend.vote_prefill_cuda_graph(object()))

    def test_cp_tail_entry_uses_the_tail_row_counts(self):
        backend = self._backend()
        cp_metadata = NS(per_rank_actual_token=[3, 3, 3, 3], total_seq_lens=10)
        tail = NS(real_rows_count=None, cp_metadata=cp_metadata)
        tail_metadata = NS(
            late_layer_tail=tail, core_attn_metadata=NS(request_window_layout=None)
        )
        backend.tail_forward_metadata = tail_metadata
        backend.forward_metadata = full = object()
        backend.token_to_kv_pool = NS(request_window=None)
        backend._activate_request_window = lambda: None
        full_cp = object()
        batch = NS(
            attn_cp_metadata=full_cp,
            global_num_token_non_padded_cpu=4096,
            global_num_token_non_padded=torch.tensor(4096),
            num_token_non_padded=torch.tensor(1024),
        )
        non_padded_gpu = batch.global_num_token_non_padded
        local = batch.num_token_non_padded
        buffer_lens = []
        with (
            mock.patch.object(
                deepseek_v4_backend, "get_local_dp_buffer_len", return_value=4096
            ),
            mock.patch.object(
                deepseek_v4_backend,
                "set_local_dp_buffer_len",
                side_effect=buffer_lens.append,
            ),
        ):
            saved = backend.enter_late_layer_tail(batch)
            self.assertIs(backend.forward_metadata, tail_metadata)
            self.assertIs(batch.attn_cp_metadata, cp_metadata)
            self.assertEqual(batch.global_num_token_non_padded_cpu, 10)
            self.assertIsNone(batch.global_num_token_non_padded)
            self.assertIsNone(batch.num_token_non_padded)
            backend.exit_late_layer_tail(saved, batch)
        self.assertEqual(buffer_lens, [12, 4096])
        self.assertIs(backend.forward_metadata, full)
        self.assertIs(batch.attn_cp_metadata, full_cp)
        self.assertEqual(batch.global_num_token_non_padded_cpu, 4096)
        self.assertIs(batch.global_num_token_non_padded, non_padded_gpu)
        self.assertIs(batch.num_token_non_padded, local)


class TestBreakHelpers(CustomTestCase):
    def test_suspend_restores_the_graph_flag_and_recorder(self):
        recorder = object()
        with enable_breakable_cuda_graph(), use_breakable_capture_recorder(recorder):
            with suspend_breakable_cuda_graph():
                self.assertFalse(is_in_breakable_cuda_graph())
                self.assertIsNone(get_breakable_capture_recorder())
            self.assertTrue(is_in_breakable_cuda_graph())
            self.assertIs(get_breakable_capture_recorder(), recorder)

    def test_packer_adopts_a_filled_buffer(self):
        packer = AuxHiddenStatePacker(2)
        packer.append(torch.ones(3, 2))
        self.assertEqual(tuple(packer.buffer.shape), (3, 4))
        filled = torch.arange(12.0).view(3, 4)
        packer.adopt_packed(filled, 2)
        self.assertEqual(len(packer), 2)
        self.assertIs(packer.finalize(), filled)

    def test_replay_tail_gate_needs_a_warm_runner_and_a_cp_tail(self):
        tail_graph = deepseek_v4_replay_tail.DecoderReplayTail.__new__(
            deepseek_v4_replay_tail.DecoderReplayTail
        )
        tail = NS(positions=torch.arange(6))
        flags = NS(dp=NS(capturing_prefill_graph=False))
        recorder = NS(recording=False)
        cls = deepseek_v4_replay_tail.DecoderReplayTail
        with (
            mock.patch.object(deepseek_v4_replay_tail, "get_flags", return_value=flags),
            mock.patch.object(
                deepseek_v4_replay_tail,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            mock.patch(
                "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                return_value=False,
            ),
            mock.patch.object(cls, "_cp_tail_supported", return_value=True),
            mock.patch.object(cls, "_can_capture_moe_bound", return_value=True),
        ):
            for warm, rows, tail_arg, expected in (
                (True, 8, tail, True),
                (False, 8, tail, False),
                (True, None, tail, False),
                (True, 8, None, False),
            ):
                with self.subTest(warm=warm, rows=rows, tail=tail_arg is not None):
                    tail_graph.runner = NS(warm=warm, bucket_rows=lambda n, r=rows: r)
                    self.assertEqual(
                        tail_graph.can_run_in_cp_bcg(tail_arg, NS()), expected
                    )
            tail_graph.runner = NS(warm=True, bucket_rows=lambda n: 8)
            flags.dp.capturing_prefill_graph = True
            self.assertFalse(tail_graph.can_run_in_cp_bcg(tail, NS()))


def _cp_tail():
    return LateLayerTail(
        token_indices=torch.tensor([1, 3]),
        positions=torch.tensor([5, 13, 0]),
        extend_seq_lens=torch.tensor([2]),
        extend_seq_lens_cpu=[2],
        swa_out_cache_loc=torch.empty(0, dtype=torch.int32),
        pad_rows=1,
        cp_metadata=NS(per_rank_actual_token=[3, 3], total_seq_lens=5),
        local_lens_cpu=[2],
        global_token_indices=torch.tensor([5, 6, 12, 13, 14]),
    )


class TestCpBoundedTailBreak(CustomTestCase):
    def _run(self, *, tail, capture_dspark, replay):
        streams = torch.arange(4 * 1 * 2, dtype=torch.float32).view(4, 1, 2) + 1
        pre = torch.arange(4, dtype=torch.float32).view(4, 1) + 10
        early_aux = torch.arange(4 * 4, dtype=torch.float32).view(4, 4) + 100
        rows = 4 if tail is None else 3
        residual = torch.full((rows, 1, 2), 7.0)
        tail_pre = torch.full((rows, 1), 8.0)
        tail_aux = torch.full((rows, 2), 9.0)
        replay_tail = NS(
            can_run_in_cp_bcg=mock.Mock(return_value=replay),
            run=mock.Mock(return_value=(residual, tail_pre, [tail_aux])),
        )
        live_batch = NS(name="live")
        graph_batch = NS(name="graph")
        backend = NS(
            prefill_graph_replay_batch=live_batch,
            tail_forward_metadata=NS(late_layer_tail=tail),
            write_tail_source_kv=mock.Mock(),
            enter_late_layer_tail=mock.Mock(return_value="saved"),
            exit_late_layer_tail=mock.Mock(),
        )
        model = NS(
            late_layer_start=2,
            end_layer=4,
            hidden_size=2,
            dspark_layers_to_capture=[0, 3] if capture_dspark else None,
            layers=[NS(self_attn=object()) for _ in range(4)],
            late_layer_vl_routing=False,
            decoder_replay_tail=replay_tail,
            _check_late_layer_tail_readers=mock.Mock(),
        )
        out_streams = torch.full_like(streams, -1.0)
        out_pre = torch.full_like(pre, -1.0)
        out_aux = torch.full((4, 4), -1.0) if capture_dspark else None
        ctx = NS(forward_batch=graph_batch)
        eager = mock.Mock(
            return_value=deepseek_v4_mhc.HcState(residual.clone(), tail_pre.clone())
        )
        with (
            mock.patch.object(
                deepseek_v4, "get_tc_piecewise_forward_context", return_value=ctx
            ),
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            mock.patch.object(
                deepseek_v4,
                "get_moe_a2a_backend",
                return_value=NS(is_none=lambda: False),
            ),
            mock.patch.object(deepseek_v4, "note_rank_barrier_in_prefill_graph"),
            mock.patch.object(deepseek_v4, "_cp_bounded_tail_eager", eager),
        ):
            deepseek_v4._cp_bounded_tail(
                model,
                streams,
                pre,
                torch.ones(4, 2),
                torch.arange(4),
                torch.arange(4),
                torch.arange(4),
                early_aux if capture_dspark else None,
                1 if capture_dspark else 0,
                out_streams,
                out_pre,
                out_aux,
            )
        self.assertIs(ctx.forward_batch, graph_batch)
        self.assertIsNone(backend.prefill_graph_replay_batch)
        return NS(
            backend=backend,
            replay_tail=replay_tail,
            eager=eager,
            live_batch=live_batch,
            streams=streams,
            early_aux=early_aux,
            residual=residual,
            tail_pre=tail_pre,
            out_streams=out_streams,
            out_pre=out_pre,
            out_aux=out_aux,
        )

    def test_tail_rows_go_back_to_the_shard_without_dspark(self):
        for replay in (True, False):
            with self.subTest(replay=replay):
                r = self._run(tail=_cp_tail(), capture_dspark=False, replay=replay)
                r.backend.write_tail_source_kv.assert_called_once()
                run_batch = r.backend.enter_late_layer_tail.call_args.args[0]
                self.assertIsNot(run_batch, r.live_batch)
                self.assertEqual(run_batch.name, "live")
                r.backend.exit_late_layer_tail.assert_called_once_with(
                    "saved", run_batch
                )
                self.assertEqual(r.replay_tail.run.called, replay)
                self.assertEqual(r.eager.called, not replay)
                expected = torch.zeros_like(r.streams)
                expected[[1, 3]] = r.residual[:2]
                torch.testing.assert_close(r.out_streams, expected)
                expected_pre = torch.zeros(4, 1)
                expected_pre[[1, 3]] = r.tail_pre[:2]
                torch.testing.assert_close(r.out_pre, expected_pre)

    def test_dspark_keeps_tail_rows_compact_with_their_captures(self):
        r = self._run(tail=_cp_tail(), capture_dspark=True, replay=True)
        torch.testing.assert_close(r.out_streams[:3], r.residual)
        torch.testing.assert_close(r.out_pre[:3], r.tail_pre)
        # Early capture: the tail rows of column block 0, a zero pad row after.
        torch.testing.assert_close(r.out_aux[:2, :2], r.early_aux[[1, 3], :2])
        torch.testing.assert_close(r.out_aux[2, :2], torch.zeros(2))
        torch.testing.assert_close(r.out_aux[:3, 2:], torch.full((3, 2), 9.0))

    def test_without_a_tail_every_row_runs_eagerly(self):
        r = self._run(tail=None, capture_dspark=False, replay=True)
        r.backend.write_tail_source_kv.assert_not_called()
        r.backend.enter_late_layer_tail.assert_not_called()
        r.replay_tail.run.assert_not_called()
        r.eager.assert_called_once()
        torch.testing.assert_close(r.out_streams, r.residual)


class _TailModel(NS, CPBoundedTailLogits):
    prepare_cp_logits_inputs = DeepseekV4ForCausalLM.prepare_cp_logits_inputs


def _batch():
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.arange(6),
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([6]),
        out_cache_loc=torch.arange(6),
        seq_lens_sum=6,
        positions=torch.arange(6),
        extend_seq_lens=torch.tensor([6]),
        extend_seq_lens_cpu=[6],
        extend_prefix_lens_cpu=[0],
        extend_logprob_start_lens_cpu=[6],
        dp_padding_mode=NS(is_max_len=lambda: True),
    )


class TestCompactCpTailGather(CustomTestCase):
    def test_bcg_gathers_compact_dspark_tail_with_its_cp_layout(self):
        batch = _batch()
        static_batch = _batch()
        full_cp = NS(per_rank_actual_token=[4, 4], total_seq_lens=6)
        tail_cp = NS(per_rank_actual_token=[2, 2], total_seq_lens=3)
        static_batch.attn_cp_metadata = full_cp
        global_indices = torch.tensor([1, 4, 5])
        tail = NS(
            extend_seq_lens=torch.tensor([3]),
            extend_seq_lens_cpu=[3],
            token_indices=torch.tensor([0, 2]),
            global_token_indices=global_indices,
            cp_metadata=tail_cp,
        )
        backend = NS(tail_forward_metadata=NS(late_layer_tail=tail))
        model = _TailModel(
            capture_aux_hidden_states=True,
            model=NS(late_layer_start=1),
            pp_group=NS(is_last_rank=True),
            lm_head=object(),
            logits_processor=mock.Mock(return_value=NS()),
        )
        # Four bucket rows per rank; the first two are this rank's tail rows.
        local_hidden = torch.arange(12, dtype=torch.float32).view(4, 3)
        local_pre = torch.ones(4, 3)
        local_aux = torch.arange(20, dtype=torch.float32).view(4, 5)
        runner = NS(
            prefill_cp_bcg_input=NS(live_local_tokens=4),
            model_runner=NS(model=model),
            backend=NS(
                replay=mock.Mock(return_value=((local_hidden, local_pre), local_aux))
            ),
            _prefill_forward_context=lambda *a, **kw: nullcontext(),
        )
        seen = []

        def gather(x, fb, *_args):
            first = x[0] if isinstance(x, tuple) else x
            seen.append((fb.attn_cp_metadata, tuple(first.shape)))
            if isinstance(x, tuple):
                return tuple(torch.cat([t, t + 100], dim=0) for t in x)
            return torch.cat([x, x + 100], dim=0)

        with (
            get_parallel().override(attn_cp_rank=1, attn_cp_size=2),
            mock.patch(MODEL + ".get_attn_backend", return_value=backend),
            mock.patch(MODEL + ".LogitsMetadata.from_forward_batch", return_value=NS()),
            mock.patch(BCG + ".cp_gather_after_forward", side_effect=gather),
            mock.patch(BCG + ".torch.cuda.current_stream", return_value=None),
        ):
            output = execute_prefill_cp_bcg(runner, batch, static_batch, 8, 6)

        self.assertEqual(seen, [(tail_cp, (2, 3)), (tail_cp, (2, 5))])
        self.assertIs(static_batch.attn_cp_metadata, full_cp)
        args = model.logits_processor.call_args.args
        torch.testing.assert_close(args[0], batch.input_ids[global_indices])
        self.assertEqual(tuple(args[1].shape), (3, 3))
        self.assertEqual(tuple(args[4].shape), (3, 5))
        self.assertIs(output.hidden_states_token_indices, global_indices)


if __name__ == "__main__":
    unittest.main()
