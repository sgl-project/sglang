"""GaaD CUDA graph selection and metadata on CPU tensors."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as graphs
from sglang.srt.model_executor.runner import gaad_cuda_graph_runner as gaad
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def make_batch(width, bs):
    return NS(
        batch_size=bs,
        forward_mode=ForwardMode.DECODE if width == 1 else ForwardMode.TARGET_VERIFY,
        input_ids=torch.zeros(bs * width, dtype=torch.int64),
        spec_info=(
            None
            if width == 1
            else NgramVerifyInput(draft_token_num=width, custom_mask=torch.ones(2))
        ),
        replace_embeds=None,
        beam=None,
    )


class TestGaaDGraphs(CustomTestCase):
    def setUp(self):
        r = self.runner = gaad.GaaDCudaGraphRunner.__new__(gaad.GaaDCudaGraphRunner)
        r.model_runner = NS(
            model=None,
            model_config=None,
            spec_algorithm=SpeculativeAlgorithm.GAAD,
            prefill_attention_backend_str="triton",
            decode_attention_backend_str="triton",
            device="cuda",
            lora_manager=None,
            hisparse_coordinator=None,
            use_mla_backend=False,
            is_hybrid_swa=False,
        )
        r.backend = MagicMock(spec=gaad.FullCudaGraphBackend)
        r.buffers = NS(custom_mask=torch.ones(64, dtype=torch.bool))
        r.capture_forward_mode = ForwardMode.TARGET_VERIFY
        r.captured_req_width = r.speculative_num_draft_tokens = 8
        r.capture_bs = [1, 2, 3, 4, 8, 16, 32, 64]
        r.max_bs = 64
        r.pp_size = 1
        r.enable_torch_compile = r.disable_padding = False
        r.require_mlp_sync = r.require_mlp_tp_gather = False
        r.is_encoder_decoder = r.ragged_verify_mode = False
        r.enable_two_batch_overlap = r.record_nolora_graph = False
        self.parallel = NS(tp_size=1)
        self.deterministic = NS(enable_deterministic_inference=False)
        self.enterContext(
            patch.object(
                gaad, "get_exec", return_value=NS(deterministic=self.deterministic)
            )
        )
        self.enterContext(
            patch.object(gaad, "get_parallel", return_value=self.parallel)
        )
        self.enterContext(patch.object(gaad, "mambaish_config", return_value=None))
        self.enterContext(
            patch.object(graphs, "megakernel_can_run_graph", return_value=True)
        )
        self.captured = {}

        def record(view):
            for bs in view.capture_bs:
                key = view._make_graph_key(bs)
                self.assertNotIn(key, self.captured)
                self.captured[key] = (
                    view.capture_forward_mode,
                    view.get_spec_info(bs * view.captured_req_width),
                )

        self.enterContext(
            patch.object(graphs.DecodeCudaGraphRunner, "_capture_one_stream", record)
        )

    def test_only_gaad_selects_this_runner(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        model = self.runner.model_runner
        model.decode_graph_runner_cls = None
        self.assertIs(
            ModelRunner._decode_cuda_graph_runner_cls(model), gaad.GaaDCudaGraphRunner
        )
        model.spec_algorithm = SpeculativeAlgorithm.NGRAM
        self.assertIs(
            ModelRunner._decode_cuda_graph_runner_cls(model),
            graphs.DecodeCudaGraphRunner,
        )

    def test_graphs_share_storage_and_keep_width_specific_metadata(self):
        r = self.runner
        r._capture_one_stream()
        self.assertEqual(len(self.captured), len(r.capture_bs) + 7 * 6)

        def replay(view, batch, pp):
            self.assertIs(view.buffers, r.buffers)
            self.assertIs(view.backend, r.backend)
            key = view._make_graph_key(
                view._pad_to_bucket(batch.batch_size, view.capture_bs)
            )
            return self.captured[key]

        with patch.object(graphs.DecodeCudaGraphRunner, "execute", replay):
            for width in (1, 8, 2, 3, 7, 4, 1, 5, 6, 8):
                for bs in (1, 2, 3, 7, 16, 31, 32):
                    batch = make_batch(width, bs)
                    self.assertTrue(r.can_run_graph(batch))
                    mode, info = r.execute(batch)
                    self.assertEqual(mode, batch.forward_mode)
                    if width == 1:
                        self.assertIsNone(info)
                    else:
                        self.assertEqual(info.num_tokens_per_req, width)
                        self.assertIsNone(info.custom_mask)
        self.assertEqual(r.captured_req_width, 8)
        self.assertEqual(r.capture_forward_mode, ForwardMode.TARGET_VERIFY)

    def test_wrong_shapes_and_missing_buckets_fall_back(self):
        r = self.runner
        r.disable_padding = True
        r.backend.can_run.side_effect = lambda fb, key: key in self.captured
        r._capture_one_stream()
        self.assertFalse(r.can_run_graph(make_batch(1, 33)))
        self.assertFalse(r.can_run_graph(make_batch(4, 33)))
        self.assertTrue(r.can_run_graph(make_batch(8, 64)))
        self.assertFalse(r.can_run_graph(make_batch(9, 4)))
        batch = make_batch(4, 3)
        batch.input_ids = torch.zeros(3 * 8, dtype=torch.int64)
        self.assertFalse(r.can_run_graph(batch))
        self.assertFalse(r.can_run_graph(make_batch(2, 3)))
        self.assertTrue(r.can_run_graph(make_batch(2, 4)))
        self.assertTrue(r.can_run_graph(make_batch(8, 3)))

    def test_deterministic_triton_keeps_uniform_kv_indices(self):
        self.deterministic.enable_deterministic_inference = True
        self.runner._capture_one_stream()
        self.assertFalse(self.runner.gaad_causal_verify)
        self.assertEqual(len(self.captured), len(self.runner.capture_bs))
        for _, info in self.captured.values():
            self.assertFalse(getattr(info, "gaad_packed_verify", False))

    def test_unsupported_configuration_only_captures_original_grid(self):
        r = self.runner
        self.parallel.tp_size = 2
        r._capture_one_stream()
        self.assertEqual(len(self.captured), len(r.capture_bs))
        for _, info in self.captured.values():
            self.assertIs(info.custom_mask, r.buffers.custom_mask)
        self.assertFalse(r.can_run_graph(make_batch(1, 2)))
        self.assertTrue(r.can_run_graph(make_batch(8, 2)))
        self.parallel.tp_size = 1
        r.model_runner.decode_attention_backend_str = "flashinfer"
        self.assertFalse(r._supports_short_graphs())


if __name__ == "__main__":
    unittest.main()
