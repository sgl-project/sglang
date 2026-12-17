"""GaaD CUDA graph selection and metadata on CPU tensors."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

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
        args = self.enterContext(
            published_topology(
                device="cpu", attention_backend="triton", speculative_algorithm="GAAD"
            )
        )
        hf_config = NS(architectures=["Qwen3ForCausalLM"], model_type="qwen3")
        model = MagicMock(
            model=torch.nn.Identity(),
            model_config=NS(
                hf_config=hf_config,
                hf_text_config=hf_config,
                is_encoder_decoder=False,
                hidden_size=128,
                vocab_size=256,
                dtype=torch.float16,
            ),
            spec_algorithm=SpeculativeAlgorithm.GAAD,
            prefill_attention_backend_str="triton",
            decode_attention_backend_str="triton",
            device="cuda",
            server_args=args,
            is_draft_worker=False,
            lora_manager=None,
            hisparse_coordinator=None,
            use_mla_backend=False,
            is_hybrid_swa=False,
        )
        model.attn_backend.dllm_attention = None
        model.attn_backend.get_decode_graph_variants.return_value = None
        model.ngram_embedding_manager.enabled = False
        model.decode_num_tokens_per_req.return_value = 8
        # Use the production constructor with CPU buffers and a capture recorder.
        with (
            patch.object(
                graphs,
                "get_batch_sizes_to_capture",
                return_value=([1, 2, 3, 4, 8, 16, 32, 64], []),
            ),
            patch.object(
                graphs,
                "resolve_decode_backend",
                return_value=MagicMock(spec=gaad.FullCudaGraphBackend),
            ),
            patch.object(graphs.DecodeInputBuffers, "create") as buffers,
            patch.object(graphs, "build_decode_registry"),
            patch.object(graphs.DecodeCudaGraphRunner, "capture"),
        ):
            buffers.return_value.custom_mask = torch.ones(64, dtype=torch.bool)
            self.runner = gaad.GaaDCudaGraphRunner(
                model, speculative_num_steps=7, speculative_num_draft_tokens=8
            )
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
        self.assertEqual(len(self.captured), 2 * len(r.capture_bs))

        def replay(view, batch, pp):
            self.assertIs(view.buffers, r.buffers)
            self.assertIs(view.backend, r.backend)
            key = view._make_graph_key(
                view._pad_to_bucket(batch.batch_size, view.capture_bs)
            )
            return self.captured[key]

        with patch.object(graphs.DecodeCudaGraphRunner, "execute", replay):
            for width in (1, 8, 1, 8):
                for bs in (1, 2, 3, 7, 16, 31, 32, 39, 64):
                    batch = make_batch(width, bs)
                    self.assertTrue(r.can_run_graph(batch))
                    mode, info = r.execute(batch)
                    self.assertEqual(mode, batch.forward_mode)
                    if width == 1:
                        self.assertIsNone(info)
                    else:
                        self.assertEqual(info.num_tokens_per_req, 8)

    def test_reject_incompatible_shapes_and_modes(self):
        r = self.runner
        r._capture_one_stream()
        self.assertFalse(r.can_run_graph(make_batch(1, 65)))
        self.assertTrue(r.can_run_graph(make_batch(8, 64)))
        self.assertFalse(r.can_run_graph(make_batch(4, 4)))
        batch = make_batch(1, 4)
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        self.assertFalse(r.can_run_graph(batch))
        batch = make_batch(1, 4)
        batch.spec_info = make_batch(8, 4).spec_info
        self.assertFalse(r.can_run_graph(batch))
        r.disable_padding = True
        self.assertFalse(r.has_decode_bucket(7))
        self.assertTrue(r.has_decode_bucket(8))

    def test_unsupported_configuration_keeps_verify_only(self):
        self.parallel.tp_size = 2
        r = self.runner
        r._capture_one_stream()
        self.assertFalse(r.can_run_graph(make_batch(1, 4)))
        self.assertTrue(r.can_run_graph(make_batch(8, 4)))
        self.assertEqual(len(self.captured), len(r.capture_bs))


if __name__ == "__main__":
    unittest.main()
