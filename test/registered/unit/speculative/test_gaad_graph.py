"""GaaD CUDA graph selection and metadata on CPU tensors."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch
from transformers import Qwen3Config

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
from sglang.srt.model_executor.runner.gaad_cuda_graph_runner import GaaDCudaGraphRunner
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def make_batch(width, bs):
    info = None
    if width != 1:
        info = NgramVerifyInput(draft_token_num=width, custom_mask=torch.ones(2))
    return NS(
        batch_size=bs,
        forward_mode=ForwardMode.DECODE if width == 1 else ForwardMode.TARGET_VERIFY,
        input_ids=torch.zeros(bs * width, dtype=torch.int64),
        spec_info=info,
        replace_embeds=None,
        beam=None,
    )


class TestGaaDGraphs(CustomTestCase):
    def capture(self, tp_size=1):
        args = self.enterContext(
            published_topology(
                device="cpu",
                tp_size=tp_size,
                attention_backend="triton",
                speculative_algorithm="GAAD",
            )
        )
        hf_config = Qwen3Config(architectures=["Qwen3ForCausalLM"])
        model = MagicMock(
            model=torch.nn.Identity(),
            model_config=NS(
                hf_config=hf_config,
                hf_text_config=hf_config,
                linear_attn_registry_result=None,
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
        # Construct the real runner, recording graph metadata without a GPU.
        sizes = [1, 2, 3, 4, 8, 16, 32, 64]
        backend = MagicMock(spec=FullCudaGraphBackend)
        with (
            patch.multiple(
                graphs,
                get_batch_sizes_to_capture=MagicMock(return_value=(sizes, [])),
                resolve_decode_backend=MagicMock(return_value=backend),
                build_decode_registry=MagicMock(),
            ),
            patch.object(graphs.DecodeInputBuffers, "create") as buffers,
            patch.object(graphs.DecodeCudaGraphRunner, "capture"),
        ):
            buffers.return_value.custom_mask = torch.ones(64, dtype=torch.bool)
            runner = GaaDCudaGraphRunner(
                model, speculative_num_steps=7, speculative_num_draft_tokens=8
            )
        self.captured = {}

        def record(view):
            for bs in view.capture_bs:
                key = view._make_graph_key(bs)
                self.assertNotIn(key, self.captured)
                info = view.get_spec_info(bs * view.captured_req_width)
                self.captured[key] = (view.capture_forward_mode, info)

        with patch.object(graphs.DecodeCudaGraphRunner, "_capture_one_stream", record):
            runner._capture_one_stream()
        return runner

    def test_only_gaad_selects_this_runner(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        def select(algo):
            model = NS(decode_graph_runner_cls=None, spec_algorithm=algo)
            return ModelRunner._decode_cuda_graph_runner_cls(model)

        self.assertIs(select(SpeculativeAlgorithm.GAAD), GaaDCudaGraphRunner)
        self.assertIs(select(SpeculativeAlgorithm.NGRAM), graphs.DecodeCudaGraphRunner)

    def test_graphs_share_storage_and_keep_width_specific_metadata(self):
        r = self.capture()
        self.assertEqual(len(self.captured), 2 * len(r.capture_bs))

        def replay(view, batch, pp):
            self.assertIs(view.buffers, r.buffers)
            self.assertIs(view.backend, r.backend)
            bs = view._pad_to_bucket(batch.batch_size, view.capture_bs)
            return self.captured[view._make_graph_key(bs)]

        with patch.object(graphs.DecodeCudaGraphRunner, "execute", replay):
            for bs in (1, 2, 3, 7, 16, 31, 32, 39, 64):
                for width in (1, 8):
                    batch = make_batch(width, bs)
                    self.assertTrue(r.can_run_graph(batch))
                    mode, info = r.execute(batch)
                    self.assertEqual(mode, batch.forward_mode)
                    if width == 1:
                        self.assertIsNone(info)
                    else:
                        self.assertEqual(info.num_tokens_per_req, 8)

    def test_reject_incompatible_shapes_and_modes(self):
        r = self.capture()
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
        r = self.capture(tp_size=2)
        self.assertFalse(r.can_run_graph(make_batch(1, 4)))
        self.assertTrue(r.can_run_graph(make_batch(8, 4)))
        self.assertEqual(len(self.captured), len(r.capture_bs))


if __name__ == "__main__":
    unittest.main()
