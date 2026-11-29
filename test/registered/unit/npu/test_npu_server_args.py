import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.cuda_graph_hook import handle_cuda_graph_config
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.platform_hook import handle_npu_backends
from sglang.srt.hardware_backend.npu.utils import set_default_server_args
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestJetNPUServerArgs(CustomTestCase):
    def make_args(self, architecture):
        args = ServerArgs(
            device="npu",
            model_path="/workspace/model",
            linear_attn_backend="triton",
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture]),
            dtype=torch.bfloat16,
            is_multimodal=False,
        )
        return args

    def resolve_npu_args(self, args):
        handle_cuda_graph_config(args)
        handle_npu_backends(args)
        return resolving_view(args)

    @patch(
        "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
        return_value=32 * 1024,
    )
    def test_jet_default_graphs_keep_prefix_reuse_and_overlap_enabled(self, _memory):
        for architecture, decode_backend in (
            ("JetNemotronForCausalLM", Backend.FULL),
            ("JetVLMForConditionalGeneration", Backend.DISABLED),
        ):
            with self.subTest(architecture=architecture):
                args = self.make_args(architecture)
                cfg = self.resolve_npu_args(args)
                self.assertEqual(cfg.page_size, 128)
                self.assertFalse(cfg.disable_radix_cache)
                self.assertFalse(cfg.disable_overlap_schedule)
                self.assertEqual(cfg.cuda_graph_config.decode.backend, decode_backend)
                self.assertEqual(
                    cfg.cuda_graph_config.prefill.backend, Backend.DISABLED
                )
                self.assertEqual(cfg.cuda_graph_config.decode.max_bs, 16)
                self.assertEqual(cfg.attention_backend, "ascend")
                self.assertIsNone(args.cuda_graph_config)

    @patch(
        "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
        return_value=32 * 1024,
    )
    def test_jet_can_disable_default_decode_graph(self, _memory):
        args = self.make_args("JetNemotronForCausalLM")
        args.cuda_graph_backend_decode = Backend.DISABLED
        cfg = self.resolve_npu_args(args)
        self.assertEqual(cfg.cuda_graph_config.decode.backend, Backend.DISABLED)
        self.assertEqual(cfg.cuda_graph_config.prefill.backend, Backend.DISABLED)
        self.assertFalse(cfg.disable_radix_cache)
        self.assertFalse(cfg.disable_overlap_schedule)

    @patch(
        "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
        return_value=32 * 1024,
    )
    def test_jet_requires_eager_prefill(self, _memory):
        for backend in (Backend.FULL, Backend.BREAKABLE):
            with self.subTest(backend=backend):
                args = self.make_args("JetNemotronForCausalLM")
                args.cuda_graph_backend_prefill = backend
                with self.assertRaisesRegex(ValueError, "require eager prefill"):
                    self.resolve_npu_args(args)

    @patch(
        "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
        return_value=32 * 1024,
    )
    def test_jet_falls_back_only_for_unsupported_default_graphs(self, _memory):
        for field, value, message in (
            ("page_size", 64, "page-size 128"),
            ("tp_size", 2, "single-card"),
            ("speculative_algorithm", "EAGLE", "non-speculative"),
            ("linear_attn_backend", "flashinfer", "Triton linear attention"),
        ):
            with self.subTest(field=field):
                args = self.make_args("JetNemotronForCausalLM")
                setattr(args, field, value)
                cfg = self.resolve_npu_args(args)
                self.assertEqual(cfg.cuda_graph_config.decode.backend, Backend.DISABLED)
                self.assertEqual(
                    cfg.cuda_graph_config.prefill.backend, Backend.DISABLED
                )

                args = self.make_args("JetNemotronForCausalLM")
                args.cuda_graph_backend_decode = Backend.FULL
                setattr(args, field, value)
                with self.assertRaisesRegex(ValueError, message):
                    self.resolve_npu_args(args)

    @patch(
        "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
        return_value=32 * 1024,
    )
    def test_other_models_keep_cache_and_graph_settings(self, _memory):
        args = self.make_args("Qwen2ForCausalLM")
        args.page_size = 16
        args.cuda_graph_config = CudaGraphConfig()
        args.cuda_graph_config.decode.max_bs = 16
        original_graphs = args.cuda_graph_config.to_dict()
        cfg = self.resolve_npu_args(args)
        self.assertEqual(cfg.page_size, 16)
        self.assertFalse(cfg.disable_radix_cache)
        self.assertFalse(cfg.disable_overlap_schedule)
        self.assertEqual(cfg.cuda_graph_config.to_dict(), original_graphs)

    @patch(
        "sglang.srt.hardware_backend.npu.utils.get_npu_memory_capacity",
        return_value=32 * 1024,
    )
    def test_npu_defaults_do_not_require_model_config(self, _memory):
        args = self.make_args("Qwen2ForCausalLM")
        del args._model_config
        del args.model_path
        args.cuda_graph_config = CudaGraphConfig()
        set_default_server_args(args)
        cfg = resolving_view(args)
        self.assertEqual(cfg.page_size, 128)
        self.assertEqual(cfg.cuda_graph_config.decode.max_bs, 16)

    def test_jet_graph_hook_skips_non_npu_and_instance_connectors(self):
        for device, model_path in (
            ("cuda", "/workspace/model"),
            ("npu", "instance://1"),
        ):
            with self.subTest(device=device, model_path=model_path):
                args = self.make_args("JetNemotronForCausalLM")
                args.device = device
                args.model_path = model_path
                del args._model_config
                args.cuda_graph_backend_prefill = Backend.DISABLED
                args.cuda_graph_backend_decode = Backend.FULL
                handle_cuda_graph_config(args)
                self.assertEqual(
                    resolving_view(args).cuda_graph_config.decode.backend, Backend.FULL
                )


if __name__ == "__main__":
    unittest.main()
