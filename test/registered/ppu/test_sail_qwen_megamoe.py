"""SAIL Qwen MegaMoE routing, shared-gate rounding and verify overlap."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.moe import qwen
from sglang.srt.layers.moe import mega_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.runtime_context import get_context, get_disagg, get_platform
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

_CONFIG = NS(
    model_type="qwen4_exp_text",
    hidden_size=2560,
    num_experts=512,
    num_experts_per_tok=10,
)


@unittest.skipUnless(is_sail(), "requires SAIL")
class TestQwenMegaMoE(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(get_context().override_server_args(model_path="dummy"))
        self.enterContext(get_disagg().override(disaggregation_mode="decode"))
        torch.manual_seed(31)

    def test_router_dispatch(self):
        from sglang.srt.layers.deep_gemm_wrapper import compile_utils
        from sglang.srt.layers.linear import ReplicatedLinear

        with patch.object(qwen.entrypoint, "deep_gemm", NS(), create=True):
            router, _ = qwen.configure_mega_moe(_CONFIG, False)
            self.assertIs(router, ReplicatedLinear)
        self.assertIs(qwen.configure_mega_moe(_CONFIG, True)[0], ReplicatedLinear)
        router, _ = qwen.configure_mega_moe(_CONFIG, False)
        with torch.device("cuda"):
            gate = router(2560, 512, bias=False, params_dtype=torch.bfloat16)
        gate.weight.data.normal_()
        self.assertIs(type(gate.quant_method), qwen.UnquantizedLinearMethod)
        fast = (
            get_platform().device_sm == 89
            and qwen.entrypoint.ENABLE_JIT_DEEPGEMM
            and hasattr(qwen.entrypoint.deep_gemm, "bf16_gemm_nt")
        )
        with (
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False),
            patch.object(
                qwen.entrypoint,
                "bf16_router_gemm_nt",
                wraps=qwen.entrypoint.bf16_router_gemm_nt,
            ) as gemm,
        ):
            for rows in (1, 2, 32, 33):
                x = gate.weight.new_empty((rows, 2560)).normal_()
                gemm.reset_mock()
                actual, _ = gate(x)
                self.assertEqual(gemm.called, fast and 2 <= rows <= 32)
                ref = x.float() @ gate.weight.float().T
                error = torch.linalg.vector_norm(actual.float() - ref)
                self.assertLess(error / torch.linalg.vector_norm(ref), 0.005)
            with patch.object(
                qwen, "is_batch_invariant_mode_enabled", return_value=True
            ):
                x = x[:2]
                gemm.reset_mock()
                actual, _ = gate(x)
                self.assertFalse(gemm.called)
                self.assertTrue(
                    torch.equal(actual, torch.nn.functional.linear(x, gate.weight))
                )

    def test_shared_gate_aliased_views(self):
        from sglang.srt.hardware_backend.sail.moe.shared_gate_finalize import (
            sigmoid_gate_mul_add_bf16,
        )

        # A write into a shifted view must not clobber another block's input.
        buf = torch.randn(8193, dtype=torch.bfloat16, device="cuda")
        main = buf[1:4097].view(64, 64)
        for shared, gate in (
            (buf[:4096].view_as(main), buf[-64:, None]),
            (buf[4097:].view_as(main), buf[1:65, None]),
        ):
            expected = main + torch.sigmoid(gate) * shared
            actual = sigmoid_gate_mul_add_bf16(main, shared, gate)
            self.assertIs(actual, main)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_shared_gate_and_overlap(self):
        class _SharedGateBlock(torch.nn.Module):
            _forward_mega_moe = Qwen2MoeSparseMoeBlock._forward_mega_moe
            _forward_shared_experts = Qwen2MoeSparseMoeBlock._forward_shared_experts

        block = _SharedGateBlock()
        block.is_nextn = False
        block.experts = NS(_mega_moe_mma_type="mxf4xmxf4")
        block.enable_shared_expert_fusion = False
        block.alt_stream = torch.cuda.Stream()
        block._mega_hidden_size = block._mega_intermediate_size = 16
        block._mega_top_k = 1
        block.gate = lambda x: (x, None)
        block.topk = lambda x, logits: StandardTopKOutput(
            x.new_ones((len(x), 1)), x.new_zeros((len(x), 1), dtype=torch.int32), logits
        )
        block.shared_expert = torch.nn.Identity()
        block.shared_expert_gate = torch.nn.Linear(
            16, 1, bias=False, device="cuda", dtype=torch.bfloat16
        )
        _, block._mega_moe_front = qwen.configure_mega_moe(_CONFIG, block.is_nextn)
        shared_streams = []
        block.shared_expert.register_forward_hook(
            lambda *_: shared_streams.append(torch.cuda.current_stream())
        )

        def forward(x, mode, overlap):
            shared_streams.clear()
            with envs.SGLANG_SAIL_QWEN_MEGAMOE_OVERLAP.override(overlap):
                return block._forward_mega_moe(x, NS(forward_mode=mode))

        self.enterContext(
            patch.object(mega_moe, "is_mega_moe_experts_ready", return_value=True)
        )
        self.enterContext(
            patch.object(
                mega_moe, "run_mega_routed_experts", lambda _, x, *a, **kw: x * 0.5 + 1
            )
        )
        verify = ForwardMode.TARGET_VERIFY
        hidden = torch.randn(193, 16, device="cuda", dtype=torch.bfloat16)
        for rows, mode, enabled in (
            (0, verify, True),
            (16, ForwardMode.DECODE, True),
            (16, ForwardMode.EXTEND, True),
            (16, verify, False),
            (192, verify, True),
            (193, verify, True),
        ):
            with self.subTest(rows=rows, mode=mode, enabled=enabled):
                x = hidden[:rows]
                actual = forward(x, mode, enabled)
                aux = mode == verify and enabled and rows <= 192
                stream = block.alt_stream if aux else torch.cuda.current_stream()
                self.assertEqual(shared_streams, [stream] if rows else [])
                expected = x * 0.5 + 1
                if rows:
                    expected += torch.sigmoid(block.shared_expert_gate(x)) * x
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        x = hidden[:16]
        forward(x, verify, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = forward(x, verify, True)
        for _ in range(2):
            x.neg_()
            graph.replay()
            torch.testing.assert_close(
                actual, forward(x, verify, False), rtol=0, atol=0
            )

        block.shared_expert_gate = None
        actual = forward(x, verify, True)
        self.assertEqual(shared_streams, [torch.cuda.current_stream()])
        torch.testing.assert_close(actual, x * 0.5 + 1 + x, rtol=0, atol=0)
        block.shared_expert = None
        block.enable_shared_expert_fusion = True
        block._append_shared_to_topk_output = lambda topk, _: topk
        actual = forward(x, verify, True)
        self.assertEqual(shared_streams, [])
        torch.testing.assert_close(actual, x * 0.5 + 1, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
