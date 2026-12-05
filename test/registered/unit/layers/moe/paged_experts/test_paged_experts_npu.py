"""Unit tests for paged_experts NPU backend adaptation (CPU-runnable with mocks)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.moe.paged_experts import AscendRunnerContract
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.paged_experts.formats import format_for
from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    contract_for,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend


class TestPagedExpertsNPU(unittest.TestCase):
    def test_ascend_runner_contract_registration_and_config(self):
        runner = SimpleNamespace(runner_backend=MoeRunnerBackend.ASCEND)
        contract = contract_for(runner)
        self.assertIsInstance(contract, AscendRunnerContract)
        self.assertIsInstance(contract, CombiningContract)
        self.assertTrue(contract.combines)
        self.assertFalse(contract.drops_outside)

        cfg = contract.runner_config(MoeRunnerConfig(num_experts=16), num_slots=4)
        self.assertEqual(cfg.num_experts, 4)
        self.assertEqual(cfg.num_local_experts, 4)
        self.assertFalse(cfg.no_combine)

    def test_combining_contract_multi_wave_sum(self):
        contract = AscendRunnerContract()
        hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
        topk_weights = torch.tensor([[0.6, 0.4], [0.2, 0.8]], dtype=torch.float32)
        dispatch_out = StandardDispatchOutput(
            hidden_states=hidden,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=None,
            ),
        )

        # Fake combining base_method: sums hidden * weight for active slots.
        class _FakeBaseMethod:
            def apply(self, layer, dispatch_output):
                ids = dispatch_output.topk_output.topk_ids
                w = dispatch_output.topk_output.topk_weights
                # Assert out-of-wave entries use slot 0 (drops_outside=False) with weight 0.
                assert (ids >= 0).all()
                out = dispatch_output.hidden_states * w.sum(dim=-1, keepdim=True).to(
                    dispatch_output.hidden_states.dtype
                )
                return StandardCombineInput(hidden_states=out)

        base = _FakeBaseMethod()
        wave1_slots = torch.tensor([[0, -1], [-1, 0]], dtype=torch.int32)
        wave2_slots = torch.tensor([[-1, 1], [1, -1]], dtype=torch.int32)

        out1 = contract.run_wave(base, None, dispatch_out, wave1_slots, None)
        out2 = contract.run_wave(base, None, dispatch_out, wave2_slots, None)
        merged = out1.float() + out2
        final = contract.finish(merged, hidden, routed_scaling_factor=1.0)
        self.assertTrue(torch.allclose(final.float(), hidden.float(), atol=1e-2))

    def test_npu_format_recognition(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUW8A8Int8MoEMethod,
        )

        method = NPUW8A8Int8MoEMethod()
        layer = SimpleNamespace(scheme=None)
        with patch("sglang.srt.utils.is_npu", return_value=True):
            fmt = format_for(layer, method)
        self.assertIsNotNone(fmt)
        self.assertEqual(fmt.label, "Ascend NPU MoE")

        from sglang.srt.layers.quantization.modelslim.modelslim import (
            ModelSlimFusedMoEMethod,
        )

        ms_method = ModelSlimFusedMoEMethod(quantization_config=None)
        with patch("sglang.srt.utils.is_npu", return_value=True):
            ms_fmt = format_for(layer, ms_method)
        self.assertIsNotNone(ms_fmt)
        self.assertEqual(ms_fmt.label, "Ascend NPU MoE")

    def test_opaque_nz_layout_and_page_in(self):
        from sglang.srt.layers.moe.paged_experts.formats import _paged_rows_like
        from sglang.srt.layers.moe.paged_experts.method import _slot_table_bytes
        from sglang.srt.layers.moe.paged_experts.store import HostExpertStore

        # Simulate a K=2 layer with w13_weight in FRACTAL_NZ (29) and w13_weight_scale in ND.
        w13 = torch.nn.Parameter(
            torch.zeros((2, 16, 8), dtype=torch.bfloat16), requires_grad=False
        )
        scale = torch.nn.Parameter(
            torch.zeros((2, 16, 1), dtype=torch.float32), requires_grad=False
        )
        layer = SimpleNamespace(w13_weight=w13, w13_weight_scale=scale)

        with (
            patch("sglang.srt.utils.is_npu", return_value=True),
            patch(
                "sglang.kernels.ops.moe.paged_experts_npu.is_opaque_npu_tensor",
                side_effect=lambda t: t.data_ptr() == w13.data_ptr(),
            ),
            patch(
                "sglang.kernels.ops.moe.paged_experts_npu.npu_row_nbytes",
                return_value=512,  # padded NZ row > logical 256 bytes
            ),
            patch(
                "sglang.kernels.ops.moe.paged_experts_npu.get_npu_format",
                return_value=29,
            ),
        ):
            layout, opaque = _paged_rows_like(
                layer, ("w13_weight", "w13_weight_scale")
            )

        self.assertEqual(layout["w13_weight"], ((512,), torch.uint8))
        self.assertEqual(layout["w13_weight_scale"], ((16, 1), torch.float32))
        self.assertEqual(opaque["w13_weight"], ((16, 8), torch.bfloat16, 29))

        store = HostExpertStore(layout, num_experts=4)
        store.opaque_formats = opaque

        # _slot_table_bytes should only count ND tensors for slab allocation.
        fake_method = SimpleNamespace(store=store)
        self.assertEqual(_slot_table_bytes(fake_method, num_resident=2), 256)

        with patch(
            "sglang.kernels.ops.moe.paged_experts_npu.npu_copy_storage_h2d"
        ) as mock_h2d:
            store.page_in(layer, loads=[(3, 1)])
        mock_h2d.assert_called_once()
        self.assertEqual(mock_h2d.call_args.kwargs["slot_offset"], 1)
        self.assertTrue(mock_h2d.call_args.kwargs["non_blocking"])


if __name__ == "__main__":
    unittest.main()
