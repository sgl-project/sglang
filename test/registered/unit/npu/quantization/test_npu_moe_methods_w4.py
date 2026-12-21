"""Unit tests for Ascend W4A4 and W4A8 MoE weight post-processing."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch_npu

import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt import runtime_context
from sglang.srt.hardware_backend.npu.eplb import _ExpertWeightAdapter
from sglang.srt.hardware_backend.npu.moe import mega_moe, standard_dispatch
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUW4A4Int4MoEMethod,
    NPUW4A8Int8MoEMethod,
)
from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, init_npu_backend
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=20, suite="nightly-test-1-npu-a3", nightly=True)


class _Layer(torch.nn.Module):
    def __init__(self, **params):
        super().__init__()
        for name, value in params.items():
            self.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )
        self.dispatcher = _RecordingDispatcher()


class _RecordingDispatcher:
    def __init__(self):
        self.quant_config = None
        self.calls = 0

    def set_quant_config(self, config):
        self.calls += 1
        self.quant_config = config


class TestW4A4ProcessWeights(CustomTestCase):
    def _method(self):
        # Skip __init__: it builds the grouped-matmul kernel wrappers.
        return object.__new__(NPUW4A4Int4MoEMethod)

    def _layer(self, with_offset):
        experts, out_dim, in_dim = 1, 8, 8
        params = dict(
            w13_weight=torch.zeros(
                experts, in_dim, out_dim, device="npu", dtype=torch.int8
            ),
            w13_weight_scale=torch.ones(
                experts, out_dim, 1, device="npu", dtype=torch.float32
            ),
        )
        if with_offset:
            params["w13_weight_offset"] = torch.zeros(
                experts, out_dim, 1, device="npu", dtype=torch.float32
            )
        return _Layer(**params)

    def test_packs_weight_and_reinterprets_scale(self):
        method = self._method()
        layer = self._layer(with_offset=True)

        method.process_weights_after_loading(layer, "w13")

        scale: Any = layer.w13_weight_scale
        self.assertIsInstance(scale, torch.nn.Parameter)
        self.assertFalse(scale.requires_grad)
        # [E, N, 1] fp32 -> [E, N] reinterpreted as uint64.
        self.assertEqual(tuple(scale.shape), (1, 8))
        self.assertEqual(scale.dtype, torch.int64)
        self.assertTrue(scale.is_npu)

        offset: Any = layer.w13_weight_offset
        self.assertEqual(tuple(offset.shape), (1, 8))
        self.assertTrue(offset.is_npu)

        weight: Any = layer.w13_weight
        # int4 pairs packed into int8, then 4 int8 viewed as one int32.
        self.assertEqual(weight.dtype, torch.int32)
        self.assertEqual(tuple(weight.shape), (1, 8, 1))
        self.assertEqual(
            getattr(layer, standard_dispatch._DISPATCH_DTYPE_ATTR),
            standard_dispatch.DispatcherOutputDtype.BF16.value,
        )

    def test_missing_offset_is_tolerated(self):
        method = self._method()
        layer = self._layer(with_offset=False)

        method.process_weights_after_loading(layer, "w13")

        self.assertFalse(hasattr(layer, "w13_weight_offset"))
        self.assertEqual(layer.w13_weight.dtype, torch.int32)

    def test_w2_keeps_dispatch_dtype_untouched(self):
        method = self._method()
        layer = _Layer(
            w2_weight=torch.zeros(1, 8, 8, device="npu", dtype=torch.int8),
            w2_weight_scale=torch.ones(1, 8, 1, device="npu", dtype=torch.float32),
        )

        method.process_weights_after_loading(layer, "w2")

        self.assertFalse(hasattr(layer, standard_dispatch._DISPATCH_DTYPE_ATTR))

    def test_missing_weight_raises(self):
        method = self._method()
        with self.assertRaisesRegex(AttributeError, "w13_weight"):
            method.process_weights_after_loading(_Layer(), "w13")


class TestW4A8ProcessScale(CustomTestCase):
    def _method(self):
        return object.__new__(NPUW4A8Int8MoEMethod)

    def test_per_channel_scale_becomes_uint64_on_device(self):
        method = self._method()
        scale = torch.arange(1 * 4 * 1, dtype=torch.float32).reshape(1, 4, 1) + 1.0

        processed: Any = method._process_scale(
            weight=torch.zeros(1, 2, 2, device="npu", dtype=torch.int8),
            scale=scale,
            per_group_scale=None,
            is_per_channel=True,
        )

        self.assertTrue(processed.is_npu)
        self.assertEqual(processed.dtype, torch.int64)
        self.assertEqual(tuple(processed.shape), (1, 1, 4))
        # Bitwise reinterpret stays on the host side, so the values are checkable.
        expected = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32).view(np.uint32)
        self.assertEqual(
            processed.cpu().numpy().reshape(-1).tolist(),
            expected.astype(np.int64).reshape(-1).tolist(),
        )

    def test_per_group_scale_packs_channel_and_group(self):
        method = self._method()
        experts, k_dim, n_dim = 1, 2, 4
        weight = torch.zeros(experts, k_dim, n_dim, device="npu", dtype=torch.int8)
        channel_scale = torch.ones(experts, n_dim * 2, 1, dtype=torch.float32) * 2.0
        group_scale = torch.ones(experts, 2, n_dim, dtype=torch.float32) * 3.0

        processed: Any = method._process_scale(
            weight=weight,
            scale=channel_scale,
            per_group_scale=group_scale,
            is_per_channel=False,
        )

        self.assertTrue(processed.is_npu)
        self.assertEqual(processed.dtype, torch.int64)
        # n = n_dim * 2 = 8; group_num=1, quantgroup_num=1.
        self.assertEqual(tuple(processed.shape), (1, 1, 8))
        values = processed.cpu().numpy().reshape(-1)
        fp32 = np.zeros((1, 1, 8), dtype=np.float32)
        fp32[...] = 6.0
        fp32 = fp32.view(np.uint32)
        packed = np.zeros((1, 1, 16), dtype=np.uint32)
        packed[..., ::2] = fp32
        expected = packed.view(np.int64).reshape(-1)
        self.assertEqual(values.tolist(), expected.tolist())


class TestW4A8MegaMoEWeights(CustomTestCase):
    def _load_experts(self, method, layer, prefix, seed):
        segments = 16 if prefix == "w2" else 1
        source = (
            (torch.arange(3 * 32 * 64) + seed)
            .remainder(251)
            .to(torch.int8)
            .reshape(3, 32, 64)
        )
        scales = (torch.arange(3 * 64, dtype=torch.float32) - seed).reshape(3, 64, 1)
        bias = (
            torch.arange(3 * 64 * segments, dtype=torch.float32).reshape(
                3, 64, segments
            )
            + seed
        )
        for suffix, values in (
            ("weight", source),
            ("weight_scale", scales),
            ("scale_bias", bias),
        ):
            setattr(
                layer,
                f"{prefix}_{suffix}",
                torch.nn.Parameter(values.npu(), requires_grad=False),
            )
        method.process_weights_after_loading(layer, prefix)
        words = scales[:, :, 0].numpy().view(np.uint32).astype(np.int64) | (1 << 46)
        return source.transpose(1, 2), torch.from_numpy(words), bias.sum(-1)

    def _check_migration(self, layer, operands, expected):
        routed = [param.data[:2] for param in layer.parameters()]
        self.assertEqual([param.shape[0] for param in routed], [2, 2, 2])
        adapter = _ExpertWeightAdapter({0: routed}, [0], 0)
        for view in adapter.make_weight_views(routed):
            view[0].copy_(view[1])
        weights, scales, biases = operands
        for dest, origin in enumerate((1, 1, 2)):
            self.assertEqual(weights[dest].storage_offset(), 0)
            matrix = torch_npu.npu_format_cast(
                weights[dest].view(torch.int8), int(NPUACLFormat.ACL_FORMAT_ND)
            )
            torch.testing.assert_close(matrix.cpu(), expected[0][origin])
            torch.testing.assert_close(
                scales[dest].view(torch.int64).cpu(), expected[1][origin]
            )
            torch.testing.assert_close(biases[dest].cpu(), expected[2][origin])

    def test_expert_migration_and_reload_use_the_same_rows(self):
        init_npu_backend()
        if not torch.npu.get_device_name().startswith("Ascend910_93"):
            self.skipTest("Requires an A3 device")
        method = NPUW4A8Int8MoEMethod(is_per_channel_weight=True)
        model = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v41")
        )
        context = self.enterContext(patch.object(runtime_context, "get_context"))
        context.return_value.is_config_namespace_published.return_value = True
        self.enterContext(
            patch.object(runtime_context, "process_model_config", return_value=model)
        )
        for prefix in ("w13", "w2"):
            with self.subTest(prefix=prefix):
                layer = _Layer()
                layer.moe_tp_size = 1
                layer.moe_tp_rank = 0
                layer.dispatcher.moe_ascend_ops_config = AscendOpsConfig(
                    prefill="fused_op", decode="fused_op"
                )
                expected = self._load_experts(method, layer, prefix, 3)
                operands = mega_moe._arch22_expert_args(layer, prefix, True, True)
                self._check_migration(layer, operands, expected)
                reloaded = self._load_experts(method, layer, prefix, 17)
                self.assertIs(
                    mega_moe._arch22_expert_args(layer, prefix, True, True), operands
                )
                self._check_migration(layer, operands, reloaded)

    def test_w4a8_packing_is_limited_to_both_v41_fused_phases(self):
        layer = _Layer()
        config = AscendOpsConfig(prefill="fused_op", decode="fused_op")
        layer.dispatcher.moe_ascend_ops_config = config
        context = self.enterContext(patch.object(runtime_context, "get_context"))
        context.return_value.is_config_namespace_published.return_value = False
        self.assertFalse(mega_moe.can_pack_w4a8_experts(layer, "w13"))
        context.return_value.is_config_namespace_published.return_value = True
        model = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v4")
        )
        self.enterContext(
            patch.object(runtime_context, "process_model_config", return_value=model)
        )
        self.assertFalse(mega_moe.can_pack_w4a8_experts(layer, "w13"))
        model.hf_text_config.model_type = "deepseek_v41"
        for field, mode in (("prefill", "alltoallv"), ("decode", "low_latency")):
            with patch.object(config, field, mode):
                self.assertFalse(mega_moe.can_pack_w4a8_experts(layer, "w13"))
        with patch.object(torch.npu, "get_device_name", return_value="Ascend910B1"):
            self.assertFalse(mega_moe.can_pack_w4a8_experts(layer, "w13"))

    def test_each_expert_owns_one_nz_matrix(self):
        """A contiguous expert slice can retain the entire stack during NZ conversion."""
        init_npu_backend()
        method = NPUW4A8Int8MoEMethod(is_per_channel_weight=True)
        # NZ tile alignment makes the expected storage size independent of padding.
        checkpoint = torch.arange(3 * 32 * 64).remainder(251).to(torch.int8)
        checkpoint = checkpoint.reshape(3, 32, 64).npu()
        # After transposition, w13 has strided slices and w2 has contiguous ones.
        for prefix, source in (("w13", checkpoint), ("w2", checkpoint.transpose(1, 2))):
            with self.subTest(prefix=prefix):
                experts, packed_channels, _ = source.shape
                layer = _Layer(
                    **{
                        f"{prefix}_weight": source,
                        f"{prefix}_weight_scale": torch.ones(
                            experts, 2 * packed_channels, 1, device="npu"
                        ),
                    }
                )
                layer.dispatcher.moe_ascend_ops_config = AscendOpsConfig(
                    prefill="fused_op", decode="fused_op"
                )

                method.process_weights_after_loading(layer, prefix)

                self.assertEqual(getattr(layer, f"{prefix}_weight").numel(), 0)
                weights = getattr(layer, f"_mega_moe_{prefix}_weights")
                for packed, original in zip(weights, source, strict=True):
                    self.assertEqual(packed.dtype, torch.int32)
                    self.assertEqual(packed.untyped_storage().nbytes(), original.nbytes)
                    packed_bytes = packed.view(torch.int8)
                    self.assertEqual(
                        torch.ops.npu.get_npu_format(packed_bytes),
                        NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
                    )
                    restored = torch_npu.npu_format_cast(
                        packed_bytes, int(NPUACLFormat.ACL_FORMAT_ND)
                    )
                    torch.testing.assert_close(restored.cpu(), original.cpu().T)


if __name__ == "__main__":
    unittest.main()
