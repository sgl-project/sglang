"""Unit tests for sglang.srt.hardware_backend.npu.quantization.linear_method_npu."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

# Initialize the quantization package first: linear_method_npu imports
# base_config -> quantization.__init__ -> modelslim -> linear_method_npu.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.layers import linear
from sglang.srt.layers.linear import ReplicatedLinear, RowParallelLinear
from sglang.srt.layers.quantization import fp8
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

from sglang.srt.hardware_backend.npu.quantization import (  # isort: skip
    linear_method_npu as lm,
    linear_utils as lu,
)

register_npu_ci(est_time=7, suite="extra-a-test-npu")


class _DummyRowParallelLinear(RowParallelLinear):
    def __init__(self, *, rank_in_group: int):
        torch.nn.Module.__init__(self)
        self.tp_group = SimpleNamespace(rank_in_group=rank_in_group)
        self.quant_bias = "qb"
        self.weight = "w"
        self.deq_scale = "dq"


@contextmanager
def _strip_npu_to():
    """Make ``Tensor.to('npu:...')`` a no-op on a CPU-only torch build."""
    orig = torch.Tensor.to

    def patched(self, *args, **kwargs):
        dev = kwargs.get("device", args[0] if args else None)
        if isinstance(dev, str) and dev.startswith("npu"):
            kwargs = dict(kwargs)
            kwargs.pop("device", None)
            args = args[1:]
        return orig(self, *args, **kwargs)

    with patch.object(torch.Tensor, "to", patched):
        yield


@contextmanager
def _npu_ops(*, matmul_ops=None, quant_ops=None, torch_ops=None):
    all_ops = {}
    with ExitStack() as stack:
        if matmul_ops is not None:
            stack.enter_context(
                patch.object(
                    lm, "npu_matmul_ops", SimpleNamespace(**matmul_ops), create=True
                )
            )
            all_ops.update(matmul_ops)
        if quant_ops is not None:
            stack.enter_context(
                patch.object(
                    lm, "npu_quant_ops", SimpleNamespace(**quant_ops), create=True
                )
            )
            all_ops.update(quant_ops)
        if torch_ops is not None:
            stack.enter_context(
                patch.object(
                    torch.ops, "npu", SimpleNamespace(**torch_ops), create=True
                )
            )
            all_ops.update(torch_ops)
        yield SimpleNamespace(**all_ops)


def _layer(**attrs: Any) -> Any:
    """A namespace stand-in for the linear layer the methods mutate."""
    return SimpleNamespace(**attrs)


def _dtypes():
    return patch.multiple(
        lm,
        _get_float8_e8m0fnu_dtype=MagicMock(return_value=torch.uint8),
        _get_float4_e2m1fn_x2_dtype=MagicMock(return_value=torch.uint8),
    )


class TestPrepareBias(CustomTestCase):
    def test_none(self):
        self.assertIsNone(lm._prepare_mxfp4_w4a8_bias(None))

    def test_one_dim_unsqueezed(self):
        out = lm._prepare_mxfp4_w4a8_bias(torch.ones(4, dtype=torch.float32))
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (1, 4))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_two_dim_kept(self):
        out = lm._prepare_mxfp4_w4a8_bias(torch.ones(2, 4))
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (2, 4))

    def test_prepare_dual_level_weight_l0_scale_2d_and_3d(self):
        s2d = torch.arange(6.0).reshape(2, 3)
        self.assertTrue(torch.equal(lm._prepare_dual_level_weight_l0_scale(s2d), s2d.T))

        for out_dim, k_dim in ((1, 3), (3, 1)):
            s3d = torch.arange(float(out_dim * k_dim)).reshape(out_dim, k_dim, 1)
            res = lm._prepare_dual_level_weight_l0_scale(s3d)
            self.assertEqual(res.shape, (k_dim, out_dim))
            self.assertTrue(torch.equal(res, s3d.reshape(out_dim, k_dim).T))


class TestBaseInit(CustomTestCase):
    def test_stores_config(self):
        method = lm.NPUW8A8Int8DynamicLinearMethod(quant_config="cfg")
        self.assertEqual(method.quant_config, "cfg")

    def test_default_none(self):
        self.assertIsNone(lm.NPUW8A8Int8DynamicLinearMethod().quant_config)


class TestW8A8Int8(CustomTestCase):
    def test_process_weights(self):
        method = lm.NPUW8A8Int8LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(2, 4)),
            input_scale=SimpleNamespace(data=torch.tensor([2.0])),
            input_offset=SimpleNamespace(data=torch.tensor([3.0])),
        )
        with (
            patch.object(lu, "npu_format_cast", side_effect=lambda t: t),
            _strip_npu_to(),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data.shape, (4, 2))
        self.assertTrue(
            torch.equal(layer.aclnn_input_scale.data, torch.full((4,), 2.0))
        )
        self.assertTrue(
            torch.equal(layer.aclnn_input_scale_reciprocal.data, torch.full((4,), 0.5))
        )
        self.assertTrue(
            torch.equal(layer.aclnn_input_offset.data, torch.full((4,), 3.0))
        )

    def test_apply_quantizes(self):
        method = lm.NPUW8A8Int8LinearMethod()
        layer = _layer(
            quant_bias="qb",
            weight="w",
            deq_scale="dq",
            aclnn_input_scale_reciprocal="isr",
            aclnn_input_offset="io",
        )
        x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
        with _npu_ops(
            torch_ops={
                "npu_quantize": MagicMock(
                    return_value=torch.zeros(6, 4, dtype=torch.int8)
                )
            },
            matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(6, 8))},
        ):
            out = method.apply(layer, x)
        self.assertEqual(out.shape, (2, 3, 8))

    def test_apply_keeps_int8_input(self):
        method = lm.NPUW8A8Int8LinearMethod()
        layer = _layer(quant_bias="qb", weight="w", deq_scale="dq")
        x = torch.zeros(2, 4, dtype=torch.int8)
        with _npu_ops(
            torch_ops={"npu_quantize": MagicMock()},
            matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))},
        ) as ns:
            out = method.apply(layer, x)
        self.assertEqual(out.shape, (2, 8))
        ns.npu_quantize.assert_not_called()

    def test_apply_empty_input_short_circuits(self):
        method = lm.NPUW8A8Int8LinearMethod()
        layer = _layer(weight=torch.zeros(4, 8), quant_bias="qb", deq_scale="dq")
        with _npu_ops(
            torch_ops={"npu_quantize": MagicMock()},
            matmul_ops={"quant_matmul": MagicMock()},
        ) as ns:
            out = method.apply(layer, torch.empty(0, 4, dtype=torch.bfloat16))
        self.assertEqual(out.shape, (0, 8))
        self.assertEqual(out.dtype, torch.bfloat16)
        ns.npu_quantize.assert_not_called()
        ns.quant_matmul.assert_not_called()

    def test_apply_row_parallel_nonzero_rank_drops_bias(self):
        method = lm.NPUW8A8Int8LinearMethod()
        layer = _DummyRowParallelLinear(rank_in_group=1)
        x = torch.zeros(2, 4, dtype=torch.int8)
        with _npu_ops(
            matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))}
        ) as ns:
            method.apply(layer, x)
        self.assertIsNone(ns.quant_matmul.call_args.kwargs["bias"])


class TestW8A8Int8Dynamic(CustomTestCase):
    def test_process_weights(self):
        method = lm.NPUW8A8Int8DynamicLinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(2, 4)),
            weight_scale=SimpleNamespace(data=torch.ones(2, 1)),
        )
        with patch.object(lu, "npu_format_cast", side_effect=lambda t: t):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data.shape, (4, 2))
        self.assertEqual(layer.weight_scale.data.shape, (2,))

    def test_apply_tuple(self):
        method = lm.NPUW8A8Int8DynamicLinearMethod()
        layer = _layer(weight="w", weight_scale="ws")
        x: Any = (torch.zeros(4, 4, dtype=torch.int8), torch.ones(4, 1))
        with _npu_ops(
            matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(4, 8))}
        ) as ns:
            out = method.apply(layer, x)
        self.assertEqual(out.shape, (4, 8))
        self.assertEqual(ns.quant_matmul.call_args.kwargs["pertoken_scale"].shape, (4,))

    def test_apply_empty_tuple_short_circuits(self):
        method = lm.NPUW8A8Int8DynamicLinearMethod()
        layer = _layer(weight=torch.zeros(4, 8), weight_scale="ws")
        x: Any = (torch.empty(0, 4, dtype=torch.int8), torch.empty(0))
        with _npu_ops(matmul_ops={"quant_matmul": MagicMock()}) as ns:
            out = method.apply(layer, x)
        self.assertEqual(out.shape, (0, 8))
        self.assertEqual(out.dtype, torch.bfloat16)
        ns.quant_matmul.assert_not_called()

    def test_apply_tensor(self):
        method = lm.NPUW8A8Int8DynamicLinearMethod()
        layer = _layer(weight="w", weight_scale="ws")
        x = torch.randn(2, 3, 4)
        with _npu_ops(
            quant_ops={
                "dynamic_quant": MagicMock(
                    return_value=(torch.zeros(6, 4), torch.ones(6))
                )
            },
            matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(6, 8))},
        ):
            out = method.apply(layer, x)
        self.assertEqual(out.shape, (2, 3, 8))


class TestSerializedMXFP8(CustomTestCase):
    def _layer(self, config, arch35=True, prefix="proj"):
        with (
            patch.object(fp8, "is_npu", return_value=True),
            patch.object(fp8, "is_npu_arch35", return_value=arch35),
        ):
            return ReplicatedLinear(
                64,
                2,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix=prefix,
            )

    def test_uint8_checkpoint_scales_keep_exponent_bytes(self):
        config = fp8.Fp8Config.from_config(
            {"quant_method": "mxfp8", "activation_scheme": "dynamic"}
        )
        weight = torch.arange(128).reshape(2, 64).to(torch.float8_e4m3fn)
        raw = torch.tensor([[0, 127], [128, 254]], dtype=torch.uint8)
        layer = self._layer(config)
        self.assertIsInstance(layer.quant_method, lm.NPUSerializedMXFP8LinearMethod)
        self.assertEqual(layer.weight.dtype, weight.dtype)
        scale = layer.weight_scale_inv
        self.assertEqual(scale.dtype, torch.uint8)
        layer.weight.weight_loader(layer.weight, weight)
        scale.weight_loader(scale, raw)
        layer.quant_method.process_weights_after_loading(layer)
        self.assertTrue(
            torch.equal(layer.weight.T.view(torch.uint8), weight.view(torch.uint8))
        )
        self.assertTrue(torch.equal(layer.weight_scale_inv, raw.unsqueeze(0)))

    def test_create_weights_preserves_partition_layout_and_loader(self):
        config = fp8.Fp8Config.from_config(
            {"quant_method": "mxfp8", "activation_scheme": "dynamic"}
        )
        method = lm.NPUSerializedMXFP8LinearMethod(config)
        loader = MagicMock()
        layer = torch.nn.Module()
        layer.tp_group = None

        method.create_weights(
            layer,
            input_size_per_partition=64,
            output_partition_sizes=[2, 3],
            input_size=64,
            output_size=5,
            params_dtype=torch.bfloat16,
            weight_loader=loader,
        )

        self.assertEqual(layer.logical_widths, [2, 3])
        self.assertEqual(layer.output_size_per_partition, 5)
        self.assertEqual(layer.weight.shape, (5, 64))
        self.assertEqual(layer.weight_scale_inv.shape, (5, 2))
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight_scale_inv.dtype, torch.uint8)
        self.assertIs(layer.weight.weight_loader, loader)
        self.assertIs(layer.weight_scale_inv.weight_loader, loader)

    def test_tp8_qkv_scale_shards_replicate_kv_heads(self):
        config = fp8.Fp8Config.from_config(
            {"quant_method": "mxfp8", "activation_scheme": "dynamic"}
        )
        q = torch.arange(16, dtype=torch.uint8).reshape(8, 2)
        k, v = q[:4] + 32, q[:4] + 64
        for rank in range(8):
            group = SimpleNamespace(rank_in_group=rank, world_size=8)
            with (
                self.subTest(rank=rank),
                patch.object(fp8, "is_npu", return_value=True),
                patch.object(fp8, "is_npu_arch35", return_value=True),
                patch.object(
                    linear, "get_parallel", return_value=SimpleNamespace(tp_group=group)
                ),
            ):
                layer = linear.QKVParallelLinear(
                    64, 1, 8, 4, bias=False, quant_config=config
                )
                param = layer.weight_scale_inv
                for shard, raw in zip("qkv", (q, k, v)):
                    param.weight_loader(param, raw, shard)
                expected = torch.stack((q[rank], k[rank // 2], v[rank // 2]))
                self.assertTrue(torch.equal(param, expected))

    def test_online_and_other_architectures_keep_existing_dispatch(self):
        online = fp8.Fp8Config(use_mxfp8=True)
        serialized = fp8.Fp8Config.from_config(
            {
                "quant_method": "mxfp8",
                "activation_scheme": "dynamic",
                "ignored_layers": ["fc"],
            }
        )
        for layer in (self._layer(online), self._layer(serialized, arch35=False)):
            self.assertIsInstance(layer.quant_method, lm.NPUMXFP8LinearMethod)
            self.assertEqual(layer.weight.dtype, torch.bfloat16)
            self.assertFalse(hasattr(layer, "weight_scale_inv"))
        ignored = self._layer(serialized, prefix="fc")
        self.assertEqual(ignored.weight.dtype, torch.bfloat16)
        self.assertFalse(hasattr(ignored, "weight_scale_inv"))


class TestMXFP8(CustomTestCase):
    def test_create_weights(self):
        method = lm.NPUMXFP8LinearMethod()
        layer = torch.nn.Module()
        method.create_weights(layer, 4, [8], 4, 8, torch.bfloat16)
        self.assertEqual(layer.weight.shape, (8, 4))
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(layer.logical_widths, [8])
        self.assertEqual(layer.orig_dtype, torch.bfloat16)

    def test_process_offline_pads_odd_scales(self):
        method = lm.NPUMXFP8LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.float8_e4m3fn)),
            weight_scale=SimpleNamespace(
                data=torch.arange(1, 13, dtype=torch.uint8).reshape(4, 3)
            ),
            bias=torch.ones(4, dtype=torch.bfloat16),
        )
        method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data.shape, (4, 4))
        self.assertEqual(layer.weight_scale_inv.data.shape, (2, 4, 2))
        self.assertTrue(
            torch.equal(
                layer.weight_scale_inv.data[1, :, 1], torch.zeros(4, dtype=torch.uint8)
            )
        )
        self.assertFalse(hasattr(layer, "weight_scale"))
        self.assertEqual(layer.bias_fp32.dtype, torch.float32)

    def test_process_online_quantizes(self):
        method = lm.NPUMXFP8LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.bfloat16))
        )
        qw = torch.zeros(4, 4, dtype=torch.float8_e4m3fn)
        w_scale = torch.zeros(4, 1, 2, dtype=torch.uint8)
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={"dynamic_mx_quant": MagicMock(return_value=(qw, w_scale))}
            ),
            patch.object(torch.Tensor, "is_npu", True, create=True),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data.shape, (4, 4))
        self.assertEqual(layer.weight_scale_inv.data.shape, (1, 4, 2))

    def test_process_online_casts_bad_dtype(self):
        method = lm.NPUMXFP8LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.float32))
        )
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
                            torch.zeros(4, 1, 2, dtype=torch.uint8),
                        )
                    )
                }
            ) as ns,
            patch.object(torch.Tensor, "is_npu", True, create=True),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(ns.dynamic_mx_quant.call_args.args[0].dtype, torch.bfloat16)
        self.assertEqual(layer.weight.data.shape, (4, 4))

    def test_apply_tensor(self):
        method = lm.NPUMXFP8LinearMethod()
        layer = _layer(weight="w", weight_scale_inv="ws")
        x = torch.randn(2, 4, dtype=torch.bfloat16)
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 4),
                            torch.zeros(2, 1, 2, dtype=torch.uint8),
                        )
                    )
                },
                matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))},
            ) as ns,
        ):
            out = method.apply(layer, x, bias=torch.ones(8, dtype=torch.bfloat16))
        self.assertEqual(out.shape, (2, 8))
        self.assertEqual(ns.quant_matmul.call_args.kwargs["bias"].dtype, torch.float32)

    def test_apply_tuple(self):
        method = lm.NPUMXFP8LinearMethod()
        layer = _layer(weight="w", weight_scale_inv="ws")
        qx = torch.zeros(2, 64)
        scale = torch.zeros(4, dtype=torch.uint8)
        with (
            _dtypes(),
            _npu_ops(
                matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))}
            ) as ns,
        ):
            out = method.apply(
                layer, (qx, scale), bias=torch.ones(8, dtype=torch.bfloat16)
            )
        self.assertEqual(out.shape, (2, 8))
        kwargs = ns.quant_matmul.call_args.kwargs
        self.assertEqual(kwargs["pertoken_scale"].shape, (2, 1, 2))
        self.assertEqual(kwargs["bias"].dtype, torch.float32)


class TestNpuW8A8Mxfp8Linear(CustomTestCase):
    def test_rejects_non_fp8_weight(self):
        with self.assertRaises(ValueError):
            lm.npu_w8a8_mxfp8_linear(
                torch.zeros(2, 4), torch.zeros(4, 4), [1, 1, 32], torch.zeros(4)
            )

    def test_computes(self):
        weight = torch.zeros(4, 4, dtype=torch.float8_e4m3fn)
        weight_scale = torch.zeros(4, 1, 2, dtype=torch.uint8)
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 4),
                            torch.zeros(2, 1, 2, dtype=torch.uint8),
                        )
                    )
                },
                matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 4))},
            ),
        ):
            out = lm.npu_w8a8_mxfp8_linear(
                torch.randn(2, 4), weight, [1, 1, 32], weight_scale
            )
        self.assertEqual(out.shape, (2, 4))

    def test_casts_input_and_bias(self):
        weight = torch.zeros(4, 4, dtype=torch.float8_e4m3fn)
        weight_scale = torch.zeros(4, 1, 2, dtype=torch.uint8)
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 4),
                            torch.zeros(2, 1, 2, dtype=torch.uint8),
                        )
                    )
                },
                matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 4))},
            ) as ns,
        ):
            lm.npu_w8a8_mxfp8_linear(
                torch.randn(2, 4, dtype=torch.float32),
                weight,
                [1, 1, 32],
                weight_scale,
                bias=torch.zeros(4, dtype=torch.bfloat16),
            )
        self.assertEqual(ns.quant_matmul.call_args.kwargs["bias"].dtype, torch.float32)


class TestW4A4Dynamic(CustomTestCase):
    def _layer(self) -> Any:
        return SimpleNamespace(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.int8)),
            weight_scale=SimpleNamespace(data=torch.zeros(4, 4)),
            weight_offset=SimpleNamespace(data=torch.zeros(4, 4)),
        )

    def test_process_new_packing(self):
        method = lm.NPU_W4A4DynamicLinearMethod()
        layer = self._layer()
        with patch.object(
            lm.envs.SGLANG_NPU_W4A4_NEW_PACKING, "get", return_value=True
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data.dtype, torch.int32)
        self.assertEqual(layer.weight.data.shape, (4, 1))
        self.assertEqual(layer.weight_scale.data.ndim, 1)
        self.assertEqual(layer.weight_scale_fp32.dtype, torch.float32)

    def test_process_legacy_packing(self):
        method = lm.NPU_W4A4DynamicLinearMethod()
        layer = self._layer()
        with (
            patch.object(
                lm.envs.SGLANG_NPU_W4A4_NEW_PACKING, "get", return_value=False
            ),
            _npu_ops(
                torch_ops={
                    "npu_convert_weight_to_int4pack": MagicMock(
                        return_value=torch.zeros(4, 4)
                    )
                }
            ) as ns,
        ):
            method.process_weights_after_loading(layer)
        ns.npu_convert_weight_to_int4pack.assert_called_once()

    def test_apply(self):
        method = lm.NPU_W4A4DynamicLinearMethod()
        layer = _layer(weight="w", weight_scale="ws")
        with _npu_ops(
            quant_ops={
                "dynamic_quant": MagicMock(
                    return_value=(torch.zeros(2, 4), torch.ones(2))
                )
            },
            matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))},
        ):
            out = method.apply(layer, torch.randn(2, 4))
        self.assertEqual(out.shape, (2, 8))


class TestMXFP4W4A8Offline(CustomTestCase):
    def test_process(self):
        method = lm.NPUMXFP4W4A8OfflineLinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 8, dtype=torch.uint8)),
            weight_scale=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.uint8)),
        )
        with (
            _dtypes(),
            patch.object(
                lm, "npu_format_cast", side_effect=lambda t, fmt, **kw: t
            ) as cast,
        ):
            method.process_weights_after_loading(layer)
        cast.assert_called_once()
        self.assertEqual(layer.weight.data.shape, (8, 4))
        self.assertEqual(layer.weight_scale.data.shape, (2, 4, 2))

    def test_apply(self):
        method = lm.NPUMXFP4W4A8OfflineLinearMethod()
        layer = _layer(weight="w", weight_scale="ws")
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 4),
                            torch.zeros(2, 1, 2, dtype=torch.uint8),
                        )
                    )
                },
                matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))},
            ) as ns,
        ):
            out = method.apply(layer, torch.randn(2, 4), bias=torch.zeros(8))
        self.assertEqual(out.shape, (2, 8))
        self.assertEqual(ns.quant_matmul.call_args.kwargs["bias"].shape, (1, 8))

    def test_apply_casts_input(self):
        method = lm.NPUMXFP4W4A8OfflineLinearMethod()
        layer = _layer(weight="w", weight_scale="ws")
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 4),
                            torch.zeros(2, 1, 2, dtype=torch.uint8),
                        )
                    )
                },
                matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))},
            ) as ns,
        ):
            method.apply(layer, torch.randn(2, 4, dtype=torch.float32))
        self.assertEqual(
            ns.quant_matmul.call_args.kwargs["output_dtype"], torch.bfloat16
        )


class TestSingleLevelMXFP4(CustomTestCase):
    def test_create_weights(self):
        method = lm.NPUSingleLevelMXFP4LinearMethod()
        layer = torch.nn.Module()
        method.create_weights(layer, 4, [8], 4, 8, torch.bfloat16)
        self.assertEqual(layer.weight.shape, (8, 4))
        self.assertEqual(layer.weight.dtype, torch.bfloat16)

    def test_process_3d_scale(self):
        method = lm.NPUSingleLevelMXFP4LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.bfloat16))
        )
        qw = torch.zeros(4, 2, dtype=torch.uint8)
        w_scale = torch.zeros(4, 1, 2, dtype=torch.uint8)
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={"dynamic_mx_quant": MagicMock(return_value=(qw, w_scale))}
            ),
            patch.object(torch.Tensor, "is_npu", True, create=True),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data.shape, (2, 4))
        self.assertEqual(layer.weight_scale.data.shape, (1, 4, 2))

    def test_process_2d_scale(self):
        method = lm.NPUSingleLevelMXFP4LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.bfloat16))
        )
        qw = torch.zeros(4, 2, dtype=torch.uint8)
        w_scale = torch.zeros(4, 2, dtype=torch.uint8)
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={"dynamic_mx_quant": MagicMock(return_value=(qw, w_scale))}
            ),
            patch.object(torch.Tensor, "is_npu", True, create=True),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_scale.data.shape, (1, 4, 2))

    def test_process_casts_bad_dtype(self):
        method = lm.NPUSingleLevelMXFP4LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.float32))
        )
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(4, 2, dtype=torch.uint8),
                            torch.zeros(4, 1, 2, dtype=torch.uint8),
                        )
                    )
                }
            ) as ns,
            patch.object(torch.Tensor, "is_npu", True, create=True),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(ns.dynamic_mx_quant.call_args.args[0].dtype, torch.bfloat16)
        self.assertEqual(layer.weight.data.shape, (2, 4))

    def test_apply(self):
        method = lm.NPUSingleLevelMXFP4LinearMethod()
        layer = _layer(weight="w", weight_scale="ws")
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 2),
                            torch.zeros(2, 1, 2, dtype=torch.uint8),
                        )
                    )
                },
                matmul_ops={"quant_matmul": MagicMock(return_value=torch.zeros(2, 8))},
            ) as ns,
        ):
            out = method.apply(layer, torch.randn(2, 4), bias=torch.zeros(8))
        self.assertEqual(out.shape, (2, 8))
        self.assertEqual(ns.quant_matmul.call_args.kwargs["bias"].dtype, torch.float32)


class TestSingleLevelMXFP4Offline(CustomTestCase):
    def test_process(self):
        method = lm.NPUSingleLevelMXFP4OfflineLinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 2, dtype=torch.uint8)),
            weight_scale=SimpleNamespace(data=torch.zeros(4, 2, dtype=torch.uint8)),
        )
        with patch.object(torch.Tensor, "is_npu", True, create=True):
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.data.shape, (2, 4))
        self.assertEqual(layer.weight_scale.data.shape, (1, 4, 2))


class TestDualLevelMXFP4(CustomTestCase):
    def test_process(self):
        method = lm.NPUDualLevelMXFP4LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.bfloat16))
        )
        qw = torch.zeros(4, 2, dtype=torch.uint8)
        w_l0 = torch.zeros(4, 1, 1)
        w_l1 = torch.zeros(4, 1)
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_dual_level_mx_quant": MagicMock(
                        return_value=(qw, w_l0, w_l1)
                    )
                }
            ),
            patch.object(torch.Tensor, "is_npu", True, create=True),
            patch.object(
                lm, "npu_format_cast", side_effect=lambda t, fmt, **kw: t
            ) as cast,
        ):
            method.process_weights_after_loading(layer)
        cast.assert_called_once()
        self.assertEqual(layer.weight_l0_scale.data.shape, (1, 4))
        self.assertEqual(layer.weight_l1_scale.data.shape, (4, 1))

    def test_process_casts_bad_dtype(self):
        method = lm.NPUDualLevelMXFP4LinearMethod()
        layer = _layer(
            weight=SimpleNamespace(data=torch.zeros(4, 4, dtype=torch.float32))
        )
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_dual_level_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(4, 2, dtype=torch.uint8),
                            torch.zeros(4, 1, 1),
                            torch.zeros(4, 1),
                        )
                    )
                }
            ) as ns,
            patch.object(torch.Tensor, "is_npu", True, create=True),
            patch.object(lm, "npu_format_cast", side_effect=lambda t, fmt, **kw: t),
        ):
            method.process_weights_after_loading(layer)
        self.assertEqual(
            ns.dynamic_dual_level_mx_quant.call_args.args[0].dtype, torch.bfloat16
        )
        self.assertEqual(layer.weight_l0_scale.data.shape, (1, 4))

    def test_apply(self):
        method = lm.NPUDualLevelMXFP4LinearMethod()
        layer = _layer(weight="w", weight_l0_scale="l0", weight_l1_scale="l1")
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_dual_level_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 2),
                            torch.zeros(2, 1),
                            torch.zeros(2, 1),
                        )
                    )
                },
                matmul_ops={
                    "dual_level_quant_matmul": MagicMock(return_value=torch.zeros(2, 8))
                },
            ),
        ):
            out = method.apply(layer, torch.randn(2, 4), bias=torch.zeros(8))
        self.assertEqual(out.shape, (2, 8))

    def test_apply_casts_input(self):
        method = lm.NPUDualLevelMXFP4LinearMethod()
        layer = _layer(weight="w", weight_l0_scale="l0", weight_l1_scale="l1")
        with (
            _dtypes(),
            _npu_ops(
                quant_ops={
                    "dynamic_dual_level_mx_quant": MagicMock(
                        return_value=(
                            torch.zeros(2, 2),
                            torch.zeros(2, 1),
                            torch.zeros(2, 1),
                        )
                    )
                },
                matmul_ops={
                    "dual_level_quant_matmul": MagicMock(return_value=torch.zeros(2, 8))
                },
            ) as ns,
        ):
            method.apply(layer, torch.randn(2, 4, dtype=torch.float32))
        self.assertEqual(
            ns.dual_level_quant_matmul.call_args.kwargs["output_dtype"], torch.bfloat16
        )


if __name__ == "__main__":
    unittest.main()
