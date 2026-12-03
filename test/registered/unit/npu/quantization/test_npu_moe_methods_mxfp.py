"""Unit tests for MXFP4 MoE methods in sglang.srt.hardware_backend.npu.quantization.moe_methods."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

# Initialize the quantization package first: base_config / linear_method_npu
# otherwise hit a circular import on a cold interpreter.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

from sglang.srt.hardware_backend.npu.quantization import (  # isort: skip
    moe_methods as moe_mod,
    moe_utils,
)
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (  # isort: skip
    NPUW4A4MXFP4MoEMethod,
    NPUW4A8MXFP4MoEMethod,
    _NPUMoEMethodBase,
    _pair_pack_mxfp_act_scale,
    fused_moe_npu,
    w4a8_mxfp_gmm,
)

register_npu_ci(est_time=8, suite="extra-a-test-npu")


class _Layer:
    """Minimal torch module stand-in with parameter registration."""

    dispatcher: Any
    w13_weight: Any
    w13_weight_scale: Any

    def __init__(self, **kwargs: Any) -> None:
        self.moe_tp_size = 1
        self.moe_tp_rank = 0
        for key, value in kwargs.items():
            setattr(self, key, value)

    def register_parameter(self, name, value):
        setattr(self, name, value)


def _quant_info(**attrs) -> Any:
    return SimpleNamespace(**attrs)


@contextmanager
def _npu_ops(**overrides):
    ops = SimpleNamespace(
        dynamic_mx_quant=MagicMock(return_value=(torch.zeros(4, 8), torch.ones(4, 2))),
        swiglu=MagicMock(return_value=torch.zeros(4, 8)),
        npu_grouped_matmul=MagicMock(return_value=[torch.zeros(4, 8)]),
        npu_moe_init_routing=MagicMock(
            return_value=(torch.zeros(4, 8), torch.zeros(4), torch.zeros(4))
        ),
        npu_moe_compute_expert_tokens=MagicMock(return_value=torch.zeros(2)),
        npu_moe_finalize_routing=MagicMock(return_value=torch.zeros(4, 8)),
    )
    for key, value in overrides.items():
        setattr(ops, key, value)
    with (
        patch.object(
            moe_mod,
            "npu_quant_ops",
            SimpleNamespace(dynamic_mx_quant=ops.dynamic_mx_quant),
            create=True,
        ),
        patch.object(
            moe_mod,
            "npu_activation_ops",
            SimpleNamespace(swiglu=ops.swiglu),
            create=True,
        ),
        patch.object(
            torch.ops,
            "npu",
            SimpleNamespace(
                npu_grouped_matmul=ops.npu_grouped_matmul,
                npu_moe_init_routing=ops.npu_moe_init_routing,
                npu_moe_compute_expert_tokens=ops.npu_moe_compute_expert_tokens,
                npu_moe_finalize_routing=ops.npu_moe_finalize_routing,
            ),
            create=True,
        ),
    ):
        yield ops


def _fake_hs_quant(*args, **kwargs):
    q = MagicMock(return_value=("quantized", "scale"))
    q.quant_dtype = kwargs.get("quant_dtype", torch.uint8)
    return q


def _patch_runtime():
    """Patch hardware-only NPU helpers while letting pure-Python prep run."""
    return (
        patch.object(
            moe_utils, "npu_format_cast", MagicMock(side_effect=lambda t, *a, **kw: t)
        ),
        patch.object(
            moe_utils,
            "_get_float4_e2m1fn_x2_dtype",
            MagicMock(return_value=torch.uint8),
        ),
        patch.object(moe_mod, "GroupedMatmul", MagicMock()),
        patch.object(moe_mod, "GroupedMatmulSwigluQuant", MagicMock()),
        patch.object(moe_mod, "HiddenStatesDynamicQuant", side_effect=_fake_hs_quant),
        patch.object(
            moe_mod,
            "_get_float4_e2m1fn_x2_dtype",
            MagicMock(return_value=torch.uint8),
        ),
        patch.object(
            moe_mod, "_require_e8m0_dtype", MagicMock(return_value=torch.uint8)
        ),
    )


class _PatchRuntime:
    def __enter__(self):
        self._patches = _patch_runtime()
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


class TestPairPack(CustomTestCase):
    def test_reshapes_pairs(self):
        out = _pair_pack_mxfp_act_scale(torch.zeros(4, 8))
        self.assertEqual(out.shape, (4, 4, 2))

    def test_non_2d_is_returned_as_is(self):
        scale = torch.zeros(4)
        self.assertIs(_pair_pack_mxfp_act_scale(scale), scale)

    def test_odd_last_dim_raises(self):
        with self.assertRaises(ValueError):
            _pair_pack_mxfp_act_scale(torch.zeros(4, 7))


class TestW4A8MxfpGmm(CustomTestCase):
    def _call(self, input_scale, **overrides):
        kwargs: dict[str, Any] = dict(
            input=torch.zeros(4, 8),
            input_scale=input_scale,
            weight=torch.zeros(4, 8),
            weight_scale=torch.zeros(4, 2),
            group_list_type=0,
            group_list=torch.zeros(2, dtype=torch.int32),
            output_dtype=torch.bfloat16,
        )
        kwargs.update(overrides)
        with _npu_ops() as ops, _PatchRuntime():
            out = w4a8_mxfp_gmm(**kwargs)
        return out, ops

    def test_dynamic_quant_path(self):
        out, ops = self._call(None)
        self.assertEqual(out.shape, (4, 8))
        kwargs = ops.dynamic_mx_quant.call_args.kwargs
        self.assertEqual(kwargs["axis"], 1)
        self.assertEqual(kwargs["block_size"], 32)
        self.assertEqual(ops.npu_grouped_matmul.call_args.kwargs["split_item"], 2)

    def test_explicit_scale_path(self):
        _, ops = self._call(torch.zeros(4, 4, 2))
        ops.dynamic_mx_quant.assert_not_called()
        gmm = ops.npu_grouped_matmul.call_args.kwargs
        self.assertEqual(gmm["per_token_scale"][0].shape, (4, 4, 2))

    def test_group_list_cast_to_int64(self):
        _, ops = self._call(None)
        self.assertEqual(
            ops.npu_grouped_matmul.call_args.kwargs["group_list"].dtype, torch.int64
        )


class TestFusedMoeNpu(CustomTestCase):
    def _run(self, activation):
        moe_runner_config = SimpleNamespace(activation=activation)
        topk_output = (
            torch.zeros(4, 2),
            torch.zeros(4, 2, dtype=torch.int64),
            None,
        )
        with _npu_ops() as ops:
            out = fused_moe_npu(
                torch.zeros(4, 8),
                torch.zeros(2, 8, 4),
                torch.zeros(2, 4, 8),
                topk_output,
                moe_runner_config,
            )
        return out, ops

    def test_silu_path(self):
        out, ops = self._run("silu")
        self.assertEqual(out.shape, (4, 8))
        ops.swiglu.assert_called_once()

    def test_other_activation_uses_gelu_and_mul(self):
        out, ops = self._run("gelu")
        self.assertEqual(out.shape, (4, 8))
        ops.swiglu.assert_not_called()


class TestBaseHelpers(CustomTestCase):
    def test_set_dispatch_dtype_with_dispatcher(self):
        layer = _Layer(dispatcher=SimpleNamespace(set_quant_config=MagicMock()))
        _NPUMoEMethodBase._set_moe_dispatch_dtype(layer, "bf16")
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )
        layer.dispatcher.set_quant_config.assert_called_once_with(
            {"dispatcher_output_dtype": "bf16"}
        )

    def test_set_dispatch_dtype_without_dispatcher(self):
        layer = _Layer()
        _NPUMoEMethodBase._set_moe_dispatch_dtype(layer, "int8")
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "int8"
        )

    def test_get_bias_args_scale_bias(self):
        info = _quant_info(w13_scale_bias="bias", w13_weight_bias=None)
        self.assertEqual(
            _NPUMoEMethodBase._get_bias_args(info, "w13"), {"bias": ["bias"]}
        )

    def test_get_bias_args_weight_bias(self):
        info = _quant_info(w2_scale_bias=None, w2_weight_bias="bias")
        self.assertEqual(
            _NPUMoEMethodBase._get_bias_args(info, "w2"), {"bias": ["bias"]}
        )

    def test_get_bias_args_none(self):
        info = _quant_info(w2_scale_bias=None, w2_weight_bias=None)
        self.assertEqual(_NPUMoEMethodBase._get_bias_args(info, "w2"), {})

    def test_validate_weight_prefix(self):
        _NPUMoEMethodBase._validate_weight_prefix(_Layer(w13_weight="w"), "w13")
        with self.assertRaises(AttributeError):
            _NPUMoEMethodBase._validate_weight_prefix(_Layer(), "w13")


class TestW4A8MXFP4Method(CustomTestCase):
    def test_init_selects_fused_kernel_for_w13(self):
        with _PatchRuntime():
            fused = NPUW4A8MXFP4MoEMethod()
            unfused = NPUW4A8MXFP4MoEMethod(weight_prefix="w2")
        self.assertTrue(fused.use_fused_gmm1)
        self.assertIsNotNone(fused.fused_matmul)
        self.assertFalse(unfused.use_fused_gmm1)
        self.assertIsNone(unfused.fused_matmul)

    def test_process_weights_requires_fp4(self):
        with _PatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        layer = _Layer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 4, 8, dtype=torch.bfloat16)),
            w13_weight_scale=torch.nn.Parameter(torch.zeros(2, 4)),
        )
        with (
            patch.object(
                moe_mod, "_get_float4_e2m1fn_x2_dtype", MagicMock(return_value=None)
            ),
            self.assertRaises(RuntimeError),
        ):
            method.process_weights_after_loading(layer, "w13")

    def test_process_weights_quantizes_and_sets_dispatch(self):
        with _PatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        layer = _Layer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 6, 8, dtype=torch.bfloat16)),
            w13_weight_scale=torch.nn.Parameter(torch.zeros(2, 6, 4)),
            dispatcher=SimpleNamespace(set_quant_config=MagicMock()),
        )
        with (
            _PatchRuntime(),
            _npu_ops(
                dynamic_mx_quant=MagicMock(
                    return_value=(
                        torch.zeros(2, 6, 4, dtype=torch.uint8),
                        torch.zeros(2, 6, 2, 2, dtype=torch.uint8),
                    )
                )
            ) as ops,
            patch.object(torch.Tensor, "is_npu", True, create=True),
        ):
            method.process_weights_after_loading(layer, "w13")
        ops.dynamic_mx_quant.assert_called_once()
        self.assertIsInstance(layer.w13_weight, torch.nn.Parameter)
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 4, 6))
        # [E, N, K/64, 2] online scales flatten to [E, N, K/32], then pair to [E, K/64, N, 2].
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 2, 6, 2))
        layer.dispatcher.set_quant_config.assert_called_once_with(
            dict(method.DISPATCHER_QUANT_CONFIG)
        )

    def test_apply_quantizes_activations(self):
        with _PatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(
            w13_weight="w",
            w13_weight_scale="s",
            w13_scale_bias=None,
            w13_weight_bias=None,
        )
        with _npu_ops() as ops, _PatchRuntime():
            out = method.apply(
                quant_info,
                torch.zeros(2, 128),
                torch.zeros(2, dtype=torch.int32),
                None,
                torch.bfloat16,
                "w13",
                0,
            )
        ops.dynamic_mx_quant.assert_called_once()
        self.assertEqual(
            ops.dynamic_mx_quant.call_args.kwargs["dst_type"], torch.float8_e4m3fn
        )
        self.assertEqual(out.shape, (4, 8))

    def test_apply_reshapes_supplied_scale(self):
        with _PatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight="w", w13_weight_scale="s")
        with _npu_ops() as ops, _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 128),
                torch.zeros(2, dtype=torch.int32),
                torch.zeros(2, 4),
                torch.bfloat16,
                "w13",
                0,
            )
        tokens = ops.npu_grouped_matmul.call_args.kwargs["per_token_scale"][0]
        self.assertEqual(tokens.shape, (2, 2, 2))

    def test_fused_gmm1_requires_fp4(self):
        with _PatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        with (
            patch.object(
                moe_mod, "_get_float4_e2m1fn_x2_dtype", MagicMock(return_value=None)
            ),
            self.assertRaises(RuntimeError),
        ):
            method.apply_fused_gmm1_swiglu(
                _quant_info(), torch.zeros(2, 128), torch.zeros(2), None, 0
            )

    def test_fused_gmm1_quantizes_when_scale_missing(self):
        with _PatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="scale")
        with _PatchRuntime():
            method.apply_fused_gmm1_swiglu(
                quant_info, torch.zeros(2, 128), torch.zeros(2), None, 0
            )
        method.hidden_states_quantizer.assert_called_once()
        kwargs = method.fused_matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["weight_dtype"], torch.uint8)
        self.assertTrue(kwargs["transposed"])

    def test_fused_gmm1_reshapes_supplied_scale(self):
        with _PatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="scale")
        with _PatchRuntime():
            method.apply_fused_gmm1_swiglu(
                quant_info,
                torch.zeros(2, 128),
                torch.zeros(2),
                torch.zeros(2, 4),
                0,
            )
        method.hidden_states_quantizer.assert_not_called()
        self.assertEqual(
            method.fused_matmul.forward.call_args.kwargs["x_scale"].shape,
            (2, 2, 2),
        )


class TestW4A4MXFP4Method(CustomTestCase):
    def test_init_requires_fp4(self):
        with (
            patch.object(
                moe_mod, "_get_float4_e2m1fn_x2_dtype", MagicMock(return_value=None)
            ),
            self.assertRaises(RuntimeError),
        ):
            NPUW4A4MXFP4MoEMethod()

    def test_process_weights_offline_relayouts(self):
        with _PatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        weight = torch.nn.Parameter(
            torch.zeros(2, 4, 8, dtype=torch.uint8), requires_grad=False
        )
        scale = torch.nn.Parameter(
            torch.zeros(2, 4, 8, dtype=torch.uint8), requires_grad=False
        )
        layer = _Layer(
            w13_weight=weight,
            w13_weight_scale=scale,
            dispatcher=SimpleNamespace(set_quant_config=MagicMock()),
        )
        with _PatchRuntime():
            method.process_weights_after_loading(layer, "w13")
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 8, 4))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 4, 4, 2))
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )
        layer.dispatcher.set_quant_config.assert_called_once_with(
            {"dispatcher_output_dtype": "bf16"}
        )

    def test_process_weights_online_quantizes(self):
        with _PatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        layer = _Layer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 6, 8, dtype=torch.bfloat16)),
        )
        with (
            _PatchRuntime(),
            _npu_ops(
                dynamic_mx_quant=MagicMock(
                    return_value=(
                        torch.zeros(2, 6, 4, dtype=torch.uint8),
                        torch.zeros(2, 6, 2, 2, dtype=torch.uint8),
                    )
                )
            ) as ops,
            patch.object(torch.Tensor, "is_npu", True, create=True),
        ):
            method.process_weights_after_loading(layer, "w13")
        ops.dynamic_mx_quant.assert_called_once()
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 4, 6))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 2, 6, 2))
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_process_weights_rejects_float32(self):
        with _PatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        layer = _Layer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 4, 8, dtype=torch.float32)),
        )
        with self.assertRaisesRegex(ValueError, "FP16/BF16"):
            method.process_weights_after_loading(layer, "w13")

    def test_fused_gmm1_init_and_apply(self):
        with _PatchRuntime():
            w13_method = NPUW4A4MXFP4MoEMethod(weight_prefix="w13", use_fused_gmm1=True)
            w2_method = NPUW4A4MXFP4MoEMethod(weight_prefix="w2", use_fused_gmm1=True)
        self.assertTrue(w13_method.use_fused_gmm1)
        self.assertIsNotNone(w13_method.fused_matmul)
        self.assertFalse(w2_method.use_fused_gmm1)
        self.assertIsNone(w2_method.fused_matmul)

        quant_info = _quant_info(w13_weight_scale="scale")
        with _PatchRuntime():
            w13_method.apply_fused_gmm1_swiglu(
                quant_info, torch.zeros(2, 64), torch.zeros(2), None, 0
            )
        kwargs = w13_method.fused_matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["weight_dtype"], torch.uint8)
        self.assertEqual(kwargs["quant_dtype"], torch.uint8)
        self.assertEqual(kwargs["x_dtype"], torch.uint8)

    def test_apply_quantizes_when_scale_missing(self):
        with _PatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="s")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 64),
                torch.zeros(2, dtype=torch.int32),
                None,
                torch.bfloat16,
                "w13",
                0,
            )
        method.hidden_states_quantizer.assert_called_once()
        kwargs = method.matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["x_dtype"], torch.uint8)
        self.assertEqual(kwargs["scale"], ["s"])

    def test_apply_reshapes_supplied_scale(self):
        with _PatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="s")
        for supplied_scale in (torch.zeros(2, 4), torch.zeros(2, 2, 2)):
            with self.subTest(scale_dim=supplied_scale.dim()), _PatchRuntime():
                method.apply(
                    quant_info,
                    torch.zeros(2, 64),
                    torch.zeros(2, dtype=torch.int32),
                    supplied_scale,
                    torch.bfloat16,
                    "w13",
                    0,
                )
                kwargs = method.matmul.forward.call_args.kwargs
                self.assertEqual(kwargs["per_token_scale"][0].shape, (2, 2, 2))


if __name__ == "__main__":
    unittest.main()
