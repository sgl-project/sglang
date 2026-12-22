"""Unit tests for sglang.srt.hardware_backend.npu.quantization.moe_methods."""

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
    NPUMXFP8MoEMethod,
    NPUUnquantMoEMethod,
    NPUW4A4Int4MoEMethod,
    NPUW4A4MXFP4MoEMethod,
    NPUW4A8Int8MoEMethod,
    NPUW4A8MXFP4MoEMethod,
    NPUW8A8Int8MoEMethod,
    NPUWNA16Int4MoEMethod,
    _NPUMoEMethodBase,
    _pair_pack_mxfp_act_scale,
    fused_moe_npu,
    w4a8_mxfp_gmm,
)

register_npu_ci(est_time=15, suite="extra-a-test-npu")


class _MxfpLayer:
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


@contextmanager
def _mxfp_npu_ops(**overrides):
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


class _MxfpPatchRuntime:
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
        with _mxfp_npu_ops() as ops, _MxfpPatchRuntime():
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
        with _mxfp_npu_ops() as ops:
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
        layer = _MxfpLayer(dispatcher=SimpleNamespace(set_quant_config=MagicMock()))
        _NPUMoEMethodBase._set_moe_dispatch_dtype(layer, "bf16")
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )
        layer.dispatcher.set_quant_config.assert_called_once_with(
            {"dispatcher_output_dtype": "bf16"}
        )

    def test_set_dispatch_dtype_without_dispatcher(self):
        layer = _MxfpLayer()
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
        _NPUMoEMethodBase._validate_weight_prefix(_MxfpLayer(w13_weight="w"), "w13")
        with self.assertRaises(AttributeError):
            _NPUMoEMethodBase._validate_weight_prefix(_MxfpLayer(), "w13")


class TestW4A8MXFP4Method(CustomTestCase):
    def test_init_selects_fused_kernel_for_w13(self):
        with _MxfpPatchRuntime():
            fused = NPUW4A8MXFP4MoEMethod()
            unfused = NPUW4A8MXFP4MoEMethod(weight_prefix="w2")
        self.assertTrue(fused.use_fused_gmm1)
        self.assertIsNotNone(fused.fused_matmul)
        self.assertFalse(unfused.use_fused_gmm1)
        self.assertIsNone(unfused.fused_matmul)

    def test_process_weights_requires_fp4(self):
        with _MxfpPatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        layer = _MxfpLayer(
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
        with _MxfpPatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        layer = _MxfpLayer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 6, 8, dtype=torch.bfloat16)),
            w13_weight_scale=torch.nn.Parameter(torch.zeros(2, 6, 4)),
            dispatcher=SimpleNamespace(set_quant_config=MagicMock()),
        )
        with (
            _MxfpPatchRuntime(),
            _mxfp_npu_ops(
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
        with _MxfpPatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(
            w13_weight="w",
            w13_weight_scale="s",
            w13_scale_bias=None,
            w13_weight_bias=None,
        )
        with _mxfp_npu_ops() as ops, _MxfpPatchRuntime():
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
        with _MxfpPatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight="w", w13_weight_scale="s")
        with _mxfp_npu_ops() as ops, _MxfpPatchRuntime():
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
        with _MxfpPatchRuntime():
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
        with _MxfpPatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="scale")
        with _MxfpPatchRuntime():
            method.apply_fused_gmm1_swiglu(
                quant_info, torch.zeros(2, 128), torch.zeros(2), None, 0
            )
        method.hidden_states_quantizer.assert_called_once()
        kwargs = method.fused_matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["weight_dtype"], torch.uint8)
        self.assertTrue(kwargs["transposed"])

    def test_fused_gmm1_reshapes_supplied_scale(self):
        with _MxfpPatchRuntime():
            method = NPUW4A8MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="scale")
        with _MxfpPatchRuntime():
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
        with _MxfpPatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        weight = torch.nn.Parameter(
            torch.zeros(2, 4, 8, dtype=torch.uint8), requires_grad=False
        )
        scale = torch.nn.Parameter(
            torch.zeros(2, 4, 8, dtype=torch.uint8), requires_grad=False
        )
        layer = _MxfpLayer(
            w13_weight=weight,
            w13_weight_scale=scale,
            dispatcher=SimpleNamespace(set_quant_config=MagicMock()),
        )
        with _MxfpPatchRuntime():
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
        with _MxfpPatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        layer = _MxfpLayer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 6, 8, dtype=torch.bfloat16)),
        )
        with (
            _MxfpPatchRuntime(),
            _mxfp_npu_ops(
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
        with _MxfpPatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        layer = _MxfpLayer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 4, 8, dtype=torch.float32)),
        )
        with self.assertRaisesRegex(ValueError, "FP16/BF16"):
            method.process_weights_after_loading(layer, "w13")

    def test_fused_gmm1_init_and_apply(self):
        with _MxfpPatchRuntime():
            w13_method = NPUW4A4MXFP4MoEMethod(weight_prefix="w13", use_fused_gmm1=True)
            w2_method = NPUW4A4MXFP4MoEMethod(weight_prefix="w2", use_fused_gmm1=True)
        self.assertTrue(w13_method.use_fused_gmm1)
        self.assertIsNotNone(w13_method.fused_matmul)
        self.assertFalse(w2_method.use_fused_gmm1)
        self.assertIsNone(w2_method.fused_matmul)

        quant_info = _quant_info(w13_weight_scale="scale")
        with _MxfpPatchRuntime():
            w13_method.apply_fused_gmm1_swiglu(
                quant_info, torch.zeros(2, 64), torch.zeros(2), None, 0
            )
        kwargs = w13_method.fused_matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["weight_dtype"], torch.uint8)
        self.assertEqual(kwargs["quant_dtype"], torch.uint8)
        self.assertEqual(kwargs["x_dtype"], torch.uint8)

    def test_apply_quantizes_when_scale_missing(self):
        with _MxfpPatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="s")
        with _MxfpPatchRuntime():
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
        with _MxfpPatchRuntime():
            method = NPUW4A4MXFP4MoEMethod()
        quant_info = _quant_info(w13_weight_scale="s")
        for supplied_scale in (torch.zeros(2, 4), torch.zeros(2, 2, 2)):
            with self.subTest(scale_dim=supplied_scale.dim()), _MxfpPatchRuntime():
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


class _Layer(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.moe_tp_size = 1
        self.moe_tp_rank = 0
        for key, value in kwargs.items():
            setattr(self, key, value)


def _runtime_patches():
    return (
        patch.object(moe_mod, "npu_format_cast", MagicMock(side_effect=lambda t: t)),
        patch.object(moe_mod, "GroupedMatmul", MagicMock()),
        patch.object(moe_mod, "GroupedMatmulSwigluQuant", MagicMock()),
        patch.object(
            moe_mod,
            "HiddenStatesDynamicQuant",
            MagicMock(return_value=MagicMock(return_value=("q", "s"))),
        ),
        patch.object(
            moe_mod, "_require_e8m0_dtype", MagicMock(return_value=torch.uint8)
        ),
    )


class _PatchRuntime:
    def __enter__(self):
        self._patches = _runtime_patches()
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


def _quant_info(**attrs: Any) -> Any:
    return SimpleNamespace(**attrs)


def _npu_ops(**ops):
    return patch.object(torch.ops, "npu", SimpleNamespace(**ops), create=True)


@contextmanager
def _quant_ops(**ops):
    ns = SimpleNamespace(**ops)
    with patch.object(moe_mod, "npu_quant_ops", ns, create=True):
        yield ns


def _torch_npu():
    return patch.object(
        torch, "npu", SimpleNamespace(current_device=lambda: 0), create=True
    )


class TestW4A4Int4Method(CustomTestCase):
    def _method(self):
        with _PatchRuntime():
            return NPUW4A4Int4MoEMethod()

    def test_pack_int4_2d(self):
        method = self._method()
        weight = torch.tensor([[1, 2, 3, 4]], dtype=torch.int8)
        packed = method._pack_int4(weight)
        self.assertEqual(packed.shape, (1, 2))
        # Low nibble from the first element, high nibble from the second.
        self.assertEqual(int(packed[0, 0]), (2 << 4) | 1)
        self.assertEqual(int(packed[0, 1]), (4 << 4) | 3)

    def test_pack_int4_3d(self):
        method = self._method()
        weight = torch.tensor([[[1, 2]]], dtype=torch.int8)
        packed = method._pack_int4(weight)
        self.assertEqual(packed.shape, (1, 1, 1))

    def test_pack_int4_rejects_odd_last_dim(self):
        method = self._method()
        with self.assertRaises(AssertionError):
            method._pack_int4(torch.zeros(1, 3, dtype=torch.int8))

    def test_w4a4_pack_roundtrips_axes(self):
        method = self._method()
        weight = torch.tensor([[[1, 2], [3, 4]]], dtype=torch.int8)
        packed = method._w4a4_pack_int4(weight)
        self.assertEqual(packed.shape, (1, 1, 2))

    def test_pack_to_int32(self):
        method = self._method()
        weight = torch.zeros(1, 8, dtype=torch.int8)
        self.assertEqual(method._pack_to_int32(weight).dtype, torch.int32)

    def test_apply_quantizes_when_scale_missing(self):
        method = self._method()
        quant_info = _quant_info(w13_weight_scale="s")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2, dtype=torch.int32),
                None,
                torch.bfloat16,
                "w13",
                0,
            )
        method.hidden_states_quantizer.assert_called_once()
        kwargs = method.matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["per_token_scale"], ["s"])


class TestW8A8Int8Method(CustomTestCase):
    def _method(self):
        with _PatchRuntime():
            return NPUW8A8Int8MoEMethod()

    def test_init(self):
        method = self._method()
        self.assertIsNotNone(method.matmul)

    def test_maybe_process_fuseep_false_for_other_backends(self):
        layer = _Layer()
        with patch(
            "sglang.srt.layers.moe.get_moe_a2a_backend",
            return_value=SimpleNamespace(is_ascend_fuseep=lambda: False),
        ):
            self.assertFalse(NPUW8A8Int8MoEMethod.maybe_process_fuseep_weights(layer))

    def test_maybe_process_fuseep_runs_once(self):
        layer = _Layer()
        fused = MagicMock()
        with (
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_ascend_fuseep=lambda: True),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.moe.fuseep.process_fuseep_weights",
                fused,
            ),
        ):
            self.assertTrue(NPUW8A8Int8MoEMethod.maybe_process_fuseep_weights(layer))
            self.assertTrue(NPUW8A8Int8MoEMethod.maybe_process_fuseep_weights(layer))
        # Processed once per prefix (w13, w2) despite the second call.
        self.assertEqual(fused.call_count, 2)

    def test_process_weights_squeezes_scale_and_transposes_weight(self):
        method = self._method()
        layer = _Layer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 4, 8)),
            w13_weight_scale=torch.nn.Parameter(torch.zeros(2, 4, 1)),
            w13_weight_offset=torch.nn.Parameter(torch.zeros(2, 4, 1)),
        )
        with (
            _PatchRuntime(),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_ascend_fuseep=lambda: False),
            ),
        ):
            method.process_weights_after_loading(layer, "w13")
        self.assertIsInstance(layer.w13_weight_scale, torch.Tensor)
        self.assertIsInstance(layer.w13_weight_offset, torch.Tensor)
        self.assertIsInstance(layer.w13_weight, torch.Tensor)
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 4))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.w13_weight_offset.shape), (2, 4))
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 8, 4))
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "int8"
        )

    def test_apply_uses_supplied_scale(self):
        method = self._method()
        quant_info = _quant_info(w2_weight_scale="s")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2, dtype=torch.int32),
                torch.zeros(2, 2),
                torch.bfloat16,
                "w2",
                0,
            )
        method.hidden_states_quantizer.assert_not_called()
        kwargs = method.matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["transposed"], True)

    def test_apply_quantizes_when_scale_missing(self):
        method = self._method()
        quant_info = _quant_info(w2_weight_scale="s")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2, dtype=torch.int32),
                None,
                torch.bfloat16,
                "w2",
                0,
            )
        method.hidden_states_quantizer.assert_called_once()
        self.assertEqual(
            method.matmul.forward.call_args.kwargs["per_token_scale"], ["s"]
        )

    def test_process_weights_returns_early_under_fuseep(self):
        method = self._method()
        layer = _Layer()
        fused = MagicMock()
        with (
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_ascend_fuseep=lambda: True),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.moe.fuseep.process_fuseep_weights",
                fused,
            ),
        ):
            # Missing w13_weight would raise AttributeError unless FuseEP returns early.
            method.process_weights_after_loading(layer, "w13")
        self.assertTrue(layer._fuseep_weights_processed)
        self.assertEqual(fused.call_count, 2)


class TestW4A8Int8Method(CustomTestCase):
    def test_update_bias_noop_without_scale_bias(self):
        layer = _Layer()
        NPUW4A8Int8MoEMethod._update_bias(layer, "w2")
        self.assertFalse(hasattr(layer, "w2_scale_bias"))

    def test_update_bias_transposes_and_sums(self):
        bias = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
        layer = _Layer()
        layer.register_parameter(
            "w13_scale_bias", torch.nn.Parameter(bias.clone(), requires_grad=False)
        )
        NPUW4A8Int8MoEMethod._update_bias(layer, "w13")
        expected = bias.transpose(1, 2).contiguous().sum(dim=1)
        self.assertIsInstance(layer.w13_scale_bias, torch.Tensor)
        self.assertTrue(torch.equal(layer.w13_scale_bias.data, expected))

    def test_update_bias_w2_uses_tp_shard(self):
        bias = torch.arange(2 * 3 * 8, dtype=torch.float32).view(2, 3, 8)
        layer = _Layer(moe_tp_size=2, moe_tp_rank=1)
        layer.register_parameter(
            "w2_scale_bias", torch.nn.Parameter(bias.clone(), requires_grad=False)
        )
        NPUW4A8Int8MoEMethod._update_bias(layer, "w2")
        shard = bias.narrow(2, 4, 4)
        expected = shard.transpose(1, 2).contiguous().sum(dim=1)
        self.assertIsInstance(layer.w2_scale_bias, torch.Tensor)
        self.assertTrue(torch.equal(layer.w2_scale_bias.data, expected))

    def test_update_bias_w2_rejects_uneven_tp(self):
        layer = _Layer(moe_tp_size=3, moe_tp_rank=0)
        layer.register_parameter(
            "w2_scale_bias",
            torch.nn.Parameter(torch.zeros(2, 3, 8), requires_grad=False),
        )
        with self.assertRaises(AssertionError):
            NPUW4A8Int8MoEMethod._update_bias(layer, "w2")

    def test_pack_to_int32_requires_multiple_of_four(self):
        method = object.__new__(NPUW4A8Int8MoEMethod)
        with self.assertRaises(AssertionError):
            method._pack_to_int32(torch.zeros(2, 6, dtype=torch.int8))
        self.assertEqual(
            method._pack_to_int32(torch.zeros(2, 8, dtype=torch.int8)).dtype,
            torch.int32,
        )

    def test_process_weights_clip_path(self):
        with _PatchRuntime():
            method = NPUW4A8Int8MoEMethod(activation_use_clip=True)
        dispatcher = SimpleNamespace(set_quant_config=MagicMock())
        layer = _Layer(
            w2_weight=torch.nn.Parameter(
                torch.zeros(2, 8, 4, dtype=torch.int8), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(torch.zeros(2, 8, 1)),
            w2_bias=torch.nn.Parameter(torch.zeros(2, 8)),
            dispatcher=dispatcher,
        )
        with _PatchRuntime():
            method.process_weights_after_loading(layer, "w2")
        self.assertEqual(layer.w2_weight_scale.shape, (2, 1, 8))
        self.assertTrue(hasattr(layer, "w2_scale_bias"))
        self.assertEqual(layer.w2_weight.dtype, torch.int32)
        self.assertFalse(hasattr(layer, moe_mod.ascend_dispatch._DISPATCH_DTYPE_ATTR))
        dispatcher.set_quant_config.assert_not_called()

    def test_process_weights_group_path(self):
        with _PatchRuntime():
            method = NPUW4A8Int8MoEMethod()
        layer = _Layer(
            w13_weight=torch.nn.Parameter(
                torch.zeros(2, 8, 4, dtype=torch.int8), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.ones(2, 8, 1), requires_grad=False
            ),
            w13_weight_scale_second=torch.nn.Parameter(
                torch.ones(2, 8, 2), requires_grad=False
            ),
            w13_weight_offset_second=torch.nn.Parameter(
                torch.zeros(2, 8, 2), requires_grad=False
            ),
            w13_scale_bias=torch.nn.Parameter(torch.ones(2, 3, 4), requires_grad=False),
        )
        with (
            _PatchRuntime(),
            patch.object(torch.Tensor, "npu", lambda self: self, create=True),
        ):
            method.process_weights_after_loading(layer, "w13")
        self.assertEqual(layer.w13_weight_scale.dtype, torch.int64)
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 2, 8))
        self.assertFalse(hasattr(layer, "w13_weight_scale_second"))
        self.assertFalse(hasattr(layer, "w13_weight_offset_second"))
        self.assertTrue(torch.equal(layer.w13_scale_bias.data, torch.full((2, 3), 4.0)))
        self.assertEqual(layer.w13_weight.dtype, torch.int32)
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "int8"
        )

    def test_apply_quantizes_when_scale_missing(self):
        with _PatchRuntime():
            method = NPUW4A8Int8MoEMethod()
        quant_info = _quant_info(w2_weight_scale="s")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2),
                None,
                torch.bfloat16,
                "w2",
                0,
            )
        method.hidden_states_quantizer.assert_called_once()
        self.assertEqual(
            method.matmul.forward.call_args.kwargs["per_token_scale"], ["s"]
        )

    def test_apply_uses_supplied_scale(self):
        with _PatchRuntime():
            method = NPUW4A8Int8MoEMethod()
        quant_info = _quant_info(w2_weight_scale="s")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2),
                torch.zeros(2, 2),
                torch.bfloat16,
                "w2",
                0,
            )
        method.hidden_states_quantizer.assert_not_called()


class TestWNA16Int4Method(CustomTestCase):
    def _method(self):
        with _PatchRuntime():
            return NPUWNA16Int4MoEMethod()

    def test_unpack_packed_dim1(self):
        method = self._method()
        value = torch.tensor([[0x00000021, 0x00000043]], dtype=torch.int32)
        out = method._unpack_from_int32(value, 4)
        self.assertEqual(out.shape, (1, 16))
        # First nibble is 1 -> 1 - 8 = -7.
        self.assertEqual(int(out[0, 0]), -7)
        self.assertEqual(int(out[0, 1]), -6)

    def test_unpack_truncates_to_shape(self):
        method = self._method()
        value = torch.tensor([[0x00000021]], dtype=torch.int32)
        out = method._unpack_from_int32(value, 4, shape=torch.Size((1, 4)))
        self.assertEqual(out.shape, (1, 4))

    def test_unpack_packed_dim2(self):
        method = self._method()
        value = torch.tensor([[0x00000021], [0x00000043]], dtype=torch.int32)
        out = method._unpack_from_int32(value, 4, packed_dim=2)
        self.assertEqual(out.shape, (16, 1))

    def test_unpack_packed_dim2_truncates(self):
        method = self._method()
        value = torch.tensor([[0x00000021]], dtype=torch.int32)
        out = method._unpack_from_int32(
            value, 4, shape=torch.Size((4, 1)), packed_dim=2
        )
        self.assertEqual(out.shape, (4, 1))

    def test_unpack_rejects_bad_input(self):
        method = self._method()
        with self.assertRaises(ValueError):
            method._unpack_from_int32(torch.zeros(1, 2, dtype=torch.int8), 4)
        with self.assertRaises(ValueError):
            method._unpack_from_int32(torch.zeros(1, 2, dtype=torch.int32), 16)

    def test_pack_int8_branch(self):
        method = self._method()
        out = method._pack_to_int32(torch.zeros(2, 4, 8, dtype=torch.int8))
        self.assertEqual(out.dtype, torch.int32)
        with self.assertRaises(AssertionError):
            method._pack_to_int32(torch.zeros(2, 4, 6, dtype=torch.int8))

    def test_pack_int32_branch_uses_npu_op(self):
        method = self._method()
        ops = SimpleNamespace(
            npu_convert_weight_to_int4pack=MagicMock(
                return_value=torch.zeros(8, dtype=torch.int32)
            )
        )
        with _npu_ops(**vars(ops)):
            out = method._pack_to_int32(torch.zeros(2, 1, 8, dtype=torch.int32))
        self.assertEqual(tuple(out.shape), (2, 1, 4))
        ops.npu_convert_weight_to_int4pack.assert_called_once()

    def test_pack_rejects_unsupported_dtype(self):
        method = self._method()
        with self.assertRaises(ValueError):
            method._pack_to_int32(torch.zeros(2, 1, 8, dtype=torch.bfloat16))

    def test_process_weights_transposes_scale_and_repacks(self):
        method = self._method()
        # Packed weight [E, N, K/8]; unpacking yields [E, K, N] int8/int32.
        weight = torch.zeros(2, 8, 2, dtype=torch.int32)
        layer = _Layer(
            w13_weight=torch.nn.Parameter(weight, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(torch.zeros(2, 8, 1)),
            w13_weight_offset=torch.nn.Parameter(torch.zeros(2, 8, 1)),
        )
        ops = SimpleNamespace(
            npu_convert_weight_to_int4pack=MagicMock(
                return_value=torch.zeros(2 * 16, dtype=torch.int32)
            )
        )
        with _PatchRuntime(), _npu_ops(**vars(ops)):
            method.process_weights_after_loading(layer, "w13")
        self.assertIsInstance(layer.w13_weight_scale, torch.Tensor)
        self.assertIsInstance(layer.w13_weight_offset, torch.Tensor)
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 1, 8))
        self.assertEqual(tuple(layer.w13_weight_offset.shape), (2, 1, 8))
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_process_weights_without_offset_and_w2(self):
        method = self._method()
        dispatcher = SimpleNamespace(set_quant_config=MagicMock())
        layer = _Layer(
            w2_weight=torch.nn.Parameter(
                torch.zeros(2, 8, 2, dtype=torch.int32), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(torch.zeros(2, 8, 1)),
            dispatcher=dispatcher,
        )
        ops = SimpleNamespace(
            npu_convert_weight_to_int4pack=MagicMock(
                return_value=torch.zeros(32, dtype=torch.int32)
            )
        )
        with _PatchRuntime(), _npu_ops(**vars(ops)):
            method.process_weights_after_loading(layer, "w2")
        self.assertFalse(hasattr(layer, "w2_weight_offset"))
        self.assertFalse(hasattr(layer, moe_mod.ascend_dispatch._DISPATCH_DTYPE_ATTR))
        dispatcher.set_quant_config.assert_not_called()

    def test_apply_passes_antiquant_args(self):
        method = self._method()
        quant_info = _quant_info(w2_weight_scale="s", w2_weight_offset="o")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2),
                None,
                torch.bfloat16,
                "w2",
                0,
            )
        kwargs = method.matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["antiquant_scale"], ["s"])
        self.assertEqual(kwargs["antiquant_offset"], ["o"])

    def test_apply_omits_missing_offset(self):
        method = self._method()
        quant_info = _quant_info(w2_weight_scale="s", w2_weight_offset=None)
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2),
                None,
                torch.bfloat16,
                "w2",
                0,
            )
        self.assertEqual(method.matmul.forward.call_args.kwargs["antiquant_offset"], [])


class TestUnquantMethod(CustomTestCase):
    def test_process_weights_and_dispatch(self):
        with _PatchRuntime():
            method = NPUUnquantMoEMethod()
        layer = _Layer(w13_weight=torch.nn.Parameter(torch.zeros(2, 4, 8)))
        with _PatchRuntime():
            method.process_weights_after_loading(layer, "w13")
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_process_weights_w2_skips_dispatch(self):
        with _PatchRuntime():
            method = NPUUnquantMoEMethod()
        dispatcher = SimpleNamespace(set_quant_config=MagicMock())
        layer = _Layer(
            w2_weight=torch.nn.Parameter(torch.zeros(2, 4, 8)),
            dispatcher=dispatcher,
        )
        with _PatchRuntime():
            method.process_weights_after_loading(layer, "w2")
        self.assertFalse(hasattr(layer, moe_mod.ascend_dispatch._DISPATCH_DTYPE_ATTR))
        dispatcher.set_quant_config.assert_not_called()

    def test_apply_passes_bias(self):
        with _PatchRuntime():
            method = NPUUnquantMoEMethod()
        quant_info = _quant_info(w2_scale_bias="b", w2_weight_bias=None)
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 32),
                torch.zeros(2),
                None,
                torch.bfloat16,
                "w2",
                0,
            )
        kwargs = method.matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["bias"], ["b"])
        self.assertFalse(kwargs["transposed"])


class _FakeTensor:
    """NPU-tensor stand-in so no real device transfer happens."""

    def __init__(self, dtype, is_npu=True):
        self.dtype = dtype
        self.is_npu = is_npu

    def to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.dtype):
            return _FakeTensor(args[0], self.is_npu)
        return self


class TestMXFP8Method(CustomTestCase):
    def test_init_roles(self):
        with _PatchRuntime():
            w13 = NPUMXFP8MoEMethod("w13")
            w2 = NPUMXFP8MoEMethod("w2")
        self.assertIsNotNone(w13.unfused_matmul)
        self.assertFalse(hasattr(w2, "unfused_matmul"))
        self.assertIsNone(w2.hidden_states_quantizer)

    def test_quantize_online_moves_and_quantizes(self):
        with (
            _quant_ops(dynamic_mx_quant=MagicMock(return_value=("w", "s"))) as ops,
            _torch_npu(),
        ):
            out = NPUMXFP8MoEMethod._quantize_weight_online(
                _FakeTensor(torch.bfloat16, is_npu=False), "w13"
            )
        self.assertEqual(out, ("w", "s"))
        ops.dynamic_mx_quant.assert_called_once()

    def test_quantize_online_casts_other_dtypes(self):
        with (
            _quant_ops(dynamic_mx_quant=MagicMock(return_value=("w", "s"))) as ops,
            _torch_npu(),
        ):
            weight = _FakeTensor(torch.float32)
            NPUMXFP8MoEMethod._quantize_weight_online(weight, "w13")
        passed = ops.dynamic_mx_quant.call_args.args[0]
        self.assertEqual(passed.dtype, torch.bfloat16)

    def test_process_weights_offline_relayouts_scales(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        layer = _Layer(
            w13_weight=torch.nn.Parameter(
                torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros(2, 4, 4, dtype=torch.uint8), requires_grad=False
            ),
        )
        with (
            _PatchRuntime(),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_deepep=lambda: False),
            ),
        ):
            method.process_weights_after_loading(layer, "w13")
        # Pair-split scale: [E, K/64, N, 2], transposed to [E, N, K/64, 2].
        self.assertIsInstance(layer.w13_weight_scale, torch.Tensor)
        self.assertIsInstance(layer.w13_weight, torch.Tensor)
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 2, 4, 2))
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 8, 4))
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "mxfp8"
        )

    def test_process_weights_deepep_keeps_bf16_dispatch(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        layer = _Layer(
            w13_weight=torch.nn.Parameter(
                torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros(2, 4, 4, dtype=torch.uint8), requires_grad=False
            ),
        )
        with (
            _PatchRuntime(),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_deepep=lambda: True),
            ),
        ):
            method.process_weights_after_loading(layer, "w13")
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_process_weights_deepep_arch35_sets_dispatcher_quant_config(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        layer = _Layer(
            w13_weight=torch.nn.Parameter(
                torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros(2, 4, 4, dtype=torch.uint8), requires_grad=False
            ),
            dispatcher=SimpleNamespace(set_quant_config=MagicMock()),
        )
        with (
            _PatchRuntime(),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_deepep=lambda: True),
            ),
            patch.object(moe_mod, "is_npu_arch35", MagicMock(return_value=True)),
        ):
            method.process_weights_after_loading(layer, "w13")
        layer.dispatcher.set_quant_config.assert_called_once_with(
            dict(NPUMXFP8MoEMethod.DISPATCHER_QUANT_CONFIG)
        )
        self.assertEqual(
            layer.dispatcher.set_quant_config.call_args.args[0][
                "low_latency_dispatcher_output_dtype"
            ],
            "mxfp8",
        )
        # The layer attribute stays in sync with the config's normal mode.
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_process_weights_deepep_without_dispatcher_does_not_raise(self):
        # The shared _Layer stand-in carries no dispatcher attribute; the
        # DeepEP path must skip set_quant_config instead of raising.
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        layer = _Layer(
            w13_weight=torch.nn.Parameter(
                torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros(2, 4, 4, dtype=torch.uint8), requires_grad=False
            ),
        )
        with (
            _PatchRuntime(),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_deepep=lambda: True),
            ),
            patch.object(moe_mod, "is_npu_arch35", MagicMock(return_value=True)),
        ):
            method.process_weights_after_loading(layer, "w13")
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_process_weights_deepep_non_arch35_keeps_base_dispatch_selection(self):
        # Non-arch35 keeps the base per-mode selection: only the single-key
        # dispatcher_output_dtype write happens, never the arch35 two-key
        # DISPATCHER_QUANT_CONFIG (whose low_latency=mxfp8 would requant on
        # SoCs that dispatch BF16).
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        layer = _Layer(
            w13_weight=torch.nn.Parameter(
                torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros(2, 4, 4, dtype=torch.uint8), requires_grad=False
            ),
            dispatcher=SimpleNamespace(set_quant_config=MagicMock()),
        )
        with (
            _PatchRuntime(),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_deepep=lambda: True),
            ),
            patch.object(moe_mod, "is_npu_arch35", MagicMock(return_value=False)),
        ):
            method.process_weights_after_loading(layer, "w13")
        layer.dispatcher.set_quant_config.assert_called_once_with(
            {"dispatcher_output_dtype": "bf16"}
        )

    def test_apply_fused_quantizes_when_scale_missing(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        quant_info = _quant_info(w13_weight_scale="s")
        with _PatchRuntime():
            method.apply_fused_gmm1_swiglu(
                quant_info, torch.zeros(2, 64), torch.zeros(2), None, 0
            )
        method.hidden_states_quantizer.assert_called_once()
        kwargs = method.matmul.forward.call_args.kwargs
        self.assertIsNone(kwargs["weight_dtype"])
        self.assertTrue(kwargs["transposed"])

    def test_apply_w13_quantizes_activations(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        quant_info = _quant_info(w13_weight_scale="s")
        with (
            _quant_ops(
                dynamic_mx_quant=MagicMock(
                    return_value=(torch.zeros(2, 64), torch.zeros(2, 1, 2))
                )
            ) as ops,
            _PatchRuntime(),
        ):
            method.apply(
                quant_info,
                torch.zeros(2, 64),
                torch.zeros(2),
                None,
                torch.bfloat16,
                "w13",
                0,
            )
        ops.dynamic_mx_quant.assert_called_once()
        kwargs = method.unfused_matmul.forward.call_args.kwargs
        self.assertEqual(kwargs["per_token_scale"][0].shape[-1], 2)

    def test_apply_w2_uses_plain_matmul(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w2")
        quant_info = _quant_info(w2_weight_scale="s")
        with _PatchRuntime():
            method.apply(
                quant_info,
                torch.zeros(2, 64),
                torch.zeros(2),
                torch.zeros(2, 2, 2),
                torch.bfloat16,
                "w2",
                0,
            )
        kwargs = method.matmul.forward.call_args.kwargs
        self.assertIsNone(kwargs["x_dtype"])

    def test_process_weights_online_path_quantizes(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        layer = _Layer(
            w13_weight=torch.nn.Parameter(torch.zeros(2, 4, 8, dtype=torch.bfloat16))
        )
        with (
            _PatchRuntime(),
            _quant_ops(
                dynamic_mx_quant=MagicMock(
                    return_value=(
                        torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn),
                        torch.zeros(2, 4, 2, 2, dtype=torch.uint8),
                    )
                )
            ) as ops,
            patch.object(torch.Tensor, "is_npu", True, create=True),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_deepep=lambda: False),
            ),
        ):
            method.process_weights_after_loading(layer, "w13")
        ops.dynamic_mx_quant.assert_called_once()
        self.assertIsInstance(layer.w13_weight, torch.Tensor)
        self.assertEqual(tuple(layer.w13_weight.shape), (2, 8, 4))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 2, 4, 2))
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "mxfp8"
        )

    def test_apply_fused_reshapes_supplied_scale(self):
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        quant_info = _quant_info(w13_weight_scale="s")
        with _PatchRuntime():
            method.apply_fused_gmm1_swiglu(
                quant_info,
                torch.zeros(2, 64),
                torch.zeros(2),
                torch.zeros(2, 1, 2),
                0,
            )
        method.hidden_states_quantizer.assert_not_called()
        self.assertEqual(
            method.matmul.forward.call_args.kwargs["x_scale"].shape,
            (2, 1, 2),
        )

    def test_apply_fused_reshapes_flat_supplied_scale(self):
        # DeepEP low-latency dispatch hands over flat [M, K/32] e8m0 scales;
        # gmm1 must pair-split them to [M, K/64, 2].
        with _PatchRuntime():
            method = NPUMXFP8MoEMethod("w13")
        quant_info = _quant_info(w13_weight_scale="s")
        with _PatchRuntime():
            method.apply_fused_gmm1_swiglu(
                quant_info,
                torch.zeros(2, 64),
                torch.zeros(2),
                torch.zeros(2, 2),
                0,
            )
        method.hidden_states_quantizer.assert_not_called()
        self.assertEqual(
            method.matmul.forward.call_args.kwargs["x_scale"].shape,
            (2, 1, 2),
        )


if __name__ == "__main__":
    unittest.main()
