"""CPU guards for DeepGEMM UE8M0 weight-scale requantization decisions."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.fp8 as fp8_mod
import sglang.srt.layers.quantization.fp8_utils as fp8_utils
import sglang.srt.model_loader.utils as model_loader_utils
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.test.test_utils import CustomTestCase

BLOCK_SIZE = [128, 128]


def _make_params(n: int = 64, k: int = 128):
    weight = torch.nn.Parameter(torch.zeros((n, k)), requires_grad=False)
    weight_scale = torch.nn.Parameter(torch.ones((1, 1)), requires_grad=False)
    weight_scale.format_ue8m0 = False
    return weight, weight_scale


class TestDeepGemmUE8M0Requant(CustomTestCase):
    def _enabled_deepgemm_ue8m0(self):
        return patch.multiple(
            deep_gemm_wrapper,
            ENABLE_JIT_DEEPGEMM=True,
            DEEPGEMM_SCALE_UE8M0=True,
        )

    def test_helper_requants_supported_deepgemm_bf16_once(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )
            fired_again = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertTrue(fired)
        self.assertFalse(fired_again)
        self.assertTrue(weight_scale.format_ue8m0)
        requant.assert_called_once_with(weight, weight_scale, BLOCK_SIZE)

    def test_sm120_requants_grouped_moe_but_not_dense_weights(self):
        """SM120's DeepGEMM grouped MoE GEMM faults on FP32 block scales that are
        not powers of two; dense block-FP8 GEMMs there keep FP32 scales."""
        dense = _make_params()
        experts = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(model_loader_utils, "get_device_sm", return_value=120),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            dense_fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                *dense,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=dense[0].shape,
            )
            experts_fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                *experts,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=experts[0].shape,
                grouped_moe=True,
            )

        self.assertFalse(dense_fired)
        self.assertTrue(experts_fired)
        requant.assert_called_once_with(*experts, BLOCK_SIZE)

    def test_helper_skips_non_bf16_output(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.float16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_shape_deepgemm_will_not_run(self):
        weight, weight_scale = _make_params(n=96, k=128)

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_non_deepgemm_runner(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=False,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_unsupported_block_size(self):
        weight, weight_scale = _make_params()
        unsupported_block_size = [128, 256]

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                unsupported_block_size,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()


def _fake_deep_gemm_modules():
    """Minimal deep_gemm.utils stub backed by fp8_utils's pure-Torch UE8M0 packer."""

    def _align(a: int, b: int) -> int:
        return ((a + b - 1) // b) * b

    def _get_tma_aligned_size(x: int, element_size: int) -> int:
        return _align(x, 16 // element_size)

    dg_mod = types.ModuleType("deep_gemm")
    utils_mod = types.ModuleType("deep_gemm.utils")
    layout_mod = types.ModuleType("deep_gemm.utils.layout")
    utils_mod.align = _align
    utils_mod.get_tma_aligned_size = _get_tma_aligned_size
    layout_mod.get_mn_major_tma_aligned_packed_ue8m0_tensor = (
        fp8_utils._get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl
    )
    utils_mod.layout = layout_mod
    dg_mod.utils = utils_mod
    return {
        "deep_gemm": dg_mod,
        "deep_gemm.utils": utils_mod,
        "deep_gemm.utils.layout": layout_mod,
    }


def _cpu_scaled_fp8_quant(tensor: torch.Tensor, scale: torch.Tensor | None = None):
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    if scale is None:
        amax = tensor.abs().float().amax().clamp(min=1e-12)
        scale = (amax / fp8_max).to(torch.float32)
    q = (
        (tensor.float() / scale.float())
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
    )
    return q, scale


def _unpack_ue8m0_scales(sf_packed: torch.Tensor, k_blocks: int) -> torch.Tensor:
    e, mn, k_packed = sf_packed.shape
    sf_u8 = (
        sf_packed.contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .view(e, mn, k_packed * 4)[..., :k_blocks]
    )
    return (sf_u8.to(torch.int32) << 23).view(torch.float32)


def _make_per_tensor_moe_layer(
    num_experts: int = 2,
    intermediate_size: int = 256,
    hidden_size: int = 384,
    *,
    serialized: bool = True,
):
    gen = torch.Generator().manual_seed(42)
    w13_ref = (
        torch.randn(
            (num_experts, 2 * intermediate_size, hidden_size),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.25
    )
    w2_ref = (
        torch.randn(
            (num_experts, hidden_size, intermediate_size),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.25
    )
    # Distinct scales across gate/up shards and experts to exercise fusion + requant.
    w13_ref[0, :intermediate_size] *= 0.6
    w13_ref[0, intermediate_size:] *= 1.3
    w13_ref[1, :intermediate_size] *= 1.7
    w13_ref[1, intermediate_size:] *= 0.8
    w2_ref[0] *= 0.9
    w2_ref[1] *= 1.5

    if serialized:
        w13_q = torch.empty_like(w13_ref, dtype=torch.float8_e4m3fn)
        w13_s = torch.empty((num_experts, 2), dtype=torch.float32)
        w2_q = torch.empty_like(w2_ref, dtype=torch.float8_e4m3fn)
        w2_s = torch.empty((num_experts,), dtype=torch.float32)
        for e in range(num_experts):
            w13_q[e, :intermediate_size], w13_s[e, 0] = _cpu_scaled_fp8_quant(
                w13_ref[e, :intermediate_size]
            )
            w13_q[e, intermediate_size:], w13_s[e, 1] = _cpu_scaled_fp8_quant(
                w13_ref[e, intermediate_size:]
            )
            w2_q[e], w2_s[e] = _cpu_scaled_fp8_quant(w2_ref[e])
        w13_param = torch.nn.Parameter(w13_q, requires_grad=False)
        w2_param = torch.nn.Parameter(w2_q, requires_grad=False)
    else:
        w13_param = torch.nn.Parameter(w13_ref.to(torch.bfloat16), requires_grad=False)
        w2_param = torch.nn.Parameter(w2_ref.to(torch.bfloat16), requires_grad=False)
        w13_s = torch.ones((num_experts, 2), dtype=torch.float32)
        w2_s = torch.ones((num_experts,), dtype=torch.float32)

    layer = torch.nn.Module()
    layer.num_local_experts = num_experts
    layer.intermediate_size_per_partition = intermediate_size
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.register_parameter("w13_weight", w13_param)
    layer.register_parameter("w2_weight", w2_param)
    layer.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(w13_s, requires_grad=False)
    )
    layer.register_parameter(
        "w2_weight_scale", torch.nn.Parameter(w2_s, requires_grad=False)
    )
    layer.w13_input_scale = None
    layer.w2_input_scale = None
    return layer, w13_ref, w2_ref


def _make_per_tensor_moe_method(
    *, serialized: bool, runner_backend: MoeRunnerBackend
) -> Fp8MoEMethod:
    method = object.__new__(Fp8MoEMethod)
    method.quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=serialized,
        activation_scheme="dynamic",
        weight_block_size=None,
    )
    method.use_mxfp8 = False
    method.block_quant = False
    method.weight_block_size = None
    method.w2_weight_block_size = None
    method.is_fp4_expert = False
    method.use_marlin = False
    method._owns_moe_runner = True
    method._moe_runner_backend = runner_backend
    method.runner = SimpleNamespace(runner_backend=runner_backend)
    return method


class TestPerTensorMoeDeepGemmUE8M0Requant(CustomTestCase):
    def _run_process_weights(
        self,
        *,
        serialized: bool,
        runner_backend: MoeRunnerBackend,
        ue8m0: bool,
        intermediate_size: int = 256,
        hidden_size: int = 384,
    ):
        layer, w13_ref, w2_ref = _make_per_tensor_moe_layer(
            num_experts=2,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            serialized=serialized,
        )
        method = _make_per_tensor_moe_method(
            serialized=serialized, runner_backend=runner_backend
        )
        with (
            patch.dict(sys.modules, _fake_deep_gemm_modules()),
            patch.multiple(
                deep_gemm_wrapper,
                ENABLE_JIT_DEEPGEMM=True,
                DEEPGEMM_SCALE_UE8M0=ue8m0,
            ),
            patch.object(
                fp8_mod, "scaled_fp8_quant", side_effect=_cpu_scaled_fp8_quant
            ),
            patch.object(fp8_mod, "fp8_dtype", torch.float8_e4m3fn),
            patch.object(fp8_mod, "_is_hip", False),
            patch.object(fp8_mod, "_use_hip_int4", False),
            patch.object(fp8_mod, "_is_fp8_fnuz", False),
            patch.object(
                fp8_mod, "get_moe_runner_backend", return_value=runner_backend
            ),
        ):
            method.process_weights_after_loading(layer)
            quant_info = method.get_deep_gemm_quant_info(layer)
        return method, layer, quant_info, w13_ref, w2_ref

    def test_sm100_serialized_per_tensor_requants_to_packed_ue8m0(self):
        # hidden_size=640 -> 5 K-blocks (packed_k=2, non-multiple of 4);
        # intermediate_size=256 -> 2 K-blocks (packed_k=1, TMA stride edge case).
        method, layer, quant_info, w13_ref, w2_ref = self._run_process_weights(
            serialized=True,
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            ue8m0=True,
            intermediate_size=256,
            hidden_size=640,
        )

        self.assertTrue(getattr(layer.w13_weight_scale, "format_ue8m0", False))
        self.assertTrue(getattr(layer.w2_weight_scale, "format_ue8m0", False))
        # Scales remain nn.Parameters with dim-0 == num_local_experts for EPLB/Elastic EP.
        self.assertIsInstance(layer.w13_weight_scale, torch.nn.Parameter)
        self.assertIsInstance(layer.w2_weight_scale, torch.nn.Parameter)
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 512, 2))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (2, 640, 1))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.int32)
        self.assertEqual(layer.w2_weight_scale.dtype, torch.int32)
        self.assertEqual(layer.w13_weight_scale.stride(-2), 1)
        self.assertEqual(layer.w2_weight_scale.stride(-2), 1)
        self.assertEqual(layer.w13_weight_scale.stride(-1), 512)
        self.assertEqual(layer.w2_weight_scale.stride(-1), 640)

        # get_deep_gemm_quant_info returns pre-packed scales directly without copying.
        self.assertEqual(quant_info.block_shape, [128, 128])
        self.assertIs(quant_info.w13_scale, layer.w13_weight_scale)
        self.assertIs(quant_info.w2_scale, layer.w2_weight_scale)

        # Requantized FP8 weights * unpacked UE8M0 scales match original weights.
        w13_sf = _unpack_ue8m0_scales(quant_info.w13_scale, k_blocks=5)
        w13_dq = layer.w13_weight.float() * w13_sf.repeat_interleave(128, dim=-1)
        w2_sf = _unpack_ue8m0_scales(quant_info.w2_scale, k_blocks=2)
        w2_dq = layer.w2_weight.float() * w2_sf.repeat_interleave(128, dim=-1)
        cos_w13 = torch.nn.functional.cosine_similarity(
            w13_dq.flatten(), w13_ref.flatten(), dim=0
        ).item()
        cos_w2 = torch.nn.functional.cosine_similarity(
            w2_dq.flatten(), w2_ref.flatten(), dim=0
        ).item()
        self.assertGreater(cos_w13, 0.995)
        self.assertGreater(cos_w2, 0.995)

        # Calling the requant helper a second time is a no-op.
        w13_ptr = layer.w13_weight_scale.data_ptr()
        with (
            patch.dict(sys.modules, _fake_deep_gemm_modules()),
            patch.multiple(
                deep_gemm_wrapper,
                ENABLE_JIT_DEEPGEMM=True,
                DEEPGEMM_SCALE_UE8M0=True,
            ),
        ):
            method._requant_per_tensor_weights_ue8m0_for_deepgemm(layer)
        self.assertEqual(layer.w13_weight_scale.data_ptr(), w13_ptr)

    def test_sm100_online_quant_per_tensor_requants_to_packed_ue8m0(self):
        _, layer, quant_info, w13_ref, w2_ref = self._run_process_weights(
            serialized=False,
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            ue8m0=True,
            intermediate_size=256,
            hidden_size=512,
        )

        self.assertTrue(getattr(layer.w13_weight_scale, "format_ue8m0", False))
        self.assertTrue(getattr(layer.w2_weight_scale, "format_ue8m0", False))
        self.assertEqual(tuple(quant_info.w13_scale.shape), (2, 512, 1))
        self.assertEqual(tuple(quant_info.w2_scale.shape), (2, 512, 1))
        self.assertEqual(quant_info.w13_scale.dtype, torch.int32)
        self.assertEqual(quant_info.w2_scale.dtype, torch.int32)

        w13_sf = _unpack_ue8m0_scales(quant_info.w13_scale, k_blocks=4)
        w13_dq = layer.w13_weight.float() * w13_sf.repeat_interleave(128, dim=-1)
        w2_sf = _unpack_ue8m0_scales(quant_info.w2_scale, k_blocks=2)
        w2_dq = layer.w2_weight.float() * w2_sf.repeat_interleave(128, dim=-1)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(
                w13_dq.flatten(), w13_ref.flatten(), dim=0
            ).item(),
            0.995,
        )
        self.assertGreater(
            torch.nn.functional.cosine_similarity(
                w2_dq.flatten(), w2_ref.flatten(), dim=0
            ).item(),
            0.995,
        )

    def test_sm90_per_tensor_keeps_fp32_repeated_block_scales(self):
        _, layer, quant_info, _, _ = self._run_process_weights(
            serialized=True,
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            ue8m0=False,
            intermediate_size=256,
            hidden_size=384,
        )

        self.assertFalse(getattr(layer.w13_weight_scale, "format_ue8m0", False))
        self.assertFalse(getattr(layer.w2_weight_scale, "format_ue8m0", False))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2,))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (2,))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)
        self.assertEqual(tuple(quant_info.w13_scale.shape), (2, 4, 3))
        self.assertEqual(tuple(quant_info.w2_scale.shape), (2, 3, 2))
        self.assertEqual(quant_info.w13_scale.dtype, torch.float32)
        self.assertEqual(quant_info.w2_scale.dtype, torch.float32)

    def test_non_deepgemm_runner_skips_per_tensor_ue8m0_requant(self):
        _, layer, _, _, _ = self._run_process_weights(
            serialized=True,
            runner_backend=MoeRunnerBackend.TRITON,
            ue8m0=True,
            intermediate_size=256,
            hidden_size=512,
        )

        self.assertFalse(getattr(layer.w13_weight_scale, "format_ue8m0", False))
        self.assertFalse(getattr(layer.w2_weight_scale, "format_ue8m0", False))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2,))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (2,))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)

    def test_unaligned_w2_skips_both_weights_atomically(self):
        # w13 is (2, 192, 256) (N%64==0, K%128==0) but w2 is (2, 256, 96) (K%128!=0).
        _, layer, _, _, _ = self._run_process_weights(
            serialized=True,
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            ue8m0=True,
            intermediate_size=96,
            hidden_size=256,
        )

        self.assertFalse(getattr(layer.w13_weight_scale, "format_ue8m0", False))
        self.assertFalse(getattr(layer.w2_weight_scale, "format_ue8m0", False))
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2,))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (2,))

    def test_get_deep_gemm_quant_info_survives_stripped_format_ue8m0_attr(self):
        """OffloaderV1 functional_call and OffloaderV2 meta re-wrapping strip custom
        Python attributes like .format_ue8m0; detection must use tensor invariants."""
        method, layer, _, _, _ = self._run_process_weights(
            serialized=True,
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            ue8m0=True,
            intermediate_size=256,
            hidden_size=640,
        )

        # Simulate OffloaderV1 functional_call passing plain tensors without .format_ue8m0.
        plain_params = {
            name: param.detach() for name, param in layer.named_parameters()
        }
        self.assertFalse(hasattr(plain_params["w13_weight_scale"], "format_ue8m0"))
        self.assertFalse(hasattr(plain_params["w2_weight_scale"], "format_ue8m0"))

        def _forward_get_quant_info():
            return method.get_deep_gemm_quant_info(layer)

        layer.forward = _forward_get_quant_info
        quant_info = torch.func.functional_call(layer, plain_params, ())
        self.assertEqual(quant_info.block_shape, [128, 128])
        self.assertEqual(tuple(quant_info.w13_scale.shape), (2, 512, 2))
        self.assertEqual(tuple(quant_info.w2_scale.shape), (2, 640, 1))
        self.assertEqual(quant_info.w13_scale.dtype, torch.int32)
        self.assertEqual(quant_info.w2_scale.dtype, torch.int32)

        # Re-running the requant helper after .format_ue8m0 was stripped is a no-op.
        delattr(layer.w13_weight_scale, "format_ue8m0")
        delattr(layer.w2_weight_scale, "format_ue8m0")
        w13_ptr = layer.w13_weight_scale.data_ptr()
        with (
            patch.dict(sys.modules, _fake_deep_gemm_modules()),
            patch.multiple(
                deep_gemm_wrapper,
                ENABLE_JIT_DEEPGEMM=True,
                DEEPGEMM_SCALE_UE8M0=True,
            ),
        ):
            method._requant_per_tensor_weights_ue8m0_for_deepgemm(layer)
        self.assertEqual(layer.w13_weight_scale.data_ptr(), w13_ptr)

    def test_online_quant_second_reload_re_requants_both_w13_and_w2(self):
        """A second process_weights_after_loading (RLHF reload) must re-initialize
        both w13_weight_scale and w2_weight_scale as float32 instead of writing
        float32 scales < 1.0 into packed int32 w2_weight_scale (truncating to 0)."""
        method, layer, _, _, _ = self._run_process_weights(
            serialized=False,
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            ue8m0=True,
            intermediate_size=256,
            hidden_size=512,
        )
        self.assertEqual(layer.w2_weight_scale.dtype, torch.int32)

        # Reload fresh BF16 weights with distinct magnitudes and re-run postprocess.
        gen = torch.Generator().manual_seed(99)
        new_w13_ref = (
            torch.randn((2, 512, 512), generator=gen, dtype=torch.float32) * 0.4
        )
        new_w2_ref = (
            torch.randn((2, 512, 256), generator=gen, dtype=torch.float32) * 0.35
        )
        layer.w13_weight = torch.nn.Parameter(
            new_w13_ref.to(torch.bfloat16), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            new_w2_ref.to(torch.bfloat16), requires_grad=False
        )

        with (
            patch.dict(sys.modules, _fake_deep_gemm_modules()),
            patch.multiple(
                deep_gemm_wrapper,
                ENABLE_JIT_DEEPGEMM=True,
                DEEPGEMM_SCALE_UE8M0=True,
            ),
            patch.object(
                fp8_mod, "scaled_fp8_quant", side_effect=_cpu_scaled_fp8_quant
            ),
            patch.object(fp8_mod, "fp8_dtype", torch.float8_e4m3fn),
            patch.object(fp8_mod, "_is_hip", False),
            patch.object(fp8_mod, "_use_hip_int4", False),
            patch.object(fp8_mod, "_is_fp8_fnuz", False),
            patch.object(
                fp8_mod,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.DEEP_GEMM,
            ),
        ):
            method.process_weights_after_loading(layer)
            quant_info = method.get_deep_gemm_quant_info(layer)

        self.assertEqual(tuple(quant_info.w13_scale.shape), (2, 512, 1))
        self.assertEqual(tuple(quant_info.w2_scale.shape), (2, 512, 1))
        self.assertEqual(quant_info.w13_scale.dtype, torch.int32)
        self.assertEqual(quant_info.w2_scale.dtype, torch.int32)
        self.assertTrue((quant_info.w2_scale != 0).any())

        w13_sf = _unpack_ue8m0_scales(quant_info.w13_scale, k_blocks=4)
        w13_dq = layer.w13_weight.float() * w13_sf.repeat_interleave(128, dim=-1)
        w2_sf = _unpack_ue8m0_scales(quant_info.w2_scale, k_blocks=2)
        w2_dq = layer.w2_weight.float() * w2_sf.repeat_interleave(128, dim=-1)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(
                w13_dq.flatten(), new_w13_ref.flatten(), dim=0
            ).item(),
            0.995,
        )
        self.assertGreater(
            torch.nn.functional.cosine_similarity(
                w2_dq.flatten(), new_w2_ref.flatten(), dim=0
            ).item(),
            0.995,
        )

    def test_malformed_w2_scale_raises_before_mutating_w13(self):
        layer, _, _ = _make_per_tensor_moe_layer(
            num_experts=2, intermediate_size=256, hidden_size=512, serialized=True
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.tensor([0.01, 0.02], dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones((2, 2), dtype=torch.float32), requires_grad=False
        )
        w13_orig_bytes = layer.w13_weight.data.view(torch.uint8).clone()
        w13_scale_orig = layer.w13_weight_scale.data.clone()
        method = _make_per_tensor_moe_method(
            serialized=True, runner_backend=MoeRunnerBackend.DEEP_GEMM
        )

        with (
            patch.dict(sys.modules, _fake_deep_gemm_modules()),
            patch.multiple(
                deep_gemm_wrapper,
                ENABLE_JIT_DEEPGEMM=True,
                DEEPGEMM_SCALE_UE8M0=True,
            ),
            self.assertRaises(AssertionError),
        ):
            method._requant_per_tensor_weights_ue8m0_for_deepgemm(layer)

        self.assertFalse(getattr(layer.w13_weight_scale, "format_ue8m0", False))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)
        self.assertTrue(torch.equal(layer.w13_weight_scale.data, w13_scale_orig))
        self.assertTrue(
            torch.equal(layer.w13_weight.data.view(torch.uint8), w13_orig_bytes)
        )

    def test_empty_zero_expert_shard_and_borrowed_delegate_skip_requant(self):
        # Empty 0-expert shard exits cleanly without touching scales.
        empty_layer = torch.nn.Module()
        empty_layer.register_parameter(
            "w13_weight",
            torch.nn.Parameter(
                torch.empty((0, 512, 512), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
        )
        empty_layer.register_parameter(
            "w2_weight",
            torch.nn.Parameter(
                torch.empty((0, 512, 256), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
        )
        empty_layer.register_parameter(
            "w13_weight_scale",
            torch.nn.Parameter(
                torch.empty((0,), dtype=torch.float32), requires_grad=False
            ),
        )
        empty_layer.register_parameter(
            "w2_weight_scale",
            torch.nn.Parameter(
                torch.empty((0,), dtype=torch.float32), requires_grad=False
            ),
        )
        method = _make_per_tensor_moe_method(
            serialized=True, runner_backend=MoeRunnerBackend.DEEP_GEMM
        )
        with (
            patch.dict(sys.modules, _fake_deep_gemm_modules()),
            patch.multiple(
                deep_gemm_wrapper,
                ENABLE_JIT_DEEPGEMM=True,
                DEEPGEMM_SCALE_UE8M0=True,
            ),
        ):
            method._requant_per_tensor_weights_ue8m0_for_deepgemm(empty_layer)
        self.assertEqual(empty_layer.w13_weight_scale.dtype, torch.float32)
        self.assertFalse(getattr(empty_layer.w13_weight_scale, "format_ue8m0", False))

        # Borrowed delegate (owns no MoE runner) skips even if global DeepGEMM is enabled.
        layer, _, _ = _make_per_tensor_moe_layer(
            num_experts=2, intermediate_size=256, hidden_size=512, serialized=True
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.tensor([0.01, 0.02], dtype=torch.float32), requires_grad=False
        )
        delegate = _make_per_tensor_moe_method(
            serialized=True, runner_backend=MoeRunnerBackend.DEEP_GEMM
        )
        delegate._owns_moe_runner = False
        delegate.runner = None
        delegate._moe_runner_backend = None
        with (
            patch.dict(sys.modules, _fake_deep_gemm_modules()),
            patch.multiple(
                deep_gemm_wrapper,
                ENABLE_JIT_DEEPGEMM=True,
                DEEPGEMM_SCALE_UE8M0=True,
            ),
            patch.object(
                delegate, "is_deepgemm_moe_runner_backend_enabled", return_value=True
            ),
        ):
            delegate._requant_per_tensor_weights_ue8m0_for_deepgemm(layer)
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2,))
        self.assertFalse(getattr(layer.w13_weight_scale, "format_ue8m0", False))


if __name__ == "__main__":
    unittest.main(verbosity=3)
