# SPDX-License-Identifier: Apache-2.0
"""Architecture gates that make Inkling-2-Mini runnable on pre-Hopper GPUs.

The gates are pure functions of the platform, so these run on CPU with faked
architectures. The numerics of the three Triton kernels are covered by the
kernel tests that compare them against their torch references.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.models.inkling_common.inkling2_arch import (
    prefer_triton_fallbacks,
    supports_fa4,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cuda(device_sm: int) -> SimpleNamespace:
    # device_sm is the two-digit form sglang stores (80, 90, 100).
    return SimpleNamespace(
        is_cuda=True, device_sm=device_sm, device_capability=(device_sm // 10, 0)
    )


def _rocm(device_sm: int) -> SimpleNamespace:
    return SimpleNamespace(
        is_cuda=False, device_sm=device_sm, device_capability=(device_sm // 10, 0)
    )


def _nvfp4_experts() -> SimpleNamespace:
    # NVFP4 w13 (one expert, 2 x 16) and a w2 already in BF16, so only w13 can expand.
    def frozen(tensor):
        return nn.Parameter(tensor, requires_grad=False)

    return SimpleNamespace(
        w13_weight=frozen(torch.zeros(1, 2, 8, dtype=torch.uint8)),
        w13_scale=frozen(torch.ones(1, 2, 1).to(torch.float8_e4m3fn)),
        w13_amax=frozen(torch.ones(1)),
        w13_outer_scale_denominator=frozen(torch.full((1,), 448.0 * 6)),
        w2_weight=frozen(torch.zeros(1, 2, 16, dtype=torch.bfloat16)),
        _nvfp4_scale_shapes={"w13": (1, 2, 1)},
        _routed_kernels=torch.uint8,
        _lacks_routed_kernels=False,
    )


class TestInkling2PreHopperGates(CustomTestCase):
    def test_fa4_is_hopper_and_newer(self):
        for device_sm, expected in ((80, False), (90, True), (100, True), (120, True)):
            platform = _cuda(device_sm)
            with patch(
                "sglang.srt.models.inkling_common.inkling2_arch.get_platform",
                return_value=platform,
            ):
                self.assertIs(supports_fa4(), expected, f"sm{device_sm}")

    def test_fa4_is_false_without_a_capability(self):
        platform = SimpleNamespace(
            is_cuda=True, device_sm=None, device_capability=(None, None)
        )
        with patch(
            "sglang.srt.models.inkling_common.inkling2_arch.get_platform",
            return_value=platform,
        ):
            self.assertFalse(supports_fa4())

    def test_triton_fallbacks_only_on_pre_hopper_cuda(self):
        self.assertTrue(prefer_triton_fallbacks(_cuda(80)))
        for device_sm in (90, 100, 120):
            self.assertFalse(
                prefer_triton_fallbacks(_cuda(device_sm)), f"sm{device_sm}"
            )

    def test_triton_fallbacks_leave_rocm_alone(self):
        # ROCm reports a gfx major through device_sm as well, so only the CUDA
        # check keeps gfx90a on the existing CUTE kernels.
        for gfx_major in (9, 10):
            self.assertFalse(
                prefer_triton_fallbacks(_rocm(gfx_major)), f"gfx{gfx_major}"
            )

    def test_rms_norm_picks_the_triton_kernel_on_sm80(self):
        from sglang.srt.models.inkling_common.inkling2_norm import RMSNorm

        with patch(
            "sglang.srt.models.inkling_common.inkling2_arch.get_platform",
            return_value=_cuda(80),
        ):
            self.assertTrue(RMSNorm(128, pre_affine=True)._use_triton)

        with patch(
            "sglang.srt.models.inkling_common.inkling2_arch.get_platform",
            return_value=_cuda(90),
        ):
            self.assertFalse(RMSNorm(128, pre_affine=True)._use_triton)

    def test_only_pre_hopper_cuda_expands_experts_to_bf16(self):
        """Expansion quadruples expert memory and drops SM100 / ROCm expert kernels;
        SM80 expands only when SGLANG_USE_INKLING2_BF16_EXPERTS asks."""
        from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Experts

        for platform, bf16_experts, expanded in (
            (_cuda(100), True, False),
            (_rocm(9), True, False),
            (_cuda(80), False, False),
            (_cuda(80), True, True),
        ):
            experts = _nvfp4_experts()
            with (
                patch(
                    "sglang.srt.models.inkling_common.inkling2_arch.get_platform",
                    return_value=platform,
                ),
                envs.SGLANG_USE_INKLING2_BF16_EXPERTS.override(bf16_experts),
            ):
                Inkling2Experts.dequantize_experts_to_bf16(experts)
            self.assertIs(
                experts.w13_weight.dtype != torch.uint8,
                expanded,
                f"{platform} bf16_experts={bf16_experts}",
            )

    def test_pre_hopper_refuses_multi_gpu_at_startup(self):
        """Pre-Hopper TP dies at its first collective, which needs NVLink multicast;
        Hopper keeps its multi-GPU recipes."""
        from sglang.srt.arg_groups.model_overrides.inkling import _validate_pre_hopper

        for tp_size, ep_size in ((2, 1), (1, 2), (2, 2)):
            with self.assertRaisesRegex(ValueError, "single GPU"):
                _validate_pre_hopper(
                    cfg=SimpleNamespace(tp_size=tp_size, ep_size=ep_size),
                    platform=_cuda(80),
                )
        _validate_pre_hopper(
            cfg=SimpleNamespace(tp_size=1, ep_size=1), platform=_cuda(80)
        )
        with envs.SGLANG_USE_INKLING2_BF16_EXPERTS.override(False):
            _validate_pre_hopper(
                cfg=SimpleNamespace(tp_size=4, ep_size=4), platform=_cuda(90)
            )

    def test_pre_sm80_is_refused_at_startup(self):
        """Marlin builds an empty kernel below SM80;
        an SM75 GPU must fail at startup instead of serving uninitialized outputs."""
        from sglang.srt.arg_groups.model_overrides.inkling import _validate_pre_hopper

        single = SimpleNamespace(tp_size=1, ep_size=1)
        for device_sm in (70, 75):
            with self.assertRaisesRegex(ValueError, "SM80"):
                _validate_pre_hopper(cfg=single, platform=_cuda(device_sm))
        _validate_pre_hopper(cfg=single, platform=_cuda(80))
        _validate_pre_hopper(cfg=single, platform=_cuda(86))

    def test_bf16_experts_option_is_refused_outside_pre_hopper(self):
        """The option only changes pre-Hopper loading;
        startup rejects it elsewhere instead of silently ignoring it."""
        from sglang.srt.arg_groups.model_overrides.inkling import _validate_pre_hopper

        single = SimpleNamespace(tp_size=1, ep_size=1)
        with envs.SGLANG_USE_INKLING2_BF16_EXPERTS.override(True):
            _validate_pre_hopper(cfg=single, platform=_cuda(80))
            for platform in (_cuda(90), _cuda(100), _rocm(9)):
                with self.assertRaisesRegex(ValueError, "pre-Hopper"):
                    _validate_pre_hopper(cfg=single, platform=platform)
        with envs.SGLANG_USE_INKLING2_BF16_EXPERTS.override(False):
            _validate_pre_hopper(cfg=single, platform=_cuda(90))


if __name__ == "__main__":
    unittest.main()
