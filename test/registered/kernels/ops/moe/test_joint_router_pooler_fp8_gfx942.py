"""Native FNUZ joint projections and their optional MXFP4 output on gfx942."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, stage="base-b", runner_config="1-gpu-small-amd")


def relative_l2(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


class RecordingKernel:
    """Capture the real compiled kernel's resource/ISA metadata after launching it."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.compiled = None

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.compiled = self.kernel[grid](*args, **kwargs)
            return self.compiled

        return launch


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "requires ROCm")
class TestJointRouterPoolerFp8Gfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.gemm import fp8w_small_m_gemm as small
        from sglang.kernels.ops.moe import router_pooler_topk as rp

        if rp.current_arch().hip.gcn_arch != "gfx942":
            raise unittest.SkipTest("the new launch table targets gfx942")
        cls.small = small
        cls.rp = rp

    def setUp(self):
        context = envs.SGLANG_ROCM_GFX942_JOINT_FP8.override(True)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.rp._fp8_joint_runs_here.cache_clear()
        self.addCleanup(self.rp._fp8_joint_runs_here.cache_clear)
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        self.addCleanup(torch.set_float32_matmul_precision, precision)

    def weights(self, generator):
        router = torch.randn(8192, 256, device="cuda", generator=generator) * 0.02
        pooler = (
            torch.randn(4096, 8192, device="cuda", generator=generator) * 0.02
        ).to(torch.bfloat16)
        packed = self.rp.pack_joint_router_pooler_weight(router, pooler)
        fp8 = self.rp.quantize_joint_pooler(packed)
        return router, pooler, packed, fp8

    def launch(self, x, packed, fp8, bias, norm, quant_out=None):
        xq, xs = self.small.quantize_rows(x)
        self.assertIs(xq.dtype, torch.float8_e4m3fnuz)
        self.assertIs(fp8[0].dtype, xq.dtype)
        self.assertTrue(self.rp.joint_router_pooler_fp8_applies(xq, packed, fp8))
        recorder = RecordingKernel(self.rp._joint_fp8_partial)
        with patch.object(self.rp, "_joint_fp8_partial", recorder):
            output = self.rp.joint_router_pooler_topk_fp8(
                xq, xs, x, packed, fp8, bias, norm, 0.5, 1.0, 1e-6, quant_out
            )
        self.assertLessEqual(recorder.compiled.metadata.shared, 65536)
        self.assertIn("fp8_fp8", recorder.compiled.asm["amdgcn"])
        return output, xq, xs, recorder.compiled.metadata.shared

    def test_joint_projections_match_dequantized_reference(self):
        for seed in (2, 11):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            router, pooler, packed, fp8 = self.weights(generator)
            bias = torch.randn(256, device="cuda", generator=generator) * 0.001
            norm = (
                1 + 0.05 * torch.randn(4096, device="cuda", generator=generator)
            ).to(torch.bfloat16)
            for m in (17, 32, 33, 64, 65, 128, 129, 256, 257, 512):
                with self.subTest(seed=seed, m=m):
                    x = torch.randn(m, 8192, device="cuda", generator=generator).to(
                        torch.bfloat16
                    )
                    (scores, ids, output), xq, xs, shared = self.launch(
                        x, packed, fp8, bias, norm
                    )
                    wq, ws = fp8
                    ref = (xq.float() * xs[:, None]) @ (wq.float() * ws[:, None]).T
                    ref = ref.to(torch.bfloat16).float()
                    ref = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + 1e-6)
                    ref = ref * norm.float()
                    quantized_error = relative_l2(output, ref)
                    self.assertLess(quantized_error, 0.01)
                    dense = x.float() @ pooler.float().T
                    dense = (
                        dense
                        * torch.rsqrt(dense.square().mean(-1, keepdim=True) + 1e-6)
                        * norm.float()
                    )
                    dense_error = relative_l2(output, dense)
                    self.assertLess(dense_error, 0.05)
                    probabilities = torch.sigmoid((x.float() @ router) * 0.5)
                    reference_ids = torch.topk(probabilities + bias, 8, dim=-1).indices
                    agreement = (
                        (
                            torch.sort(ids.long(), -1).values
                            == torch.sort(reference_ids, -1).values
                        )
                        .float()
                        .mean()
                        .item()
                    )
                    self.assertGreater(agreement, 0.97)
                    chosen = probabilities.gather(-1, ids.long())
                    reference_scores = chosen / (chosen.sum(-1, keepdim=True) + 1e-15)
                    torch.testing.assert_close(
                        scores, reference_scores, rtol=0.002, atol=1e-5
                    )
                    self.assertTrue(torch.isfinite(output).all())
                    print(
                        json.dumps(
                            {
                                "seed": seed,
                                "m": m,
                                "shared_bytes": shared,
                                "native_fp8": True,
                                "quantized_relative_l2": quantized_error,
                                "bf16_relative_l2": dense_error,
                                "router_agreement": agreement,
                            }
                        )
                    )

    def test_zero_row_and_mxfp4_output(self):
        generator = torch.Generator(device="cuda").manual_seed(19)
        _, _, packed, fp8 = self.weights(generator)
        for m in (17, 257):
            with self.subTest(m=m):
                x = torch.randn(m, 8192, device="cuda", generator=generator).to(
                    torch.bfloat16
                )
                x[0].zero_()
                q = torch.empty((m, 2048), device="cuda", dtype=torch.uint8)
                qs = torch.empty((m, 128), device="cuda", dtype=torch.uint8)
                (scores, ids, output), _, _, _ = self.launch(
                    x,
                    packed,
                    fp8,
                    torch.zeros(256, device="cuda"),
                    torch.ones(4096, device="cuda", dtype=torch.bfloat16),
                    (q, qs),
                )
                self.assertEqual(torch.count_nonzero(output[0]).item(), 0)
                self.assertEqual(torch.count_nonzero(q[0]).item(), 0)
                torch.testing.assert_close(scores[0], torch.full_like(scores[0], 0.125))
                self.assertTrue(
                    torch.equal(
                        ids[0], torch.arange(8, device="cuda", dtype=torch.int32)
                    )
                )
                # Independent E2M1/E8M0 decoding checks the fused output layout/scales.
                values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
                nibbles = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2).long()
                magnitude = values[nibbles & 7]
                signed = torch.where((nibbles & 8) != 0, -magnitude, magnitude)
                exponent = (qs.int() - 127).repeat_interleave(32, dim=-1)
                decoded = torch.ldexp(signed, exponent)
                self.assertLess(relative_l2(decoded[1:], output[1:]), 0.20)

    def test_production_dispatch_honors_flag_and_weight_tensor(self):
        from sglang.srt.rocm_muse_spark import router_pooler as front

        generator = torch.Generator(device="cuda").manual_seed(23)
        router, _, packed, fp8 = self.weights(generator)
        norm = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
        bias = torch.zeros(256, device="cuda")
        op = SimpleNamespace(
            router_score_normalization="sigmoid",
            num_valid_tokens=None,
            local_expert_mapping=None,
            sol_topk_out=None,
        )
        moe = SimpleNamespace(
            router=SimpleNamespace(weight=router),
            router_in_fp32=True,
            top_k=8,
            num_experts=256,
            _routing_op=lambda: op,
            pre_expert_proj=SimpleNamespace(weight=packed[:4096], bias=None),
            pre_expert_norm=SimpleNamespace(
                weight=norm, _get_effective_weight=lambda: norm, eps=1e-6
            ),
            router_pooler_packed_weight=packed,
            router_pooler_fp8_weight=fp8[0],
            router_pooler_fp8_scale=fp8[1],
            expert_bias=bias,
            router_multiplier=0.5,
            route_scale=1.0,
            layer_idx=0,
        )
        for m in (64, 257):
            x = torch.randn(m, 8192, device="cuda", generator=generator).to(
                torch.bfloat16
            )
            xq, xs = self.small.quantize_rows(x)
            for enabled in (False, True):
                with (
                    self.subTest(m=m, enabled=enabled),
                    envs.SGLANG_ROCM_GFX942_JOINT_FP8.override(enabled),
                ):
                    self.rp._fp8_joint_runs_here.cache_clear()
                    self.assertEqual(
                        front.can_route_fp8_joint(moe, x, (xq, xs)), enabled
                    )
                    if not enabled and m == 257:
                        self.assertFalse(front.can_share_router_pooler(moe, x))
                        continue
                    result = front.route_with_shared_pooler(moe, x, x_fp8=(xq, xs))
                    if enabled:
                        expected = self.rp.joint_router_pooler_topk_fp8(
                            xq, xs, x, packed, fp8, bias, norm, 0.5, 1.0, 1e-6
                        )
                    else:
                        expected = self.rp.joint_router_pooler_topk(
                            x, packed, bias, norm, 0.5, 1.0, 1e-6
                        )
                    for actual, reference in zip(result[:3], expected):
                        self.assertTrue(torch.equal(actual, reference))
                    self.assertIsNone(result[3])


if __name__ == "__main__":
    unittest.main()
