import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.quantization.arch22_block_fp8 import (
    NPUArch22BlockFp8MoEMethod,
    npu_dequant_block_fp8_2d,
    npu_dequant_block_fp8_3d,
    npu_fp8_e4m3_to_float32,
)
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=300, suite="full-test-1-npu-a3", nightly=True)


def _dequant_ref_2d(
    w_u8: torch.Tensor, s_f32: torch.Tensor, bn: int, bk: int
) -> torch.Tensor:
    rows, cols = w_u8.shape
    w = w_u8.view(torch.float8_e4m3fn).to(torch.float32)
    pr = (bn - rows % bn) % bn
    pc = (bk - cols % bk) % bk
    if pr or pc:
        w = F.pad(w, (0, pc, 0, pr))
    rn, ck = w.shape[0] // bn, w.shape[1] // bk
    return (w.view(rn, bn, ck, bk) * s_f32.view(rn, 1, ck, 1)).reshape(w.shape)[
        :rows, :cols
    ]


def _dequant_ref_3d(
    w_u8: torch.Tensor, s_f32: torch.Tensor, bn: int, bk: int
) -> torch.Tensor:
    c, rows, cols = w_u8.shape
    w = w_u8.view(torch.float8_e4m3fn).to(torch.float32)
    pr = (bn - rows % bn) % bn
    pc = (bk - cols % bk) % bk
    if pr or pc:
        w = F.pad(w, (0, pc, 0, pr))
    rn, ck = w.shape[1] // bn, w.shape[2] // bk
    return (w.view(c, rn, bn, ck, bk) * s_f32.view(c, rn, 1, ck, 1)).reshape(
        c, w.shape[1], w.shape[2]
    )[:, :rows, :cols]


@unittest.skipUnless(is_npu(), "Ascend NPU required")
class TestArch22BlockFp8(CustomTestCase):
    """Testcase: Verify Ascend arch22 block-FP8 E4M3 LUT dequant and deterministic MoE.

    [Test Category] Basic Function
    [Test Target] Ascend arch22 block-FP8 E4M3 LUT dequant and deterministic MoE
    """

    @classmethod
    def setUpClass(cls):
        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            raise unittest.SkipTest("NPU device not available")
        torch.npu.set_device(0)

    def test_e4m3_lut_all_256_values(self):
        raw_cpu = torch.arange(256, dtype=torch.uint8)
        ref = raw_cpu.view(torch.float8_e4m3fn).to(torch.float32)
        out = npu_fp8_e4m3_to_float32(raw_cpu.to("npu").view(torch.float8_e4m3fn)).cpu()
        nan_mask = torch.isnan(ref)
        self.assertTrue(torch.equal(torch.isnan(out), nan_mask))
        self.assertTrue(torch.equal(out[~nan_mask], ref[~nan_mask]))

    def test_dequant_2d_and_3d_with_padding(self):
        torch.manual_seed(0)
        # Non-multiple-of-128 shape (300 x 260)
        w2_u8 = torch.randint(0, 120, (300, 260), dtype=torch.uint8)
        s2 = torch.rand(3, 3, dtype=torch.float32) * 0.1
        ref2 = _dequant_ref_2d(w2_u8, s2, 128, 128).to(torch.bfloat16)
        out2 = npu_dequant_block_fp8_2d(
            w2_u8.to("npu").view(torch.float8_e4m3fn),
            s2.to("npu"),
            128,
            128,
            torch.bfloat16,
        ).cpu()
        self.assertTrue(torch.equal(out2, ref2))

        w3_u8 = torch.randint(0, 120, (4, 150, 200), dtype=torch.uint8)
        s3 = torch.rand(4, 2, 2, dtype=torch.float32) * 0.1
        ref3 = _dequant_ref_3d(w3_u8, s3, 128, 128).to(torch.bfloat16)
        out3 = npu_dequant_block_fp8_3d(
            w3_u8.to("npu").view(torch.float8_e4m3fn),
            s3.to("npu"),
            128,
            128,
            torch.bfloat16,
        ).cpu()
        self.assertTrue(torch.equal(out3, ref3))

    def test_moe_accuracy_and_5x_bit_exact_determinism(self):
        torch.manual_seed(7)
        num_tokens, hidden, inter, num_experts, top_k = 256, 1024, 256, 16, 8
        bn, bk = 128, 128
        rsf, clamp_lim = 2.5, 10.0

        w13_u8 = (
            (torch.randn(num_experts, 2 * inter, hidden) * 0.02)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        s13 = (
            torch.rand(
                num_experts, (2 * inter) // bn, hidden // bk, dtype=torch.float32
            )
            * 0.5
            + 0.5
        )
        w2_u8 = (
            (torch.randn(num_experts, hidden, inter) * 0.02)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        s2 = (
            torch.rand(num_experts, hidden // bn, inter // bk, dtype=torch.float32)
            * 0.5
            + 0.5
        )

        x_cpu = torch.randn(num_tokens, hidden, dtype=torch.bfloat16) * 0.5
        topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
        # Inject invalid expert IDs (-1) to verify masking + zero-fill path
        topk_ids[0, 3] = -1
        topk_ids[17, 7] = -1
        topk_w = torch.softmax(
            torch.randn(num_tokens, top_k, dtype=torch.float32), dim=-1
        )

        # FP32 CPU reference
        w13_ref = _dequant_ref_3d(w13_u8, s13, bn, bk)
        w2_ref = _dequant_ref_3d(w2_u8, s2, bn, bk)
        out_ref = torch.zeros(num_tokens, hidden, dtype=torch.float32)
        x_f32 = x_cpu.float()
        for t in range(num_tokens):
            for k in range(top_k):
                e = int(topk_ids[t, k])
                if e < 0 or e >= num_experts:
                    continue
                g1 = x_f32[t] @ w13_ref[e].T
                gate, up = g1.chunk(2, dim=-1)
                act = F.silu(gate).clamp(max=clamp_lim) * up.clamp(
                    min=-clamp_lim, max=clamp_lim
                )
                g2 = act @ w2_ref[e].T
                out_ref[t] += g2 * topk_w[t, k]
        out_ref = (out_ref * rsf).to(torch.bfloat16)

        method = NPUArch22BlockFp8MoEMethod.__new__(NPUArch22BlockFp8MoEMethod)
        method._chunk_size = 64
        method.weight_block_size = [bn, bk]
        method.w2_weight_block_size = None
        method.moe_runner_config = SimpleNamespace(
            apply_router_weight_on_input=False,
            gemm1_clamp_limit=clamp_lim,
            swiglu_limit=None,
            routed_scaling_factor=rsf,
        )
        layer = SimpleNamespace(
            w13_weight=w13_u8.to("npu").view(torch.float8_e4m3fn),
            w13_weight_scale_inv=s13.to("npu"),
            w2_weight=w2_u8.to("npu").view(torch.float8_e4m3fn),
            w2_weight_scale_inv=s2.to("npu"),
        )
        dispatch = StandardDispatchOutput(
            hidden_states=x_cpu.to("npu"),
            hidden_states_scale=None,
            topk_output=(topk_w.to("npu"), topk_ids.to("npu"), None),
        )

        # Verify 5-run bit-exact determinism and numerical parity vs FP32 ref
        outs = [method.apply(layer, dispatch).hidden_states for _ in range(5)]
        for run_idx in range(1, 5):
            self.assertTrue(
                torch.equal(outs[0], outs[run_idx]),
                f"Run {run_idx} differed from run 0 (max={(outs[0].float() - outs[run_idx].float()).abs().max().item()})",
            )
        diff = (outs[0].cpu().float() - out_ref.float()).abs()
        self.assertLess(diff.mean().item(), 1e-4)
        self.assertLess(diff.max().item(), 1e-3)
        print(
            f"[PASS] MoE 5x bit-exact; vs FP32 ref mean={diff.mean().item():.6f} max={diff.max().item():.6f}"
        )


if __name__ == "__main__":
    unittest.main()
