"""Parity of the HY4-Flash Engram combine path with the nn.RMSNorm reference.

The reference uses plain ``nn.RMSNorm`` (``eps=None``), which resolves to the
FP32 accumulation epsilon.  Dims are the Hy4-flash ones: hc_mult=4,
hidden_size=3072, 16 hash heads x 96 columns.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.embeddings.hy4_flash_engram import hy4_flash_engram_combine
from sglang.srt.models import hunyuan_v4_flash
from sglang.srt.models.hunyuan_v4_flash import FlashEngram
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

H, HC, HEADS = 3072, 4, 16
EPS32 = torch.finfo(torch.float32).eps
EPSBF = torch.finfo(torch.bfloat16).eps
# Per-token mean-square of the row scales: embed_tokens, post-Layer-0, unit.
CASES = {"low_variance": (0.010, 0.055), "post_layer0": (0.25, 0.46)}
CASES["unit_variance"] = (1.0, 1.0)


def _inputs(dtype, case, tokens=6):
    gen = torch.Generator(device="cuda").manual_seed(0)
    scale = torch.linspace(*CASES[case], tokens, device="cuda")[:, None]
    kv = torch.randn(tokens, (HC + 1) * H, generator=gen, device="cuda") * scale
    hidden = (
        torch.randn(tokens, HC, H, generator=gen, device="cuda") * scale[:, :, None]
    )
    hashes = torch.randint(0, 64, (tokens, HEADS), generator=gen, device="cuda")
    hashes[0] = -1  # An all-masked row.
    return kv.to(dtype), hidden.to(dtype), hashes


class _Reference(nn.Module):
    """HYV4FlashEngramLayer's combine formula with plain nn.RMSNorm modules."""

    def __init__(self, dtype):
        super().__init__()
        self.norm_key = nn.ModuleList([nn.RMSNorm(H, dtype=dtype) for _ in range(HC)])
        self.norm_query = nn.ModuleList([nn.RMSNorm(H, dtype=dtype) for _ in range(HC)])
        self.unified_rmsnorm = nn.RMSNorm(H, elementwise_affine=False, dtype=dtype)
        torch.manual_seed(0)
        self.unified_pre_gamma = nn.Parameter(torch.randn(H, dtype=dtype) * 0.3)
        self.unified_per_hc_scales = nn.Parameter(torch.randn(HC, H, dtype=dtype) * 0.1)

    def forward(self, kv, hidden, hashes):
        keys = kv.view(-1, HC + 1, H)
        gates = []
        for c in range(HC):
            dot = (self.norm_key[c](keys[:, c]) * self.norm_query[c](hidden[:, c])).sum(
                -1
            ) * H**-0.5
            gates.append((dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid())
        gate = torch.stack(gates, dim=1)
        signal = self.unified_pre_gamma * self.unified_rmsnorm(keys[:, HC])
        branch = self.unified_per_hc_scales.unsqueeze(0) * signal.unsqueeze(1)
        result = gate.unsqueeze(-1) * signal.unsqueeze(1) + branch
        return hidden + result.masked_fill((hashes < 0).all(-1)[:, None, None], 0)


def _engram(reference):
    engram = FlashEngram.__new__(FlashEngram)
    nn.Module.__init__(engram)
    engram.hc_mult, engram.hidden_size = HC, H
    engram.norm_key = torch.stack([m.weight for m in reference.norm_key])
    engram.norm_query = torch.stack([m.weight for m in reference.norm_query])
    engram.unified_pre_gamma = reference.unified_pre_gamma
    engram.unified_per_hc_scales = reference.unified_per_hc_scales
    engram.params = (
        engram.norm_key,
        engram.norm_query,
        reference.unified_pre_gamma,
        reference.unified_per_hc_scales,
    )
    return engram


def _ulp_diff(actual, expected):
    def ordered(tensor):
        bits = tensor.view(torch.int16).to(torch.int32) & 0xFFFF
        return torch.where(bits & 0x8000 != 0, 0xFFFF - bits, bits + 0x8000)

    ulps = (ordered(actual) - ordered(expected)).abs()
    return torch.where(expected.abs() >= 1e-2, ulps, 0)


def _combine(engram, kv, hidden, hashes):
    return hy4_flash_engram_combine(kv, hidden, hashes, *engram.params)


@unittest.skipUnless(torch.cuda.is_available(), "HY4 Engram kernels need CUDA")
class TestHy4FlashEngram(CustomTestCase):
    def test_nn_rmsnorm_eps_is_fp32_not_bf16(self):
        x = (torch.randn(8, H, device="cuda") * 0.03).to(torch.bfloat16)
        default = nn.RMSNorm(H, dtype=torch.bfloat16, device="cuda")(x)
        self.assertEqual(default.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(default, F.rms_norm(x, (H,), eps=EPS32)))
        self.assertFalse(torch.equal(default, F.rms_norm(x, (H,), eps=EPSBF)))

    def test_eager_and_triton_match_reference(self):
        for dtype in (torch.bfloat16, torch.float32):
            reference = _Reference(dtype).cuda()
            engram = _engram(reference)
            for case in CASES:
                kv, hidden, hashes = _inputs(dtype, case)
                expected = reference(kv, hidden, hashes)
                eager = engram._combine_eager(kv, hidden, hashes)
                self.assertTrue(torch.equal(eager, expected))
                if dtype == torch.bfloat16:
                    actual = _combine(engram, kv, hidden, hashes)
                    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
                    # Correlated keys/queries avoid sign(s)*sqrt(|s|) flips at s≈0.
                    corr_kv = kv.clone()
                    corr_kv[:, : HC * H] = hidden.reshape(-1, HC * H)
                    corr_expected = reference(corr_kv, hidden, hashes)
                    corr_actual = _combine(engram, corr_kv, hidden, hashes)
                    torch.testing.assert_close(
                        corr_actual, corr_expected, atol=1e-2, rtol=1e-2
                    )
                    self.assertLessEqual(
                        _ulp_diff(corr_actual, corr_expected).max().item(), 1
                    )

    def test_zero_tokens_masked_rows_and_fallback(self):
        reference = _Reference(torch.bfloat16).cuda()
        engram = _engram(reference)
        empty = torch.empty(0, HC, H, dtype=torch.bfloat16, device="cuda")
        no_hashes = torch.empty(0, HEADS, dtype=torch.int64, device="cuda")
        self.assertEqual(_combine(engram, empty, empty, no_hashes).shape, empty.shape)
        self.assertEqual(
            FlashEngram.forward(engram, empty, no_hashes).shape, empty.shape
        )

        kv, hidden, hashes = _inputs(torch.bfloat16, "unit_variance")
        hidden[2].zero_()  # The key/query dot product is exactly zero.
        expected = reference(kv, hidden, hashes)
        actual = _combine(engram, kv, hidden, hashes)
        self.assertTrue(torch.equal(actual[:1], hidden[:1]))
        self.assertTrue(
            torch.equal(engram._combine_eager(kv, hidden, hashes), expected)
        )
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        signal = reference.unified_pre_gamma * reference.unified_rmsnorm(
            kv.view(-1, HC + 1, H)[:, HC]
        )
        zero_gate = (
            0.5 * signal.unsqueeze(1)
            + reference.unified_per_hc_scales.unsqueeze(0) * signal.unsqueeze(1)
        ).to(torch.bfloat16)
        self.assertLessEqual(_ulp_diff(actual[2], zero_gate[2]).max().item(), 1)

        engram.multi_head_embedding = SimpleNamespace(weight=torch.empty(0))
        engram._lookup_eager = lambda hashes, dtype: torch.zeros(
            hashes.shape[0], 1, device=hashes.device, dtype=dtype
        )
        engram._combine_eager = lambda kv, hidden, hashes: hidden
        with patch.object(hunyuan_v4_flash, "_maybe_all_reduce", lambda x: x):
            for device in ("cuda", "cpu"):
                hidden = torch.zeros(2, HC, H, device=device)
                engram._fused_kv = (
                    torch.zeros((HC + 1) * H, 1, device=device),
                    torch.zeros((HC + 1) * H, device=device),
                )
                hashes = torch.zeros(2, HEADS, dtype=torch.int64, device=device)
                self.assertIs(FlashEngram.forward(engram, hidden, hashes), hidden)

    def test_cuda_graph_capture_and_replay(self):
        reference = _Reference(torch.bfloat16).cuda()
        engram = _engram(reference)
        kv, hidden, hashes = _inputs(torch.bfloat16, "unit_variance", tokens=4)
        for _ in range(3):  # Warm up the Triton JIT before capture.
            _combine(engram, kv, hidden, hashes)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
            actual = _combine(engram, kv, hidden, hashes)
        kv.copy_(_inputs(torch.bfloat16, "post_layer0", tokens=4)[0])
        hidden.copy_(_inputs(torch.bfloat16, "post_layer0", tokens=4)[1])
        graph.replay()
        expected = reference(kv, hidden, hashes)
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        direct = _combine(engram, kv, hidden, hashes)
        self.assertTrue(torch.equal(actual, direct))


if __name__ == "__main__":
    unittest.main()
