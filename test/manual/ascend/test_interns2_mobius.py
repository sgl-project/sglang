import unittest

import torch
from torch import nn

from sglang.srt.hardware_backend.npu.moe.matmul import GroupedMatmul
from sglang.srt.hardware_backend.npu.moe.topk import fused_topk_npu
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.models.interns2_mobius import _get_mobius_routed_bank


class TestMobiusRouting(unittest.TestCase):
    def test_grouped_matmul(self):
        layer = nn.Module()
        rng = torch.Generator().manual_seed(1464)
        weights = torch.randn(2560, 32, 64, generator=rng).bfloat16()
        for ids in (
            [0, 1023, 1024, 1024, 2047, 2048, 2559],
            [1, 2559],
            [1024, 2047],
            [],
        ):
            x = torch.randn(len(ids), 32, generator=rng).bfloat16()
            expected = torch.bmm(x.float()[:, None], weights[ids].float()).squeeze(1)
            counts = torch.bincount(torch.tensor(ids, dtype=torch.long), minlength=2560)
            for mode, groups in enumerate((counts.cumsum(0), counts)):
                transposed = mode == 1
                layer.w_weight = (
                    weights if transposed else weights.transpose(1, 2).contiguous()
                ).npu()
                actual = GroupedMatmul().forward(
                    layer, "w", x.npu(), groups.npu(), torch.bfloat16, mode, transposed
                )
                torch.testing.assert_close(
                    actual.cpu().float(), expected, rtol=0.01, atol=0.01
                )

    def test_bank_reuse(self):
        banks = nn.ModuleList(nn.Identity() for _ in range(4))
        for layer_id, expected in enumerate(list(banks) * 10):
            self.assertIs(_get_mobius_routed_bank(banks, layer_id), expected)

    def test_bf16_routing(self):
        generator = torch.Generator().manual_seed(1464)
        for tokens in (1, 17, 128):
            with self.subTest(tokens=tokens):
                logits = torch.randn(tokens, 2560, generator=generator).bfloat16()
                # Separate the winners to avoid ambiguous BF16 ties at the cutoff.
                winners = torch.rand(tokens, 2560, generator=generator).topk(8).indices
                logits.clamp_(max=3)
                scores = torch.arange(4, 8, 0.5).bfloat16().expand(tokens, -1)
                logits.scatter_(1, winners, scores)
                values, ids = logits.float().topk(8)
                hidden = torch.zeros(tokens, 2048, device="npu", dtype=torch.bfloat16)
                result = fused_topk_npu(hidden, logits.npu(), TopKConfig(top_k=8))
                torch.testing.assert_close(result.topk_ids.cpu().long(), ids)
                torch.testing.assert_close(
                    result.topk_weights.cpu(), values.softmax(-1), rtol=0.02, atol=1e-4
                )


if __name__ == "__main__":
    unittest.main()
