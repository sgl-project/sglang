"""Qwen-Image VAE spatial-parallel attention computes SDPA/proj/residual only
for each rank\x27s local height rows while keeping global K/V."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    disable_spatial_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
    QwenImageAttentionBlock,
)


class TestQwenImageVaeAttentionRows(unittest.TestCase):
    def test_row_range_matches_full_frame_rows(self):
        torch.manual_seed(0)
        block = QwenImageAttentionBlock(16).eval()
        x = torch.randn(1, 16, 2, 7, 5)
        with torch.no_grad():
            full = block(x)
            for first, count in ((0, 2), (2, 3), (5, 2), (7, 0)):
                with self.subTest(rows=(first, count)):
                    part = block(x, rows=(first, count))
                    torch.testing.assert_close(
                        part,
                        full[..., first : first + count, :],
                        rtol=1e-5,
                        atol=1e-5,
                    )

    def test_row_range_preserves_sgl_gate_channels_last_3d(self):
        torch.manual_seed(1)
        block = QwenImageAttentionBlock(16).eval()
        block._sgl_gate = SimpleNamespace(enabled=True)
        x = torch.randn(1, 16, 2, 6, 5).to(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            full = block(x)
            part = block(x, rows=(2, 3))
            self.assertEqual(part.stride(1), 1)
            torch.testing.assert_close(part, full[..., 2:5, :], rtol=1e-5, atol=1e-5)

    def test_spatial_parallel_dispatches_local_rows_and_falls_back(self):
        torch.manual_seed(2)
        block = QwenImageAttentionBlock(16, spatial_parallel=True).eval()
        full_x = torch.randn(1, 16, 1, 7, 5)
        with torch.no_grad():
            with disable_spatial_parallel_decode():
                ref = block(full_x)

            # Uneven split across 4 ranks: heights [2, 2, 2, 1], plus tail-empty [1, 1, 0, 0]
            for heights in ([2, 2, 2, 1], [3, 4], [7, 0]):
                x_use = full_x if sum(heights) == 7 else full_x[..., : sum(heights), :]
                with disable_spatial_parallel_decode():
                    ref_use = block(x_use)
                ws = len(heights)
                parts = []
                offset = 0
                for rank, h in enumerate(heights):
                    shard = x_use[..., offset : offset + h, :].contiguous()
                    offset += h
                    q_lens = []
                    orig_sdpa = torch.nn.functional.scaled_dot_product_attention

                    def _spy_sdpa(q, k, v, *args, **kwargs):
                        q_lens.append((q.shape[-2], k.shape[-2]))
                        return orig_sdpa(q, k, v, *args, **kwargs)

                    with (
                        patch(
                            "sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage.get_decode_parallel_world_size",
                            return_value=ws,
                        ),
                        patch(
                            "sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage.get_decode_parallel_rank",
                            return_value=rank,
                        ),
                        patch(
                            "sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage.gather_variable_height",
                            return_value=(x_use, heights),
                        ),
                        patch(
                            "sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage.F.scaled_dot_product_attention",
                            side_effect=_spy_sdpa,
                        ),
                    ):
                        out = block(shard)
                    if h == 0:
                        self.assertEqual(q_lens, [])
                        self.assertEqual(out.shape[-2], 0)
                    else:
                        self.assertEqual(q_lens, [(h * 5, sum(heights) * 5)])
                        self.assertEqual(out.shape[-2], h)
                    parts.append(out)
                torch.testing.assert_close(
                    torch.cat(parts, dim=-2), ref_use, rtol=1e-5, atol=1e-5
                )

            # 1-GPU world_size=1 fallback does not gather
            with (
                patch(
                    "sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage.get_decode_parallel_world_size",
                    return_value=1,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage.gather_variable_height",
                    side_effect=AssertionError("should not gather on world_size=1"),
                ),
            ):
                out_1gpu = block(full_x)
                torch.testing.assert_close(out_1gpu, ref, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
