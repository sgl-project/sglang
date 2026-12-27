import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    disable_spatial_parallel_decode,
)
from sglang.multimodal_gen.runtime.models.vaes import autoencoder_kl_qwenimage as vae


class TestQwenImageVaeAttentionRows(unittest.TestCase):
    def test_row_range_matches_full_frame_rows(self):
        torch.manual_seed(0)
        block = vae.QwenImageAttentionBlock(16).eval()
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
        block = vae.QwenImageAttentionBlock(16).eval()
        block._sgl_gate = SimpleNamespace(enabled=True)
        x = torch.randn(1, 16, 2, 6, 5).to(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            full = block(x)
            part = block(x, rows=(2, 3))
            self.assertEqual(part.stride(1), 1)
            torch.testing.assert_close(part, full[..., 2:5, :], rtol=1e-5, atol=1e-5)

    def test_spatial_parallel_dispatches_local_rows_and_falls_back(self):
        torch.manual_seed(2)
        block = vae.QwenImageAttentionBlock(16, spatial_parallel=True).eval()
        full_x = torch.randn(1, 16, 1, 7, 5)
        with torch.no_grad():
            with disable_spatial_parallel_decode():
                ref = block(full_x)

            for heights in ([2, 2, 2, 1], [3, 4], [7, 0]):
                parts = []
                for rank, shard in enumerate(full_x.split(heights, dim=-2)):
                    with (
                        self.subTest(heights=heights, rank=rank),
                        patch.object(
                            vae,
                            "get_decode_parallel_world_size",
                            return_value=len(heights),
                        ),
                        patch.object(
                            vae, "get_decode_parallel_rank", return_value=rank
                        ),
                        patch.object(
                            vae,
                            "gather_variable_height",
                            return_value=(full_x, heights),
                        ),
                        patch.object(
                            vae.F,
                            "scaled_dot_product_attention",
                            wraps=vae.F.scaled_dot_product_attention,
                        ) as sdpa,
                    ):
                        out = block(shard.contiguous())
                        self.assertEqual(out.shape[-2], heights[rank])
                        if heights[rank] == 0:
                            sdpa.assert_not_called()
                        else:
                            sdpa.assert_called_once()
                            query, key = sdpa.call_args.args[:2]
                            self.assertEqual(
                                query.shape[-2], heights[rank] * full_x.size(-1)
                            )
                            self.assertEqual(
                                key.shape[-2], full_x.size(-2) * full_x.size(-1)
                            )
                        parts.append(out)
                torch.testing.assert_close(
                    torch.cat(parts, dim=-2), ref, rtol=1e-5, atol=1e-5
                )

            with (
                patch.object(vae, "get_decode_parallel_world_size", return_value=1),
                patch.object(vae, "gather_variable_height") as gather,
            ):
                torch.testing.assert_close(block(full_x), ref, rtol=0, atol=0)
                gather.assert_not_called()


if __name__ == "__main__":
    unittest.main()
