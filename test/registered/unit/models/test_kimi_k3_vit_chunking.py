"""Unit tests for Kimi-K3 MoonViT3d grid-aligned token-block chunking."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.models.kimi_k3_vl import (
    KimiK3MultiModalProjector,
    KimiK3VisionTower,
    get_kimi_vit_token_block,
    partition_grid_thw_chunks,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _make_tiny_vision_config() -> SimpleNamespace:
    return SimpleNamespace(
        patch_size=2,
        init_pos_emb_height=4,
        init_pos_emb_width=4,
        init_pos_emb_time=4,
        pos_emb_type="divided_fixed",
        pos_emb_interpolation_mode="bilinear",
        patch_embed_proj_bias=True,
        merge_kernel_size=(2, 2),
        merge_type="sd2_tpool",
        vt_hidden_size=16,
        mm_hidden_size=16,
        text_hidden_size=32,
        vt_num_attention_heads=2,
        vt_num_hidden_layers=2,
        num_hidden_layers=2,
        vt_intermediate_size=32,
        qkv_hidden_size=16,
        norm_type="rmsnorm",
        activation_func="gelu_pytorch_tanh",
        attn_bias=False,
        linear_bias=False,
        projector_ln_eps=1e-5,
    )


class TestKimiK3ViTChunking(CustomTestCase):
    def test_partition_grid_thw_chunks_respects_boundaries(self):
        # Patch counts: [16, 48, 24, 64, 12] -> total 164
        shapes = ((1, 4, 4), (2, 4, 6), (1, 6, 4), (4, 4, 4), (1, 2, 6))

        # Disabled (<= 0) -> single chunk
        self.assertEqual(partition_grid_thw_chunks(shapes, 0), [(0, 5, 0, 164)])
        self.assertEqual(partition_grid_thw_chunks(shapes, -1), [(0, 5, 0, 164)])
        self.assertEqual(partition_grid_thw_chunks((), 32), [])

        # Block size 64:
        #   chunk 0: grids [0, 2) -> 16 + 48 = 64
        #   chunk 1: grids [2, 3) -> 24 (adding 64 would be 88 > 64)
        #   chunk 2: grids [3, 4) -> 64 (adding 12 would be 76 > 64)
        #   chunk 3: grids [4, 5) -> 12
        chunks = partition_grid_thw_chunks(shapes, 64)
        self.assertEqual(
            chunks,
            [
                (0, 2, 0, 64),
                (2, 3, 64, 88),
                (3, 4, 88, 152),
                (4, 5, 152, 164),
            ],
        )

        # Oversized single grid (64 > 32) stays intact in its own 1-grid chunk.
        chunks_small = partition_grid_thw_chunks(shapes, 32)
        self.assertEqual(
            chunks_small,
            [
                (0, 1, 0, 16),
                (1, 2, 16, 64),
                (2, 3, 64, 88),
                (3, 4, 88, 152),
                (4, 5, 152, 164),
            ],
        )

    def test_env_default_and_override(self):
        old = os.environ.pop("SGLANG_KIMI_VIT_TOKEN_BLOCK", None)
        try:
            self.assertEqual(get_kimi_vit_token_block(), 32768)
            self.assertEqual(envs.SGLANG_KIMI_VIT_TOKEN_BLOCK.get(), 32768)
            os.environ["SGLANG_KIMI_VIT_TOKEN_BLOCK"] = "16384"
            self.assertEqual(get_kimi_vit_token_block(), 16384)
            os.environ["SGLANG_KIMI_VIT_TOKEN_BLOCK"] = "0"
            self.assertEqual(get_kimi_vit_token_block(), 0)
        finally:
            if old is None:
                os.environ.pop("SGLANG_KIMI_VIT_TOKEN_BLOCK", None)
            else:
                os.environ["SGLANG_KIMI_VIT_TOKEN_BLOCK"] = old

    def test_vision_tower_and_projector_exact_parity_when_chunked(self):
        torch.manual_seed(42)
        cfg = _make_tiny_vision_config()
        tower = KimiK3VisionTower(cfg).eval()
        projector = KimiK3MultiModalProjector(cfg).eval()

        # Mixed 2D images (t=1) and 3D video chunks (t=2, t=4)
        shapes = [(1, 4, 4), (2, 4, 6), (1, 6, 4), (4, 4, 4), (1, 2, 6)]
        grid_thws = torch.tensor(shapes, dtype=torch.int64)
        total_patches = sum(t * h * w for t, h, w in shapes)
        pixel_values = torch.randn(total_patches, 3, 2, 2, dtype=torch.float32)

        with envs.SGLANG_KIMI_VIT_TOKEN_BLOCK.override(0):
            with torch.no_grad():
                ref_tower_out = tower(pixel_values, grid_thws, grid_thw_list=shapes)
                ref_proj_out = projector(ref_tower_out)

        # Test both multi-grid chunking (block=64) and oversized-grid + MLP/projector
        # token-block chunking (block=16, smaller than individual grids).
        for block_size, expected_chunks in ((64, 4), (16, 5)):
            with envs.SGLANG_KIMI_VIT_TOKEN_BLOCK.override(block_size):
                seen_chunks = []
                orig_single = tower._forward_single_chunk

                def _spy(pv, gt, **kwargs):
                    seen_chunks.append(
                        (
                            pv.shape[0],
                            tuple(tuple(g) for g in kwargs["grid_thw_list"]),
                            kwargs.get("clone_graph_outputs", False),
                        )
                    )
                    return orig_single(pv, gt, **kwargs)

                tower._forward_single_chunk = _spy
                try:
                    with torch.no_grad():
                        chunked_tower_out = tower(
                            pixel_values, grid_thws, grid_thw_list=shapes
                        )
                        chunked_proj_out = projector(chunked_tower_out)
                finally:
                    tower._forward_single_chunk = orig_single

                self.assertEqual(len(seen_chunks), expected_chunks)
                # Every multi-chunk call must protect against graph buffer aliasing.
                self.assertTrue(all(clone_flag for _, _, clone_flag in seen_chunks))
                # Verify grid boundaries were never split.
                flat_grids = [g for _, gs, _ in seen_chunks for g in gs]
                self.assertEqual(flat_grids, [tuple(s) for s in shapes])

                self.assertEqual(len(chunked_tower_out), len(ref_tower_out))
                for got, ref in zip(chunked_tower_out, ref_tower_out):
                    self.assertEqual(got.shape, ref.shape)
                    max_diff = (got - ref).abs().max().item()
                    self.assertLess(
                        max_diff,
                        1e-5,
                        f"tower parity diff {max_diff} too large for block={block_size}",
                    )
                proj_diff = (chunked_proj_out - ref_proj_out).abs().max().item()
                self.assertLess(
                    proj_diff,
                    1e-5,
                    f"projector parity diff {proj_diff} too large for block={block_size}",
                )


if __name__ == "__main__":
    unittest.main()
