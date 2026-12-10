import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.rotary_embedding.mrope import (
    Ernie4_5_VLRotaryEmbedding,
    MRotaryEmbedding,
    apply_interleaved_rope,
)
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def build_mrope(
    mrope_section: list[int],
    rotary_dim: int,
    interleaved: bool = False,
    glm: bool = False,
    head_size: int | None = None,
) -> MRotaryEmbedding:
    return MRotaryEmbedding(
        head_size=head_size if head_size is not None else rotary_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=64,
        base=10000,
        is_neox_style=True,
        dtype=torch.float32,
        mrope_section=mrope_section,
        mrope_interleaved=interleaved,
        mrope_interleaved_glm=glm,
    )


def select_by_axis(table: torch.Tensor, axis_map: torch.Tensor) -> torch.Tensor:
    """Take every lane from the axis the map names, the way the kernel does."""
    lanes = torch.arange(table.shape[2])
    return table[axis_map, :, lanes].T


class TestMRopeAxisMap(CustomTestCase):
    def setUp(self):
        cpu_patch = patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        cpu_patch.start()
        self.addCleanup(cpu_patch.stop)
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        torch.manual_seed(0)

    def test_interleaved_matches_apply_interleaved_rope(self):
        # Under [1, 1, 30] the reference places only 10 of the 30 lanes it was asked
        # for, so this pins that the map reproduces that loss.
        for section, rotary_dim in (
            ([24, 20, 20], 128),
            ([11, 11, 10], 64),
            ([1, 1, 30], 64),
        ):
            with self.subTest(section=section):
                rope = build_mrope(section, rotary_dim, interleaved=True)
                table = torch.randn(3, 7, rotary_dim // 2)
                torch.testing.assert_close(
                    select_by_axis(table, rope.axis_map),
                    apply_interleaved_rope(table, section),
                    atol=0,
                    rtol=0,
                )

    def test_contiguous_matches_section_split(self):
        section, rotary_dim = [24, 20, 20], 128
        rope = build_mrope(section, rotary_dim)
        table = torch.randn(3, 7, rotary_dim // 2)
        torch.testing.assert_close(
            select_by_axis(table, rope.axis_map),
            torch.cat(
                [m[i] for i, m in enumerate(table.split(section, dim=-1))], dim=-1
            ),
            atol=0,
            rtol=0,
        )

    def test_ernie_text_positions_match_native(self):
        """Ernie RoPE rotates 1-D (text-only) positions the way forward_native does on
        every platform; the CUDA dispatch must not raise."""
        head_size = 64
        ernie = Ernie4_5_VLRotaryEmbedding(
            head_size=head_size,
            rotary_dim=head_size,
            max_position_embeddings=64,
            base=10000,
            is_neox_style=True,
            dtype=torch.float32,
            mrope_section=[8, 8, 16],
        )
        # The rotation does not need the compiled wrapper.
        ernie._apply_rotary_emb_wrapped = apply_rotary_emb
        positions = torch.arange(5)
        query, key = torch.randn(5, 2 * head_size), torch.randn(5, head_size)
        want_query, want_key = ernie.forward_native(positions, query, key)

        got_query, got_key = ernie(positions, query.clone(), key.clone())

        torch.testing.assert_close(got_query, want_query, atol=0, rtol=0)
        torch.testing.assert_close(got_key, want_key, atol=0, rtol=0)
        self.assertFalse(torch.equal(got_query, query))


def kernel_lane_masks(rope: MRotaryEmbedding, pad_hd: int) -> torch.Tensor:
    """The (t, h, w) lane selection the Triton kernel performs, in torch."""
    lanes = torch.arange(pad_hd // 2)
    half_rd = rope.rotary_dim // 2
    valid_rd = lanes < half_rd
    section_t, section_h, section_w = rope.mrope_section
    if rope.mrope_interleaved:
        if rope.mrope_interleaved_glm:
            axes = rope.axis_map[lanes.clamp(max=half_rd - 1)]
            axes = torch.where(valid_rd, axes, -1)
            return [(axes == axis) & valid_rd for axis in range(3)]
        h_mask = ((lanes % 3) == 1) & (lanes <= 3 * section_h) & valid_rd
        w_mask = ((lanes % 3) == 2) & (lanes <= 3 * section_w) & valid_rd
        return [valid_rd & ~(h_mask | w_mask), h_mask, w_mask]
    return [
        lanes < section_t,
        (section_t <= lanes) & (lanes < section_t + section_h),
        (section_t + section_h <= lanes) & (lanes < half_rd),
    ]


def reference_from_axis_map(rope, positions, query, key):
    """Native rotation against the axis map the GLM Triton path implements."""
    cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)
    cos_out, sin_out = torch.empty_like(cos), torch.empty_like(sin)
    for axis in range(3):
        owned = rope.axis_map == axis
        cos_out[..., owned] = cos[:, axis, :][..., owned]
        sin_out[..., owned] = sin[:, axis, :][..., owned]

    def rotate(x):
        shape = x.shape
        x = x.view(shape[0], -1, rope.head_size)
        rotated = apply_rotary_emb(
            x[..., : rope.rotary_dim], cos_out, sin_out, rope.is_neox_style
        )
        return torch.cat((rotated, x[..., rope.rotary_dim :]), dim=-1).reshape(shape)

    return rotate(query), rotate(key)


class TestMRopePartialRotary(CustomTestCase):
    """Partial rotary (rotary_dim < head_size) pads the lane block past the real
    row and past ``axis_map``; every lane the kernel touches must stay inside."""

    CONFIGS = (
        # GLM-4.5V: 0.5 partial rotary factor, interleaved axis map.
        dict(section=[8, 12, 12], rotary_dim=64, interleaved=True, glm=True),
        # Qwen3-VL: interleaved M-RoPE on a partial rotary dim.
        dict(section=[8, 12, 12], rotary_dim=64, interleaved=True),
        dict(section=[8, 12, 12], rotary_dim=64),
    )

    def test_axis_map_covers_exactly_the_rotary_lanes(self):
        for config in self.CONFIGS:
            with self.subTest(**config):
                rope = build_mrope(head_size=128, **config)
                self.assertEqual(rope.axis_map.numel(), rope.rotary_dim // 2)
                self.assertEqual(rope.axis_map.max().item() <= 2, True)

    def test_padded_lanes_are_never_selected(self):
        for config in self.CONFIGS:
            with self.subTest(**config):
                rope = build_mrope(head_size=128, **config)
                masks = kernel_lane_masks(rope, pad_hd=128)
                selected = torch.stack(masks).any(dim=0)
                self.assertFalse(selected[rope.rotary_dim // 2 :].any())
                # Every real lane is owned by exactly one axis.
                self.assertTrue(selected[: rope.rotary_dim // 2].all())
                self.assertTrue(
                    torch.stack(masks).sum(dim=0)[: rope.rotary_dim // 2].eq(1).all()
                )

    def test_empty_batch_short_circuits(self):
        rope = build_mrope([8, 12, 12], 64, interleaved=True, glm=True, head_size=128)
        query = torch.empty(0, 40 * 128)
        key = torch.empty(0, 4 * 128)
        positions = torch.zeros(3, 0, dtype=torch.long)
        got_query, got_key = rope.forward_cuda(positions, query, key)
        self.assertIs(got_query, query)
        self.assertIs(got_key, key)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_partial_rotary_triton_matches_native(self):
        torch.manual_seed(0)
        max_pos = 64
        for config in self.CONFIGS:
            for is_neox_style in (True, False):
                with self.subTest(is_neox_style=is_neox_style, **config):
                    rope = build_mrope(head_size=128, **config).cuda()
                    rope.is_neox_style = is_neox_style
                    # Last position: the old mask read past the cache tail here.
                    positions = torch.full((3, 7), max_pos - 1, device="cuda").long()
                    query = torch.randn(7, 40 * 128, device="cuda")
                    key = torch.randn(7, 4 * 128, device="cuda")
                    reference = (
                        reference_from_axis_map
                        if config.get("glm")
                        else MRotaryEmbedding.forward_native
                    )
                    want_q, want_k = reference(
                        rope, positions, query.clone(), key.clone()
                    )
                    got_q, got_k = rope.forward_triton(
                        positions, query.clone(), key.clone()
                    )
                    torch.testing.assert_close(got_q, want_q, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(got_k, want_k, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
