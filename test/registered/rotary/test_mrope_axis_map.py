import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.rotary_embedding.mrope import (
    Ernie4_5_VLRotaryEmbedding,
    MRotaryEmbedding,
    apply_interleaved_rope,
)
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def build_mrope(
    mrope_section: list[int],
    rotary_dim: int,
    interleaved: bool = False,
    glm: bool = False,
) -> MRotaryEmbedding:
    return MRotaryEmbedding(
        head_size=rotary_dim,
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
        self.addCleanup(reset_context)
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

    def test_glm_native_and_position_cache(self):
        """GLM reassigns exhausted axes only when interleaving is enabled."""
        positions = torch.tensor([[0, 1], [2, 3], [4, 5]])
        q, k = torch.randn(2, 16), torch.randn(2, 8)
        for interleaved, axes in ((True, [0, 1, 2, 1]), (False, [0, 1, 1, 2])):
            with self.subTest(interleaved=interleaved):
                rope = build_mrope([1, 2, 1], 8, interleaved=interleaved, glm=True)
                cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)
                axis_map = torch.tensor(axes)
                cos = select_by_axis(cos, axis_map)
                sin = select_by_axis(sin, axis_map)

                got_q, got_k = rope.forward_native(positions, q, k)
                for x, got in ((q, got_q), (k, got_k)):
                    want = apply_rotary_emb(x.view(2, -1, 8), cos, sin, True)
                    torch.testing.assert_close(got, want.reshape_as(x), atol=0, rtol=0)

                rope.get_cos_sin_with_position(positions)
                for x, got in ((cos, rope.position_cos), (sin, rope.position_sin)):
                    want = x.repeat(1, 2).view(2, 1, 1, 8)
                    torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_cos_sin_rows_selects_each_lane_by_axis(self):
        for s, d, ilv, glm in (
            ([8, 12, 12], 64, True, True),
            ([24, 20, 20], 128, False, False),
        ):
            r, p = build_mrope(s, d, ilv, glm), torch.randint(0, 64, (3, 9))
            c, sn = r.cos_sin_cache[p].chunk(2, dim=-1)
            w = torch.cat(
                (select_by_axis(c, r.axis_map), select_by_axis(sn, r.axis_map)), -1
            )
            torch.testing.assert_close(r.cos_sin_rows(p), w, atol=0, rtol=0)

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

    def test_mrope_extend_shift_and_wrapper_gates(self):
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.layers.rotary_embedding.mrope import is_mrope_rotary_emb
        from sglang.srt.models.hunyuan_v4_flash import _FlashMRotaryEmbedding

        plain = RotaryEmbedding(64, 64, 64, 10000, True, torch.bfloat16)
        mrope = build_mrope([8, 12, 12], 64)
        wrap = _FlashMRotaryEmbedding(plain, mrope)
        self.assertEqual(
            [is_mrope_rotary_emb(x) for x in (plain, mrope, wrap)], [False, True, True]
        )
        qe = torch.empty(0, 2, 64)
        self.assertEqual(
            mrope.forward_triton(torch.empty(0, dtype=torch.int64), qe, qe)[0].shape,
            qe.shape,
        )
        with self.assertRaises(ValueError):
            mrope.forward_triton(
                torch.zeros(2, 3, dtype=torch.int64),
                torch.randn(3, 2, 64),
                torch.randn(3, 1, 64),
            )


if __name__ == "__main__":
    unittest.main()
