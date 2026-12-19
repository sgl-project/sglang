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

    def test_glm_interleaved_forward_native_and_position_cache(self):
        section, rotary_dim = [16, 24, 24], 128
        seq_len = 6
        t = torch.arange(seq_len, dtype=torch.long)
        positions = torch.stack([t, t * 2 + 1, t * 3 + 5])
        q = torch.randn(seq_len, 4 * rotary_dim)
        k = torch.randn(seq_len, 2 * rotary_dim)

        for interleaved in (False, True):
            with self.subTest(interleaved=interleaved):
                rope = build_mrope(
                    section, rotary_dim, interleaved=interleaved, glm=True
                )
                cos_sin = rope.cos_sin_cache[positions]
                cos_raw, sin_raw = cos_sin.chunk(2, dim=-1)
                want_cos = select_by_axis(cos_raw, rope.axis_map)
                want_sin = select_by_axis(sin_raw, rope.axis_map)
                want_q = apply_rotary_emb(
                    q.view(seq_len, -1, rotary_dim), want_cos, want_sin, True
                ).reshape_as(q)
                want_k = apply_rotary_emb(
                    k.view(seq_len, -1, rotary_dim), want_cos, want_sin, True
                ).reshape_as(k)

                got_q, got_k = rope.forward_native(positions, q.clone(), k.clone())
                torch.testing.assert_close(got_q, want_q, atol=0, rtol=0)
                torch.testing.assert_close(got_k, want_k, atol=0, rtol=0)

                rope.get_cos_sin_with_position(positions)
                torch.testing.assert_close(
                    rope.position_cos,
                    want_cos.repeat(1, 2).view(-1, 1, 1, rotary_dim),
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    rope.position_sin,
                    want_sin.repeat(1, 2).view(-1, 1, 1, rotary_dim),
                    atol=0,
                    rtol=0,
                )

    def test_glm_interleaved_cuda_matches_native(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        section, rotary_dim = [16, 24, 24], 128
        seq_len = 8
        t = torch.arange(seq_len, dtype=torch.long, device="cuda")
        positions = torch.stack([t, t * 2 + 1, t * 3 + 5])
        q = torch.randn(seq_len, 4 * rotary_dim, device="cuda")
        k = torch.randn(seq_len, 2 * rotary_dim, device="cuda")

        qwen_rope = build_mrope(
            section, rotary_dim, interleaved=True, glm=False
        ).to("cuda")
        qwen_q, _ = qwen_rope.forward_cuda(positions, q.clone(), k.clone())
        contig_rope = build_mrope(
            section, rotary_dim, interleaved=False, glm=False
        ).to("cuda")
        contig_q, _ = contig_rope.forward_cuda(positions, q.clone(), k.clone())

        for interleaved in (False, True):
            with self.subTest(interleaved=interleaved):
                rope = build_mrope(
                    section, rotary_dim, interleaved=interleaved, glm=True
                ).to("cuda")
                cuda_q, cuda_k = rope.forward_cuda(positions, q.clone(), k.clone())
                native_q, native_k = rope.forward_native(
                    positions, q.clone(), k.clone()
                )
                torch.testing.assert_close(cuda_q, native_q, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(cuda_k, native_k, atol=1e-5, rtol=1e-5)
                self.assertFalse(torch.allclose(cuda_q, qwen_q, atol=1e-2, rtol=1e-2))
                self.assertFalse(
                    torch.allclose(cuda_q, contig_q, atol=1e-2, rtol=1e-2)
                )


if __name__ == "__main__":
    unittest.main()
