"""MLA scatter and query concatenation parity."""

import unittest

import torch

from sglang.kernels.ops.attention.concat_mla import concat_mla_absorb_q
from sglang.kernels.ops.attention.mla_fp8_cast import mla_cast_fp8
from sglang.kernels.ops.attention.set_mla_kv_concat_q import (
    can_use_set_mla_kv_concat_q,
    can_use_set_mla_kv_concat_q_fp8,
    set_mla_kv_concat_q,
    set_mla_kv_concat_q_fp8,
)
from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
from sglang.kernels.ops.kvcache.mla_buffer import (
    capture_mla_row_writes,
    set_mla_kv_buffer_triton,
)
from sglang.kernels.ops.kvcache.set_mla_kv_buffer import set_mla_kv_buffer
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


NOPE_DIM = 512

ROPE_DIM = 64

MLA_DIM = NOPE_DIM + ROPE_DIM

MLA_PAGES = 256


def _make_mla_inputs(batch_size, num_heads, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return (
            torch.randn(*shape, generator=generator, device="cuda", dtype=torch.float32)
            .mul(0.1)
            .to(torch.bfloat16)
        )

    pool = randn(MLA_PAGES, MLA_DIM)
    latent = randn(batch_size, MLA_DIM)
    query = randn(batch_size, num_heads, MLA_DIM)
    loc = (
        torch.randperm(MLA_PAGES - 1, generator=generator, device="cuda")[:batch_size]
        + 1
    ).to(torch.int64)
    return (
        pool,
        loc,
        latent[:, :NOPE_DIM],
        latent[:, NOPE_DIM:],
        query[..., :NOPE_DIM],
        query[..., NOPE_DIM:],
    )


class TestMLAScatterConcat(CustomTestCase):
    def test_mla_scatter_concat_bf16_and_fp8(self):
        batch_size, num_heads = 64, 8
        pool, loc, k_nope, k_rope, q_nope, q_rope = _make_mla_inputs(
            batch_size, num_heads, seed=0
        )

        if not can_use_set_mla_kv_concat_q(NOPE_DIM * 2, ROPE_DIM * 2):
            self.skipTest("fused MLA scatter+concat requires SM90+")
        pool_ref = pool.clone()
        query = set_mla_kv_concat_q(pool, loc, k_nope, k_rope, q_nope, q_rope)
        set_mla_kv_buffer(pool_ref, loc, k_nope, k_rope)
        query_ref = concat_mla_absorb_q(q_nope, q_rope)
        self.assertTrue(torch.equal(pool, pool_ref))
        self.assertTrue(torch.equal(query, query_ref))

        if not can_use_set_mla_kv_concat_q_fp8():
            self.skipTest("fused FP8 MLA scatter+concat requires SM90+")
        fp8_pool = torch.zeros(
            MLA_PAGES, MLA_DIM, device="cuda", dtype=torch.float8_e4m3fn
        )
        fp8_ref = fp8_pool.clone()
        fp8_query = set_mla_kv_concat_q_fp8(
            fp8_pool, loc, k_nope, k_rope, q_nope, q_rope
        )
        row = torch.cat([k_nope, k_rope], dim=-1).to(torch.float8_e4m3fn)
        fp8_ref[loc] = row
        fp8_query_ref = concat_mla_absorb_q_general(q_nope, q_rope).to(
            torch.float8_e4m3fn
        )
        self.assertTrue(
            torch.equal(fp8_pool.view(torch.uint8), fp8_ref.view(torch.uint8))
        )
        self.assertTrue(
            torch.equal(
                fp8_query.view(torch.uint8),
                fp8_query_ref.view(torch.uint8),
            )
        )

    def test_fp8_mrope_matches_mrope_then_cast_then_scatter(self):
        if not can_use_set_mla_kv_concat_q_fp8():
            self.skipTest("fused FP8 MLA scatter+concat requires SM90+")
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        num_heads = 64
        # Each option is taken once across the two cases.
        for rows, glm, store, loc_dtype, trigger_first in (
            (7, True, torch.uint8, torch.int64, False),
            (32, False, torch.float8_e4m3fn, torch.int32, True),
        ):
            with self.subTest(rows=rows, glm=glm):
                rope = MRotaryEmbedding(
                    head_size=ROPE_DIM,
                    rotary_dim=ROPE_DIM,
                    max_position_embeddings=MLA_PAGES,
                    base=1000000,
                    is_neox_style=False,
                    dtype=torch.bfloat16,
                    mrope_section=[8, 12, 12] if glm else [16, 8, 8],
                    mrope_interleaved=glm,
                    mrope_interleaved_glm=glm,
                ).cuda()
                _, loc, k_nope, k_rope, q_nope, q_rope = _make_mla_inputs(
                    rows, num_heads, seed=rows
                )
                loc[rows // 2] = 0  # a CUDA-graph padding row: not written
                positions = torch.randint(0, MLA_PAGES, (3, rows), device="cuda")
                fill = torch.randint(
                    0, 120, (MLA_PAGES, MLA_DIM), device="cuda", dtype=torch.uint8
                )

                q_rot = torch.empty_like(q_rope)
                k_rot = rope.forward_into(
                    positions, q_rope, k_rope.unsqueeze(1), query_out=q_rot
                )
                q_ref, k_nope8, k_rope8 = mla_cast_fp8(
                    q_nope, q_rot, k_nope, k_rot.squeeze(1)
                )
                kv_ref = fill.clone().view(store)
                set_mla_kv_buffer_triton(
                    kv_ref, loc, k_nope8.view(store), k_rope8.view(store)
                )

                kv = fill.clone().view(store)
                q = set_mla_kv_concat_q_fp8(
                    kv,
                    loc.to(loc_dtype),
                    k_nope,
                    k_rope,
                    q_nope,
                    q_rope,
                    mrope=(rope, positions),
                    skip_loc=0,
                    trigger_first=trigger_first,
                )
                self.assertTrue(
                    torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(
                    torch.equal(kv.view(torch.uint8), kv_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(kv.view(torch.uint8)[0], fill[0]))

    def test_capture_records_the_scatter_instead_of_launching(self):
        kv = torch.zeros(16, MLA_DIM, dtype=torch.uint8, device="cuda")
        loc = torch.tensor([3, 5], device="cuda")
        nope = torch.ones(2, NOPE_DIM, dtype=torch.uint8, device="cuda")
        rope = torch.ones(2, ROPE_DIM, dtype=torch.uint8, device="cuda")
        with capture_mla_row_writes() as writes:
            set_mla_kv_buffer_triton(kv, loc, nope, rope)
        self.assertEqual(len(writes), 1)
        self.assertIs(writes[0].kv_buffer, kv)
        self.assertEqual(writes[0].reserved_skip_index, 0)
        self.assertFalse(kv.any())
        set_mla_kv_buffer_triton(kv, loc, nope, rope)
        self.assertTrue(kv[3].all() and kv[5].all())


if __name__ == "__main__":
    unittest.main()
