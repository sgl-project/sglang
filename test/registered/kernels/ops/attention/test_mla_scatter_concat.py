"""MLA scatter and query concatenation parity."""

import unittest

import torch

from sglang.kernels.ops.attention.concat_mla import concat_mla_absorb_q
from sglang.kernels.ops.attention.set_mla_kv_concat_q import (
    can_use_set_mla_kv_concat_q,
    can_use_set_mla_kv_concat_q_fp8,
    set_mla_kv_concat_q,
    set_mla_kv_concat_q_fp8,
)
from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
from sglang.kernels.ops.kvcache.set_mla_kv_buffer import set_mla_kv_buffer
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


def _make_mla_skip_inputs(nan_rows, batch_size, num_heads=8, seed=0):
    """Finite q rows, NaN k rows where the KV write must be skipped."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return (
            torch.randn(*shape, generator=generator, device="cuda", dtype=torch.float32)
            .mul(0.1)
            .to(torch.bfloat16)
        )

    k_nope = randn(batch_size, NOPE_DIM)
    k_rope = randn(batch_size, ROPE_DIM)
    for row in nan_rows:
        k_nope[row].fill_(float("nan"))
        k_rope[row].fill_(float("nan"))
    return (
        k_nope,
        k_rope,
        randn(batch_size, num_heads, NOPE_DIM),
        randn(batch_size, num_heads, ROPE_DIM),
    )


def _make_mla_pool(seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pool = torch.randn(
        MLA_PAGES, MLA_DIM, generator=generator, device="cuda", dtype=torch.float32
    ).to(torch.bfloat16)
    pool[0] = 0.5  # finite sentinel that must survive a skipped write
    return pool


def _make_fp8_pool():
    return torch.full(
        (MLA_PAGES, MLA_DIM), 1.5, device="cuda", dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)


def _fp8_rows(k_nope, k_rope):
    return torch.cat([k_nope, k_rope], dim=-1).to(torch.float8_e4m3fn)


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

    def test_bf16_reserved_skip_index(self):
        if not can_use_set_mla_kv_concat_q(NOPE_DIM * 2, ROPE_DIM * 2):
            self.skipTest("fused MLA scatter+concat requires SM90+")
        k_nope, k_rope, q_nope, q_rope = _make_mla_skip_inputs(
            [0, 2], batch_size=4, seed=11
        )
        rows = torch.cat([k_nope, k_rope], dim=-1)
        query_ref = concat_mla_absorb_q(q_nope, q_rope)
        loc_values = [0, 7, 0, 9]
        for loc_dtype in (torch.int32, torch.int64):
            with self.subTest(loc_dtype=loc_dtype):
                loc = torch.tensor(loc_values, dtype=loc_dtype, device="cuda")
                pool = _make_mla_pool(seed=12)
                sentinel = pool[0].clone()
                query = set_mla_kv_concat_q(pool, loc, k_nope, k_rope, q_nope, q_rope)
                self.assertTrue(torch.equal(pool[0], sentinel))
                self.assertTrue(torch.equal(pool[7], rows[1]))
                self.assertTrue(torch.equal(pool[9], rows[3]))
                self.assertTrue(torch.equal(query, query_ref))

                pool = _make_mla_pool(seed=12)
                set_mla_kv_concat_q(
                    pool,
                    loc,
                    k_nope,
                    k_rope,
                    q_nope,
                    q_rope,
                    reserved_skip_index=-1,
                )
                self.assertTrue(
                    torch.equal(pool[0].view(torch.int16), rows[0].view(torch.int16))
                )
                self.assertTrue(torch.equal(pool[7], rows[1]))
                self.assertTrue(torch.equal(pool[9], rows[3]))

    def test_fp8_reserved_skip_index(self):
        if not can_use_set_mla_kv_concat_q_fp8():
            self.skipTest("fused FP8 MLA scatter+concat requires SM90+")
        k_nope, k_rope, q_nope, q_rope = _make_mla_skip_inputs(
            [0, 2], batch_size=4, seed=21
        )
        rows = _fp8_rows(k_nope, k_rope)
        query_ref = concat_mla_absorb_q_general(q_nope, q_rope).to(torch.float8_e4m3fn)
        loc_values = [0, 7, 0, 9]
        for loc_dtype in (torch.int32, torch.int64):
            with self.subTest(loc_dtype=loc_dtype):
                loc = torch.tensor(loc_values, dtype=loc_dtype, device="cuda")
                pool = _make_fp8_pool()
                sentinel = pool[0].clone()
                query = set_mla_kv_concat_q_fp8(
                    pool, loc, k_nope, k_rope, q_nope, q_rope
                )
                self.assertTrue(
                    torch.equal(pool[0].view(torch.uint8), sentinel.view(torch.uint8))
                )
                for slot, row in ((7, 1), (9, 3)):
                    self.assertTrue(
                        torch.equal(
                            pool[slot].view(torch.uint8),
                            rows[row].view(torch.uint8),
                        )
                    )
                self.assertTrue(
                    torch.equal(query.view(torch.uint8), query_ref.view(torch.uint8))
                )

                pool = _make_fp8_pool()
                set_mla_kv_concat_q_fp8(
                    pool,
                    loc,
                    k_nope,
                    k_rope,
                    q_nope,
                    q_rope,
                    reserved_skip_index=-1,
                )
                self.assertFalse(
                    torch.equal(pool[0].view(torch.uint8), sentinel.view(torch.uint8))
                )
                self.assertTrue(torch.isnan(pool[0].to(torch.float32)).all())

    def test_fp8_dcp_reserved_skip_index(self):
        if not can_use_set_mla_kv_concat_q_fp8():
            self.skipTest("fused FP8 MLA scatter+concat requires SM90+")
        k_nope, k_rope, q_nope, q_rope = _make_mla_skip_inputs(
            [0, 4], batch_size=6, seed=31
        )
        rows = _fp8_rows(k_nope, k_rope)
        query_ref = concat_mla_absorb_q_general(q_nope, q_rope).to(torch.float8_e4m3fn)
        loc_values = [0, 1, 2, 3, 0, 5]
        # Physical rows each rank owns after ``loc // dcp_world_size``: virtual
        # 0 is skipped, so rank 0 writes vloc 2 -> row 1; rank 1 writes vloc
        # 1/3/5 -> rows 0/1/2 (vloc 1 compacting onto row 0 must NOT skip).
        rank_writes = ((0, {1: 2}), (1, {0: 1, 1: 3, 2: 5}))
        for loc_dtype in (torch.int32, torch.int64):
            loc = torch.tensor(loc_values, dtype=loc_dtype, device="cuda")
            for dcp_rank, writes in rank_writes:
                with self.subTest(loc_dtype=loc_dtype, dcp_rank=dcp_rank):
                    pool = _make_fp8_pool()
                    query = set_mla_kv_concat_q_fp8(
                        pool,
                        loc,
                        k_nope,
                        k_rope,
                        q_nope,
                        q_rope,
                        dcp_world_size=2,
                        dcp_rank=dcp_rank,
                    )
                    expected = _make_fp8_pool()
                    for dst, src in writes.items():
                        expected[dst] = rows[src]
                    self.assertTrue(
                        torch.equal(pool.view(torch.uint8), expected.view(torch.uint8))
                    )
                    self.assertTrue(
                        torch.equal(
                            query.view(torch.uint8), query_ref.view(torch.uint8)
                        )
                    )

            with self.subTest(loc_dtype=loc_dtype, reserved_skip_index=-1):
                pool = _make_fp8_pool()
                sentinel = pool[0].clone()
                set_mla_kv_concat_q_fp8(
                    pool,
                    loc,
                    k_nope,
                    k_rope,
                    q_nope,
                    q_rope,
                    dcp_world_size=2,
                    dcp_rank=0,
                    reserved_skip_index=-1,
                )
                self.assertFalse(
                    torch.equal(pool[0].view(torch.uint8), sentinel.view(torch.uint8))
                )
                self.assertTrue(torch.isnan(pool[0].to(torch.float32)).all())
                self.assertTrue(
                    torch.equal(pool[1].view(torch.uint8), rows[2].view(torch.uint8))
                )


if __name__ == "__main__":
    unittest.main()
