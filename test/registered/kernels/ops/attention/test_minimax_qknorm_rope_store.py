"""Single-GPU check of the combined QK norm + RoPE + NVFP4 KV store kernel
(``SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE``, SM100 only).

The reference is the stock pair on the same projection rows: the grouped head
norms + RoPE with FP8 Q (``minimax_qknorm_rope_grouped_fp8``) and the NVFP4
store (``nvfp4_store_kv_index``) into a pool laid out as SGLang's MiniMax-M3.1
page rows. The combined kernel must leave the projection rows, the FP8 Q /
index-Q and every byte of both caches identical, for the TP4 (16 query heads)
and TP8 (8 query heads) rank geometries with one KV head, and for a rank that
holds the whole attention (attention DP: 64 query, 4 KV and 4 index-Q heads).
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

D, PAGE, ROT = 128, 128, 64
MAX_POS, PAGES = 4096, 8
EPS = 1e-6


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


class _Pool:
    """One layer's page rows: main [K codes | K scales | V codes | V scales],
    index [codes | scales]; the views are strided inside the wider rows."""

    def __init__(self, dev, nkv):
        b, s = nkv * PAGE * D // 2, nkv * PAGE * 8
        # A fill the kernels never write: untouched bytes must stay untouched.
        self.main = torch.full(
            (PAGES, 2 * (b + s)), 0xA5, dtype=torch.uint8, device=dev
        )
        self.index = torch.full(
            (PAGES, PAGE * (D // 2 + 8)), 0xA5, dtype=torch.uint8, device=dev
        )
        m, i = self.main, self.index
        self.k = m[:, :b].view(PAGES, nkv, PAGE, D // 2)
        self.ks = m[:, b : b + s].view(PAGES, nkv, PAGE, 8)
        self.v = m[:, b + s : 2 * b + s].view(PAGES, nkv, PAGE, D // 2)
        self.vs = m[:, 2 * b + s :].view(PAGES, nkv, PAGE, 8)
        ib = PAGE * D // 2
        self.ik = i[:, :ib].view(PAGES, PAGE, D // 2)
        self.iks = i[:, ib:].view(PAGES, PAGE, 8)

    def buffers(self):
        return self.k, self.ks, self.v, self.vs, self.ik, self.iks


class _Case:
    NQ, NKV, NIQ = 16, 1, 1

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        dev = "cuda"
        cls.heads = cls.NQ + 2 * cls.NKV + cls.NIQ + 1
        cls.weights = [(torch.randn(D, device=dev) * 0.1).bfloat16() for _ in range(4)]
        inv = 1.0 / (10000 ** (torch.arange(0, ROT, 2, device=dev).float() / ROT))
        ang = torch.arange(MAX_POS, device=dev).float()[:, None] * inv[None, :]
        cls.cos_sin = torch.cat((ang.cos(), ang.sin()), dim=-1)  # fp32 [pos, ROT]
        cls.one = torch.ones(1, device=dev)

    def _groups(self):
        nq, nkv, niq = self.NQ, self.NKV, self.NIQ
        return [
            (self.weights[0], 0, nq),
            (self.weights[1], nq, nkv),
            (self.weights[2], nq + 2 * nkv, niq),
            (self.weights[3], nq + 2 * nkv + niq, 1),
        ]

    def _fp8(self, rows, heads):
        return torch.zeros(rows, heads, D, dtype=torch.float8_e4m3fn, device="cuda")

    def _stock(self, qkv, positions, slots):
        from sglang.kernels.ops.attention.minimax_qknorm_rope import (
            minimax_qknorm_rope_grouped_fp8,
        )
        from sglang.kernels.ops.kvcache.nvfp4_store_kv_index import (
            nvfp4_store_kv_index,
        )

        rows, nq, nkv = qkv.shape[0], self.NQ, self.NKV
        q8, iq8 = self._fp8(rows, nq), self._fp8(rows, self.NIQ)
        minimax_qknorm_rope_grouped_fp8(
            qkv,
            self._groups(),
            self.cos_sin,
            positions,
            EPS,
            fp8_a=q8,
            group_a=0,
            fp8_b=iq8,
            group_b=2,
        )
        pool = _Pool("cuda", nkv)
        nvfp4_store_kv_index(
            qkv[:, nq * D : (nq + nkv) * D].reshape(rows, nkv, D),
            qkv[:, (nq + nkv) * D : (nq + 2 * nkv) * D].reshape(rows, nkv, D),
            qkv[:, -D:],
            *pool.buffers(),
            slots,
            self.one,
            page_size=PAGE,
        )
        return q8, iq8, pool

    def _combined(self, qkv, positions, slots, early_release=False):
        from sglang.kernels.ops.attention.minimax_qknorm_rope_store import (
            minimax_qknorm_rope_nvfp4_store,
        )

        rows, nq = qkv.shape[0], self.NQ
        q8, iq8 = self._fp8(rows, nq), self._fp8(rows, self.NIQ)
        pool = _Pool("cuda", self.NKV)
        k, ks, v, vs, ik, iks = pool.buffers()
        minimax_qknorm_rope_nvfp4_store(
            qkv,
            self._groups(),
            nq + self.NKV,
            self.cos_sin,
            positions,
            EPS,
            fp8_q=q8,
            fp8_idx_q=iq8,
            k_payload=k,
            k_scale=ks,
            v_payload=v,
            v_scale=vs,
            idx_k_payload=ik,
            idx_k_scale=iks,
            indices=slots,
            global_scale=self.one,
            page_size=PAGE,
            early_release=early_release,
        )
        return q8, iq8, pool

    def test_rows(self):
        dev = "cuda"
        for rows in (1, 3, 8, 16, 33, 128, 129, 144, 192, 256, 384):
            with self.subTest(rows=rows):
                qkv = (torch.randn(rows, self.heads * D, device=dev) * 2).bfloat16()
                # Blocks whose scale underflows or is zero, and large values.
                qkv[0, self.NQ * D : self.NQ * D + 16] = 0
                v0 = (self.NQ + self.NKV) * D  # the first V head
                qkv[0, v0 : v0 + 32] *= 1e-30
                qkv[rows - 1, -D:] *= 300
                positions = torch.randint(0, MAX_POS, (rows,), device=dev)
                slots = torch.randperm(PAGES * PAGE, device=dev)[:rows]
                a, b = qkv.clone(), qkv.clone()
                q_ref, iq_ref, pool_ref = self._stock(a, positions, slots)
                q_got, iq_got, pool_got = self._combined(
                    b, positions, slots, early_release=rows % 2 == 0
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(a, b), "projection rows")
                for name, x, y in (("q", q_got, q_ref), ("iq", iq_got, iq_ref)):
                    self.assertTrue(
                        torch.equal(x.view(torch.uint8), y.view(torch.uint8)), name
                    )
                self.assertTrue(torch.equal(pool_got.main, pool_ref.main), "main cache")
                self.assertTrue(
                    torch.equal(pool_got.index, pool_ref.index), "index cache"
                )
                # The store did write: the slots no longer hold the fill.
                p, r = slots // PAGE, slots % PAGE
                for h in range(self.NKV):
                    self.assertFalse(bool((pool_got.ks[p, h, r] == 0xA5).all()))
                    self.assertFalse(bool((pool_got.vs[p, h, r] == 0xA5).all()))
                print(f"nq={self.NQ} nkv={self.NKV} rows={rows} identical")

    def test_int32_positions(self):
        rows = 8
        qkv = torch.randn(rows, self.heads * D, device="cuda").bfloat16()
        positions = torch.randint(0, MAX_POS, (rows,), device="cuda")
        slots = torch.arange(rows, device="cuda") + 5
        a, b = qkv.clone(), qkv.clone()
        _, _, pool_ref = self._stock(a, positions, slots)
        _, _, pool_got = self._combined(b, positions.int(), slots)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(pool_got.main, pool_ref.main))
        self.assertTrue(torch.equal(pool_got.index, pool_ref.index))


@unittest.skipUnless(_sm100(), "needs an SM100 GPU")
class TestQKNormRopeStoreTP4(_Case, unittest.TestCase):
    NQ = 16


@unittest.skipUnless(_sm100(), "needs an SM100 GPU")
class TestQKNormRopeStoreTP8(_Case, unittest.TestCase):
    NQ = 8


@unittest.skipUnless(_sm100(), "needs an SM100 GPU")
class TestQKNormRopeStoreAttnDP(_Case, unittest.TestCase):
    NQ, NKV, NIQ = 64, 4, 4


if __name__ == "__main__":
    unittest.main()
