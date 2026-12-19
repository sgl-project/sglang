import random
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa import dsa_sparse_gfx942 as D
from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd
from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, suite="base-b-test-1-gpu-small-amd")

DV, TOPK, WIDTH, SM = 512, 2051, 2112, 0.0625
POOL, CTX = 1 << 18, 8192


def _pages(b, seed, short=False):
    r = random.Random(seed)
    rows = []
    for _ in range(b):
        n = (
            r.choice([1, 2, 63, 64, 65, 700, 2047, r.randrange(1, TOPK)])
            if short
            else TOPK
        )
        start = r.randrange(0, POOL - CTX)
        rows.append(r.sample(range(start, start + CTX), n) + [-1] * (TOPK - n))
    return torch.tensor(rows, dtype=torch.int32, device="cuda")


def _padded(pages, width=WIDTH):
    tail = pages.new_full((pages.shape[0], width - pages.shape[1]), -1)
    return torch.cat((pages, tail), dim=-1).unsqueeze(1)


def _q(b, h):
    return (torch.randn(b, h, DV, device="cuda") * 2).bfloat16()


def _bits(t):
    return t.contiguous().view(torch.int16)


def _spy(rets, real=D.try_sparse_decode):
    def call(*args, **kwargs):
        rets.append(real(*args, **kwargs))
        return rets[-1]

    return call


def _decode(q, kv, pages, sm=SM):
    return dsa_backend.DeepseekSparseAttnBackend._forward_tilelang(
        None, q, kv, DV, pages, sm
    )


@unittest.skipUnless(
    torch.version.hip
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) only",
)
class TestDsaSparseGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.kv = (torch.randn(POOL, 1, DV, device="cuda") * 0.5).to(
            torch.float8_e4m3fnuz
        )

    def test_bit_identical_to_tilelang(self):
        for h in D.TABLES:
            for b in (1, 2, 9, 10, 16, 27, 28, 33, 64):
                for short in (False, True):
                    q, pages = _q(b, h), _pages(b, 100 * b + h + short, short)
                    ref = tilelang_sparse_fwd(q, self.kv, _padded(pages), SM, DV)
                    rets = []
                    with mock.patch.object(
                        D, "try_sparse_decode", side_effect=_spy(rets)
                    ):
                        out = _decode(q, self.kv, pages)
                    self.assertEqual(len(rets), 1)
                    self.assertIsNotNone(rets[0])
                    self.assertEqual(out.shape, ref.squeeze(0).shape)
                    self.assertTrue(
                        torch.equal(_bits(out), _bits(ref.squeeze(0))),
                        f"{h=} {b=} {short=}",
                    )

    def test_edge_values(self):
        q, pages = _q(4, 16), _pages(4, 7)
        q[0, 0, :8] = torch.tensor(
            [300.0, -300.0, 247.0, 248.0, float("inf"), float("nan"), 1e-30, -0.0]
        )
        ref = tilelang_sparse_fwd(q, self.kv, _padded(pages), SM, DV).squeeze(0)
        self.assertTrue(torch.equal(_bits(_decode(q, self.kv, pages)), _bits(ref)))

    def test_fallback(self):
        q, pages = _q(4, 16), _pages(4, 9)
        self.assertIsNotNone(D.try_sparse_decode(q, self.kv, _padded(pages), SM, DV))
        bad = (
            (_q(65, 16), self.kv, _padded(_pages(65, 10)), SM),
            (_q(4, 12), self.kv, _padded(pages), SM),
            (q, self.kv, _padded(pages), SM * 1.0001),
            (q, self.kv, _padded(pages, WIDTH + 64), SM),
            (q, self.kv[:4096].bfloat16(), _padded(pages), SM),
            (q, self.kv[:4096].view(torch.float8_e4m3fn), _padded(pages), SM),
            (q.float(), self.kv, _padded(pages), SM),
            (
                q.transpose(0, 1).contiguous().transpose(0, 1),
                self.kv,
                _padded(pages),
                SM,
            ),
            (q, self.kv, _padded(pages).long(), SM),
        )
        for args in bad:
            self.assertIsNone(D.try_sparse_decode(*args, DV))
        with mock.patch.object(
            D.envs.SGLANG_ROCM_DSA_SPARSE_GFX942, "get", return_value=False
        ):
            self.assertIsNone(D.try_sparse_decode(q, self.kv, _padded(pages), SM, DV))
            ref = tilelang_sparse_fwd(q, self.kv, _padded(pages), SM, DV).squeeze(0)
            self.assertTrue(torch.equal(_bits(_decode(q, self.kv, pages)), _bits(ref)))


if __name__ == "__main__":
    unittest.main()
