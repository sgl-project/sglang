"""Vendored gfx950 paged_attention_decode against an FP32 reference, with and without the folded norm-gate.

The kernel uses TLX primitives, so it runs only where Triton has the uTLX plugin (or on fbtriton)."""

import importlib.util
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

HQ, HK, D, PAGE = 16, 2, 64, 16
CONTEXT, MAX_CONTEXT, EPS = 3000, 8192, 1e-6


def _has_tlx() -> bool:
    try:
        return importlib.util.find_spec("triton.language.extra.tlx") is not None
    except ModuleNotFoundError:
        return False


def _reference(q, kc, vc, bt, window, gate):
    rows = q.shape[0]
    lo = max(0, CONTEXT - window) if window else 0
    pages = bt[:rows, : (CONTEXT + PAGE - 1) // PAGE].long()
    k = kc[pages].float().reshape(rows, -1, HK, D)[:, lo:CONTEXT]
    v = vc[pages].float().reshape(rows, -1, HK, D)[:, lo:CONTEXT]
    qf = q.float().view(rows, HK, HQ // HK, D)
    p = torch.softmax(torch.einsum("bgqd,bkgd->bgqk", qf, k) * D**-0.5, dim=-1)
    o = torch.einsum("bgqk,bkgd->bgqd", p, v).reshape(rows, HQ, D)
    if gate is not None:
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS)
        o = o * torch.sigmoid(gate.float()).view(rows, HQ, D)
    return o.reshape(rows, HQ * D)


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported() and _has_tlx(),
    "gfx950 and Triton with TLX (uTLX or fbtriton)",
)
class TestTlxPagedAttentionDecode(CustomTestCase):
    @torch.inference_mode()
    def test_matches_fp32_reference(self):
        from sglang.kernels.ops.attention.tlx import (
            paged_attention_decode,
            paged_attention_decode_supported,
        )

        one = torch.ones(1, device="cuda")
        for rows in (1, 4, 16):
            for window in (2048, 0):
                for norm_gate in (False, True):
                    with self.subTest(rows=rows, window=window, norm_gate=norm_gate):
                        g = torch.Generator(device="cuda").manual_seed(rows)
                        pages = (CONTEXT + PAGE - 1) // PAGE
                        blocks = rows * pages
                        kc, vc = (
                            (
                                torch.randn(
                                    blocks, PAGE, HK, D, device="cuda", generator=g
                                )
                                * 0.5
                            ).to(torch.float8_e4m3fn)
                            for _ in range(2)
                        )
                        # CUDA-graph decode passes the whole page-table buffer: more rows than the batch.
                        bt = torch.zeros(
                            rows + 4,
                            MAX_CONTEXT // PAGE,
                            dtype=torch.int32,
                            device="cuda",
                        )
                        perm = torch.randperm(blocks, device="cuda", generator=g)
                        bt[:rows, :pages] = perm.to(torch.int32).view(rows, pages)
                        seq = torch.full((rows,), CONTEXT, device="cuda")
                        q = torch.randn(
                            rows,
                            HQ * D,
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=g,
                        )
                        gate = (
                            torch.randn(
                                rows,
                                HQ * D,
                                device="cuda",
                                dtype=torch.bfloat16,
                                generator=g,
                            )
                            if norm_gate
                            else None
                        )
                        out = torch.empty_like(q)
                        q3 = q.view(rows, HQ, D)
                        self.assertTrue(
                            paged_attention_decode_supported(q3, kc, vc, bt)
                        )
                        paged_attention_decode(
                            q3, kc, vc, out.view(rows, HQ, D), seq, bt, D**-0.5,
                            window, MAX_CONTEXT, one, one, out_gate=gate, out_norm_eps=EPS,
                        )  # fmt: skip
                        ref = _reference(q, kc, vc, bt, window, gate)
                        # Within one BF16 ulp of the largest output (the kernel rounds P and the output to BF16).
                        err = (out.float() - ref).abs().max().item()
                        self.assertLessEqual(err, 2**-7 * ref.abs().max().item())


if __name__ == "__main__":
    unittest.main()
