import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.linear import kda_decode_gfx942 as D
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


def _inputs(T, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rn = lambda *s, sc=1.0: torch.randn(*s, generator=g, device="cuda") * sc
    qkv = rn(T, 3072).bfloat16()
    return dict(
        q=qkv[:, :1024].view(1, T, 8, 128),
        k=qkv[:, 1024:2048].view(1, T, 8, 128),
        v=qkv[:, 2048:].view(1, T, 8, 128),
        a=rn(T, 1024, sc=2.0).bfloat16(),
        b=rn(1, T, 8, sc=2.0).bfloat16(),
        A_log=(torch.rand(1, 1, 8, 1, generator=g, device="cuda") * 15 + 1).log(),
        dt_bias=rn(1024, sc=0.5),
        state=rn(T, 8, 128, 128, sc=0.3),
    )


def _run(x, cu, idx, on, lower_bound=-5.0):
    pool = x["state"][: idx.numel()].clone()
    with mock.patch.object(
        D.envs.SGLANG_ROCM_KDA_DECODE_GFX942, "get", return_value=on
    ):
        o = TritonKDAKernel().decode(
            x["q"],
            x["k"],
            x["v"],
            x["a"],
            x["b"],
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
            ssm_states=pool,
            cache_indices=idx,
            query_start_loc=cu,
            lower_bound=lower_bound,
        )
    return o, pool


def _bits(t):
    return t.contiguous().view(torch.uint8)


@unittest.skipUnless(
    torch.version.hip
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) only",
)
class TestKdaDecodeGfx942(CustomTestCase):
    def _check(self, T, cu, n, idt=torch.int32, lower_bound=-5.0, fired=True):
        x = _inputs(T)
        idx = torch.arange(n, device="cuda", dtype=idt)
        ref_o, ref_s = _run(x, cu, idx, False, lower_bound)
        got = []
        real = D.decode
        with mock.patch.object(
            D,
            "decode",
            side_effect=lambda *a, **kw: got.append(real(*a, **kw)) or got[-1],
        ):
            o, s = _run(x, cu, idx, True, lower_bound)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0] is not None, fired, f"{T=} {n=}")
        self.assertTrue(torch.equal(_bits(o), _bits(ref_o)), f"o {T=} {n=}")
        self.assertTrue(torch.equal(_bits(s), _bits(ref_s)), f"state {T=} {n=}")

    def test_bit_identical_to_triton(self):
        for n in (1, 2, 3, 8, 9, 12, 13, 16, 17, 33, 64):
            for idt in (torch.int32, torch.int64):
                self._check(n, torch.arange(n + 1, device="cuda", dtype=idt), n, idt)

    def test_varlen(self):
        for idt in (torch.int32, torch.int64):
            cu = torch.tensor([0, 1, 3, 4, 5], device="cuda", dtype=idt)
            self._check(7, cu, 4, idt)

    def test_fallback(self):
        self._check(
            65, torch.arange(66, device="cuda", dtype=torch.int32), 65, fired=False
        )
        cu = torch.arange(9, device="cuda", dtype=torch.int32)
        self._check(8, cu, 8, lower_bound=None, fired=False)
        x = _inputs(8)
        idx = torch.arange(8, device="cuda", dtype=torch.int32)
        with mock.patch.object(
            D.envs.SGLANG_ROCM_KDA_DECODE_GFX942, "get", return_value=False
        ):
            self.assertIsNone(
                D.decode(
                    x["q"],
                    x["k"],
                    x["v"],
                    x["a"],
                    x["b"],
                    A_log=x["A_log"],
                    dt_bias=x["dt_bias"],
                    ssm_states=x["state"],
                    cache_indices=idx,
                    query_start_loc=cu,
                    lower_bound=-5.0,
                )
            )


if __name__ == "__main__":
    unittest.main()
