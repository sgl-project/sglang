"""Every tuned gfx942 GEMM size of Mistral-Large-4 at TP4 runs on this aiter build.

aiter raises on a CK kernel that its compiled module does not hold. The in-tree table
loader has to leave such a row out, so that the size keeps aiter's default kernel."""

import csv
import glob
import os
import unittest

import torch

from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.utils import aiter_tuned_tables as tables
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")


def _sizes():
    folder = os.path.join(os.path.dirname(tables.__file__), "aiter_tuned_configs")
    (path,) = glob.glob(f"{folder}/*/mistral_large4_tp4.csv")
    with open(path) as f:
        return [tuple(int(r[c]) for c in "MNK") for r in csv.DictReader(f)]


@unittest.skipUnless(fp8_utils._use_aiter_gfx942, "gfx942 with AITER only")
class TestMistralLarge4Gfx942GemmRows(CustomTestCase):
    def test_every_tuned_size_gives_the_bits_of_the_default_kernel(self):
        tables.install_aiter_tuned_tables()
        from aiter.ops.gemm_op_a8w8 import (
            gemm_a8w8_blockscale_bpreshuffle,
            gemm_a8w8_blockscale_bpreshuffle_ck,
        )
        from aiter.ops.shuffle import shuffle_weight

        torch.manual_seed(0)
        weights = {}
        for m, n, k in _sizes():
            if (n, k) not in weights:
                w = torch.randn(n, k, device="cuda") * 50
                scale = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2
                fp8 = w.clamp(-240, 240).to(torch.float8_e4m3fnuz)
                weights[n, k] = shuffle_weight(fp8, (16, 16)), scale + 1e-3
            w, w_scale = weights[n, k]
            x = (torch.randn(m, k, device="cuda") * 50).clamp(-240, 240)
            args = (x.to(torch.float8_e4m3fnuz), w)
            args += (torch.rand(m, k // 128, device="cuda") * 1e-2 + 1e-3, w_scale)
            with self.subTest(m=m, n=n, k=k):
                out = gemm_a8w8_blockscale_bpreshuffle(*args, dtype=torch.bfloat16)
                ref = gemm_a8w8_blockscale_bpreshuffle_ck(*args, torch.empty_like(out))
                self.assertTrue(torch.isfinite(ref).all())
                same = torch.equal(out.view(torch.int16), ref.view(torch.int16))
                self.assertTrue(same)


if __name__ == "__main__":
    unittest.main()
