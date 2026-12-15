# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from sglang.kernels.ops.attention.ergo_append_splitkv import (
    choose_ergo_append_splits,
    ergo_append_splitkv,
)
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


def _is_gfx950():
    if not (is_hip() and torch.cuda.is_available()):
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return "gfx95" in arch


@unittest.skipUnless(_is_gfx950(), "gfx950 ROCm GPU required")
class TestErgoAppendSplitKV(unittest.TestCase):
    def _check_case(self, lens_q, lens_p, kv_dtype=torch.float8_e4m3fn):
        torch.manual_seed(0)
        device = "cuda"
        total_q = sum(lens_q)
        total_p = sum(lens_p)
        q = torch.randn(total_q, 8, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(total_q, 1, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(total_q, 1, 128, device=device, dtype=torch.bfloat16)
        kc = torch.randn(total_p + 16, 1, 128, device=device, dtype=torch.bfloat16).to(
            kv_dtype
        )
        vc = torch.randn(total_p + 16, 1, 128, device=device, dtype=torch.bfloat16).to(
            kv_dtype
        )
        qo = torch.tensor(
            [0] + torch.cumsum(torch.tensor(lens_q), 0).tolist(),
            device=device,
            dtype=torch.int64,
        )
        kp = torch.tensor(
            [0] + torch.cumsum(torch.tensor(lens_p), 0).tolist(),
            device=device,
            dtype=torch.int64,
        )
        idx = torch.arange(total_p, device=device, dtype=torch.int32)
        sm_scale = 1.0 / (128**0.5)
        o_ref = torch.empty_like(q)
        o_split = torch.empty_like(q)
        # Generic fallback: disable split-KV by passing kv_scale != 1 or testing direct call.
        extend_attention_fwd(
            q,
            k,
            v,
            o_ref,
            kc,
            vc,
            qo,
            kp,
            idx,
            None,
            True,
            None,
            max(lens_q),
            1.0,
            1.0,
            sm_scale=sm_scale,
            bf16_dot=True,
        )
        ns = choose_ergo_append_splits(len(lens_q), total_q, 8)
        self.assertGreater(ns, 1)
        ergo_append_splitkv(
            q, k, v, kc, vc, qo, kp, idx, o_split, sm_scale, num_splits=ns
        )
        diff = (o_ref.float() - o_split.float()).abs().max().item()
        self.assertLessEqual(diff, 0.01)

    def test_single_long_prefix_append(self):
        self._check_case([128], [131072])
        self._check_case([512], [131072])

    def test_mixed_batch_append_with_zero_prefix(self):
        self._check_case([16, 128, 300, 64], [0, 32768, 65536, 16384])


if __name__ == "__main__":
    unittest.main()
