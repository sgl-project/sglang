"""MiMo-V2.5's vision tower masks attention to a token window and adds a learned
sink per head. The AITER vision backend must apply both.
"""

import itertools
import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.vision import VisionAiterAttention
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

HEADS, KV_HEADS, HEAD_DIM, WINDOW = 32, 8, 64, 64


def _reference(q, k, v, window, sinks):
    q, k, v = (x.float().transpose(0, 1) for x in (q, k, v))
    k, v = (x.repeat_interleave(HEADS // KV_HEADS, 0) for x in (k, v))
    mask = torch.ones(q.shape[1], q.shape[1], dtype=torch.bool, device=q.device)
    if window >= 0:
        mask = mask.tril(window).triu(-window)
    out = F.scaled_dot_product_attention(q, k, v, mask)
    if sinks is not None:
        scores = (q @ k.mT / HEAD_DIM**0.5).masked_fill(~mask, float("-inf"))
        share = torch.sigmoid(scores.logsumexp(-1) - sinks.float()[:, None])
        out = out * share[..., None]
    return out.transpose(0, 1)


class TestVisionAiterWindowSinks(CustomTestCase):
    def _check(self, lens, window, with_sinks):
        gen = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = (
            torch.randn(
                sum(lens),
                h,
                HEAD_DIM,
                device="cuda",
                generator=gen,
                dtype=torch.float32,
            ).bfloat16()
            for h in (HEADS, KV_HEADS, KV_HEADS)
        )
        sinks = None
        if with_sinks:
            sinks = torch.linspace(-2, 6, HEADS, device="cuda", dtype=torch.bfloat16)
        bounds = [0, *itertools.accumulate(lens)]
        out = VisionAiterAttention()(
            q,
            k,
            v,
            cu_seqlens=torch.tensor(bounds, dtype=torch.int32, device="cuda"),
            bsz=1,
            seq_len=sum(lens),
            softmax_scale=HEAD_DIM**-0.5,
            window_size=(window, window),
            s_aux=sinks,
        ).float()
        for a, b in zip(bounds, bounds[1:]):
            ref = _reference(q[a:b], k[a:b], v[a:b], window, sinks)
            err = ((out[a:b] - ref).norm() / ref.norm()).item()
            self.assertLess(err, 0.02, f"{lens=} {window=} {with_sinks=}")

    def test_window(self):
        self._check([1024, 300, 40], WINDOW, False)

    def test_window_and_sinks(self):
        self._check([1024, 300, 40], WINDOW, True)

    def test_full_attention(self):
        self._check([1024, 300, 40], -1, False)


if __name__ == "__main__":
    unittest.main()
