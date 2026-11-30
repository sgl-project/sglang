import math

import torch

from sglang.srt.layers.engram import _e8m0_to_float
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_decode_all_engram_scale_bytes():
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8).reshape(16, 16).T
    before = raw.clone()
    expected = torch.tensor(
        [math.ldexp(1.0, byte - 127) for byte in range(255)] + [math.inf],
        dtype=torch.float32,
    )
    actual = _e8m0_to_float(raw)

    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.contiguous().view(torch.int32),
        expected.reshape(16, 16).T.contiguous().view(torch.int32),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(raw, before, rtol=0, atol=0)
