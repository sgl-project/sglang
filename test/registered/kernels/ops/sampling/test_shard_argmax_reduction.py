import sys

import pytest
import torch

from sglang.kernels.ops.sampling.softcap_row_argmax import softcap_row_argmax
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cap", [None, 30.0])
@pytest.mark.parametrize("width", [4097, 32769, 131072])
def test_shard_argmax_reduction(dtype, cap, width):
    logits = torch.full((4, width + 17), -1.0, dtype=dtype, device="cuda")
    logits[:, width:] = 100
    logits[0, :width] = -torch.inf
    # The earlier winner has a higher lane index than the later tied winner.
    logits[1, 4095:4097] = 8
    logits[2, 0] = 7
    logits[2, 4096] = 8
    logits[3, width - 1] = 9

    offset = 131072
    actual = softcap_row_argmax(logits, cap, width, offset)
    ref = logits[:, :width].float()
    if cap:
        ref = torch.tanh(ref / cap) * cap
    values, indices = ref.max(dim=1)
    torch.testing.assert_close(actual[:, 0], values)
    torch.testing.assert_close(actual[:, 1], (indices + offset).float(), rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
