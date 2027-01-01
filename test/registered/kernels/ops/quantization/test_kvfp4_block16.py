import sys

import pytest
import torch

from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kvfp4_min_scale_decodes_normal_bf16():
    # Each byte holds +2 and -2. Scale code zero means 2^-127, so both
    # decoded values are normal even though the scale is subnormal.
    packed = torch.full((1, 1, 8), 0xC4, device="cuda", dtype=torch.uint8)
    scales = torch.zeros((1, 1), device="cuda", dtype=torch.uint8)
    actual = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
        packed, scales, dtype=torch.bfloat16
    )
    tiny = torch.finfo(torch.bfloat16).tiny
    expected = torch.tensor([tiny, -tiny] * 8, dtype=torch.bfloat16).view(1, 1, 16)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
