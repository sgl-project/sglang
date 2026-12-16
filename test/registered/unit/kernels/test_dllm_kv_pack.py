"""pack_prefix_current must work when the token tile count exceeds gridY's limit."""

import pytest
import torch

from sglang.kernels.ops.attention.dllm_kv_pack import pack_prefix_current
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="2-gpu-large")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("max_length", [128, 65536])
def test_pack_prefix_current_long_context(max_length: int):
    h, d = 8, 128
    torch.manual_seed(0)
    k = torch.randn((1, h, d), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, h, d), device="cuda", dtype=torch.bfloat16)
    kb = torch.randn((max_length - 1, h, d), device="cuda", dtype=torch.bfloat16)
    vb = torch.randn((max_length - 1, h, d), device="cuda", dtype=torch.bfloat16)
    qo = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    ki = torch.tensor([0, max_length - 1], device="cuda", dtype=torch.int32)
    ids = torch.arange(max_length - 1, device="cuda", dtype=torch.int32)
    kd = torch.empty((max_length, h, d), device="cuda", dtype=torch.bfloat16)
    vd = torch.empty((max_length, h, d), device="cuda", dtype=torch.bfloat16)
    cu = torch.empty(2, device="cuda", dtype=torch.int32)

    pack_prefix_current(k, v, kb, vb, qo, ki, ids, kd, vd, cu, max_length)
    torch.cuda.synchronize()

    assert cu.tolist() == [0, max_length]
    torch.testing.assert_close(kd[-1], k[0])
    torch.testing.assert_close(vd[-1], v[0])
    torch.testing.assert_close(kd[0], kb[0])
    torch.testing.assert_close(vd[0], vb[0])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
