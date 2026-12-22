"""Check that split-K decode writes LSE into the requested view only."""

import pytest
import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.parametrize("kv_heads", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("strided", [False, True])
def test_decode_lse_output(kv_heads, strided):
    q = torch.zeros(2, 4, 64, dtype=torch.bfloat16, device="cuda")
    kv = q.new_zeros((8, kv_heads, 64))
    # Interleave each LSE with a sentinel and start at a nonzero offset.
    storage = torch.full((2, 4, 2), -42.0, device=q.device)
    lse = storage[..., 1] if strided else storage.new_empty((2, 4))
    decode_attention_fwd(
        q,
        kv,
        kv,
        torch.empty_like(q),
        torch.tensor([0, 3, 8], dtype=torch.int32, device=q.device),
        torch.arange(8, device=q.device),
        torch.empty(2, 4, 2, 64, device=q.device),
        torch.empty(2, 4, 2, device=q.device),
        torch.full((2,), 2, dtype=torch.int32, device=q.device),
        2,
        0.125,
        1.0,
        1.0,
        lse_out=lse,
    )
    # Zero scores give log(sequence length) for every query head.
    expected = torch.tensor([3.0, 5.0], device=q.device).log()
    torch.testing.assert_close(lse, expected[:, None].expand_as(lse))
    if strided:
        torch.testing.assert_close(storage[..., 0], torch.full_like(lse, -42))
