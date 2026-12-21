import pytest
import torch
from sgl_kernel import causal_conv1d_fwd, causal_conv1d_update


@pytest.mark.parametrize("mode", ["forward", "varlen", "update"])
def test_causal_conv1d_empty_batch(mode):
    weight = torch.randn(128, 4, device="cuda", dtype=torch.bfloat16)
    state = weight.new_ones(1, 128, 3)
    indices = torch.empty(0, device="cuda", dtype=torch.int32)

    if mode == "update":
        x = weight.new_empty(0, 128, 1)
        causal_conv1d_update(x, state, weight, None, True, None, indices, -1)
    else:
        x = (
            weight.new_empty(128, 0)
            if mode == "varlen"
            else weight.new_empty(0, 128, 8)
        )
        starts = indices.new_zeros(1) if mode == "varlen" else None
        causal_conv1d_fwd(x, weight, None, state, starts, indices, None, True, -1)

    torch.testing.assert_close(state, torch.ones_like(state))
