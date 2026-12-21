import pytest
import torch
from sgl_kernel import prepare_moe_input, shuffle_rows


@pytest.mark.parametrize("blockscaled", [False, True])
def test_prepare_moe_input_empty_tokens(blockscaled):
    ids = torch.empty((0, 2), device="cuda", dtype=torch.int32)
    offsets = ids.new_full((5,), -1)
    block_offsets = offsets.clone() if blockscaled else None
    sizes1 = ids.new_full((4, 3), -1)
    sizes2 = sizes1.clone()
    prepare_moe_input(
        ids,
        offsets,
        sizes1,
        sizes2,
        ids.new_empty(0),
        ids.new_empty(0),
        4,
        128,
        512,
        block_offsets,
    )

    assert offsets.tolist() == [0] * 5
    if blockscaled:
        assert block_offsets.tolist() == [0] * 5
    assert sizes1.tolist() == [[0, 256, 512]] * 4
    assert sizes2.tolist() == [[0, 512, 128]] * 4


def test_shuffle_rows_empty_output():
    x = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    indices = torch.empty(0, device="cuda", dtype=torch.int32)
    out = shuffle_rows(x, indices, x.shape)
    assert out.shape == x.shape
    # A failed launch can surface at the next CUDA operation.
    assert x.new_ones(1).item() == 1
