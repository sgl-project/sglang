import sys

import pytest
import torch
from sgl_kernel import apply_token_bitmask_inplace_cuda


def test_apply_token_bitmask_inplace_kernel():
    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool)
    logits = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32
    )
    expected = torch.where(bool_mask, logits, neginf)

    logits_gpu = logits.to("cuda")
    bitmask = torch.tensor([0b1010101010], dtype=torch.int32).to("cuda")
    apply_token_bitmask_inplace_cuda(logits_gpu, bitmask)
    torch.cuda.synchronize()
    torch.testing.assert_close(logits_gpu, expected.to("cuda"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab_size", [10, 128])
def test_apply_token_bitmask_inplace_empty_batch(dtype, vocab_size):
    logits = torch.empty((0, vocab_size), dtype=dtype, device="cuda")
    bitmask = torch.empty(
        (0, (vocab_size + 31) // 32), dtype=torch.int32, device="cuda"
    )

    apply_token_bitmask_inplace_cuda(logits, bitmask)
    torch.ops.sgl_kernel.apply_token_bitmask_inplace_cuda(logits, bitmask, None)
    torch.cuda.synchronize()

    assert logits.shape == (0, vocab_size)
    assert (torch.ones(1, device="cuda") + 1).item() == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bitmask_rows", [4, 0])
def test_apply_token_bitmask_inplace_empty_indices(dtype, bitmask_rows):
    logits = torch.randn((4, 128), dtype=dtype, device="cuda")
    expected = logits.clone()
    bitmask = torch.zeros((bitmask_rows, 4), dtype=torch.int32, device="cuda")

    apply_token_bitmask_inplace_cuda(logits, bitmask, [])
    torch.cuda.synchronize()
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)

    empty_indices = torch.empty((0,), dtype=torch.int32, device="cuda")
    apply_token_bitmask_inplace_cuda(logits, bitmask, empty_indices)
    torch.ops.sgl_kernel.apply_token_bitmask_inplace_cuda(
        logits, bitmask, empty_indices
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_apply_token_bitmask_inplace_empty_vocab():
    logits_2d = torch.empty((4, 0), dtype=torch.bfloat16, device="cuda")
    bitmask_2d = torch.empty((4, 0), dtype=torch.int32, device="cuda")
    apply_token_bitmask_inplace_cuda(logits_2d, bitmask_2d)

    logits_1d = torch.empty((0,), dtype=torch.float32, device="cuda")
    bitmask_1d = torch.empty((0,), dtype=torch.int32, device="cuda")
    apply_token_bitmask_inplace_cuda(logits_1d, bitmask_1d)
    torch.cuda.synchronize()


def test_apply_token_bitmask_inplace_empty_still_validates():
    empty_logits = torch.empty((0, 128), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="same batch size"):
        apply_token_bitmask_inplace_cuda(
            empty_logits,
            torch.empty((4, 4), dtype=torch.int32, device="cuda"),
        )

    with pytest.raises(RuntimeError, match="bitmask must be of type int32"):
        apply_token_bitmask_inplace_cuda(
            empty_logits,
            torch.empty((0, 4), dtype=torch.float32, device="cuda"),
        )

    with pytest.raises(
        RuntimeError, match="logits dtype must be float, half or bfloat16"
    ):
        apply_token_bitmask_inplace_cuda(
            torch.empty((4, 128), dtype=torch.int32, device="cuda"),
            torch.empty((4, 4), dtype=torch.int32, device="cuda"),
            [],
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
