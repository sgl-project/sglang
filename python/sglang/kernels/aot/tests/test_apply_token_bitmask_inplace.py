import sys

import pytest
import sgl_kernel
import torch

if hasattr(sgl_kernel, "apply_token_bitmask_inplace_cuda"):
    apply_mask = sgl_kernel.apply_token_bitmask_inplace_cuda
else:
    from sglang.kernels.ops.grammar.bitmask_ops import (
        apply_token_bitmask_inplace_triton as apply_mask,
    )


def test_apply_token_bitmask_inplace_kernel():
    neginf = float("-inf")
    bool_mask = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.bool)
    logits = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=torch.float32
    )
    expected = torch.where(bool_mask, logits, neginf)

    logits_gpu = logits.to("cuda")
    bitmask = torch.tensor([0b1010101010], dtype=torch.int32).to("cuda")
    apply_mask(logits_gpu, bitmask)
    torch.cuda.synchronize()
    torch.testing.assert_close(logits_gpu, expected.to("cuda"))


def test_apply_token_bitmask_inplace_empty_batch_is_noop():
    # An empty batch or an empty indices tensor must not divide by zero in the
    # grid-layout dispatch (previously killed the process with SIGFPE).
    logits = torch.empty((0, 64), dtype=torch.float32, device="cuda")
    bitmask = torch.empty((0, 2), dtype=torch.int32, device="cuda")
    apply_token_bitmask_inplace_cuda(logits, bitmask)

    logits = torch.randn((4, 64), dtype=torch.float32, device="cuda")
    bitmask = torch.randint(0, 2, (4, 2), dtype=torch.int32, device="cuda")
    indices = torch.empty((0,), dtype=torch.int32, device="cuda")
    before = logits.clone()
    apply_token_bitmask_inplace_cuda(logits, bitmask, indices)
    torch.cuda.synchronize()
    torch.testing.assert_close(logits, before)


if __name__ == "__main__":
    test_apply_token_bitmask_inplace_kernel()
    sys.exit(pytest.main([__file__]))
