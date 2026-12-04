"""``wide_row_softmax_triton`` against ``torch.softmax``.

The kernel reduces each row in 4096-column blocks. A block whose logits are all
-inf (masked tokens, or a lone -inf in the last partial block) carries no mass
and must not turn the row into NaN.

    python -m pytest test/registered/kernels/ops/speculative/test_wide_row_softmax.py -v
"""

import sys

import pytest
import torch

from sglang.kernels.ops.speculative.multi_layer_eagle import wide_row_softmax_triton
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
BLOCK = 4096


def _reference(logits, temperatures):
    scaled = logits.double()
    if temperatures is not None:
        scaled = scaled / temperatures.double().view(-1, 1)
    return torch.softmax(scaled, dim=-1)


def _run(logits, temperatures):
    out = torch.empty_like(logits)
    assert wide_row_softmax_triton(logits, temperatures, out) is out
    return out


@pytest.mark.parametrize("with_temperature", [False, True])
@pytest.mark.parametrize("vocab", [1000, BLOCK, BLOCK + 1, 3 * BLOCK + 77, 151669])
def test_wide_row_softmax_matches_torch(vocab, with_temperature):
    torch.manual_seed(0)
    bs = 5
    logits = torch.randn(bs, vocab, device=DEVICE) * 4.0
    temperatures = torch.rand(bs, device=DEVICE) + 0.25 if with_temperature else None
    out = _run(logits, temperatures)
    torch.testing.assert_close(
        out.double(), _reference(logits, temperatures), rtol=1e-4, atol=1e-7
    )


@pytest.mark.parametrize("with_temperature", [False, True])
@pytest.mark.parametrize(
    "case", ["masked_block", "masked_tail", "only_one_block_alive", "alternating"]
)
def test_wide_row_softmax_all_neg_inf_block(case, with_temperature):
    torch.manual_seed(0)
    bs, vocab = 4, 3 * BLOCK + 1
    logits = torch.randn(bs, vocab, device=DEVICE) * 4.0
    if case == "masked_block":
        logits[:, BLOCK : 2 * BLOCK] = float("-inf")
    elif case == "masked_tail":
        # The last block holds one real column; the rest of it is padding.
        logits[:, -1] = float("-inf")
    elif case == "only_one_block_alive":
        logits[:, :BLOCK] = float("-inf")
        logits[:, 2 * BLOCK :] = float("-inf")
    else:
        # Rows differ: only the even rows have a fully masked block.
        logits[::2, :BLOCK] = float("-inf")
    temperatures = torch.rand(bs, device=DEVICE) + 0.25 if with_temperature else None

    out = _run(logits, temperatures)

    assert torch.isfinite(out).all()
    assert (out[logits == float("-inf")] == 0).all()
    torch.testing.assert_close(
        out.double(), _reference(logits, temperatures), rtol=1e-4, atol=1e-7
    )


def test_wide_row_softmax_strided_out_rows():
    # The output is a slot of a wider buffer (row stride > vocab).
    torch.manual_seed(0)
    bs, vocab = 3, BLOCK + 9
    logits = torch.randn(bs, vocab, device=DEVICE)
    logits[:, BLOCK:] = float("-inf")
    buffer = torch.full((bs, vocab + 5), -3.0, device=DEVICE)
    out = wide_row_softmax_triton(logits, None, buffer[:, :vocab])
    torch.testing.assert_close(
        out.double(), _reference(logits, None), rtol=1e-4, atol=1e-7
    )
    assert (buffer[:, vocab:] == -3.0).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
