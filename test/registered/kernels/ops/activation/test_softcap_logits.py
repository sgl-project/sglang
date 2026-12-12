import sys

import pytest
import torch

from sglang.kernels.ops.activation.softcap import (
    cast_to_float32_logits,
    gathered_softcap_logits,
    softcap_inplace_logits,
    softcap_to_float32_logits,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=2, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.parametrize("rows, cols", [(65536, 5), (3, 1025)])
def test_strided_softcap(rows, cols):
    """A padded row stride works across the CUDA grid-Y limit and across tiles."""
    storage = torch.randn(rows, cols + 1, device="cuda")
    logits = storage[:, :cols]
    padding = storage[:, -1].clone()
    expected = 30 * torch.tanh(logits / 30)

    softcap_inplace_logits(logits, 30.0)

    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(storage[:, -1], padding)


@pytest.mark.parametrize("rows, shard_width", [(65536, 3), (3, 513)])
def test_gathered_softcap(rows, shard_width):
    """Rank-major shards produce the correct vocabulary row across both grid limits."""
    gathered = torch.randn(2, rows, shard_width, dtype=torch.bfloat16, device="cuda")
    vocab = 2 * shard_width - 1
    output = torch.empty(rows, vocab, device="cuda")
    logits = torch.cat(gathered.unbind(), dim=-1)[:, :vocab].float()

    gathered_softcap_logits(gathered, 30.0, output)

    torch.testing.assert_close(output, 30 * torch.tanh(logits / 30))


@pytest.mark.parametrize("softcap_value", [None, 30.0], ids=["cast", "softcap"])
def test_gathered_softcap_fewer_output_rows(softcap_value):
    """Output rows control the launch, but input tokens still stride shards."""
    world, tokens, shard_width, rows = 2, 32, 513, 17
    vocab = world * shard_width - 1
    values = torch.arange(world * tokens * shard_width, device="cuda")
    gathered = (values / (tokens * shard_width)).reshape(world, tokens, shard_width)
    gathered = gathered.to(torch.bfloat16)
    storage = torch.full((tokens, vocab + 1), -123.0, device="cuda")
    output = storage[:rows, :vocab]
    expected = torch.cat(gathered.unbind(), dim=-1)[:rows, :vocab].float()
    if softcap_value is not None:
        expected = softcap_value * torch.tanh(expected / softcap_value)

    assert gathered_softcap_logits(gathered, softcap_value, output) is output

    if softcap_value is None:
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    else:
        torch.testing.assert_close(output, expected)
    assert (storage[rows:] == -123.0).all()
    assert (storage[:rows, vocab:] == -123.0).all()


@pytest.mark.parametrize("rows, cols", [(65536, 5), (3, 1025)])
@pytest.mark.parametrize("softcap", [False, True], ids=["cast", "softcap"])
def test_strided_fp32_output(rows, cols, softcap):
    inputs = torch.randn(rows, cols + 1, dtype=torch.bfloat16, device="cuda")
    logits = inputs[:, :cols]
    expected = logits.float()
    storage = torch.full((rows, cols + 2), -123.0, device="cuda")
    output = storage[:, :cols]

    if softcap:
        result = softcap_to_float32_logits(logits, 30.0, output)
        expected = 30 * torch.tanh(expected / 30)
    else:
        result = cast_to_float32_logits(logits, output)

    assert result is output
    torch.testing.assert_close(output, expected)
    assert (storage[:, cols:] == -123.0).all()


@pytest.mark.parametrize("rows, cols", [(0, 5), (3, 0)])
def test_empty_logits(rows, cols):
    logits = torch.empty(rows, cols, dtype=torch.bfloat16, device="cuda")
    output = logits.float()
    gathered = logits.unsqueeze(0)

    assert softcap_inplace_logits(logits, 30.0) is logits
    assert softcap_to_float32_logits(logits, 30.0, output) is output
    assert cast_to_float32_logits(logits, output) is output
    assert gathered_softcap_logits(gathered, 30.0, output) is output


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
