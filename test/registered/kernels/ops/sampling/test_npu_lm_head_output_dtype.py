"""NPU LM head precision and preallocated output contracts."""

import sys
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from torch import nn

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.runtime_context import create_context, use_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.device import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=15, suite="extra-b-test-1-npu-a3")


@pytest.mark.skipif(not is_npu(), reason="NPU required")
@pytest.mark.parametrize("full_precision", [True, False], ids=["full", "output-only"])
@pytest.mark.parametrize("buffered", [False, True], ids=["allocate", "reuse"])
@torch.no_grad()
def test_npu_fp32_logits(full_precision: bool, buffered: bool) -> None:
    """Keep distinct greedy scores when CUDA compatibility aliases are active."""
    config = SimpleNamespace(
        vocab_size=2,
        enable_lm_head_fp32=full_precision,
        enable_lm_head_output_fp32=not full_precision,
    )
    with use_context(create_context(ServerArgs(model_path="dummy"), role="test")):
        processor = LogitsProcessor(config, skip_all_gather=True)
    head = nn.Linear(2, 2, bias=False, device="npu", dtype=torch.bfloat16)
    head.weight.copy_(torch.tensor([[1.0, 1 / 1024], [1.0, 1 / 512]]))
    hidden = torch.ones((1, 2), dtype=torch.bfloat16, device="npu")
    out = (
        torch.full((1, 2), float("nan"), dtype=torch.float32, device="npu")
        if buffered
        else None
    )
    with (
        patch.object(
            torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
        ),
        patch.object(torch, "mm", wraps=torch.mm) as matrix_multiply,
    ):
        logits = processor._compute_lm_head(hidden, head, out=out)
        scratch = processor.lm_head_scratch_bytes(hidden, head)
    assert scratch == (
        head.weight.numel() * torch.float32.itemsize,
        hidden.shape[-1] * torch.float32.itemsize,
    )
    assert all(
        "out_dtype" not in call.kwargs for call in matrix_multiply.call_args_list
    )
    expected = torch.tensor([[1 + 1 / 1024, 1 + 1 / 512]], dtype=torch.float32)
    torch.testing.assert_close(logits.cpu(), expected, rtol=0, atol=0)
    assert logits.dtype == torch.float32
    if out is not None:
        assert logits.data_ptr() == out.data_ptr()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
