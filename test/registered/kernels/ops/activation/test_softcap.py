"""Regression tests for softcap kernels with more than 65535 rows.

CUDA caps grid axis 1 at 65535, so the row count must live on axis 0.
Before the fix, non-contiguous logits (or gathered logits) with >= 65536
rows failed to launch with "Triton Error [CUDA]: invalid argument".
"""

import pytest
import torch

from sglang.kernels.ops.activation.softcap import (
    gathered_softcap_logits,
    softcap_inplace_logits,
    softcap_to_float32_logits,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

SOFTCAP = 30.0
ROWS = 65536  # one past the grid axis-1 limit


def _reference(x):
    return SOFTCAP * torch.tanh(x.float() / SOFTCAP)


def test_softcap_inplace_non_contiguous_many_rows():
    torch.manual_seed(0)
    base = torch.randn(ROWS, 2048, device="cuda", dtype=torch.bfloat16)
    x = base[:, :1024]
    assert not x.is_contiguous()
    expected = _reference(x)
    softcap_inplace_logits(x, SOFTCAP)
    torch.testing.assert_close(x.float(), expected, rtol=1e-2, atol=2e-2)


def test_softcap_to_float32_many_rows():
    torch.manual_seed(0)
    base = torch.randn(ROWS, 2048, device="cuda", dtype=torch.bfloat16)
    x = base[:, :1024]
    expected = _reference(x)
    out = torch.empty(ROWS, 1024, device="cuda", dtype=torch.float32)
    softcap_to_float32_logits(x, SOFTCAP, out)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=2e-2)


def test_gathered_softcap_many_rows():
    torch.manual_seed(0)
    gathered = torch.randn(2, ROWS, 512, device="cuda", dtype=torch.bfloat16)
    expected = _reference(torch.cat([gathered[0], gathered[1]], dim=1))
    out = torch.empty(ROWS, 1024, device="cuda", dtype=torch.float32)
    gathered_softcap_logits(gathered, SOFTCAP, out)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=2e-2)


def test_softcap_small_still_correct():
    torch.manual_seed(0)
    x = torch.randn(37, 1500, device="cuda", dtype=torch.bfloat16)
    expected = _reference(x)
    softcap_inplace_logits(x, SOFTCAP)
    torch.testing.assert_close(x.float(), expected, rtol=1e-2, atol=2e-2)
