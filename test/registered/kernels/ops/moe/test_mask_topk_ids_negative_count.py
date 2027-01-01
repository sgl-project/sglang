"""Regression tests for ``mask_topk_ids`` with a negative pad count.

A negative ``num_token_non_padded`` is invalid metadata, not a sentinel: every
producer clamps or derives a non-negative count, and ``None`` disables masking.
The kernel must reject it instead of casting it to ``UINT32_MAX`` and silently
leaving every row unmasked.
"""

import subprocess
import sys
import textwrap

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="mask_topk_ids is a CUDA kernel"
)


def test_negative_cpu_count_raises_before_launch() -> None:
    """The host-resident scalar path can and must fail synchronously."""
    from sglang.kernels.ops.moe.dsv4 import mask_topk_ids

    topk_ids = torch.arange(4 * 6, device="cuda", dtype=torch.int32).reshape(4, 6)
    ntn = torch.tensor([-1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match=r"must be in \[0, num_tokens\]"):
        mask_topk_ids(topk_ids, ntn)


def test_negative_cuda_count_fails_device_guard() -> None:
    """A CUDA-resident scalar is checked on device (no host sync) and traps.

    Run in a subprocess because the device-side trap poisons the CUDA context.
    """
    script = textwrap.dedent(
        """
        import torch
        from sglang.kernels.ops.moe.dsv4 import mask_topk_ids

        topk_ids = torch.arange(4 * 6, device="cuda", dtype=torch.int32).reshape(4, 6)
        ntn = torch.tensor([-1], device="cuda", dtype=torch.int32)
        mask_topk_ids(topk_ids, ntn)
        torch.cuda.synchronize()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode != 0, (
        "negative CUDA num_token_non_padded was accepted silently\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "CUDA error" in proc.stderr or "device-side assert" in proc.stderr, (
        f"expected a CUDA device failure, got:\nstderr:\n{proc.stderr}"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
