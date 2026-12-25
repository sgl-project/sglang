from __future__ import annotations

import sys
from typing import Tuple

import pytest
import torch
import triton

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.deepseek_v4.compress import CompressChecks

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

# c128 input row layout: | kv | score |  each [head_dim]
HEAD_DIM = 512
RATIO = 128
ATOL = 5e-3
RTOL = 5e-3


def _gt_compress(
    kv_score_input_cpu: torch.Tensor,  # [num_q, head_dim*2]
    ape_cpu: torch.Tensor,  # [128, head_dim]
    P: int,
    head_dim: int,
) -> torch.Tensor:
    """fp64 reference for compress event at ragged position ``P`` (P % 128 == 127)."""
    lo = P - (RATIO - 1)
    kv = kv_score_input_cpu[lo : P + 1, :head_dim].double()
    sc = kv_score_input_cpu[lo : P + 1, head_dim:].double()
    return ((kv * (sc + ape_cpu.double()).softmax(dim=0)).sum(dim=0)).float()


def _make_inputs(
    num_q: int, head_dim: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    kv_score_input_cpu = torch.randn(
        num_q, head_dim * 2, generator=g, dtype=torch.float32
    )
    ape_cpu = torch.randn(RATIO, head_dim, generator=g, dtype=torch.float32)
    return kv_score_input_cpu, ape_cpu


_CHECKS = CompressChecks(
    ratio=RATIO,
    head_dim=HEAD_DIM,
    make_inputs=_make_inputs,
    reference=_gt_compress,
    atol=ATOL,
    rtol=RTOL,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["legacy", "paged"])
@pytest.mark.parametrize("seq_len", [128, 256, 512])
def test_prefill_no_context(mode: str, seq_len: int) -> None:
    """Single-shot prefill, no prefix. Every compress event must match fp64 GT."""
    kv_in_cpu, ape_cpu, out = _CHECKS.prefill(mode, [(seq_len, seq_len)], seed=seq_len)
    for plan_id, P in enumerate(range(RATIO - 1, seq_len, RATIO)):
        gt = _gt_compress(kv_in_cpu, ape_cpu, P=P, head_dim=HEAD_DIM)
        triton.testing.assert_close(out[plan_id].cpu(), gt, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("mode", ["legacy", "paged"])
@pytest.mark.parametrize("prefix_len", [0, 128, 256])
def test_prefill_then_decode(mode: str, prefix_len: int) -> None:
    """Prefill ``prefix_len`` tokens, then decode through to the next 128 boundary."""
    final_out, gt = _CHECKS.decode(mode, prefix_len)
    assert final_out is not None
    triton.testing.assert_close(final_out[0].cpu(), gt, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("mode", ["legacy", "paged"])
@pytest.mark.parametrize("prefix_len", [128, 120, 256])
@pytest.mark.parametrize("extend_len", [128, 256])
def test_prefill_then_extend(mode: str, prefix_len: int, extend_len: int) -> None:
    """Prefill once, then a second prefill that extends across compress event(s).

    A prefix that is not a multiple of the ratio (e.g. 120) makes the first
    compress event land at extend index j < window_size, so its buffer_len is
    nonzero (window_size - min(j+1, window_size)) and the overlap must be read
    out of the state buffer. Every compress event in the extend is checked.
    """
    _CHECKS.check_extend(mode, prefix_len, extend_len)


@pytest.mark.parametrize("mode", ["legacy", "paged"])
def test_prefill_multibatch(mode: str) -> None:
    """Multi-batch prefill, each batch ending at a different chunk count."""
    seq_extend = [(128, 128), (256, 256), (384, 384)]
    _CHECKS.check_multibatch(mode, seq_extend)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
