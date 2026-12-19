"""Row counts (tokens x heads) of any class that take one ROWS_PER_BLOCK reuse one
variant of the FLA gated RMSNorm, so a new batch size compiles nothing."""

import sys
from collections import defaultdict

import pytest
import torch

from sglang.kernels.ops.attention.fla import layernorm_gated
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: the HIP Triton backend's integer specialization, and level
# boundaries that follow the CU count of the AMD GPU.
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_HEAD_DIM = 128


@pytest.fixture
def compiled_variants(monkeypatch):
    """The kernel's compiled variants on this GPU, starting from none."""
    kernel = layernorm_gated._layer_norm_fwd_1pass_kernel
    monkeypatch.setattr(kernel, "device_caches", defaultdict(kernel.create_binder))
    return lambda: kernel.device_caches[torch.cuda.current_device()][0]


def _check_norm(x, z, weight, activation):
    out = layernorm_gated.rms_norm_gated(
        x=x, weight=weight, bias=None, z=z, is_rms_norm=True, activation=activation
    )
    expected = layernorm_gated.rms_norm_ref(
        x, weight, None, z=z.reshape_as(x), activation=activation
    )
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@torch.inference_mode()
def test_row_count_alignment_adds_no_variant(compiled_variants):
    torch.manual_seed(0)
    device = torch.device("cuda")
    weight = torch.randn(_HEAD_DIM, device=device, dtype=torch.bfloat16)
    row_counts = (1, 16, 17, 32, 33)
    # All of them take one ROWS_PER_BLOCK, so they differ only in M.
    assert (
        len({layernorm_gated.calc_rows_per_block(m, device) for m in row_counts}) == 1
    )
    for i, rows in enumerate(row_counts):
        x, z = torch.randn(2, rows, _HEAD_DIM, device=device, dtype=torch.bfloat16)
        _check_norm(x, z, weight, "swish")
        if i == 0:
            variants = len(compiled_variants())
        assert len(compiled_variants()) == variants, f"{rows} rows compiled a variant"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
