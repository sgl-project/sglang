"""A launch configuration of the FLA gated RMSNorm compiles and loads all its variants
at its first launch, so a row count first seen while serving compiles nothing."""

import sys
from collections import defaultdict

import pytest
import torch

from sglang.kernels.ops.attention.fla import layernorm_gated
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: HIP Triton compiles and loads the warmed levels, and the level
# boundaries follow the CU count of the AMD GPU.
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


def _gate(layout, tokens, heads, device):
    if layout == "2d":
        return torch.randn(
            tokens * heads, _HEAD_DIM, device=device, dtype=torch.bfloat16
        )
    # A column slice of a fused projection, as the Qwen3.5 GDN prefill passes it.
    proj = torch.randn(
        tokens, 2 * heads * _HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    return proj[:, heads * _HEAD_DIM :].unflatten(-1, (heads, _HEAD_DIM))


@pytest.mark.parametrize("gate_layout", ["2d", "3d_strided"])
@torch.inference_mode()
def test_first_launch_compiles_every_rows_per_block(compiled_variants, gate_layout):
    torch.manual_seed(0)
    device = torch.device("cuda")
    heads = 16
    weight = torch.randn(_HEAD_DIM, device=device, dtype=torch.bfloat16)
    sm_count = layernorm_gated._get_sm_count(device)
    token_counts = (1, 2 * sm_count // heads + 1, 4 * sm_count // heads + 1)
    levels = [
        layernorm_gated.calc_rows_per_block(tokens * heads, device)
        for tokens in token_counts
    ]
    assert levels == [1, 2, layernorm_gated.MAX_ROWS_PER_BLOCK]
    for i, tokens in enumerate(token_counts):
        x = torch.randn(tokens * heads, _HEAD_DIM, device=device, dtype=torch.bfloat16)
        _check_norm(x, _gate(gate_layout, tokens, heads, device), weight, "sigmoid")
        if i == 0:
            variants = len(compiled_variants())
            # Loaded too: a module load while serving stalls like a compile.
            assert all(k.module is not None for k in compiled_variants().values())
        assert len(compiled_variants()) == variants, f"{tokens} tokens compiled a level"


@torch.inference_mode()
def test_fixed_rows_per_block_compiles_one_level(compiled_variants, monkeypatch):
    # Batch-invariant mode launches every row count at one level.
    monkeypatch.setattr(
        layernorm_gated, "is_batch_invariant_mode_enabled", lambda: True
    )
    torch.manual_seed(0)
    x, z = torch.randn(2, 16, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    _check_norm(x, z, weight, "swish")
    assert len(compiled_variants()) == 1
    # The same variant's next launch without the mode still compiles the others.
    monkeypatch.setattr(
        layernorm_gated, "is_batch_invariant_mode_enabled", lambda: False
    )
    rows = 4 * layernorm_gated._get_sm_count(x.device) + 1
    assert layernorm_gated.calc_rows_per_block(rows, x.device) == (
        layernorm_gated.MAX_ROWS_PER_BLOCK
    )
    x, z = torch.randn(2, rows, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    _check_norm(x, z, weight, "swish")
    variants = len(compiled_variants())
    assert variants > 1
    _check_norm(x[:16], z[:16], weight, "swish")
    assert len(compiled_variants()) == variants, "16 rows compiled a level"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
