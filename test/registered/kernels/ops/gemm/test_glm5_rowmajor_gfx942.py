"""gfx942's row-major BF16 launches at GLM-5.4's TP2, TP4 and TP8 decode shapes: each against an FP32 reference, the
linear layers' dispatch between them and the default GEMM, and that only this model turns them on."""

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

# (N, K) and the most rows its launches take.
SHAPES = {
    (2624, 6144): 32,
    (8192, 2048): 32,
    (4096, 2048): 32,
    (2048, 2048): 16,
    (6144, 4096): 32,
    (6144, 2048): 16,
    (2048, 6144): 32,
    (1024, 6144): 32,
    (512, 6144): 32,
    (6144, 512): 32,
    (6144, 256): 32,
}


@pytest.fixture(autouse=True, scope="module")
def _gfx942_only():
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        pytest.skip("requires gfx942")


def _bf16(*shape, seed: int, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=g) * scale).to(torch.bfloat16)


@pytest.fixture
def _fresh_tables(monkeypatch):
    """The launch tables and registered shapes of a process that has not built GLM-5.4."""
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
    from sglang.srt.layers.quantization import unquant

    glm5_keys = gemm._GFX942_GLM5_ROW_MAJOR
    table = {k: v for k, v in gemm.ROW_MAJOR.items() if k not in glm5_keys}
    monkeypatch.setattr(gemm, "ROW_MAJOR", table)
    monkeypatch.setattr(gemm, "ROW_MAJOR_ROT", dict(gemm.ROW_MAJOR_ROT))
    monkeypatch.setattr(unquant, "_gfx950_rowmajor_weight_shapes", set())


def test_only_glm5_at_hidden_6144_enables_its_launches(_fresh_tables):
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
    from sglang.srt.models import glm5_next

    # (8192, 2048) is Muse's O projection too, whose launches are always there.
    operands = [
        (_bf16(8, k, seed=0), _bf16(n, k, seed=1))
        for n, k in SHAPES
        if (n, k) != (8192, 2048)
    ]
    assert not any(gemm.rowmajor_gemm_applies(x, w) for x, w in operands)
    glm5_next._enable_gfx942_rowmajor_launches(4096)
    assert not any(gemm.rowmajor_gemm_applies(x, w) for x, w in operands)
    glm5_next._enable_gfx942_rowmajor_launches(6144)
    assert all(gemm.rowmajor_gemm_applies(x, w) for x, w in operands)
    assert not any(gemm.rowmajor_gemm_applies(x.cpu(), w.cpu()) for x, w in operands)


@pytest.mark.parametrize("shape", SHAPES)
def test_registered_layers_run_the_launches(shape, monkeypatch, _fresh_tables):
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.models import glm5_next

    assert set(glm5_next._GFX942_ROWMAJOR_LINEAR_SHAPES) == set(SHAPES)
    glm5_next._enable_gfx942_rowmajor_launches(6144)
    calls, run = [], unquant.rowmajor_gemm

    def record(x, weight):
        calls.append(x.shape[0])
        return run(x, weight)

    monkeypatch.setattr(unquant, "rowmajor_gemm", record)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(_bf16(*shape, seed=1, scale=0.02), False)
    method = unquant.UnquantizedLinearMethod()
    method.process_weights_after_loading(layer)
    rows = (1, 2, 7, 16, 17, 25, 32, 33, 64)
    for m in rows:
        x = _bf16(m, shape[1], seed=m)
        want = x.float() @ layer.weight.float().T
        got = method.apply(layer, x)
        assert got.dtype == torch.bfloat16 and got.shape == want.shape
        error = (got.float() - want).norm() / want.norm()
        assert error < 3e-3, m  # BF16 rounding of the output
    assert calls == [m for m in rows if m <= SHAPES[shape]]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
