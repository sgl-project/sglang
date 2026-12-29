"""gfx942's row-major BF16 launches at the TP4 decode shapes of Muse Spark and its DFlash2 draft
(bf16_tiled_small_m_gemm): every launch against an FP32 reference, the convolution over split-K partials, the joint
router + pooler GEMM against the separate one, the linear layers' dispatch, CUDA-graph replay, and the
batch-invariant mode, which must not use them."""

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

QKV, O_PROJ, UNPOOLER = (4608, 8192), (8192, 2048), (8192, 4096)
# The draft's MLP down and gate/up projections, its convolution coefficients and its stacked context K/V.
DRAFT_DOWN, DRAFT_GATE_UP, DRAFT_CONV = (8192, 7168), (14336, 8192), (2048, 8192)
DRAFT_KV = (2560, 8192)


@pytest.fixture(autouse=True, scope="module")
def _gfx942_only():
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        pytest.skip("requires gfx942")


def _bf16(*shape, seed: int, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=g) * scale).to(torch.bfloat16)


def _error(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.float() - want).norm() / want.norm())


@pytest.mark.parametrize(
    "shape,rows",
    [(QKV, m) for m in (1, 7, 16, 17, 32)]
    + [(O_PROJ, m) for m in (1, 7, 16, 17, 32)]
    + [(UNPOOLER, m) for m in (17, 25, 32)]
    + [(DRAFT_DOWN, m) for m in (1, 8, 16, 17, 32)]
    + [(DRAFT_GATE_UP, m) for m in (1, 8, 16, 17, 32)]
    + [(DRAFT_CONV, m) for m in (1, 8, 16, 17, 32, 33, 64)]
    + [(DRAFT_KV, m) for m in (1, 16, 17, 32, 33, 64, 65, 128)],
)
def test_launch_matches_an_fp32_reference(shape, rows):
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm

    n, k = shape
    weight, x = _bf16(n, k, seed=1, scale=0.02), _bf16(rows, k, seed=rows)
    assert gemm.rowmajor_gemm_applies(x, weight)
    want = x.float() @ weight.float().T
    out = gemm.rowmajor_gemm(x, weight)
    assert out.dtype == torch.bfloat16 and out.shape == (rows, n)
    assert _error(out, want) < 3e-3  # BF16 rounding of the output
    partials = gemm.rowmajor_gemm_partials(x, weight)
    split = gemm.rowmajor_gemm_partials_split(rows, n, k)
    if split == 1:  # no partials: the BF16 output itself
        assert torch.equal(partials, out)
    else:
        assert partials.shape == (split, rows, n)
        assert _error(partials.sum(0), want) < 1e-5


# A launch that does not divide N or K skips its last rows or columns of the weight.
def test_every_launch_covers_the_weight():
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm

    assert not [
        key
        for key, (block_n, block_k, split_k, *_) in gemm.ROW_MAJOR.items()
        if key[0] % block_n or key[1] % (block_k * split_k)
    ]


@pytest.mark.parametrize("rows", [1, 16, 17, 33, 64])
def test_convolution_sums_the_split_k_partials(rows):
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
    from sglang.kernels.ops.speculative.dflash_grouped_conv import conv_prepare

    n, k = DRAFT_CONV
    weight, x = _bf16(n, k, seed=1, scale=0.02), _bf16(rows, k, seed=rows)
    partials = gemm.rowmajor_gemm_partials(x, weight)
    assert partials.dim() == 3
    base, layout = _bf16(2, k, seed=7), dict(block_size=8, taps=2, num_groups=k // 16)
    got = conv_prepare(partials, x, base, **layout)
    want = conv_prepare(gemm.rowmajor_gemm(x, weight), x, base, **layout)
    for a, b in zip(got, want, strict=True):
        assert torch.equal(a, b)


# gfx950's launches of the draft's shapes are gone: only gfx942's own run.
@pytest.mark.parametrize(
    "shape,rows",
    [(DRAFT_DOWN, 33), (DRAFT_GATE_UP, 33), (DRAFT_CONV, 65), (DRAFT_KV, 129)],
)
def test_draft_shapes_stop_at_their_last_launch(shape, rows):
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm

    weight, x = _bf16(*shape, seed=1), _bf16(rows, shape[1], seed=2)
    assert gemm.rowmajor_gemm_applies(x[:-1], weight)
    assert not gemm.rowmajor_gemm_applies(x, weight)


@pytest.mark.parametrize("rows", [1, 2, 7, 8, 9, 15, 16, 17, 24, 31, 32])
def test_joint_router_pooler_matches_the_separate_gemms(rows):
    from sglang.kernels.ops.moe import router_pooler_topk as rp

    g = torch.Generator(device="cuda").manual_seed(3)
    router = torch.randn((8192, 256), device="cuda", generator=g) * 0.02
    pooler, x = _bf16(4096, 8192, seed=4, scale=0.02), _bf16(rows, 8192, seed=rows)
    bias = torch.randn(256, device="cuda", generator=g) * 0.01
    norm = 1.0 + _bf16(4096, seed=6, scale=0.05)
    packed = rp.pack_joint_router_pooler_weight(router, pooler)
    assert rp.joint_router_pooler_applies(x, packed)
    args = bias, norm, 1.0, 1.0, 1e-6
    scores, ids, y = rp.joint_router_pooler_topk(x, packed, *args)[:3]
    want_scores, want_ids, want_y = rp.router_pooler_topk(x, router, pooler, *args)[:3]
    assert torch.equal(ids, want_ids)
    assert _error(scores, want_scores.float()) < 1e-5
    assert _error(y, want_y.float()) < 3e-3


@pytest.mark.parametrize("shape", [QKV, O_PROJ, DRAFT_DOWN, DRAFT_GATE_UP])
def test_linear_layers_use_the_launches_up_to_32_rows(shape, monkeypatch):
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.models import dflash
    from sglang.srt.rocm_muse_spark import model as muse

    monkeypatch.setattr(unquant, "_gfx950_rowmajor_weight_shapes", set())
    unquant.register_gfx950_unquantized_gemm_shapes(
        rowmajor_weights=(
            *muse._GFX942_ROWMAJOR_LINEAR_SHAPES,
            *dflash._GFX942_ROWMAJOR_WEIGHTS,
        )
    )
    calls, run = [], unquant.rowmajor_gemm

    def record(x, weight):
        calls.append(x.shape[0])
        return run(x, weight)

    monkeypatch.setattr(unquant, "rowmajor_gemm", record)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(_bf16(*shape, seed=5, scale=0.02), False)
    method = unquant.UnquantizedLinearMethod()
    method.process_weights_after_loading(layer)
    for rows in (1, 16, 17, 32, 33, 64):
        x = _bf16(rows, shape[1], seed=rows)
        out = method.apply(layer, x)
        assert _error(out, x.float() @ layer.weight.float().T) < 3e-3
    assert calls == [1, 16, 17, 32]


@pytest.mark.parametrize(
    "shape,rows",
    [(QKV, 8), (O_PROJ, 17), (UNPOOLER, 32), (DRAFT_CONV, 64), (DRAFT_KV, 8)],
)
def test_graph_replay_runs_the_launch_on_new_data(shape, rows):
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm

    weight, x = _bf16(*shape, seed=1, scale=0.02), _bf16(rows, shape[1], seed=2)
    gemm.rowmajor_gemm(x, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = gemm.rowmajor_gemm(x, weight)
    x.copy_(_bf16(rows, shape[1], seed=3))
    graph.replay()
    assert torch.equal(out, gemm.rowmajor_gemm(x, weight))


def test_batch_invariant_mode_does_not_use_the_launches(monkeypatch):
    from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
    from sglang.kernels.ops.moe import router_pooler_topk as rp

    shapes = (QKV, O_PROJ, DRAFT_DOWN, DRAFT_GATE_UP, DRAFT_CONV, DRAFT_KV)
    cases = [(shape, m) for shape in shapes for m in (1, 16, 17, 32)]
    cases.append((UNPOOLER, 32))
    operands = [(_bf16(m, s[1], seed=m), _bf16(*s, seed=1)) for s, m in cases]
    assert all(gemm.rowmajor_gemm_applies(x, w) for x, w in operands)
    monkeypatch.setattr(gemm, "is_batch_invariant_mode_enabled", lambda: True)
    assert not any(gemm.rowmajor_gemm_applies(x, w) for x, w in operands)
    x, packed = operands[0]
    assert x.shape[0] == 1 and not rp.joint_router_pooler_applies(x, packed)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
