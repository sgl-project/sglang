"""SGLANG_OPT_INKLING2_ROCM_EXPERT_TILES: off gfx950 the expert GEMM takes MI300X-swept
tile shapes (GFX942_TILES) with default_config's block height and K split, so its
output must stay bitwise equal."""

import os
import subprocess
import sys

import pytest
import torch
import triton

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")
register_amd_ci(est_time=150, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=150, suite="base-b-test-1-gpu-small-amd")

_ON_ROCM = torch.cuda.is_available() and torch.version.hip is not None

_FLAG = """
from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
assert experts_hip.EXPERT_TILES == {expected}, experts_hip.EXPERT_TILES
"""


@pytest.mark.skipif(_ON_ROCM, reason="CPU check of the flag plumbing")
@pytest.mark.parametrize("value", ["0", "1"])
def test_flag_reads_env(value):
    replay = subprocess.run(
        [sys.executable, "-c", _FLAG.format(expected=value == "1")],
        env={**os.environ, "SGLANG_OPT_INKLING2_ROCM_EXPERT_TILES": value},
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stderr[-3000:]


@pytest.mark.parametrize("width", [4608, 2304, 1024])
@pytest.mark.parametrize("out_size", [4608, 512, 384])
def test_tiles_keep_block_height_and_k_split(width, out_size):
    """Every table entry, at the K split expert_gemm derives from default_config,
    keeps bm and split_k and only takes tiles that divide the problem."""
    from sglang.kernels.ops.moe.inkling2_experts_hip import GFX942_TILES, gfx942_tile

    for (nvfp4, default), (bn, bk, _, _) in GFX942_TILES.items():
        tiles = width // default.bk
        split = max(s for s in range(1, default.split_k + 1) if tiles % s == 0)
        cfg = default._replace(split_k=split)
        new = gfx942_tile(default, cfg, nvfp4, width, out_size)
        assert (new.bm, new.split_k) == (cfg.bm, cfg.split_k)
        if out_size % bn == 0 and (width // split) % bk == 0:
            assert (new.bn, new.bk) == (bn, bk)
        else:
            assert new == cfg
    some = next(iter(GFX942_TILES))
    assert gfx942_tile(some[1], some[1], not some[0], width, out_size) == some[1]


_LDS_LIMIT = 65536  # gfx942 (MI300X / MI325X) LDS per workgroup


def _software_kernel():
    """_grouped_dequant_gemm rebuilt without NATIVE_CVT (the tile gfx942 runs)."""
    import types

    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    fn = experts_hip._grouped_dequant_gemm.fn
    software = dict(fn.__globals__, NATIVE_CVT=tl.constexpr(False))
    kernel = types.FunctionType(fn.__code__, software)
    kernel.__annotations__ = fn.__annotations__
    return triton.jit(kernel)


def _compile_gfx942(kernel, types, consts, warps, stages):
    """Offline (no GPU) compile for gfx942 -> LDS bytes; skips where Triton's AMD
    backend cannot build (no ld.lld)."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    types = dict(
        types, Offsets="*i32", Dst2Src="*i32", Schedule="*i32", rows="i32", N="i32"
    )
    sig, cexp, attrs = {}, {}, {}
    for i, name in enumerate(kernel.arg_names):
        if name in consts:
            sig[name], cexp[(i,)] = "constexpr", consts[name]
        else:
            sig[name] = types[name]
            if types[name].startswith("*"):
                attrs[(i,)] = [["tt.divisibility", 16]]
    try:
        k = triton.compile(
            ASTSource(kernel, sig, cexp, attrs),
            target=GPUTarget("hip", "gfx942", 64),
            options={"num_warps": warps, "num_stages": stages},
        )
    except (RuntimeError, FileNotFoundError, ImportError) as e:
        pytest.skip(f"Triton cannot compile for gfx942 here: {e}")
    return k.metadata.shared


@pytest.mark.parametrize("width", [4608, 2304])
def test_tiles_fit_gfx942_lds(width):
    """Every GFX942_TILES entry, at Inkling-2-Small's w13 / w2 widths, compiles for
    gfx942 within its 64 KB LDS."""
    from sglang.kernels.ops.moe.inkling2_experts_hip import GFX942_TILES

    kernel = _software_kernel()
    for (nvfp4, default), (bn, bk, warps, stages) in GFX942_TILES.items():
        tiles = width // default.bk
        split = max(s for s in range(1, default.split_k + 1) if tiles % s == 0)
        types = dict(
            X="*bf16",
            W="*u8" if nvfp4 else "*fp8e4nv",
            WS="*fp8e4nv" if nvfp4 else "*u8",
            Y="*fp32" if nvfp4 or split > 1 else "*bf16",
        )
        consts = dict(
            K=width, GATHER_DIV=8, NVFP4=nvfp4, MFMA_ORDER=False, BM=default.bm,
            BN=bn, BK=bk, K_SPLIT=width // split,
        )  # fmt: skip
        lds = _compile_gfx942(kernel, types, consts, warps, stages)
        assert lds <= _LDS_LIMIT, (nvfp4, default, bn, bk, warps, stages, lds)


class _Launches:
    """_grouped_dequant_gemm that records each launch's (BM, BN, BK, warps, stages)."""

    def __init__(self, kernel):
        self.kernel, self.configs = kernel, []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            bound = dict(zip(self.kernel.arg_names, args))
            self.configs.append(
                (bound["BM"], bound["BN"], bound["BK"], kwargs["num_warps"],
                 kwargs["num_stages"])
            )  # fmt: skip
            return self.kernel[grid](*args, **kwargs)

        return launch


def _software_dequant_gemm(monkeypatch):
    """expert_gemm with _grouped_dequant_gemm rebuilt without NATIVE_CVT (the tile
    gfx942 runs), so gfx950 runners test it too; returns its launch recorder."""
    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    launches = _Launches(_software_kernel())
    monkeypatch.setattr(experts_hip, "_grouped_dequant_gemm", launches)
    monkeypatch.setattr(experts_hip, "NATIVE_CVT", tl.constexpr(False))
    return launches


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
# 64 experts: 1 token -> split-K 6; 24 -> 192 rows; 100 -> 800 rows (split 2);
# 400 -> 50 rows per expert; 600 -> 75 rows per expert (prefill tile)
@pytest.mark.parametrize("tokens", [1, 24, 100, 400, 600])
@pytest.mark.parametrize("gather", [8, 1])
# 384: not a multiple of the prefill entries' BN 256 -> default tile
@pytest.mark.parametrize("n", [512, 384])
def test_expert_gemm_gfx942_tiles_bitwise(monkeypatch, fmt, tokens, gather, n):
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling2_experts_hip import GFX942_TILES

    launches = _software_dequant_gemm(monkeypatch)
    torch.manual_seed(tokens + gather)
    nexp, k, top_k, start, num_experts = 16, 1024, 8, 16, 64
    nvfp4 = fmt == "nvfp4"
    if nvfp4:
        w = torch.randint(0, 256, (nexp, n, k // 2), device="cuda", dtype=torch.uint8)
        s = (torch.rand(nexp, n, k // 16, device="cuda") * 2 + 0.25).to(
            torch.float8_e4m3fn
        )
    else:
        w = (torch.randn(nexp, n, k, device="cuda") * 8).to(torch.float8_e4m3fn)
        s = torch.randint(
            120, 130, (nexp, n, k // 32), device="cuda", dtype=torch.uint8
        )
    rows = tokens * top_k
    x = torch.randn(rows // gather, k, device="cuda", dtype=torch.bfloat16) * 2
    xq = (
        experts_sm90.fake_quantize(x, experts_hip.activation_dtype(w.dtype))[0]
        if nvfp4
        else experts_sm90.fake_quantize_mxfp8(x)
    )
    ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    route = experts_hip.route(ids.flatten(), start, nexp, num_experts)
    flat = ids.flatten()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    out_dtype = torch.float32 if nvfp4 else torch.bfloat16
    results = []
    for tiles in (False, True):
        monkeypatch.setattr(experts_hip, "EXPERT_TILES", tiles)
        out = experts_hip.expert_gemm(
            xq, w, s, route, n, gather, out_dtype, rows, num_experts=num_experts
        )
        results.append(out[:, local].float())
    assert results[0].shape == results[1].shape
    assert torch.equal(results[0].view(torch.int32), results[1].view(torch.int32))

    # The flag-on launch took GFX942_TILES' tile, or the default where it does not
    # divide the problem.
    default = experts_hip.default_config(rows, num_experts, nvfp4)
    split = max(s for s in range(1, default.split_k + 1) if (k // default.bk) % s == 0)
    plain = (default.bm, default.bn, default.bk, default.warps, default.stages)
    want, tile = plain, GFX942_TILES.get((nvfp4, default))
    if tile is not None and n % tile[0] == 0 and (k // split) % tile[1] == 0:
        want = (default.bm, *tile)
    assert launches.configs == [plain, want], launches.configs
    if tokens == 600:
        assert (want == plain) == (n == 384), want


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
