"""SGLANG_OPT_INKLING2_ROCM_ENCODED_EXPERTS: off gfx950 NVFP4 experts load re-encoded
(experts_hip.encode_nvfp4) and the expert GEMM dequantizes them with a few integer
ops into an FP16 MMA. The encoding must round-trip, and the GEMM must stay bitwise the
plain software NVFP4 GEMM."""

import os
import subprocess
import sys

import pytest
import torch
import triton

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

_ON_ROCM = torch.cuda.is_available() and torch.version.hip is not None


def _decode(encoded):
    """Reference decode of encode_nvfp4's bytes -> (..., k) e2m1 codes."""
    w = encoded.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    values = []
    for v in (0, 1):  # first / second value of each pair
        h = (w >> (16 * v)) & 0xFFFF
        pairs = [
            ((h >> 9) & 7) | (((h >> 15) & 1) << 3),
            h & 0xF,
            (h >> 4) & 0xF,
            ((h >> 12) & 7) | (((h >> 8) & 1) << 3),
        ]
        values.append(torch.stack(pairs, -1))
    codes = torch.stack(values, -1)  # [..., word, pair, value]: k = 8 word + 2 pair + v
    return codes.reshape(*encoded.shape[:-1], encoded.shape[-1] * 2)


def test_encoding_round_trips():
    from sglang.kernels.ops.moe.inkling2_experts_hip import encode_nvfp4

    torch.manual_seed(0)
    w = torch.randint(0, 256, (3, 64, 512), dtype=torch.uint8)
    codes = torch.stack([w & 0xF, w >> 4], -1).reshape(3, 64, 1024).to(torch.int64)
    encoded = encode_nvfp4(w)
    assert encoded.shape == w.shape and encoded.dtype == torch.uint8
    assert torch.equal(_decode(encoded), codes)
    # one expert at a time, as the loader's reorder hook applies it
    assert torch.equal(encode_nvfp4(w[1:2])[0], encoded[1])


_LOADER = """
from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
from sglang.srt.models.inkling_common import inkling2_moe_hip

assert experts_hip.ENCODED == {on}
weight, scale = inkling2_moe_hip.mfma_reorders((8, 512, 1024), nvfp4=True)
assert (weight is experts_hip.encode_nvfp4) == {on}, weight
assert inkling2_moe_hip.mfma_reorders((8, 512, 1024), nvfp4=False) == (None, None)
"""


@pytest.mark.skipif(_ON_ROCM, reason="CPU check of the flag plumbing")
@pytest.mark.parametrize("value", ["0", "1"])
def test_loader_encodes_only_nvfp4(value):
    replay = subprocess.run(
        [sys.executable, "-c", _LOADER.format(on=value == "1")],
        env={**os.environ, "SGLANG_OPT_INKLING2_ROCM_ENCODED_EXPERTS": value},
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stderr[-3000:]


@pytest.mark.parametrize("width", [4608, 2304, 1024])
@pytest.mark.parametrize("out_size", [4608, 384])
def test_encoded_tiles_keep_block_height_and_k_split(width, out_size):
    from sglang.kernels.ops.moe.inkling2_experts_hip import ENCODED_TILES, encoded_tile

    fallbacks = 0
    for default, (bn, bk, warps, stages) in ENCODED_TILES.items():
        tiles = width // default.bk
        split = max(s for s in range(1, default.split_k + 1) if tiles % s == 0)
        cfg = default._replace(split_k=split)
        new = encoded_tile(default, cfg, width, out_size)
        assert (new.bm, new.split_k) == (cfg.bm, cfg.split_k)
        if out_size % bn or (width // split) % bk:
            assert new == cfg
            fallbacks += 1
        else:
            assert new == cfg._replace(bn=bn, bk=bk, warps=warps, stages=stages)
    # 384 is not a multiple of the prefill entry's BN 256
    assert fallbacks >= (out_size == 384)


class _Rec:
    """Stand-in module for Inkling2Experts._load_shard (EP1 / TP1)."""


def test_reload_re_encodes_and_direct_update_is_refused():
    """A load_weights reload (update_weights_from_tensor / _from_distributed / _from_disk)
    re-encodes the new raw bytes; load_format="direct" would copy raw bytes into the
    encoded buffer, so it is refused with a clear error."""
    from torch import nn

    from sglang.kernels.ops.moe.inkling2_experts_hip import encode_nvfp4
    from sglang.srt.model_executor.model_runner_components import weight_updater
    from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Experts

    experts = nn.Module()
    experts.ep_size = experts.tp_size = 1
    experts.ep_rank = experts.tp_rank = 0
    param = nn.Parameter(
        torch.empty(3, 64, 256, dtype=torch.uint8), requires_grad=False
    )
    experts.register_parameter("weight", param)
    experts.register_parameter("bias", nn.Parameter(torch.zeros(3)))
    model = nn.Sequential(experts)
    assert weight_updater._direct_weight_update_error(model) is None
    torch.manual_seed(0)
    for _ in range(2):  # initial load, then a weight update of new raw bytes
        raw = torch.randint(0, 256, param.shape, dtype=torch.uint8)
        Inkling2Experts._load_shard(experts, param, raw, dim=None, reorder=encode_nvfp4)
        assert param.mfma_order
        assert torch.equal(param.data, encode_nvfp4(raw))
    error = weight_updater._direct_weight_update_error(model)
    assert error is not None and "load_format='direct'" in error, error
    assert weight_updater._direct_weight_update_error(model, {"0.bias"}) is None
    assert weight_updater._direct_weight_update_error(model, {"0.weight"}) == error
    assert (
        weight_updater._direct_weight_update_error(model, {"0.bias", "0.weight"})
        == error
    )
    # Existing blanket guards still apply to requests for any parameter.
    experts._direct_weight_update_error = "whole-module cache"
    assert (
        weight_updater._direct_weight_update_error(model, {"0.bias"})
        == "whole-module cache"
    )


def test_unreordered_scale_direct_update_stays_safe():
    from torch import nn

    from sglang.kernels.ops.moe.inkling2_experts_hip import keep_scales
    from sglang.srt.model_executor.model_runner_components import weight_updater
    from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Experts

    experts = nn.Module()
    experts.ep_size = experts.tp_size = 1
    experts.ep_rank = experts.tp_rank = 0
    param = nn.Parameter(
        torch.empty(2, 8, 16, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    experts.register_parameter("scale", param)
    model = nn.Sequential(experts)
    for value in (1.0, 2.0):
        raw = torch.full(param.shape, value, dtype=param.dtype)
        Inkling2Experts._load_shard(
            experts,
            param,
            raw,
            dim=None,
            reorder=keep_scales,
            reorder_changes_layout=False,
        )
        assert param.mfma_order
        assert torch.equal(param.data.view(torch.uint8), raw.view(torch.uint8))
        assert weight_updater._direct_weight_update_error(model, {"0.scale"}) is None


_LDS_LIMIT = 65536  # gfx942 (MI300X / MI325X) LDS per workgroup


def _compile_gfx942(kernel, consts, warps, stages):
    """Offline (no GPU) compile of a _grouped_dequant_gemm variant for gfx942 ->
    (LDS bytes, AMDGCN); skips where Triton's AMD backend cannot build."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    types = dict(Offsets="*i32", Dst2Src="*i32", Schedule="*i32", rows="i32", N="i32")
    types.update(consts.pop("types"))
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
    except (RuntimeError, FileNotFoundError, ImportError) as e:  # no ld.lld / backend
        pytest.skip(f"Triton cannot compile for gfx942 here: {e}")
    return k.metadata.shared, k.asm["amdgcn"]


def _software_kernel():
    import types as pytypes

    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    fn = experts_hip._grouped_dequant_gemm.fn
    software = dict(fn.__globals__, NATIVE_CVT=tl.constexpr(False))
    kernel = pytypes.FunctionType(fn.__code__, software)
    kernel.__annotations__ = fn.__annotations__
    return triton.jit(kernel)


@pytest.mark.parametrize("width", [4608, 2304])
def test_encoded_tiles_fit_gfx942_lds(width):
    """Every ENCODED_TILES entry, at Inkling-2-Small's w13 / w2 widths, compiles for
    gfx942 within its 64 KB LDS (the earlier bk128 prefill tile took exactly 65536 B)."""
    from sglang.kernels.ops.moe.inkling2_experts_hip import ENCODED_TILES

    kernel = _software_kernel()
    for default, (bn, bk, warps, stages) in ENCODED_TILES.items():
        tiles = width // default.bk
        split = max(s for s in range(1, default.split_k + 1) if tiles % s == 0)
        consts = dict(
            types=dict(X="*fp16", W="*u8", WS="*fp8e4nv", Y="*fp32"),
            K=width, GATHER_DIV=8, NVFP4=True, MFMA_ORDER=False, BM=default.bm,
            BN=bn, BK=bk, K_SPLIT=width // split, ENCODED=True,
        )  # fmt: skip
        lds, _ = _compile_gfx942(kernel, consts, warps, stages)
        assert lds <= _LDS_LIMIT, (default, bn, bk, warps, stages, lds)
        if default.bm == 128:
            assert lds <= _LDS_LIMIT - 16384, lds  # keep headroom at the prefill tile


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


def _nvfp4_problem(tokens, gather, n, k=1024, nexp=16, start=16, num_experts=64):
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    torch.manual_seed(tokens + gather + n)
    top_k = 8
    w = torch.randint(0, 256, (nexp, n, k // 2), device="cuda", dtype=torch.uint8)
    finite = torch.tensor(
        [c for c in range(256) if c & 0x7F != 0x7F], device="cuda", dtype=torch.uint8
    )
    s = finite[torch.randint(0, finite.numel(), (nexp, n, k // 16), device="cuda")]
    s = s.view(torch.float8_e4m3fn)
    rows = tokens * top_k
    x = torch.randn(rows // gather, k, device="cuda", dtype=torch.bfloat16) * 2
    ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    route = experts_hip.route(ids.flatten(), start, nexp, num_experts)
    flat = ids.flatten()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    return w, s, x, rows, route, local


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
# 64 experts: 1 token -> split-K 6; 24 -> 192 rows; 100 -> 800 rows (split 2);
# 400 -> 50 rows per expert (64-row tile, no entry: default); 600 -> 75 rows per
# expert (prefill tile)
@pytest.mark.parametrize(
    "tokens,cfg",
    [
        (1, None),
        (24, None),
        (100, None),
        (400, None),
        (600, None),
        (256, (64, 128, 64, 1, 8, 2)),
        (512, (128, 128, 128, 1, 4, 1)),
    ],
)
@pytest.mark.parametrize("gather", [8, 1])
# 384: not a multiple of the prefill entry's BN 256 -> default tile
@pytest.mark.parametrize("n", [512, 384])
def test_expert_gemm_encoded_bitwise(monkeypatch, tokens, cfg, gather, n):
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling2_experts_hip import ENCODED_TILES, GemmConfig

    launches = _software_dequant_gemm(monkeypatch)
    w, s, x, rows, route, local = _nvfp4_problem(tokens, gather, n)
    k, num_experts = x.shape[1], 64
    config = GemmConfig(*cfg) if cfg else None

    monkeypatch.setattr(experts_hip, "ENCODED", False)
    xq = experts_sm90.fake_quantize(x, experts_hip.activation_dtype(w.dtype))[0]
    plain = experts_hip.expert_gemm(
        xq, w, s, route, n, gather, torch.float32, rows,
        num_experts=num_experts, config=config,
    )[:, local]  # fmt: skip
    monkeypatch.setattr(experts_hip, "ENCODED", True)
    assert experts_hip.activation_dtype(w.dtype) == torch.float16
    xq16 = experts_sm90.fake_quantize(x, torch.float16)[0]
    encoded = experts_hip.expert_gemm(
        xq16, experts_hip.encode_nvfp4(w), s, route, n, gather, torch.float32, rows,
        num_experts=num_experts, config=config, mfma_order=True,
    )[:, local]  # fmt: skip
    assert torch.equal(plain.view(torch.int32), encoded.view(torch.int32))

    # The encoded launch took ENCODED_TILES' tile (or the default where it does not
    # divide the problem, or the caller's config).
    default = config or experts_hip.default_config(rows, num_experts, True)
    split = max(s for s in range(1, default.split_k + 1) if (k // default.bk) % s == 0)
    plain_cfg = (default.bm, default.bn, default.bk, default.warps, default.stages)
    want = plain_cfg
    tile = None if config else ENCODED_TILES.get(default)
    if tile is not None and n % tile[0] == 0 and (k // split) % tile[1] == 0:
        want = (default.bm, *tile)
    assert launches.configs == [plain_cfg, want], launches.configs
    if config is None and tokens == 600:
        assert (want == plain_cfg) == (n == 384), want
    if config is None and tokens == 400:
        assert want == plain_cfg, want


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("tokens", [1, 100, 600])
def test_unencoded_layer_fp16_activations_bitwise(monkeypatch, tokens):
    """With the flag on, NVFP4 layers the loader did not re-encode (width not a multiple
    of 32) still take FP16 activations (activation_dtype) on plain weights: bitwise the
    flag-off BF16 result, on the default tile."""
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    launches = _software_dequant_gemm(monkeypatch)
    w, s, x, rows, route, local = _nvfp4_problem(tokens, 8, 512)
    results = []
    for on in (False, True):
        monkeypatch.setattr(experts_hip, "ENCODED", on)
        act = experts_hip.activation_dtype(w.dtype)
        assert act == (torch.float16 if on else torch.bfloat16)
        xq = experts_sm90.fake_quantize(x, act)[0]
        out = experts_hip.expert_gemm(
            xq, w, s, route, 512, 8, torch.float32, rows, num_experts=64
        )
        results.append(out[:, local])
    assert torch.equal(results[0].view(torch.int32), results[1].view(torch.int32))
    assert launches.configs[0] == launches.configs[1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
