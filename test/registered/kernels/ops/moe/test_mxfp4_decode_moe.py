"""MXFP4 decode MoE kernels (``mxfp4_decode_moe``): FC2 rows against an fp64
reference on random MXFP4 weights for the Kimi-K3.1 and DeepSeek-V4 shapes,
EP offsets with non-local and -1 ids, the packed top-k handoff, flashinfer's
SwiGLU-limit MoE, determinism and CUDA graph replays."""

import functools
import sys

import msgspec
import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.quant_ref_utils import (
    make_mxfp4_trtllm_weights,
    mxfp4_moe_reference_rows,
)

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

# Mean error relative to the reference RMS. The kernel and flashinfer both land
# near 1.1e-3 on these inputs (MXFP8 activations and intermediate).
MEAN_REL_TOL = 3e-3
# Rows of the kernel vs flashinfer's rows (same MXFP8 intermediate).
VS_FLASHINFER_TOL = 2e-3
SWIGLU_LIMIT = 10.0


class Shape(msgspec.Struct, frozen=True):
    name: str
    num_experts: int  # local
    global_experts: int
    top_k: int
    hidden: int
    inter: int  # per rank, padded to 128
    swiglu: bool  # SwiGLU limit 10 (DeepSeek-V4), else SiTU (Kimi-K3.1)
    inter_real: int = 0  # unpadded intermediate (0: = inter)

    @property
    def offsets(self) -> tuple[int, ...]:
        return tuple(range(0, self.global_experts, self.num_experts))


SHAPES = [
    Shape("k31_tp8", 896, 896, 16, 3584, 384, False),
    Shape("k31_tp4ep2", 448, 896, 16, 3584, 768, False),
    Shape("v41flash_tp4", 384, 384, 6, 5120, 640, True, inter_real=576),
    Shape("v4flash_tp4", 256, 256, 6, 4096, 512, True),
    Shape("v4flash_tp8", 256, 256, 6, 4096, 256, True),
    Shape("v4pro_tp4", 384, 384, 6, 7168, 768, True),
    Shape("v4pro_tp8", 384, 384, 6, 7168, 384, True),
]
SHAPE_IDS = [s.name for s in SHAPES]
BLOCK_NS = [16, 32]
TOKENS = [1, 7, 48, 96, 256, 320, 512]


def _supported() -> bool:
    if not torch.cuda.is_available():
        return False
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


pytestmark = pytest.mark.skipif(not _supported(), reason="SM100 / SM103 kernels")


def _op():
    from sglang.kernels.ops.moe import mxfp4_decode_moe

    return mxfp4_decode_moe


def _activation(shape: Shape):
    return ("swiglu", (SWIGLU_LIMIT,)) if shape.swiglu else ("situ", (4.0, 25.0))


@pytest.fixture(scope="module", autouse=True)
def _prebuild():
    if not _supported():
        return
    from sglang.kernels.jit.utils.compile.parallel import parallel_compile

    op = _op()
    parallel_compile(
        [
            functools.partial(
                op._jit_module,
                s.num_experts,
                s.top_k,
                s.hidden,
                s.inter,
                bn,
                *_activation(s),
                max_m,
            )
            for s in SHAPES
            for bn in BLOCK_NS
            for max_m in (256, 512)
        ]
    )


@functools.cache
def _weights(shape: Shape):
    # SiTU: FC1 outputs O(1). SwiGLU: FC1 outputs O(10), so the limit clamps a share of them.
    lo13 = (118 if shape.swiglu else 117) - (shape.hidden // 3584 > 1)
    s13_lo = lo13 + (2 if shape.swiglu else 0)
    s2_lo = 113 if shape.swiglu else 118
    return make_mxfp4_trtllm_weights(
        shape.num_experts,
        shape.hidden,
        shape.inter,
        swiglu=shape.swiglu,
        s13_range=(s13_lo, s13_lo + 5),
        s2_range=(s2_lo, s2_lo + 5),
        inter_real=shape.inter_real,
    )


def _inputs(shape: Shape, num_tokens: int, seed: int, invalid: float = 0.0):
    """MXFP8 activations and a top-k routing over the global experts; a share
    `invalid` of the slots is replaced by -1."""
    from flashinfer import mxfp8_quantize

    H = shape.hidden
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, H, generator=g).to(torch.bfloat16).cuda()
    xq, xs = mxfp8_quantize(x, False)
    xs = xs.view(torch.uint8).reshape(num_tokens, H // 32)
    scores = torch.rand(num_tokens, shape.global_experts, generator=g)
    ids = scores.topk(shape.top_k, dim=1).indices.to(torch.int32)
    if invalid > 0:
        ids[torch.rand(ids.shape, generator=g) < invalid] = -1
    w = torch.softmax(torch.randn(num_tokens, shape.top_k, generator=g), dim=1)
    return xq, xs, ids.cuda(), w.cuda()


def _reference_rows(shape: Shape, xq, xs, ids, offset: int) -> torch.Tensor:
    (w13, s13, w2, s2), _ = _weights(shape)
    return mxfp4_moe_reference_rows(
        w13,
        s13,
        w2,
        s2,
        xq,
        xs,
        ids,
        top_k=shape.top_k,
        offset=offset,
        swiglu=shape.swiglu,
        swiglu_limit=SWIGLU_LIMIT,
    )


def _pack(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    wbits = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return ((ids << 16) | wbits).contiguous()


def _run(shape: Shape, xq, xs, ids, w, *, packed: bool, offset: int, block_n: int):
    _, (fw13, fs13, fw2, fs2) = _weights(shape)
    act, constants = _activation(shape)
    return _op().mxfp4_decode_moe(
        xq,
        xs,
        _pack(ids, w) if packed else ids,
        fw13,
        fs13,
        fw2,
        fs2,
        activation=act,
        activation_constants=constants,
        expert_offset=offset,
        packed=packed,
        block_n=block_n,
    )


def _mean_rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a.double() - ref).abs().mean() / ref.pow(2).mean().sqrt()).item()


def _check(shape: Shape, gemm2_out, expanded_idx, w, ref_rows) -> None:
    valid = ~ref_rows[:, 0].isnan()
    num_valid = int(valid.sum())
    idx = expanded_idx.long()
    assert torch.all(idx[~valid] == -1), "non-local slot without row -1"
    assert torch.equal(
        torch.sort(idx[valid])[0], torch.arange(num_valid, device="cuda")
    ), "expanded_idx of the local slots is not a permutation"
    if num_valid == 0:
        return
    rows = gemm2_out[idx[valid]]
    assert _mean_rel(rows, ref_rows[valid]) < MEAN_REL_TOL
    # the engine's finalize: sum_k w[t, k] * row (t, k), weight 0 for row -1
    wv = w.double().flatten() * valid
    full = torch.zeros_like(ref_rows)
    full[valid] = rows.double()
    ref = torch.where(valid.unsqueeze(1), ref_rows, 0.0)
    K, H = shape.top_k, shape.hidden
    out = (full * wv.unsqueeze(1)).view(-1, K, H).sum(1)
    ref_out = (ref * wv.unsqueeze(1)).view(-1, K, H).sum(1)
    assert _mean_rel(out, ref_out) < MEAN_REL_TOL


def _cases(shape: Shape):
    """(offset, share of -1 ids): EP shapes run every rank's offset with -1 ids."""
    if shape.num_experts < shape.global_experts:
        return [(o, 0.05) for o in shape.offsets]
    return [(0, 0.0), (0, 0.05)]


@pytest.mark.parametrize("block_n", BLOCK_NS)
@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_mxfp4_decode_moe(shape: Shape, num_tokens: int, block_n: int) -> None:
    for i, (offset, invalid) in enumerate(_cases(shape)):
        packed = (num_tokens + i) % 2 == 1  # both forms over the T sweep
        xq, xs, ids, w = _inputs(shape, num_tokens, num_tokens * 10 + i, invalid)
        gemm2_out, expanded_idx, weights = _run(
            shape, xq, xs, ids, w, packed=packed, offset=offset, block_n=block_n
        )
        torch.cuda.synchronize()
        if packed:
            assert torch.equal(weights, w.to(torch.bfloat16))
        _check(
            shape,
            gemm2_out,
            expanded_idx,
            w,
            _reference_rows(shape, xq, xs, ids, offset),
        )


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_mxfp4_decode_moe_deterministic(shape: Shape) -> None:
    offset, invalid = _cases(shape)[-1]
    xq, xs, ids, w = _inputs(shape, 96, seed=7, invalid=invalid)
    a = _run(shape, xq, xs, ids, w, packed=False, offset=offset, block_n=16)
    b = _run(shape, xq, xs, ids, w, packed=False, offset=offset, block_n=16)
    torch.cuda.synchronize()
    assert torch.equal(a[1], b[1])
    n = int((a[1] >= 0).sum())
    assert torch.equal(a[0][:n], b[0][:n])


@pytest.mark.parametrize("num_tokens", [7, 96, 256])
@pytest.mark.parametrize("shape", [s for s in SHAPES if s.swiglu], ids=lambda s: s.name)
def test_mxfp4_decode_moe_vs_flashinfer(shape: Shape, num_tokens: int) -> None:
    """DeepSeek-V4: rows against flashinfer's trtllm-gen MXFP4 MoE with the
    engine's SwiGLU parameters (gemm1_clamp_limit = swiglu_limit, alpha / beta
    None, unit output scales) and deferred finalize."""
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
    from flashinfer.tllm_enums import RoutingMethodType

    _, (fw13, fs13, fw2, fs2) = _weights(shape)
    xq, xs, ids, w = _inputs(shape, num_tokens, seed=1000 + num_tokens)
    E = shape.num_experts
    ones = torch.ones(E, dtype=torch.float32, device="cuda")
    fi_out = trtllm_fp4_block_scale_routed_moe(
        topk_ids=_pack(ids, w),
        routing_bias=None,
        hidden_states=xq,
        hidden_states_scale=xs.view(torch.float8_e4m3fn),
        gemm1_weights=fw13,
        gemm1_weights_scale=fs13.view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=torch.full_like(ones, SWIGLU_LIMIT),
        gemm2_weights=fw2,
        gemm2_weights_scale=fs2.view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=ones,
        output1_scale_gate_scalar=ones,
        output2_scale_scalar=ones,
        num_experts=shape.global_experts,
        top_k=shape.top_k,
        n_group=1,
        topk_group=1,
        intermediate_size=shape.inter,
        local_expert_offset=0,
        local_num_experts=E,
        routed_scaling_factor=1.0,
        routing_method_type=RoutingMethodType.TopK.value,
        do_finalize=False,
    )
    fi_rows, _, fi_idx = fi_out
    gemm2_out, expanded_idx, _ = _run(
        shape, xq, xs, ids, w, packed=False, offset=0, block_n=16
    )
    torch.cuda.synchronize()
    ref = fi_rows[fi_idx.long()].double()
    rel = _mean_rel(gemm2_out[expanded_idx.long()], ref)
    print(f"{shape.name} T={num_tokens}: vs flashinfer mean rel {rel:.2e}")
    assert rel < VS_FLASHINFER_TOL


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_mxfp4_decode_moe_graph_replays(shape: Shape) -> None:
    """Many replays of a graph that chains several calls of different sizes: a
    lost handoff between the kernels' roles shows up as a hang or a wrong row."""
    offset, invalid = _cases(shape)[-1]
    cases = [
        _inputs(shape, t, seed=100 + t, invalid=invalid) for t in (6, 37, 240, 320, 512)
    ]
    for bn in BLOCK_NS:
        run = functools.partial(_run, shape, packed=False, offset=offset, block_n=bn)
        for case in cases:  # warm the allocator outside the capture
            run(*case)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [run(*case) for case in cases]
        for _ in range(100):
            graph.replay()
        torch.cuda.synchronize()
        for (xq, xs, ids, w), (gemm2_out, expanded_idx, _) in zip(cases, outs):
            _check(
                shape,
                gemm2_out,
                expanded_idx,
                w,
                _reference_rows(shape, xq, xs, ids, offset),
            )


def test_mxfp4_decode_moe_route_smem_boundary_and_vinfo_width() -> None:
    """E=512, T=320 hits kRouteSmem == 48 KiB (+ 128 B static s_scan), requiring
    dynamic SMEM opt-in on both packed and unpacked route_kernel launches; also
    verifies the kMaxM=256 tier keeps 32-bit VInfo workspace sizing."""
    boundary_shape = Shape("e512_route_smem_48k", 512, 512, 8, 2048, 256, True)
    xq, xs, ids, w = _inputs(boundary_shape, 320, seed=512320, invalid=0.05)
    ref = _reference_rows(boundary_shape, xq, xs, ids, offset=0)
    for packed in (False, True):
        gemm2_out, expanded_idx, weights = _run(
            boundary_shape, xq, xs, ids, w, packed=packed, offset=0, block_n=32
        )
        torch.cuda.synchronize()
        if packed:
            assert torch.equal(weights, w.to(torch.bfloat16))
        _check(boundary_shape, gemm2_out, expanded_idx, w, ref)

    # E=448, K=16, H=3584, I=768, block_n=32: kMaxV=576, 32-bit VInfo saves 2304 B vs 64-bit.
    _, ws_256 = _op()._jit_module(448, 16, 3584, 768, 32, "situ", (4.0, 25.0), 256)
    _, ws_512 = _op()._jit_module(448, 16, 3584, 768, 32, "situ", (4.0, 25.0), 512)
    assert ws_256 == 4963328
    assert ws_512 > ws_256


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
