"""MXFP8 decode MoE kernels (``fp8_block_decode_moe``)."""

import functools
import sys

import msgspec
import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

MODEL_TOL = 1e-3


class Shape(msgspec.Struct, frozen=True):
    name: str
    num_experts: int
    global_experts: int
    top_k: int
    hidden: int
    inter: int
    swiglu_limit: float | None = None


SHAPES = [
    Shape("glm5_tp8", 256, 256, 8, 6144, 256),
    Shape("glm5_ep8", 32, 256, 8, 6144, 2048),
]
SHAPE_IDS = [s.name for s in SHAPES]


def _op():
    from sglang.kernels.ops.moe import fp8_block_decode_moe

    return fp8_block_decode_moe


def _supported() -> bool:
    return torch.cuda.is_available() and _op().is_supported_arch()


pytestmark = pytest.mark.skipif(not _supported(), reason="SM100 / SM103")


@pytest.fixture(scope="module", autouse=True)
def _prebuild():
    if not _supported():
        return
    from sglang.kernels.jit.utils.compile.parallel import parallel_compile

    parallel_compile(
        [
            functools.partial(
                _op()._jit_module,
                s.num_experts,
                s.top_k,
                s.hidden,
                s.inter,
                16,
                s.swiglu_limit,
            )
            for s in SHAPES
        ]
    )


def _quant_blocks(w: torch.Tensor, g: torch.Generator):
    E, M, K = w.shape
    blk = w.view(E, M // 128, 128, K // 128, 128)
    gain = torch.empty(E, M // 128, 1, K // 128, 1, device=w.device)
    blk = blk * gain.uniform_(-2.0, 2.0, generator=g).exp2()
    scale = (blk.abs().amax(dim=(2, 4), keepdim=True) / 448.0).log2().ceil().exp2()
    q = (blk / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(E, M, K), scale.view(E, M // 128, K // 128).contiguous()


@functools.cache
def _weights(shape: Shape):
    E, H, I = shape.num_experts, shape.hidden, shape.inter
    g = torch.Generator(device="cuda").manual_seed(H + I + E)
    w13, s13, w2, s2 = [], [], [], []
    for _ in range(0, E, 8):
        a = torch.randn(8, 2 * I, H, device="cuda", generator=g) * H**-0.5
        b = torch.randn(8, H, I, device="cuda", generator=g) * I**-0.5
        for src, qs, ss in ((a, w13, s13), (b, w2, s2)):
            q, s = _quant_blocks(src, g)
            qs.append(q)
            ss.append(s)
    return tuple(torch.cat(t).contiguous() for t in (w13, s13, w2, s2))


@functools.cache
def _trtllm_layout(shape: Shape):
    import sglang.srt.layers.quantization.fp8_utils  # noqa: F401
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

    w13, s13, w2, s2 = _weights(shape)
    ue8m0 = lambda s: (
        (s.log2().round() + 127)
        .to(torch.uint8)
        .repeat_interleave(128, 1)
        .repeat_interleave(4, 2)
        .contiguous()
    )
    layer = torch.nn.Module()
    for k, t in (
        ("w13_weight", w13.clone()),
        ("w2_weight", w2.clone()),
        ("w13_weight_scale_inv", ue8m0(s13)),
        ("w2_weight_scale_inv", ue8m0(s2)),
    ):
        setattr(layer, k, torch.nn.Parameter(t, requires_grad=False))
    flashinfer_trtllm.align_mxfp8_moe_weights_for_flashinfer_trtllm(layer)
    return (
        layer.w13_weight.data,
        layer.w13_weight_scale_inv.data,
        layer.w2_weight.data,
        layer.w2_weight_scale_inv.data,
    )


def _inputs(shape: Shape, num_tokens: int, seed: int, invalid: float = 0.05):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, shape.hidden, generator=g).to(torch.bfloat16).cuda()
    ids = (
        torch.rand(num_tokens, shape.global_experts, generator=g)
        .topk(shape.top_k, dim=1)
        .indices.to(torch.int32)
    )
    if invalid > 0:
        ids[torch.rand(ids.shape, generator=g) < invalid] = -1
    return (
        x,
        ids.cuda(),
        torch.softmax(torch.randn(num_tokens, shape.top_k, generator=g), dim=1).cuda(),
    )


def _mx_quant(a: torch.Tensor) -> torch.Tensor:
    blk = a.float().unflatten(-1, (-1, 32))
    bits = (blk.abs().amax(-1, keepdim=True) * (1.0 / 448.0)).view(torch.int32)
    e = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()).clamp(max=254)
    q = (
        (blk * ((254 - e) << 23).view(torch.float32))
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    return (q.double() * (e << 23).view(torch.float32).double()).flatten(-2)


def _reference_rows(
    shape: Shape, x: torch.Tensor, ids: torch.Tensor, offset: int
) -> torch.Tensor:
    w13, s13, w2, s2 = _weights(shape)
    flat = ids.flatten().long() - offset
    valid = (flat >= 0) & (flat < shape.num_experts)
    y = torch.full(
        (flat.numel(), shape.hidden), float("nan"), dtype=torch.float64, device="cuda"
    )
    deq = lambda q, s: (
        q.double() * s.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    )
    for e in torch.unique(flat[valid]).tolist():
        rows = (flat == e).nonzero().flatten()
        h = (_mx_quant(x[rows // shape.top_k].float()) @ deq(w13[e], s13[e]).T).float()
        up, gate = h[:, : shape.inter], h[:, shape.inter :]
        y[rows] = (
            (_mx_quant(gate * torch.sigmoid(gate) * up) @ deq(w2[e], s2[e]).T)
            .to(torch.bfloat16)
            .double()
        )
    return y


@pytest.mark.parametrize("num_tokens", [1, 48])
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_and_graph_replay(shape: Shape, num_tokens: int) -> None:
    offset = shape.num_experts if shape.num_experts < shape.global_experts else 0
    x, ids, w = _inputs(shape, num_tokens, num_tokens * 10 + 1)
    w13, s13, w2, s2 = _trtllm_layout(shape)
    packed = num_tokens == 1
    route_in = (
        (
            (ids << 16)
            | (w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF)
        ).contiguous()
        if packed
        else ids
    )
    gemm2_out, expanded_idx, weights = _op().fp8_block_decode_moe(
        x, route_in, w13, s13, w2, s2, expert_offset=offset, packed=packed
    )
    if packed:
        assert torch.equal(weights, w.to(torch.bfloat16))
    ref = _reference_rows(shape, x, ids, offset)
    valid, idx = ~ref[:, 0].isnan(), expanded_idx.long()
    assert torch.all(idx[~valid] == -1)
    assert (
        (gemm2_out[idx[valid]].double() - ref[valid]).abs().mean()
        / ref[valid].pow(2).mean().sqrt()
    ).item() < MODEL_TOL

    if num_tokens == 48:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out, cg_idx, _ = _op().fp8_block_decode_moe(
                x, ids, w13, s13, w2, s2, expert_offset=offset
            )
        for _ in range(4):
            g.replay()
        torch.cuda.synchronize()
        n = int((cg_idx >= 0).sum())
        assert torch.equal(cg_idx, expanded_idx) and torch.equal(
            cg_out[:n], gemm2_out[:n]
        )


@pytest.mark.parametrize("num_tokens", [1, 16])
def test_fused_router_and_shared_bit_exact(num_tokens: int) -> None:
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_sigmoid_bias_packed
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

    op, s = _op(), SHAPES[0]
    w13, s13, w2, s2 = _trtllm_layout(s)
    sh = tuple(t[0].contiguous() for t in (w13, s13, w2, s2))
    g = torch.Generator(device="cuda").manual_seed(913 + num_tokens)
    x = torch.randn(
        num_tokens, s.hidden, device="cuda", generator=g, dtype=torch.bfloat16
    )
    scores = torch.randn(
        num_tokens, s.num_experts, device="cuda", generator=g, dtype=torch.float32
    )
    bias = (
        torch.randn(s.num_experts, device="cuda", generator=g, dtype=torch.float32)
        * 0.2
    )

    ref_w, ref_i = moe_fused_gate(
        scores,
        bias,
        s.top_k,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        aot_gate_numerics=True,
    )
    ref_out, ref_idx, _ = op.fp8_block_decode_moe(x, ref_i, w13, s13, w2, s2)
    g2_sh, idx_sh, _ = op.fp8_block_decode_moe(
        x,
        torch.zeros((num_tokens, s.top_k), dtype=torch.int32, device="cuda"),
        w13,
        s13,
        w2,
        s2,
    )
    sh_ref = g2_sh[idx_sh.view(num_tokens, s.top_k)[:, 0]]

    rkw = dict(
        top_k=s.top_k, renormalize=True, routed_scaling_factor=2.5, apply_scale=True
    )
    fr_out, fr_idx, fr_w = op.fp8_block_decode_moe_fused_router(
        x, scores, bias, w13, s13, w2, s2, **rkw
    )
    assert (
        torch.equal(fr_w, ref_w)
        and torch.equal(fr_idx, ref_idx)
        and torch.equal(fr_out, ref_out)
    )

    fs_out, fs_idx, _, fs_sh = op.fp8_block_decode_moe_fused_shared(
        x, ref_i, w13, s13, w2, s2, *sh
    )
    assert (
        torch.equal(fs_sh, sh_ref)
        and torch.equal(fs_idx, ref_idx + num_tokens)
        and torch.equal(fs_out[num_tokens:], ref_out)
    )

    if num_tokens <= 12:
        w_gate = torch.zeros(
            s.num_experts, s.hidden, dtype=torch.bfloat16, device="cuda"
        )
        hi_bias = torch.full(
            (s.num_experts,), -10.0, dtype=torch.float32, device="cuda"
        )
        target = [224, 225, 226, 227, 252, 253, 254, 255]
        for idx_k, e in enumerate(target):
            hi_bias[e] = 10.0 - 0.1 * idx_k
        packed_ka = tiny_gemm_sigmoid_bias_packed(x, w_gate, hi_bias)
        ids_hi = (
            torch.tensor(target, dtype=torch.int32, device="cuda")
            .expand(num_tokens, s.top_k)
            .contiguous()
        )
        hi_out, hi_idx, _, hi_sh = op.fp8_block_decode_moe_fused_shared(
            x, ids_hi, w13, s13, w2, s2, *sh
        )
        pk_out, pk_idx, _, pk_sh = op.fp8_block_decode_moe_packed_router_shared(
            x, packed_ka, w13, s13, w2, s2, *sh, **rkw
        )
        assert (
            torch.equal(pk_idx, hi_idx)
            and torch.equal(pk_out, hi_out)
            and torch.equal(pk_sh, hi_sh)
        )


def test_pack_shared_expert_mxfp8_and_invalidation() -> None:
    from flashinfer import block_scale_interleave, mm_mxfp8, mxfp8_quantize

    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        get_or_pack_shared_expert_mxfp8,
    )

    s = SHAPES[0]
    g = torch.Generator(device="cuda").manual_seed(1414)
    w_gu = (
        torch.randn(
            2 * s.inter, s.hidden, dtype=torch.bfloat16, device="cuda", generator=g
        )
        * s.hidden**-0.5
    )
    w_dn = (
        torch.randn(s.hidden, s.inter, dtype=torch.bfloat16, device="cuda", generator=g)
        * s.inter**-0.5
    )
    w_gu_q, s_gu = mxfp8_quantize(w_gu, is_sf_swizzled_layout=False)
    w_dn_q, s_dn = mxfp8_quantize(w_dn, is_sf_swizzled_layout=False)
    s_gu_u8, s_dn_u8 = (
        s_gu.view(torch.uint8).reshape(2 * s.inter, s.hidden // 32),
        s_dn.view(torch.uint8).reshape(s.hidden, s.inter // 32),
    )
    s_gu_sw, s_dn_sw = (
        block_scale_interleave(s_gu_u8.contiguous()).contiguous(),
        block_scale_interleave(s_dn_u8.contiguous()).contiguous(),
    )

    sh = get_or_pack_shared_expert_mxfp8(w_gu_q, s_gu_u8, w_dn_q, s_dn_u8)
    x = torch.randn(8, s.hidden, dtype=torch.bfloat16, device="cuda", generator=g)
    ids = torch.zeros((8, s.top_k), dtype=torch.int32, device="cuda")
    x_q, x_sf = mxfp8_quantize(x, is_sf_swizzled_layout=True)
    gu_ref = mm_mxfp8(x_q, w_gu_q.t(), x_sf, s_gu_sw, out_dtype=torch.bfloat16)
    act_q, act_sf = mxfp8_quantize(
        (
            torch.nn.functional.silu(gu_ref[:, : s.inter].float())
            * gu_ref[:, s.inter :].float()
        ).bfloat16(),
        is_sf_swizzled_layout=True,
    )
    out_ref = mm_mxfp8(act_q, w_dn_q.t(), act_sf, s_dn_sw, out_dtype=torch.bfloat16)
    _, _, _, out_mx = _op().fp8_block_decode_moe_fused_shared(
        x, ids, *_trtllm_layout(s), *sh
    )
    assert (
        torch.nn.functional.cosine_similarity(
            out_mx.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    w_gu_q.copy_(w_gu_q)
    assert (
        get_or_pack_shared_expert_mxfp8(
            w_gu_q, s_gu_u8, w_dn_q, s_dn_u8, allow_pack=False
        )
        is None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
