"""Block-scaled FP8 decode MoE kernels (``fp8_block_decode_moe``): FC2 rows against a
torch model of the kernel's numerics, accuracy against the unquantized-activation
reference next to the per-(token, 128) fp32-scale contract of trtllm-gen's
DeepSeekFp8 MoE, EP offsets with non-local and -1 ids, the packed top-k handoff,
determinism and CUDA graph replays."""

import functools
import sys

import msgspec
import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

# Rows vs the torch model of the kernel (same fold, same rounding points); what is
# left is fp32 accumulation order and the fast exp.
MODEL_TOL = 1e-3
# Mean error relative to the reference RMS with unquantized activations. Allowed
# against the DeepSeekFp8 contract's error on the same inputs.
VS_CONTRACT = 1.25


class Shape(msgspec.Struct, frozen=True):
    name: str
    num_experts: int  # local
    global_experts: int
    top_k: int
    hidden: int
    inter: int  # per rank
    swiglu_limit: float | None = None

    @property
    def offsets(self) -> tuple[int, ...]:
        return tuple(range(0, self.global_experts, self.num_experts))


SHAPES = [
    Shape("glm5_tp8", 256, 256, 8, 6144, 256),
    Shape("glm5_ep8", 32, 256, 8, 6144, 2048),
    Shape("small_limit", 64, 128, 6, 1024, 384, swiglu_limit=10.0),
]
SHAPE_IDS = [s.name for s in SHAPES]
BLOCK_NS = [16, 32]
TOKENS = [1, 7, 48, 256]


def _op():
    from sglang.kernels.ops.moe import fp8_block_decode_moe

    return fp8_block_decode_moe


def _supported() -> bool:
    return torch.cuda.is_available() and _op().is_supported_arch()


pytestmark = pytest.mark.skipif(not _supported(), reason="SM100 / SM103 / SM107")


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
                bn,
                s.swiglu_limit,
            )
            for s in SHAPES
            for bn in BLOCK_NS
        ]
        + [
            functools.partial(
                _op()._jit_module,
                s.num_experts,
                s.top_k,
                s.hidden,
                s.inter,
                16,
                s.swiglu_limit,
                mx=True,
            )
            for s in SHAPES
        ]
    )


def _quant_blocks(w: torch.Tensor, g: torch.Generator, pow2: bool = False):
    """[E, M, K] f32 -> e4m3 [E, M, K], fp32 scales [E, M / 128, K / 128] (amax / 448,
    rounded up to a power of two with `pow2`). Blocks get a random gain first, so a row
    tile's scales differ along K."""
    E, M, K = w.shape
    blk = w.view(E, M // 128, 128, K // 128, 128)
    gain = torch.empty(E, M // 128, 1, K // 128, 1, device=w.device)
    blk = blk * gain.uniform_(-2.0, 2.0, generator=g).exp2()
    scale = blk.abs().amax(dim=(2, 4), keepdim=True) / 448.0
    if pow2:
        scale = scale.log2().ceil().exp2()
    q = (blk / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(E, M, K), scale.view(E, M // 128, K // 128).contiguous()


@functools.cache
def _weights(shape: Shape, pow2: bool = False):
    E, H, I = shape.num_experts, shape.hidden, shape.inter
    g = torch.Generator(device="cuda").manual_seed(H + I + E)
    w13, s13, w2, s2 = [], [], [], []
    for _ in range(0, E, 8):  # chunks keep the fp32 transient small
        a = torch.randn(8, 2 * I, H, device="cuda", generator=g) * H**-0.5
        b = torch.randn(8, H, I, device="cuda", generator=g) * I**-0.5
        for src, qs, ss in ((a, w13, s13), (b, w2, s2)):
            q, s = _quant_blocks(src, g, pow2)
            qs.append(q)
            ss.append(s)
    return tuple(torch.cat(t).contiguous() for t in (w13, s13, w2, s2))


def _inputs(shape: Shape, num_tokens: int, seed: int, invalid: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, shape.hidden, generator=g).to(torch.bfloat16).cuda()
    scores = torch.rand(num_tokens, shape.global_experts, generator=g)
    ids = scores.topk(shape.top_k, dim=1).indices.to(torch.int32)
    if invalid > 0:
        ids[torch.rand(ids.shape, generator=g) < invalid] = -1
    w = torch.softmax(torch.randn(num_tokens, shape.top_k, generator=g), dim=1)
    return x, ids.cuda(), w.cuda()


def _dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """e4m3 [M, K], [M / 128, K / 128] -> f64 [M, K]."""
    return q.double() * s.double().repeat_interleave(128, 0).repeat_interleave(128, 1)


def _group_quant(a: torch.Tensor) -> torch.Tensor:
    """trtllm-gen DeepSeekFp8 activations: e4m3 with one fp32 scale per (row, 128)."""
    blk = a.float().unflatten(-1, (-1, 128))
    scale = blk.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448.0
    q = (blk / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.double() * scale.double()).flatten(-2)


def _mx_quant(a: torch.Tensor) -> torch.Tensor:
    """MXFP8 as the kernel rounds it: e4m3 under one UE8M0 scale per 32 elements, the
    scale 2^ceil(log2(amax / 448)) taken from amax * (1 / 448) in fp32 -> dequantized f64."""
    blk = a.float().unflatten(-1, (-1, 32))
    t = blk.abs().amax(-1, keepdim=True) * (1.0 / 448.0)
    bits = t.view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    e = e.clamp(max=254)
    inv = ((254 - e) << 23).view(torch.float32)
    q = (blk * inv).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.double() * (e << 23).view(torch.float32).double()).flatten(-2)


def _fold_fc(a: torch.Tensor, wq: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The kernel's FC: rows a [R, K] f32, one expert's e4m3 wq [M, K] and scales
    [M / 128, K / 128] -> [R, M] f32."""
    K = a.shape[1]
    amax = a.abs().amax(1).clamp_min(1e-30)
    c = (amax[:, None] * s.amax(1)[None, :]) * (1.0 / 448.0)  # [R, tiles]
    scale = s[None] * (1.0 / c)[:, :, None]
    b = a[:, None, :] * scale.repeat_interleave(128, dim=2)
    b = b.clamp(-448, 448).to(torch.float8_e4m3fn).double()
    d = torch.einsum("tmk,rtk->rtm", wq.double().view(-1, 128, K), b)
    return (d.float() * c[:, :, None]).flatten(1)


def _act(shape: Shape, h: torch.Tensor) -> torch.Tensor:
    up, gate = h[:, : shape.inter], h[:, shape.inter :]  # W13 = [up; gate]
    if shape.swiglu_limit is not None:
        gate = gate.clamp(max=shape.swiglu_limit)
        up = up.clamp(-shape.swiglu_limit, shape.swiglu_limit)
    return gate * torch.sigmoid(gate) * up


def _reference_rows(shape: Shape, x, ids, offset: int, mode: str) -> torch.Tensor:
    """FC2 output of every (token, k) slot, unweighted, [T * top-k, H] f64; NaN rows
    for slots whose id is not a local expert. mode: exact (unquantized activations),
    contract (DeepSeekFp8 activations) or kernel (the kernel's fold)."""
    w13, s13, w2, s2 = _weights(shape, pow2=mode in ("mx", "exact_pow2"))
    K = shape.top_k
    flat = ids.flatten().long() - offset
    valid = (flat >= 0) & (flat < shape.num_experts)
    y = torch.full(
        (flat.numel(), shape.hidden), float("nan"), dtype=torch.float64, device="cuda"
    )
    for e in torch.unique(flat[valid]).tolist():
        rows = (flat == e).nonzero().flatten()
        a = x[rows // K].float()
        if mode == "kernel":
            act = _act(shape, _fold_fc(a, w13[e], s13[e]))
            y[rows] = _fold_fc(act, w2[e], s2[e]).to(torch.bfloat16).double()
            continue
        if mode == "mx":
            h = (_mx_quant(a) @ _dequant(w13[e], s13[e]).T).float()
            act = _mx_quant(_act(shape, h))
            y[rows] = (act @ _dequant(w2[e], s2[e]).T).to(torch.bfloat16).double()
            continue
        a = _group_quant(a) if mode == "contract" else a.double()
        act = _act(shape, a @ _dequant(w13[e], s13[e]).T)
        if mode == "contract":
            act = _group_quant(act)
        y[rows] = act @ _dequant(w2[e], s2[e]).T
    return y


def _pack(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    wbits = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return ((ids << 16) | wbits).contiguous()


def _run(
    shape: Shape,
    x,
    ids,
    w,
    *,
    packed: bool,
    offset: int,
    block_n: int,
    mx: bool = False,
):
    w13, s13, w2, s2 = _trtllm_layout(shape) if mx else _weights(shape)
    return _op().fp8_block_decode_moe(
        x,
        _pack(ids, w) if packed else ids,
        w13,
        s13,
        w2,
        s2,
        swiglu_limit=shape.swiglu_limit,
        expert_offset=offset,
        packed=packed,
        block_n=block_n,
        mx=mx,
    )


def _mean_rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a.double() - ref).abs().mean() / ref.pow(2).mean().sqrt()).item()


def _local_rows(gemm2_out, expanded_idx, ref_rows):
    """The kernel's rows of the local slots, after the expanded_idx checks."""
    valid = ~ref_rows[:, 0].isnan()
    idx = expanded_idx.long()
    assert torch.all(idx[~valid] == -1), "non-local slot without row -1"
    assert torch.equal(
        torch.sort(idx[valid])[0], torch.arange(int(valid.sum()), device="cuda")
    ), "expanded_idx of the local slots is not a permutation"
    return gemm2_out[idx[valid]], valid


def _cases(shape: Shape):
    """(offset, share of -1 ids): EP shapes run every rank's offset with -1 ids."""
    if shape.num_experts < shape.global_experts:
        return [(o, 0.05) for o in shape.offsets[:2]]
    return [(0, 0.0), (0, 0.05)]


@pytest.mark.parametrize("block_n", BLOCK_NS)
@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe(shape: Shape, num_tokens: int, block_n: int) -> None:
    for i, (offset, invalid) in enumerate(_cases(shape)):
        packed = (num_tokens + i) % 2 == 1
        x, ids, w = _inputs(shape, num_tokens, num_tokens * 10 + i, invalid)
        gemm2_out, expanded_idx, weights = _run(
            shape, x, ids, w, packed=packed, offset=offset, block_n=block_n
        )
        torch.cuda.synchronize()
        if packed:
            assert torch.equal(weights, w.to(torch.bfloat16))
        model = _reference_rows(shape, x, ids, offset, "kernel")
        rows, valid = _local_rows(gemm2_out, expanded_idx, model)
        if not valid.any():
            continue
        assert _mean_rel(rows, model[valid]) < MODEL_TOL
        # the engine's finalize: sum_k w[t, k] * row (t, k), weight 0 for row -1
        wv = w.double().flatten() * valid
        full = torch.zeros_like(model)
        full[valid] = rows.double()
        K, H = shape.top_k, shape.hidden
        out = (full * wv.unsqueeze(1)).view(-1, K, H).sum(1)
        ref = torch.where(valid.unsqueeze(1), model, 0.0) * wv.unsqueeze(1)
        assert _mean_rel(out, ref.view(-1, K, H).sum(1)) < MODEL_TOL


@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_mx(shape: Shape, num_tokens: int) -> None:
    """The block-scaled core on the runner's MXFP8 experts (row-shuffled, UE8M0 atoms)
    against the model on the same power-of-two weights in checkpoint layout."""
    for i, (offset, invalid) in enumerate(_cases(shape)):
        packed = (num_tokens + i) % 2 == 1
        x, ids, w = _inputs(shape, num_tokens, num_tokens * 10 + i, invalid)
        gemm2_out, expanded_idx, _ = _run(
            shape, x, ids, w, packed=packed, offset=offset, block_n=16, mx=True
        )
        torch.cuda.synchronize()
        model = _reference_rows(shape, x, ids, offset, "mx")
        rows, valid = _local_rows(gemm2_out, expanded_idx, model)
        if valid.any():
            assert _mean_rel(rows, model[valid]) < MODEL_TOL


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_mx_accuracy(shape: Shape) -> None:
    """MXFP8 core vs unquantized activations on the same power-of-two weights."""
    x, ids, w = _inputs(shape, 48, seed=3)
    gemm2_out, expanded_idx, _ = _run(
        shape, x, ids, w, packed=False, offset=0, block_n=16, mx=True
    )
    torch.cuda.synchronize()
    exact = _reference_rows(shape, x, ids, 0, "exact_pow2")
    rows, valid = _local_rows(gemm2_out, expanded_idx, exact)
    err = _mean_rel(rows, exact[valid])
    print(f"{shape.name}: mx kernel {err:.4f}")
    assert err < 0.05


@functools.cache
def _trtllm_layout(shape: Shape):
    """The power-of-two weights as the flashinfer_trtllm runner holds MXFP8 experts."""
    import sglang.srt.layers.quantization.fp8_utils  # noqa: F401  (before the runner)
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

    w13, s13, w2, s2 = _weights(shape, pow2=True)

    def ue8m0(s):  # [E, M / 128, K / 128] powers of two -> [E, M, K / 32] exponents
        e = (s.log2().round() + 127).to(torch.uint8)
        return e.repeat_interleave(128, 1).repeat_interleave(4, 2).contiguous()

    layer = torch.nn.Module()
    for name, t in (
        ("w13_weight", w13.clone()),
        ("w2_weight", w2.clone()),
        ("w13_weight_scale_inv", ue8m0(s13)),
        ("w2_weight_scale_inv", ue8m0(s2)),
    ):
        setattr(layer, name, torch.nn.Parameter(t, requires_grad=False))
    flashinfer_trtllm.align_mxfp8_moe_weights_for_flashinfer_trtllm(layer)
    return tuple(
        getattr(layer, n).data
        for n in (
            "w13_weight",
            "w13_weight_scale_inv",
            "w2_weight",
            "w2_weight_scale_inv",
        )
    )


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_accuracy(shape: Shape) -> None:
    """Error against unquantized activations, next to the DeepSeekFp8 contract's."""
    x, ids, w = _inputs(shape, 48, seed=3)
    gemm2_out, expanded_idx, _ = _run(
        shape, x, ids, w, packed=False, offset=0, block_n=16
    )
    torch.cuda.synchronize()
    exact = _reference_rows(shape, x, ids, 0, "exact")
    rows, valid = _local_rows(gemm2_out, expanded_idx, exact)
    err = _mean_rel(rows, exact[valid])
    contract = _reference_rows(shape, x, ids, 0, "contract")
    err_contract = _mean_rel(contract[valid], exact[valid])
    print(f"{shape.name}: kernel {err:.4f}, DeepSeekFp8 contract {err_contract:.4f}")
    assert err < VS_CONTRACT * err_contract


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_deterministic(shape: Shape) -> None:
    offset, invalid = _cases(shape)[-1]
    x, ids, w = _inputs(shape, 96, seed=7, invalid=invalid)
    a = _run(shape, x, ids, w, packed=False, offset=offset, block_n=16)
    b = _run(shape, x, ids, w, packed=False, offset=offset, block_n=16)
    torch.cuda.synchronize()
    assert torch.equal(a[1], b[1])
    n = int((a[1] >= 0).sum())
    assert torch.equal(a[0][:n], b[0][:n])


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_localized(shape: Shape) -> None:
    """Experts homed per locality domain + per-domain claims: the same rows bitwise."""
    try:
        from deep_gemm import locality_domain
    except ImportError:
        pytest.skip("no DeepGEMM")
    if not locality_domain.is_localization_available():
        pytest.skip("no locality domains")
    w13, s13, w2, s2 = _weights(shape)
    w13_l, w2_l = _op().localize_fp8_block_experts(w13, w2)
    sm_domain = locality_domain.get_sm_locality_domains()
    offset, invalid = _cases(shape)[-1]
    for t in (5, 96, 256):
        x, ids, w = _inputs(shape, t, seed=200 + t, invalid=invalid)
        a, b = (
            _op().fp8_block_decode_moe(
                x,
                ids,
                w13_,
                s13,
                w2_,
                s2,
                swiglu_limit=shape.swiglu_limit,
                expert_offset=offset,
                sm_domain=smd,
            )
            for w13_, w2_, smd in ((w13, w2, None), (w13_l, w2_l, sm_domain))
        )
        torch.cuda.synchronize()
        assert torch.equal(a[1], b[1])
        n = int((a[1] >= 0).sum())
        assert torch.equal(a[0][:n], b[0][:n])


@pytest.mark.parametrize("mx", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_tile_domains(shape: Shape, mx: bool) -> None:
    """Per-domain claims over each expert's tiles (MegaMoE's layout): the same rows
    bitwise as one queue. Placement does not change results, so any SM map will do."""
    if shape.inter % 256 or shape.hidden % 512:
        pytest.skip("two domains need whole tiles each")
    w13, s13, w2, s2 = _trtllm_layout(shape) if mx else _weights(shape)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    sm_domain = (torch.arange(num_sms, device="cuda") % 2).to(torch.uint8)
    offset, invalid = _cases(shape)[-1]
    for t in (5, 96, 256):
        x, ids, w = _inputs(shape, t, seed=300 + t, invalid=invalid)
        a, b = (
            _op().fp8_block_decode_moe(
                x,
                ids,
                w13,
                s13,
                w2,
                s2,
                swiglu_limit=shape.swiglu_limit,
                expert_offset=offset,
                sm_domain=smd,
                tile_domains=smd is not None,
                mx=mx,
            )
            for smd in (None, sm_domain)
        )
        torch.cuda.synchronize()
        assert torch.equal(a[1], b[1])
        n = int((a[1] >= 0).sum())
        assert torch.equal(a[0][:n], b[0][:n])


@pytest.mark.parametrize("case", ["plain", "memory_saver", "meta", "cpu"])
def test_fp8_block_decode_localize_layer(monkeypatch, case: str) -> None:
    """The layer hook homes the experts per domain, except under --enable-memory-saver
    and for weights the offloader parked on meta or the host."""
    from types import SimpleNamespace

    import sglang.srt.layers.quantization.fp8_utils  # noqa: F401
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

    try:
        from deep_gemm import locality_domain
    except ImportError:
        pytest.skip("no DeepGEMM")
    if (
        not current_arch().is_sm(10, 7)
        or not locality_domain.is_localization_available()
    ):
        pytest.skip("SM107 locality domains")
    monkeypatch.setattr(
        flashinfer_trtllm,
        "get_exec",
        lambda: SimpleNamespace(
            features=SimpleNamespace(enable_memory_saver=case == "memory_saver")
        ),
    )
    w13, _, w2, _ = _weights(SHAPES[0])
    if case in ("meta", "cpu"):
        w13, w2 = w13.to(case), w2.to(case)
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
    flashinfer_trtllm.localize_fp8_block_decode_experts(layer)
    localized = case == "plain"
    for got, want in ((layer.w13_weight, w13), (layer.w2_weight, w2)):
        assert (got.data_ptr() != want.data_ptr()) == localized
    assert hasattr(layer.w13_weight, "fp8_block_sm_domain") == localized
    assert layer.w13_weight.device == w13.device
    if case != "meta":
        for got, want in ((layer.w13_weight, w13), (layer.w2_weight, w2)):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_fp8_block_decode_moe_graph_replays(shape: Shape) -> None:
    """Many replays of a graph that chains several calls of different sizes: a lost
    handoff between the kernels' roles shows up as a hang or a wrong row."""
    offset, invalid = _cases(shape)[-1]
    cases = [_inputs(shape, t, seed=100 + t, invalid=invalid) for t in (6, 37, 240)]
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
        for (x, ids, w), (gemm2_out, expanded_idx, _) in zip(cases, outs):
            model = _reference_rows(shape, x, ids, offset, "kernel")
            rows, valid = _local_rows(gemm2_out, expanded_idx, model)
            assert _mean_rel(rows, model[valid]) < MODEL_TOL


def test_fp8_block_decode_moe_shape_predicate() -> None:
    from sglang.kernels.ops.moe.fp8_block_decode_moe import is_supported_shape

    assert is_supported_shape(256, 8, 6144, 256)
    assert is_supported_shape(256, 8, 8192, 256)
    assert not is_supported_shape(256, 8, 9216, 256)


def test_explicit_mxfp8_decode_backend_requantizes_block_fp8(monkeypatch) -> None:
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.layers.quantization import fp8 as fp8_mod
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
    from sglang.srt.runtime_context import get_platform

    if not get_platform().is_sm100:
        pytest.skip("SM100/SM103 Blackwell only")

    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
    )
    monkeypatch.setattr(fp8_mod, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE)
    monkeypatch.setattr(
        fp8_mod,
        "get_moe_runner_backend",
        lambda: MoeRunnerBackend.FLASHINFER_TRTLLM_MXFP8_DECODE,
    )
    with envs.SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8.override(None):
        assert Fp8MoEMethod(quant_cfg).block_fp8_as_mxfp8
    with envs.SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8.override(False):
        assert not Fp8MoEMethod(quant_cfg).block_fp8_as_mxfp8


@pytest.mark.parametrize("mx", [False, True])
@pytest.mark.parametrize("score_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [1, 4, 48, 256])
def test_fused_router_matches_unfused_bit_exact(mx, score_dtype, num_tokens):
    """Fused AOT-numerics sigmoid top-k + route_amax matches moe_fused_gate + fp8_block_decode_moe bit-exact."""
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

    shape = SHAPES[0]  # glm5_tp8: E=256, K=8, H=6144, I=256
    if mx:
        w13_run, s13_run, w2_run, s2_run = _trtllm_layout(shape)
    else:
        w13_run, s13_run, w2_run, s2_run = _weights(shape, pow2=False)

    g = torch.Generator(device="cuda").manual_seed(700 + num_tokens + int(mx) * 17)
    x = torch.randn(
        num_tokens, shape.hidden, device="cuda", generator=g, dtype=torch.bfloat16
    )
    scores = torch.randn(
        num_tokens, shape.num_experts, device="cuda", generator=g, dtype=score_dtype
    )
    bias = (
        torch.randn(shape.num_experts, device="cuda", generator=g, dtype=torch.float32)
        * 0.2
    )

    for renormalize, apply_scale, scale_factor in (
        (True, True, 2.5),
        (True, False, 1.0),
    ):
        ref_w, ref_i = moe_fused_gate(
            scores,
            bias,
            shape.top_k,
            scoring_func="sigmoid",
            renormalize=renormalize,
            routed_scaling_factor=scale_factor,
            apply_routed_scaling_factor_on_output=apply_scale,
            aot_gate_numerics=True,
        )
        ref_out, ref_idx, _ = _op().fp8_block_decode_moe(
            x, ref_i, w13_run, s13_run, w2_run, s2_run, mx=mx
        )
        fused_out, fused_idx, fused_w = _op().fp8_block_decode_moe_fused_router(
            x,
            scores,
            bias,
            w13_run,
            s13_run,
            w2_run,
            s2_run,
            top_k=shape.top_k,
            renormalize=renormalize,
            routed_scaling_factor=scale_factor,
            apply_scale=apply_scale,
            mx=mx,
        )
        assert torch.equal(fused_w, ref_w), (
            f"weights mismatch max={(fused_w - ref_w).abs().max().item()}"
        )
        assert torch.equal(fused_idx, ref_idx), "expanded_idx mismatch"
        assert torch.equal(fused_out, ref_out), "gemm2_out mismatch"


def test_fused_router_max_tokens_threshold() -> None:
    """Runtime dispatch caps fused single-CTA routing at the M=8 crossover."""
    assert _op().FUSED_ROUTER_MAX_TOKENS == 8
    assert _op().FUSED_ROUTER_MAX_TOKENS < _op().MAX_TOKENS


@pytest.mark.parametrize("num_tokens", [1, 4, 7, 8, 16, 32, 64])
def test_fused_shared_matches_unfused_bit_exact(num_tokens: int) -> None:
    """Fused shared+routed MXFP8 MoE matches separate routed + shared expert bit-exact."""
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

    shape = SHAPES[0]  # glm5_tp8: E=256, K=8, H=6144, I=256
    w13, s13, w2, s2 = _trtllm_layout(shape)
    sh_w13 = w13[0].contiguous()
    sh_s13 = s13[0].contiguous()
    sh_w2 = w2[0].contiguous()
    sh_s2 = s2[0].contiguous()

    g = torch.Generator(device="cuda").manual_seed(913 + num_tokens)
    x = torch.randn(
        num_tokens, shape.hidden, device="cuda", generator=g, dtype=torch.bfloat16
    )
    scores = torch.randn(
        num_tokens, shape.num_experts, device="cuda", generator=g, dtype=torch.float32
    )
    bias = (
        torch.randn(shape.num_experts, device="cuda", generator=g, dtype=torch.float32)
        * 0.2
    )

    sh_ids = torch.zeros((num_tokens, shape.top_k), dtype=torch.int32, device="cuda")
    g2_sh, idx_sh, _ = _op().fp8_block_decode_moe(x, sh_ids, w13, s13, w2, s2, mx=True)
    sh_ref = g2_sh[idx_sh.view(num_tokens, shape.top_k)[:, 0]]

    ref_w, ref_i = moe_fused_gate(
        scores,
        bias,
        shape.top_k,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        aot_gate_numerics=True,
    )
    ref_out, ref_idx, _ = _op().fp8_block_decode_moe(
        x, ref_i, w13, s13, w2, s2, mx=True
    )

    fused_out, fused_idx, _, fused_sh = _op().fp8_block_decode_moe_fused_shared(
        x, ref_i, w13, s13, w2, s2, sh_w13, sh_s13, sh_w2, sh_s2
    )
    assert torch.equal(fused_sh, sh_ref)
    assert torch.equal(fused_idx, ref_idx + num_tokens)
    assert torch.equal(fused_out[num_tokens:], ref_out)

    if num_tokens <= _op().FUSED_ROUTER_MAX_TOKENS:
        fr_out, fr_idx, fr_w, fr_sh = _op().fp8_block_decode_moe_fused_router_shared(
            x,
            scores,
            bias,
            w13,
            s13,
            w2,
            s2,
            sh_w13,
            sh_s13,
            sh_w2,
            sh_s2,
            top_k=shape.top_k,
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_scale=True,
        )
        assert torch.equal(fr_w, ref_w)
        assert torch.equal(fr_sh, sh_ref)
        assert torch.equal(fr_idx, ref_idx + num_tokens)
        assert torch.equal(fr_out[num_tokens:], ref_out)


def test_pack_shared_expert_block_fp8_for_mxfp8_moe() -> None:
    """Lossless DeepGEMM UE8M0 shared-expert repacking matches fp8_block_gemv and BF16."""
    from sglang.kernels.ops.gemm.fp8_block_gemv import fp8_block_gemv
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        get_or_pack_shared_expert_mxfp8,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        quant_weight_ue8m0,
        transform_scale_ue8m0,
    )

    shape = SHAPES[0]
    g = torch.Generator(device="cuda").manual_seed(1313)
    w_gu_bf16 = torch.randn(
        2 * shape.inter, shape.hidden, dtype=torch.bfloat16, device="cuda", generator=g
    ) * (shape.hidden**-0.5)
    w_dn_bf16 = torch.randn(
        shape.hidden, shape.inter, dtype=torch.bfloat16, device="cuda", generator=g
    ) * (shape.inter**-0.5)
    w_gu_q, s_gu_f = quant_weight_ue8m0(w_gu_bf16, [128, 128])
    s_gu_p = transform_scale_ue8m0(s_gu_f, mn=2 * shape.inter, block_mn=128)
    w_dn_q, s_dn_f = quant_weight_ue8m0(w_dn_bf16, [128, 128])
    s_dn_p = transform_scale_ue8m0(s_dn_f, mn=shape.hidden, block_mn=128)

    sh_w13, sh_s13, sh_w2, sh_s2 = get_or_pack_shared_expert_mxfp8(
        w_gu_q, s_gu_p, w_dn_q, s_dn_p
    )
    hit = get_or_pack_shared_expert_mxfp8(
        w_gu_q, s_gu_p, w_dn_q, s_dn_p, allow_pack=False
    )
    assert hit is not None and hit[0].data_ptr() == sh_w13.data_ptr()

    rw13, rs13, rw2, rs2 = _trtllm_layout(shape)
    for m in (1, 4, 8):
        x = torch.randn(
            m, shape.hidden, dtype=torch.bfloat16, device="cuda", generator=g
        )
        ids = torch.zeros((m, shape.top_k), dtype=torch.int32, device="cuda")
        gu_g = fp8_block_gemv(x, w_gu_q, s_gu_p)
        act_g = (
            torch.nn.functional.silu(gu_g[:, : shape.inter].float())
            * gu_g[:, shape.inter :].float()
        ).bfloat16()
        out_gemv = fp8_block_gemv(act_g, w_dn_q, s_dn_p)
        _, _, _, out_mx = _op().fp8_block_decode_moe_fused_shared(
            x, ids, rw13, rs13, rw2, rs2, sh_w13, sh_s13, sh_w2, sh_s2
        )
        cos = torch.nn.functional.cosine_similarity(
            out_mx.float().flatten(), out_gemv.float().flatten(), dim=0
        ).item()
        assert cos > 0.995, f"M={m} shared MXFP8 packing cosine={cos}"

    # In-place update bumps _version and invalidates the cached pack.
    w_gu_q.copy_(w_gu_q)
    assert (
        get_or_pack_shared_expert_mxfp8(
            w_gu_q, s_gu_p, w_dn_q, s_dn_p, allow_pack=False
        )
        is None
    )


def test_pack_shared_expert_native_mxfp8_for_mxfp8_moe() -> None:
    """Lossless native 1x32 UE8M0 shared-expert repacking matches FlashInfer mm_mxfp8."""
    from flashinfer import block_scale_interleave, mm_mxfp8, mxfp8_quantize

    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        get_or_pack_shared_expert_mxfp8,
    )

    shape = SHAPES[0]
    g = torch.Generator(device="cuda").manual_seed(1414)
    w_gu_bf16 = torch.randn(
        2 * shape.inter, shape.hidden, dtype=torch.bfloat16, device="cuda", generator=g
    ) * (shape.hidden**-0.5)
    w_dn_bf16 = torch.randn(
        shape.hidden, shape.inter, dtype=torch.bfloat16, device="cuda", generator=g
    ) * (shape.inter**-0.5)
    w_gu_q, s_gu_u8 = mxfp8_quantize(w_gu_bf16, is_sf_swizzled_layout=False)
    w_dn_q, s_dn_u8 = mxfp8_quantize(w_dn_bf16, is_sf_swizzled_layout=False)
    s_gu_u8 = s_gu_u8.view(torch.uint8).reshape(2 * shape.inter, shape.hidden // 32)
    s_dn_u8 = s_dn_u8.view(torch.uint8).reshape(shape.hidden, shape.inter // 32)
    s_gu_sw = block_scale_interleave(s_gu_u8.contiguous()).contiguous()
    s_dn_sw = block_scale_interleave(s_dn_u8.contiguous()).contiguous()

    sh_w13, sh_s13, sh_w2, sh_s2 = get_or_pack_shared_expert_mxfp8(
        w_gu_q, s_gu_u8, w_dn_q, s_dn_u8
    )
    hit = get_or_pack_shared_expert_mxfp8(
        w_gu_q, s_gu_u8, w_dn_q, s_dn_u8, allow_pack=False
    )
    assert hit is not None and hit[0].data_ptr() == sh_w13.data_ptr()

    rw13, rs13, rw2, rs2 = _trtllm_layout(shape)
    for m in (1, 4, 8, 16, 32):
        x = torch.randn(
            m, shape.hidden, dtype=torch.bfloat16, device="cuda", generator=g
        )
        ids = torch.zeros((m, shape.top_k), dtype=torch.int32, device="cuda")
        x_q, x_sf = mxfp8_quantize(x, is_sf_swizzled_layout=True)
        gu_ref = mm_mxfp8(x_q, w_gu_q.t(), x_sf, s_gu_sw, out_dtype=torch.bfloat16)
        act_ref = (
            torch.nn.functional.silu(gu_ref[:, : shape.inter].float())
            * gu_ref[:, shape.inter :].float()
        ).bfloat16()
        act_q, act_sf = mxfp8_quantize(act_ref, is_sf_swizzled_layout=True)
        out_ref = mm_mxfp8(act_q, w_dn_q.t(), act_sf, s_dn_sw, out_dtype=torch.bfloat16)
        _, _, _, out_mx = _op().fp8_block_decode_moe_fused_shared(
            x, ids, rw13, rs13, rw2, rs2, sh_w13, sh_s13, sh_w2, sh_s2
        )
        cos = torch.nn.functional.cosine_similarity(
            out_mx.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.998, f"M={m} native MXFP8 shared packing cosine={cos}"


def test_ordinary_decode_topk16_and_fused_shared_topk10() -> None:
    """Ordinary decode keeps top_k=16 (4096 rows); fused shared supports top_k=10 and rejects top_k=16."""
    op = _op()
    assert op.is_supported_shape(256, 16, 6144, 256)
    assert not op.is_fused_shared_supported_shape(256, 16, 6144, 256)
    assert op.is_fused_shared_supported_shape(256, 10, 6144, 256)

    shape16 = Shape("topk16_ordinary", 256, 256, 16, 6144, 256)
    x16, ids16, w16 = _inputs(shape16, 8, seed=1616)
    gemm2_out, expanded_idx, _ = _run(
        shape16, x16, ids16, w16, packed=False, offset=0, block_n=16
    )
    torch.cuda.synchronize()
    ref16 = _reference_rows(shape16, x16, ids16, 0, "kernel")
    rows16, valid16 = _local_rows(gemm2_out, expanded_idx, ref16)
    assert _mean_rel(rows16, ref16[valid16]) < MODEL_TOL

    shape10 = Shape("topk10_fused_shared", 256, 256, 10, 6144, 256)
    w13, s13, w2, s2 = _trtllm_layout(shape10)
    sh_w13, sh_s13, sh_w2, sh_s2 = w13[0], s13[0], w2[0], s2[0]
    x10, ids10, _ = _inputs(shape10, 8, seed=1010)
    ref_out, ref_idx, _ = op.fp8_block_decode_moe(x10, ids10, w13, s13, w2, s2, mx=True)
    fs_out, fs_idx, _, fs_sh = op.fp8_block_decode_moe_fused_shared(
        x10, ids10, w13, s13, w2, s2, sh_w13, sh_s13, sh_w2, sh_s2
    )
    torch.cuda.synchronize()
    assert torch.equal(fs_idx, ref_idx + 8)
    assert torch.equal(fs_out[8:], ref_out)
    assert fs_sh.shape == (8, shape10.hidden)


def test_cross_warp_route_bits_barrier_stress() -> None:
    """Repeated eager and CUDA-graph replays selecting high-warp experts (e.g. 224) never lose route bits."""
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_sigmoid_bias_packed

    op = _op()
    shape = SHAPES[0]
    E, K, H = shape.num_experts, shape.top_k, shape.hidden
    w13, s13, w2, s2 = _trtllm_layout(shape)
    sh_w13, sh_s13, sh_w2, sh_s2 = w13[0], s13[0], w2[0], s2[0]
    g = torch.Generator(device="cuda").manual_seed(2240)
    # Bias experts in warps 4..7 (including 224) so warp 0 atomics race any unbarriered init.
    w_gate = torch.zeros(E, H, dtype=torch.bfloat16, device="cuda")
    bias = torch.full((E,), -10.0, dtype=torch.float32, device="cuda")
    target_experts = [224, 225, 226, 227, 252, 253, 254, 255]
    for idx, e in enumerate(target_experts):
        bias[e] = 10.0 - 0.1 * idx

    for m in (1, 4, 12):
        x = torch.randn(m, H, dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
        packed_ka = tiny_gemm_sigmoid_bias_packed(x, w_gate, bias)
        ids_ref = (
            torch.tensor(target_experts, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(m, K)
            .contiguous()
        )
        ref_out, ref_idx, _, ref_sh = op.fp8_block_decode_moe_fused_shared(
            x, ids_ref, w13, s13, w2, s2, sh_w13, sh_s13, sh_w2, sh_s2
        )
        torch.cuda.synchronize()
        for _ in range(50):
            g2, eidx, _, sh = op.fp8_block_decode_moe_packed_router_shared(
                x,
                packed_ka,
                w13,
                s13,
                w2,
                s2,
                sh_w13,
                sh_s13,
                sh_w2,
                sh_s2,
                top_k=K,
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_scale=True,
            )
            assert torch.equal(eidx, ref_idx)
            assert torch.equal(g2, ref_out)
            assert torch.equal(sh, ref_sh)

    # Also stress kFusedRouter=false shared route at M=16, 32 with high-warp experts.
    for m in (16, 32):
        x = torch.randn(m, H, dtype=torch.bfloat16, device="cuda", generator=g) * 0.25
        ids = (
            torch.tensor(target_experts, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(m, K)
            .contiguous()
        )
        ref_routed, ref_ridx, _ = op.fp8_block_decode_moe(
            x, ids, w13, s13, w2, s2, mx=True
        )
        torch.cuda.synchronize()
        for _ in range(50):
            g2, eidx, _, _ = op.fp8_block_decode_moe_fused_shared(
                x, ids, w13, s13, w2, s2, sh_w13, sh_s13, sh_w2, sh_s2
            )
            assert torch.equal(eidx, ref_ridx + m)
            assert torch.equal(g2[m:], ref_routed)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
