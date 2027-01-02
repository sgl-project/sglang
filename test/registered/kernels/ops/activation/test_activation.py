import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.activation.activation import (
    SUPPORTED_ACTIVATIONS,
    new_gelu,
    quick_gelu,
    relu2,
    run_activation,
    silu_and_mul_with_activation_rounding,
    silu_and_mul_with_fp32_gate,
)
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=20, stage="nightly", runner_config="1-gpu-large")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


OPS = SUPPORTED_ACTIVATIONS
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
# The kernel requires hidden % (kMaxVecBytes / sizeof(T)) == 0, and kMaxVecBytes
# is 32 on Blackwell vs 16 before it -- so the tightest constraint is a 16-element
# vector for fp16/bf16. hidden=8 shapes (last dim 16) are rejected outright there
# and are dropped rather than made arch-conditional.
SHAPES = get_ci_test_range(
    full_range=[
        (83, 1024),
        (2, 3, 512),
        (1, 17, 4096),
        (48, 3072),
        (38, 8192),
        (39, 32768),
        *[(2**x, 2048) for x in range(0, 15, 2)],
        *[(2**x, 65536) for x in range(0, 5, 2)],
    ],
    ci_range=[(2, 3, 512), (48, 3072), (38, 8192)],
)


def _reference(op_name: str, x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    lhs = x[..., :d].float()
    rhs = x[..., d:]
    if op_name == "silu":
        act = F.silu(lhs)
    elif op_name == "gelu":
        act = F.gelu(lhs, approximate="none")
    else:
        act = F.gelu(lhs, approximate="tanh")
    return act.to(dtype=x.dtype) * rhs


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return 1e-2, 1e-2


@pytest.mark.skipif(torch.version.cuda is None, reason="CUDA activation kernel")
def test_silu_and_mul_fp32_gate_rounds_only_the_final_product() -> None:
    # Exercise every BF16 gate, including signed zeros, subnormals and NaNs.
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    gate = bits.view(torch.bfloat16).reshape(2, 32, 1024)
    up = gate.flip(-1)
    packed = torch.cat((gate, up), dim=-1)
    expected = (F.silu(gate.float()) * up.float()).to(gate.dtype)
    actual = silu_and_mul_with_fp32_gate(packed)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("op_name", OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_activation_correctness(
    op_name: str, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    x = torch.randn(shape, dtype=dtype, device="cuda")
    out = run_activation(op_name, x, None)
    expected = _reference(op_name, x)
    atol, rtol = _tolerances(dtype)
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("op_name", OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_activation_out_param(
    op_name: str, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    x = torch.randn(shape, dtype=dtype, device="cuda")
    out = torch.empty(shape[:-1] + (shape[-1] // 2,), dtype=dtype, device="cuda")
    result = run_activation(op_name, x, out)
    assert result is out
    expected = _reference(op_name, x)
    atol, rtol = _tolerances(dtype)
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


FILTER_SHAPES = get_ci_test_range(
    full_range=[(83, 1024), (256, 2048), (1024, 4096)],
    ci_range=[(83, 1024)],
)
EXPERT_STEPS = [1, 16]


@pytest.mark.parametrize("op_name", OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", FILTER_SHAPES)
@pytest.mark.parametrize("expert_step", EXPERT_STEPS)
def test_activation_filter_expert(
    op_name: str,
    dtype: torch.dtype,
    shape: tuple[int, int],
    expert_step: int,
) -> None:
    """expert_ids[token // expert_step] == -1 must leave the output row untouched."""
    num_tokens = shape[0]
    x = torch.randn(shape, dtype=dtype, device="cuda")
    # Pre-fill out with a sentinel so we can detect untouched rows.
    sentinel = float("nan")
    out = torch.full(
        shape[:-1] + (shape[-1] // 2,),
        sentinel,
        dtype=dtype,
        device="cuda",
    )

    num_groups = (num_tokens + expert_step - 1) // expert_step
    expert_ids = torch.randint(
        low=0, high=8, size=(num_groups,), dtype=torch.int32, device="cuda"
    )
    skip_mask = torch.rand(num_groups, device="cuda") < 0.4
    expert_ids[skip_mask] = -1

    result = run_activation(op_name, x, out, expert_ids, expert_step)
    assert result is out

    token_skip = skip_mask[torch.arange(num_tokens, device="cuda") // expert_step]
    expected = _reference(op_name, x)
    atol, rtol = _tolerances(dtype)

    kept = ~token_skip
    if kept.any():
        torch.testing.assert_close(out[kept], expected[kept], atol=atol, rtol=rtol)
    if token_skip.any():
        assert torch.isnan(out[token_skip]).all(), (
            "filter_expert kernel touched rows whose expert_id is -1"
        )


@pytest.mark.parametrize("op_name", OPS)
def test_activation_filter_expert_all_skipped(op_name: str) -> None:
    """If every expert id is -1, the output must be left entirely untouched."""
    shape = (32, 512)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    out = torch.full(
        shape[:-1] + (shape[-1] // 2,),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    expert_ids = torch.full((shape[0],), -1, dtype=torch.int32, device="cuda")
    run_activation(op_name, x, out, expert_ids, 1)
    assert torch.isnan(out).all()


@pytest.mark.parametrize("op_name", OPS)
def test_activation_filter_expert_none_skipped(op_name: str) -> None:
    """No -1 in expert_ids must yield bit-identical output to the unfiltered path."""
    shape = (64, 512)
    dtype = torch.bfloat16
    x = torch.randn(shape, dtype=dtype, device="cuda")
    expert_ids = torch.zeros((shape[0],), dtype=torch.int32, device="cuda")
    out_filtered = run_activation(op_name, x, None, expert_ids, 1)
    out_unfiltered = run_activation(op_name, x, None)
    torch.testing.assert_close(out_filtered, out_unfiltered, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("op_name", OPS)
@pytest.mark.parametrize("block_m", [16, 64])
def test_activation_sorted_rows(op_name: str, block_m: int) -> None:
    """Sorted MoE layout: rows past num_tokens_post_padded, padding sentinels and
    -1 expert blocks are left untouched; every other row is bit-identical."""
    num_valid, num_blocks = 300, 40
    rows = num_blocks * block_m + 7  # buffer tail past the last full block
    num_post = (num_blocks - 3) * block_m
    sorted_ids = torch.randint(0, num_valid, (rows,), dtype=torch.int32, device="cuda")
    sorted_ids[torch.rand(rows, device="cuda") < 0.3] = num_valid
    expert_ids = torch.randint(
        0, 8, (num_blocks + 1,), dtype=torch.int32, device="cuda"
    )
    expert_ids[::5] = -1
    x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
    out = torch.full((rows, 512), float("nan"), dtype=x.dtype, device="cuda")

    run_activation(
        op_name,
        x,
        out,
        expert_ids,
        block_m,
        sorted_token_ids=sorted_ids,
        num_tokens_post_padded=torch.tensor(
            [num_post], dtype=torch.int32, device="cuda"
        ),
        num_valid_tokens=num_valid,
    )

    row = torch.arange(rows, device="cuda")
    kept = (row < num_post) & (sorted_ids < num_valid)
    kept &= expert_ids[row // block_m] != -1
    assert torch.equal(out[kept], run_activation(op_name, x, None)[kept])
    assert torch.isnan(out[~kept]).all()


def test_activation_filter_expert_int64_under_torch_compile() -> None:
    """torch.topk routing ids remain usable after AOTAutograd realizes int64."""
    shape = (32, 512)
    dtype = torch.bfloat16
    x = torch.randn(shape, dtype=dtype, device="cuda")
    expert_ids = torch.zeros((shape[0],), dtype=torch.int64, device="cuda")
    expert_ids[::3] = -1
    out = torch.full(
        shape[:-1] + (shape[-1] // 2,),
        float("nan"),
        dtype=dtype,
        device="cuda",
    )

    def compiled_activation(input, output, routing_ids):
        return run_activation("silu", input, output, routing_ids, 1)

    result = torch.compile(compiled_activation, fullgraph=True)(x, out, expert_ids)
    assert result is out

    skipped = expert_ids == -1
    assert torch.isnan(out[skipped]).all()
    torch.testing.assert_close(
        out[~skipped],
        _reference("silu", x)[~skipped],
        atol=1e-2,
        rtol=1e-2,
    )


UNARY_SHAPES = get_ci_test_range(
    full_range=[
        (7, 16),
        (83, 1024),
        (3, 5, 16),
        (2, 3, 512),
        (1, 17, 4096),
        (38, 4096),
        *[(2**x, 2048) for x in range(0, 15, 2)],
    ],
    ci_range=[(7, 16), (2, 3, 512), (38, 4096)],
)


UNARY_TAIL_SHAPES = [
    (0, 128),
    (1,),
    (15,),
    (7, 19),
    (3, 5, 17),
]

UNARY_OPS = {"relu2": relu2, "new_gelu": new_gelu, "quick_gelu": quick_gelu}


def _unary_reference(op_name: str, x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    if op_name == "relu2":
        return F.relu(xf).pow(2).to(dtype=x.dtype)
    if op_name == "new_gelu":
        return F.gelu(xf, approximate="tanh").to(dtype=x.dtype)
    if op_name == "quick_gelu":
        return (xf * torch.sigmoid(1.702 * xf)).to(dtype=x.dtype)
    raise ValueError(f"Unknown unary op: {op_name}")


def _unary_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    return (1e-6, 1e-6) if dtype == torch.float32 else _tolerances(dtype)


@pytest.mark.parametrize("op_name", UNARY_OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [*UNARY_SHAPES, *UNARY_TAIL_SHAPES])
def test_unary_activation_correctness(
    op_name: str, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    x = torch.randn(shape, dtype=dtype, device="cuda") * 3.0
    out = UNARY_OPS[op_name](x)
    expected = _unary_reference(op_name, x)
    atol, rtol = _unary_tolerances(dtype)
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("op_name", UNARY_OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [*UNARY_SHAPES, *UNARY_TAIL_SHAPES])
def test_unary_activation_out_param(
    op_name: str, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    x = torch.randn(shape, dtype=dtype, device="cuda") * 3.0
    out = torch.empty(shape, dtype=dtype, device="cuda")
    result = UNARY_OPS[op_name](x, out)
    assert result is out
    expected = _unary_reference(op_name, x)
    atol, rtol = _unary_tolerances(dtype)
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    torch.version.cuda is None, reason="CUDA unary activation layer test"
)
@pytest.mark.parametrize("op_name", UNARY_OPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_unary_layer_dispatch_compile_and_cudagraph(
    op_name: str, dtype: torch.dtype
) -> None:
    from sglang.srt.layers.activation import NewGELU, QuickGELU, ReLU2

    layer = {"relu2": ReLU2, "new_gelu": NewGELU, "quick_gelu": QuickGELU}[op_name]()
    op_fn = UNARY_OPS[op_name]
    atol, rtol = _unary_tolerances(dtype)

    cpu_x = torch.randn((4, 33), dtype=dtype, device="cpu")
    torch.testing.assert_close(
        layer(cpu_x), layer.forward_native(cpu_x), atol=0.0, rtol=0.0
    )

    base = torch.randn((66, 512), dtype=dtype, device="cuda")
    strided = base[:, ::2]
    strided_1d = base.view(-1)[::2]
    assert not strided.is_contiguous() and not strided_1d.is_contiguous()
    torch.testing.assert_close(
        layer(strided), layer.forward_native(strided), atol=atol, rtol=rtol
    )
    for bad_in in (strided_1d, strided):
        with pytest.raises(AssertionError, match="input must be contiguous"):
            op_fn(bad_in)
        contig_in = torch.empty_like(bad_in, memory_format=torch.contiguous_format)
        with pytest.raises(AssertionError, match="out must be contiguous"):
            op_fn(contig_in, bad_in)

    unaligned = base.view(-1)[1 : 1 + 65 * 515].view(65, 515)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16 != 0
    torch.testing.assert_close(
        op_fn(unaligned), _unary_reference(op_name, unaligned), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        layer(unaligned), _unary_reference(op_name, unaligned), atol=atol, rtol=rtol
    )

    inplace_aligned = base.clone()
    assert op_fn(inplace_aligned, inplace_aligned) is inplace_aligned
    torch.testing.assert_close(
        inplace_aligned, _unary_reference(op_name, base), atol=atol, rtol=rtol
    )
    inplace_buf = base.clone()
    inplace_unaligned = inplace_buf.view(-1)[1 : 1 + 65 * 515].view(65, 515)
    assert op_fn(inplace_unaligned, inplace_unaligned) is inplace_unaligned
    torch.testing.assert_close(
        inplace_unaligned, _unary_reference(op_name, unaligned), atol=atol, rtol=rtol
    )
    with pytest.raises(AssertionError, match="Output shape"):
        op_fn(base, torch.empty(base.numel(), dtype=dtype, device="cuda"))

    torch._dynamo.reset()
    x = torch.randn((33, 515), dtype=dtype, device="cuda")
    compiled = torch.compile(layer, fullgraph=True)
    torch.testing.assert_close(
        compiled(x), _unary_reference(op_name, x), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        compiled(unaligned), _unary_reference(op_name, unaligned), atol=atol, rtol=rtol
    )

    gx = torch.randn((64, 1024), dtype=dtype, device="cuda")
    gout = layer(gx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = layer(gx)
    gx.neg_()
    graph.replay()
    torch.testing.assert_close(
        gout, _unary_reference(op_name, gx), atol=atol, rtol=rtol
    )


@pytest.mark.parametrize(
    "cls_name, jit_name", [("NewGELU", "new_gelu"), ("ReLU2", "relu2")]
)
def test_unary_layer_hip_dispatch_without_cuda_imports(
    monkeypatch: pytest.MonkeyPatch, cls_name: str, jit_name: str
) -> None:
    """ROCm skips the _is_cuda JIT imports; HIP dispatch must not fall through to forward_cuda."""
    import sglang.kernels.fused_op as fused_op_mod
    import sglang.srt.layers.activation as act_layers

    monkeypatch.setattr(fused_op_mod, "_platform_key", lambda: "hip")
    monkeypatch.delattr(act_layers, jit_name, raising=False)
    layer = getattr(act_layers, cls_name)()
    x = torch.randn((4, 32), dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(layer(x), layer.forward_native(x), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("fast_math", [True, False])
def test_relu2_preserves_nan(fast_math: bool) -> None:
    """ReLU2 must propagate NaN while mapping negative infinity to zero."""
    x = torch.tensor(
        [[float("nan"), -float("inf"), -2.0, 0.0, 2.0, float("inf")] + [1.0] * 10],
        device="cuda",
        dtype=torch.bfloat16,
    )
    expected = F.relu(x).square()
    torch.testing.assert_close(relu2(x, fast_math=fast_math), expected, equal_nan=True)


def test_relu2_negative_inputs_zeroed() -> None:
    """All-negative input must produce an all-zero output."""
    x = -torch.rand((64, 512), dtype=torch.bfloat16, device="cuda") - 1e-3
    out = relu2(x)
    assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("limit", [0.0, 6.3, 10.0])
@pytest.mark.skipif(not is_sm90_supported(), reason="Hopper rounding contract")
def test_rounded_silu_clamp_graph(dtype, limit):
    # Include all input bit patterns, especially eager rounding boundaries,
    # infinities and NaNs; the activation must round before multiplying up.
    values = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .to(torch.int16)
        .view(dtype)
    )
    x = torch.cat((values.view(-1, 32), values.roll(17953).view(-1, 32)), dim=1)

    def reference():
        gate, up = x.chunk(2, dim=-1)
        if limit > 0:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        return F.silu(gate) * up

    actual = silu_and_mul_with_activation_rounding(x, clamp_limit=limit)
    torch.testing.assert_close(actual, reference(), rtol=0, atol=0, equal_nan=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        silu_and_mul_with_activation_rounding(x, actual, clamp_limit=limit)
    x.neg_()
    graph.replay()
    torch.testing.assert_close(actual, reference(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rounded_silu_table_matches_the_computed_kernel(dtype):
    """The table path must reproduce the expf/divide kernel's bytes for every
    gate bit pattern, out of place and in place."""
    from sglang.kernels.ops.activation import activation as act

    if act._silu_rounding_table(torch.empty(1, dtype=dtype, device="cuda")) is None:
        pytest.skip("the SiLU table runs on sm_90 and sm_10x only")
    gate = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .to(torch.int16)
        .view(dtype)
        .view(-1, 512)
    )
    up = torch.randn(gate.shape, device="cuda").to(dtype)
    x = torch.cat((gate, up), dim=1)
    expected = torch.empty_like(gate)
    act.activation_module(dtype, fast_math=False).run_activation_with_rounding(
        x, expected, "silu", 0.0
    )
    actual = silu_and_mul_with_activation_rounding(x)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    in_place = act.silu_and_mul_with_activation_rounding_(x.clone())
    assert torch.equal(in_place.view(torch.int16), expected.view(torch.int16))


def test_swiglu_oai_split_is_the_marlin_gpt_oss_activation() -> None:
    """Marlin's GPT-OSS-style activation, gate * sigmoid(alpha * gate) * (up + 1)
    with gate clamped above and up clamped both ways, runs through
    swiglu_oai_split(beta=1). It must match that formula, be no less accurate than
    the bf16 elementwise version it replaced, and write into the given buffer."""
    from sglang.kernels.ops.activation.minimax_m3_swiglu import swiglu_oai_split

    alpha, limit, inter = 1.702, 7.0, 2880
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn((257, 2 * inter), device="cuda", generator=g) * 4).to(
        torch.bfloat16
    )

    def gpt_oss(t: torch.Tensor) -> torch.Tensor:
        gate = t[:, :inter].clamp(max=limit)
        up = t[:, inter:].clamp(min=-limit, max=limit)
        return gate * torch.sigmoid(gate * alpha) * (up + 1)

    reference = gpt_oss(x.float())
    out = torch.empty((x.shape[0], inter), device="cuda", dtype=torch.bfloat16)
    result = swiglu_oai_split(x, alpha, 1.0, limit, out=out)

    assert result.data_ptr() == out.data_ptr()
    fused_err = (out.float() - reference).abs().max()
    bf16_err = (gpt_oss(x).float() - reference).abs().max()
    assert fused_err <= bf16_err, (fused_err, bf16_err)
    torch.testing.assert_close(out.float(), reference, rtol=1.6e-2, atol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
