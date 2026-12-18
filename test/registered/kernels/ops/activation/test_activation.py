import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.activation.activation import (
    SUPPORTED_ACTIVATIONS,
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


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", UNARY_SHAPES)
def test_relu2_correctness(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    x = torch.randn(shape, dtype=dtype, device="cuda")
    out = relu2(x)
    expected = F.relu(x.float()).pow(2).to(dtype=dtype)
    atol, rtol = _tolerances(dtype)
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", UNARY_SHAPES)
def test_relu2_out_param(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    x = torch.randn(shape, dtype=dtype, device="cuda")
    out = torch.empty(shape, dtype=dtype, device="cuda")
    result = relu2(x, out)
    assert result is out
    expected = F.relu(x.float()).pow(2).to(dtype=dtype)
    atol, rtol = _tolerances(dtype)
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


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


def test_swiglu_oai_row_offset_past_int32_boundary() -> None:
    """Row offsets past 2**31 must not wrap in int32 for either MiniMax-M3 kernel."""
    from sglang.kernels.ops.activation.minimax_m3_swiglu import (
        swiglu_oai_mxfp8_quant,
        swiglu_oai_split,
    )

    n_inter = 128
    two_i = 2 * n_inter
    slot = 4 * two_i
    stride0 = (1 << 30) + slot
    base = 1 << 31
    total_elems = (1 << 32) + 4 * slot
    needed_bytes = total_elems * 2 + (512 << 20)
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < needed_bytes:
        pytest.skip(f"Need {needed_bytes / (1 << 30):.1f} GiB free VRAM")

    backing = torch.zeros(total_elems, dtype=torch.bfloat16, device="cuda")
    # Poison the signed-int32 wrapped address for row 2 (base + int32(2 * stride0)).
    backing[2 * slot : 2 * slot + two_i] = 5.0
    for row_idx, val in enumerate((1.0, 2.0, 3.0)):
        start = base + row_idx * stride0
        backing[start : start + two_i] = val

    x = torch.as_strided(
        backing, size=(3, two_i), stride=(stride0, 1), storage_offset=base
    )
    out = torch.as_strided(
        backing, size=(3, n_inter), stride=(stride0, 1), storage_offset=base + two_i
    )

    alpha, beta, limit = 1.702, 1.0, 7.0
    swiglu_oai_split(x, alpha=alpha, beta=beta, limit=limit, out=out)
    ref_out = swiglu_oai_split(x.contiguous(), alpha=alpha, beta=beta, limit=limit)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    assert (
        torch.count_nonzero(backing[2 * slot + two_i : 2 * slot + two_i + n_inter]) == 0
    )

    q, s = swiglu_oai_mxfp8_quant(x, alpha=alpha, beta=beta, limit=limit)
    q_ref, s_ref = swiglu_oai_mxfp8_quant(
        x.contiguous(), alpha=alpha, beta=beta, limit=limit
    )
    assert torch.equal(q, q_ref)
    assert torch.equal(s, s_ref)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
