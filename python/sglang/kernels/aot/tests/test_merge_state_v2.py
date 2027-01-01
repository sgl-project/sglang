import re
import sys
from typing import Optional

import pytest
import torch
from sgl_kernel import merge_state_v2

from sglang.kernels.ops.attention.merge_state import merge_state_triton


# Naive PyTorch Implements of Merge Attn States
def merge_state_torch(
    prefix_output: torch.Tensor,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    prefix_lse: torch.Tensor,  # [NUM_TOKENS, NUM_HEADS]
    suffix_output: torch.Tensor,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    suffix_lse: torch.Tensor,  # [NUM_TOKENS, NUM_HEADS]
    output: Optional[torch.Tensor] = None,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
    output_lse: Optional[torch.Tensor] = None,  # [NUM_TOKENS, NUM_HEADS]
):
    # Avoid creating new tensors if they are already provided
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(prefix_lse)
    p_lse = prefix_lse.clone()
    s_lse = suffix_lse.clone()
    # inf -> -inf
    p_lse[p_lse == torch.inf] = -torch.inf
    s_lse[s_lse == torch.inf] = -torch.inf
    p_valid = p_lse != -torch.inf
    s_valid = s_lse != -torch.inf
    both_empty = ~p_valid & ~s_valid
    # max_lse [NUM_TOKENS, NUM_HEADS]
    max_lse = torch.maximum(p_lse, s_lse)
    safe_max_lse = torch.where(both_empty, torch.zeros_like(max_lse), max_lse)
    p_lse_exp = torch.exp(p_lse - safe_max_lse)
    s_lse_exp = torch.exp(s_lse - safe_max_lse)
    out_se = p_lse_exp + s_lse_exp
    if output_lse is not None:
        merged_lse = torch.where(
            both_empty,
            torch.full_like(max_lse, -torch.inf),
            torch.log(out_se) + safe_max_lse,
        )
        output_lse.copy_(merged_lse)
    safe_out_se = torch.where(both_empty, torch.ones_like(out_se), out_se)
    p_scale = (p_lse_exp / safe_out_se).unsqueeze(2)  # [NUM_TOKENS, NUM_HEADS, 1]
    s_scale = (s_lse_exp / safe_out_se).unsqueeze(2)  # [NUM_TOKENS, NUM_HEADS, 1]
    p_term = torch.where(
        p_valid.unsqueeze(2), prefix_output * p_scale, torch.zeros_like(prefix_output)
    )
    s_term = torch.where(
        s_valid.unsqueeze(2), suffix_output * s_scale, torch.zeros_like(suffix_output)
    )
    output.copy_((p_term + s_term).to(output.dtype))
    return output, output_lse


NUM_BATCH_TOKENS = [256, 512, 613, 1024, 1536]
NUM_QUERY_HEADS = [8, 16, 32]
HEAD_SIZES = [32, 48, 64, 128, 256]
DTYPES = [torch.half, torch.bfloat16]

all_case_info: list[tuple] = []


def generate_markdown_table():
    global all_case_info
    table_header = (
        "| tokens | heads | headsize | dtype "
        "| device | torch | triton | v2 | speedup(vs triton) |"
    )
    table_separator = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"

    def shortly_dtype(dtype: torch.dtype) -> str:
        return str(dtype).removeprefix("torch.")

    def shortly_device(device: str) -> str:
        return device.removeprefix("NVIDIA").strip()

    print(table_header)
    print(table_separator)
    for info in all_case_info:
        (
            num_tokens,
            num_heads,
            head_size,
            dtype,
            device,
            time_torch,
            time_triton,
            time_v2,
        ) = info
        dtype = shortly_dtype(dtype)
        device = shortly_device(device)
        improved_triton = time_triton / time_v2
        print(
            f"| {num_tokens} | {num_heads} | {head_size} "
            f"| {dtype} | {device} | {time_torch:.4f}ms "
            f"| {time_triton:.4f}ms "
            f"| {time_v2:.4f}ms "
            f"| {improved_triton:.4f}x |"
        )


@pytest.mark.parametrize("num_tokens", NUM_BATCH_TOKENS)
@pytest.mark.parametrize("num_query_heads", NUM_QUERY_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("output_dtype", DTYPES)
@torch.inference_mode()
def test_merge_attn_states(
    num_tokens: int, num_query_heads: int, head_size: int, output_dtype: torch.dtype
):
    if not torch.cuda.is_available():
        pytest.skip(
            "Currently only support compare triton merge_attn_states "
            "with custom cuda merge_attn_states kernel"
        )

    NUM_TOKENS = num_tokens
    NUM_HEADS = num_query_heads
    HEAD_SIZE = head_size

    print(
        f"\nNUM_TOKENS:{NUM_TOKENS}, NUM_HEADS:{NUM_HEADS}, "
        f"HEAD_SIZE:{HEAD_SIZE}, DTYPE: {output_dtype}, "
        f"Device: {torch.cuda.get_device_name()}"
    )

    # prefix_lse and suffix_lse contain inf and normal values
    prefix_lse = torch.randn(NUM_TOKENS, NUM_HEADS, dtype=torch.float32, device="cuda")
    suffix_lse = torch.randn(NUM_TOKENS, NUM_HEADS, dtype=torch.float32, device="cuda")

    # Generate boolean masks (including dual-empty entries where both are True)
    mask_prefix = torch.rand(NUM_TOKENS, NUM_HEADS, device="cuda") < 0.1
    mask_suffix = torch.rand(NUM_TOKENS, NUM_HEADS, device="cuda") < 0.1

    prefix_lse[mask_prefix] = float("inf")
    suffix_lse[mask_suffix] = float("inf")

    # Other input tensors (need to be initialized but
    # no actual calculation needed)
    output = torch.zeros(
        (NUM_TOKENS, NUM_HEADS, HEAD_SIZE), dtype=output_dtype, device="cuda"
    )
    output_lse = torch.zeros(
        (NUM_TOKENS, NUM_HEADS), dtype=torch.float32, device="cuda"
    )
    prefix_output = torch.randn(
        (NUM_TOKENS, NUM_HEADS, HEAD_SIZE), dtype=output_dtype, device="cuda"
    )
    suffix_output = torch.randn(
        (NUM_TOKENS, NUM_HEADS, HEAD_SIZE), dtype=output_dtype, device="cuda"
    )

    warmup_times = 2
    repeat_times = 20

    def perf_kernel_fn(
        output_fn: torch.Tensor,
        output_lse_fn: torch.Tensor,
        kernel_fn: callable,
        fn_type: str = "torch",
    ):
        # Avoid inplace inf -> -inf, we have to use prefix_lse
        # and suffix_lse for other kernel.
        if fn_type == "torch":
            prefix_lse_ = prefix_lse.clone()
            suffix_lse_ = suffix_lse.clone()
        else:
            prefix_lse_ = prefix_lse
            suffix_lse_ = suffix_lse

        total_time = 0
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        try:
            for _ in range(warmup_times):
                output_fn, output_lse_fn = kernel_fn(
                    prefix_output,
                    prefix_lse_,
                    suffix_output,
                    suffix_lse_,
                    output_fn,
                    output_lse_fn,
                )
            torch.cuda.synchronize()

            for _ in range(repeat_times):
                start.record()
                output_fn, output_lse_fn = kernel_fn(
                    prefix_output,
                    prefix_lse_,
                    suffix_output,
                    suffix_lse_,
                    output_fn,
                    output_lse_fn,
                )
                end.record()
                torch.cuda.synchronize()
                total_time += start.elapsed_time(end)

            avg_time = total_time / repeat_times
            return avg_time, output_fn, output_lse_fn
        except Exception:
            return 0, output_fn, output_lse_fn

    # 0. Run the Torch kernel
    output_torch = output.clone()
    output_lse_torch = output_lse.clone()
    time_torch, output_torch, output_lse_torch = perf_kernel_fn(
        output_torch, output_lse_torch, merge_state_torch, fn_type="torch"
    )

    # 1. Run the Triton kernel
    output_ref_triton = output.clone()
    output_lse_ref_triton = output_lse.clone()
    time_triton, output_ref_triton, output_lse_ref_triton = perf_kernel_fn(
        output_ref_triton,
        output_lse_ref_triton,
        merge_state_triton,
        fn_type="triton",
    )

    # 2. Run the merge_state V2 kernel
    output_v2 = output.clone()
    output_lse_v2 = output_lse.clone()
    time_v2, output_v2, output_lse_v2 = perf_kernel_fn(
        output_v2, output_lse_v2, merge_state_v2, fn_type="cuda_v2"
    )

    # 3. Performance compare
    improved = time_triton / time_v2
    print(f"  Torch time: {time_torch:.6f}ms")
    print(f" Triton time: {time_triton:.6f}ms")
    print(f"CUDA v2 time: {time_v2:.6f}ms, Performance: {improved:.5f}x")
    print("-" * 100)

    # 4. Correctness compare
    # Liger Kernel: Efficient Triton Kernels for LLM Training
    # https://arxiv.org/pdf/2410.10989, 3.3 Correctness
    # use rtol = 1e-2 for bfloat16.
    rtol = 1e-2 if output_dtype == torch.bfloat16 else 1e-3

    def diff(a: torch.Tensor, b: torch.Tensor):
        af, bf = a.float(), b.float()
        same_inf = torch.isinf(af) & (af == bf)
        delta = torch.where(same_inf, torch.zeros_like(af), torch.abs(af - bf))
        return torch.max(delta)

    # Use Triton output as reference because we want to replace
    # the Triton kernel with custom CUDA kernel for merge attn
    # states operation.
    output_ref = output_ref_triton
    output_lse_ref = output_lse_ref_triton
    torch.testing.assert_close(
        output_ref.float(), output_torch.float(), atol=1e-3, rtol=rtol
    )
    torch.testing.assert_close(
        output_v2.float(), output_ref.float(), atol=1e-3, rtol=rtol
    )
    print("Output all match, max abs diff:")
    print(f"(Triton  vs Torch) : {diff(output_torch, output_ref)}")
    print(f"(CUDA v2 vs Torch) : {diff(output_torch, output_v2)}")
    print(f"(CUDA v2 vs Triton): {diff(output_ref, output_v2)}")
    print("-" * 100)

    torch.testing.assert_close(
        output_lse_ref.float(), output_lse_torch.float(), atol=1e-3, rtol=rtol
    )
    torch.testing.assert_close(
        output_lse_v2.float(), output_lse_ref.float(), atol=1e-3, rtol=rtol
    )
    print("Output LSE all match, max abs diff:")
    print(f"(Triton  vs Torch) : {diff(output_lse_torch, output_lse_ref)}")
    print(f"(CUDA v2 vs Torch) : {diff(output_lse_torch, output_lse_v2)}")
    print(f"(CUDA v2 vs Triton): {diff(output_lse_ref, output_lse_v2)}")
    print("-" * 100)

    print(
        "All output values test passed! All inf values "
        "are correctly replaced with -inf."
    )
    print("-" * 100)

    device = torch.cuda.get_device_name()
    all_case_info.append(
        (
            NUM_TOKENS,
            NUM_HEADS,
            HEAD_SIZE,
            output_dtype,
            device,
            time_torch,
            time_triton,
            time_v2,
        )
    )
    if len(all_case_info) == (
        len(NUM_BATCH_TOKENS) * len(HEAD_SIZES) * len(NUM_QUERY_HEADS) * len(DTYPES)
    ):
        generate_markdown_table()


def _merge_args(num_tokens=4, num_heads=8, head_size=128):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    v = torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda"
    )
    s = torch.randn(num_tokens, num_heads, dtype=torch.float32, device="cuda")
    return v, s, v.clone(), s.clone()


def test_merge_state_v2_rejects_sliced_output_without_writing():
    args = _merge_args()
    buf = torch.full((4, 16, 128), 99.0, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="v_merged must be contiguous"):
        merge_state_v2(*args, v_merged=buf[:, :8, :])
    torch.cuda.synchronize()
    assert torch.all(buf == 99.0)


def test_merge_state_v2_rejects_sliced_lse_output_without_writing():
    args = _merge_args()
    buf = torch.full((4, 16), 99.0, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="s_merged must be contiguous"):
        merge_state_v2(*args, s_merged=buf[:, :8])
    torch.cuda.synchronize()
    assert torch.all(buf == 99.0)


@pytest.mark.parametrize(
    "name, shape, dtype, message",
    [
        ("v_merged", (4, 4, 128), torch.bfloat16, "v_merged.size(1) != v_a.size(1)"),
        (
            "v_merged",
            (4, 8, 128),
            torch.float16,
            "CHECK_EQ(v_a.dtype(), v_merged.dtype())",
        ),
        ("s_merged", (4, 4), torch.float32, "s_merged.size(1) != s_a.size(1)"),
        (
            "s_merged",
            (4, 8),
            torch.float16,
            "CHECK_EQ(s_merged.scalar_type(), at::ScalarType::Float)",
        ),
    ],
)
def test_merge_state_v2_rejects_bad_output(name, shape, dtype, message):
    args = _merge_args()
    with pytest.raises(RuntimeError, match=re.escape(message)):
        merge_state_v2(*args, **{name: torch.empty(shape, dtype=dtype, device="cuda")})


def test_merge_state_v2_rejects_mismatched_v_b_dtype():
    v_a, s_a, v_b, s_b = _merge_args()
    message = "CHECK_EQ(v_b.dtype(), v_merged.dtype())"
    with pytest.raises(RuntimeError, match=re.escape(message)):
        merge_state_v2(v_a, s_a, v_b.half(), s_b)


def test_merge_state_v2_rejects_zero_head_size():
    args = _merge_args(head_size=0)
    with pytest.raises(RuntimeError, match="positive multiple of pack_size"):
        merge_state_v2(*args)


@pytest.mark.parametrize("name", ["v_a", "v_b", "v_merged"])
def test_merge_state_v2_rejects_unaligned_view(name):
    v_a, s_a, v_b, s_b = _merge_args()
    kwargs = dict(v_a=v_a, s_a=s_a, v_b=v_b, s_b=s_b, v_merged=v_a.clone())
    flat = torch.zeros(v_a.numel() + 1, dtype=v_a.dtype, device="cuda")
    kwargs[name] = flat[1:].view_as(v_a)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        merge_state_v2(**kwargs)


def test_merge_state_v2_empty_input():
    args = _merge_args(num_tokens=0)
    output, output_lse = merge_state_v2(*args)
    assert output.shape == (0, 8, 128)
    assert output_lse.shape == (0, 8)
    torch.cuda.synchronize()
    assert (torch.ones(1, device="cuda") + 1).item() == 2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_merge_state_empty_splits_and_nan_payload_isolation(dtype: torch.dtype):
    """Empty splits (±inf LSE) must produce zero output, -inf LSE, and ignore NaN payloads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    num_tokens, num_heads, head_size = 6, 4, 128
    v_a = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    v_b = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    s_a = torch.zeros(num_tokens, num_heads, dtype=torch.float32, device="cuda")
    s_b = torch.zeros(num_tokens, num_heads, dtype=torch.float32, device="cuda")

    # Rows 0..2: both splits empty under (-inf, -inf), (+inf, +inf), (-inf, +inf)
    s_a[0].fill_(-torch.inf)
    s_b[0].fill_(-torch.inf)
    s_a[1].fill_(torch.inf)
    s_b[1].fill_(torch.inf)
    s_a[2].fill_(-torch.inf)
    s_b[2].fill_(torch.inf)
    v_a[:3].fill_(float("nan"))
    v_b[:3].fill_(float("nan"))

    # Row 3: prefix empty with NaN payload, suffix valid
    s_a[3].fill_(-torch.inf)
    s_b[3].fill_(1.75)
    v_a[3].fill_(float("nan"))

    # Row 4: prefix valid, suffix empty (+inf) with NaN payload
    s_a[4].fill_(-0.5)
    s_b[4].fill_(torch.inf)
    v_b[4].fill_(float("nan"))

    # Row 5: both splits finite
    s_a[5].fill_(0.25)
    s_b[5].fill_(1.25)

    ref_out, ref_lse = merge_state_torch(v_a, s_a, v_b, s_b)
    for fn in (merge_state_triton, merge_state_v2):
        out = torch.full_like(v_a, 7.0)
        out_lse = torch.zeros_like(s_a)
        out, out_lse = fn(v_a, s_a, v_b, s_b, out, out_lse)
        assert not torch.isnan(out).any()
        assert not torch.isnan(out_lse).any()
        assert torch.all(out[:3] == 0)
        assert torch.all(out_lse[:3] == -torch.inf)
        torch.testing.assert_close(out[3], v_b[3], atol=0, rtol=0)
        torch.testing.assert_close(out_lse[3], s_b[3], atol=0, rtol=0)
        torch.testing.assert_close(out[4], v_a[4], atol=0, rtol=0)
        torch.testing.assert_close(out_lse[4], s_a[4], atol=0, rtol=0)
        torch.testing.assert_close(out.float(), ref_out.float(), atol=1e-3, rtol=1e-2)
        torch.testing.assert_close(out_lse, ref_lse, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
