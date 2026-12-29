import itertools
import sys

import pytest
import sgl_kernel
import torch

if not hasattr(sgl_kernel, "topk_sigmoid"):
    pytest.skip(
        "This wheel does not build native topk_sigmoid", allow_module_level=True
    )

topk_sigmoid = sgl_kernel.topk_sigmoid


@pytest.fixture(autouse=True)
def _deterministic_seed():
    # Pin RNG on every backend so torch.randn produces identical gating scores
    # across runs. The exact index comparison can otherwise be tripped by
    # near-tied sigmoid scores whose rounded values have different top-k
    # tie-break ordering between torch.topk and sgl_kernel.topk_sigmoid.
    torch.manual_seed(0)


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk",
    list(
        itertools.product(
            [1, 16, 128, 512, 1024, 2048],  # num_tokens
            [4, 8, 16, 32, 64, 128, 256],  # num_experts
            [1, 2, 4],  # topk
        )
    ),
)
def test_topk_sigmoid(num_tokens, num_experts, topk):
    gating_output = torch.randn(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_sigmoid(
        topk_weights,
        topk_indices,
        gating_output,
    )

    # Native torch implementation
    sigmoid_output = torch.sigmoid(gating_output)
    topk_weights_ref, topk_indices_ref = torch.topk(sigmoid_output, topk, dim=-1)

    # Verify the top-k weights and indices match the torch native ones
    assert torch.allclose(topk_weights_ref, topk_weights, atol=1e-3, rtol=1e-3), (
        f"Weights mismatch: torch={topk_weights_ref} vs SGLang={topk_weights}"
    )

    assert torch.allclose(topk_indices_ref.int(), topk_indices, atol=0, rtol=0), (
        f"Indices mismatch: torch={topk_indices_ref}, SGLang={topk_indices}"
    )


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk, dtype",
    list(
        itertools.product(
            [1, 16, 128, 512, 1024, 2048],  # num_tokens
            [4, 8, 16, 32, 64, 128, 256],  # num_experts
            [1, 2, 4],  # topk
            [torch.float16, torch.bfloat16, torch.float32],  # dtype
        )
    ),
)
def test_topk_sigmoid_dtype_regression(num_tokens, num_experts, topk, dtype):
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_sigmoid(
        topk_weights,
        topk_indices,
        gating_output,
    )

    topk_weights_ref = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device="cuda"
    )
    topk_indices_ref = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_sigmoid(
        topk_weights_ref,
        topk_indices_ref,
        gating_output.float(),
    )

    assert torch.allclose(topk_weights_ref, topk_weights, atol=1e-3, rtol=1e-3), (
        f"Weights mismatch: SGLang old interface={topk_weights_ref} vs SGLang new interface={topk_weights}"
    )

    assert torch.allclose(topk_indices_ref.int(), topk_indices, atol=0, rtol=0), (
        f"Indices mismatch: SGLang old interface={topk_indices_ref}, SGLang new interface={topk_indices}"
    )


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk",
    list(
        itertools.product(
            [1, 16, 128, 512, 1024, 2048],  # num_tokens
            [4, 8, 16, 32, 64, 128, 256],  # num_experts
            [1, 2, 4],  # topk
        )
    ),
)
def test_topk_sigmoid_renormalize(num_tokens, num_experts, topk):
    gating_output = torch.randn(
        (num_tokens, num_experts), dtype=torch.bfloat16, device="cuda"
    )

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_sigmoid(
        topk_weights,
        topk_indices,
        gating_output,
        renormalize=True,
    )

    topk_weights_ref = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device="cuda"
    )
    topk_indices_ref = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_sigmoid(
        topk_weights_ref,
        topk_indices_ref,
        gating_output,
    )
    topk_weights_ref = topk_weights_ref / topk_weights_ref.sum(dim=-1, keepdim=True)

    assert torch.allclose(topk_weights_ref, topk_weights, atol=1e-3, rtol=1e-3), (
        f"Weights mismatch: SGLang w/o fused renormalize={topk_weights_ref} vs SGLang w/ fused renormalize={topk_weights}"
    )

    assert torch.allclose(topk_indices_ref.int(), topk_indices, atol=0, rtol=0), (
        f"Indices mismatch: SGLang w/o fused renormalize={topk_indices_ref}, SGLang w/ fused renormalize={topk_indices}"
    )


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk",
    list(
        itertools.product(
            [1, 16, 128, 512, 1024, 2048],  # num_tokens
            [4, 8, 16, 32, 48, 64, 128, 256],  # num_experts
            [1, 2, 4],  # topk
        )
    ),
)
def test_topk_sigmoid_renormalize_correction_bias(num_tokens, num_experts, topk):
    gating_output = torch.randn(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )
    correction_bias = torch.randn((num_experts), dtype=torch.float32, device="cuda")

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")

    topk_sigmoid(
        topk_weights,
        topk_indices,
        gating_output,
        renormalize=True,
        correction_bias=correction_bias,
    )

    # Native torch implementation
    sigmoid_output = torch.sigmoid(gating_output)
    sigmoid_scores = sigmoid_output.view(-1, num_experts) + correction_bias.unsqueeze(0)
    _, topk_indices_ref = torch.topk(sigmoid_scores, k=topk, dim=-1)
    topk_weights_ref = sigmoid_output.gather(1, topk_indices_ref)
    topk_weights_ref = topk_weights_ref / topk_weights_ref.sum(dim=-1, keepdim=True)

    # Verify the top-k weights and indices match the torch native ones
    assert torch.allclose(topk_weights_ref, topk_weights, atol=1e-3, rtol=1e-3), (
        f"Weights mismatch: torch={topk_weights_ref} vs SGLang={topk_weights}"
    )

    assert torch.allclose(topk_indices_ref.int(), topk_indices, atol=0, rtol=0), (
        f"Indices mismatch: torch={topk_indices_ref}, SGLang={topk_indices}"
    )


@pytest.mark.parametrize("num_experts", [6, 8, 256, 300])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_topk_sigmoid_empty_batch(num_experts, dtype):
    """Empty batch (num_tokens=0) must return cleanly without sticky CUDA errors."""
    topk = 2
    gating_output = torch.empty((0, num_experts), dtype=dtype, device="cuda")
    topk_weights = torch.empty((0, topk), dtype=torch.float32, device="cuda")
    topk_indices = torch.empty((0, topk), dtype=torch.int32, device="cuda")

    topk_sigmoid(topk_weights, topk_indices, gating_output, renormalize=True)
    # Subsequent unrelated CUDA work must succeed.
    assert (torch.ones(16, device="cuda") * 2).sum().item() == 32.0
    torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
