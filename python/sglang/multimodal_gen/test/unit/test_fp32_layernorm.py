import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.layernorm import FP32LayerNorm

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


@requires_cuda
def test_fp32_layernorm_cache_reuse_and_invalidation():
    norm = FP32LayerNorm(16, eps=1e-5).cuda().to(torch.bfloat16)
    inputs = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        for updated in (False, True):
            if updated:
                previous = norm.__dict__["_weight_fp32_cache"]
                norm.weight.add_(1.0)
            actual = norm(inputs)
            expected = F.layer_norm(
                inputs.float(),
                norm.normalized_shape,
                norm.weight.float(),
                norm.bias.float(),
                norm.eps,
            ).to(inputs.dtype)
            torch.testing.assert_close(actual, expected)
            weight_cache = norm.__dict__["_weight_fp32_cache"]
            bias_cache = norm.__dict__["_bias_fp32_cache"]
            if updated:
                assert weight_cache[0] != previous[0]
                assert weight_cache[1] is not previous[1]
            norm(inputs)
            assert norm.__dict__["_weight_fp32_cache"][1] is weight_cache[1]
            assert norm.__dict__["_bias_fp32_cache"][1] is bias_cache[1]

    assert "_weight_fp32_cache" not in norm.state_dict()
    assert "_bias_fp32_cache" not in norm.state_dict()


@requires_cuda
def test_fp32_layernorm_grad_mode_preserves_autograd_path():
    norm = FP32LayerNorm(16, eps=1e-5).cuda().to(torch.bfloat16)
    inputs = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    output = norm(inputs).float().sum()
    output.backward()

    assert inputs.grad is not None
    assert "_weight_fp32_cache" not in norm.__dict__
    assert "_bias_fp32_cache" not in norm.__dict__


def test_fp32_layernorm_inference_mode_cpu():
    """Forward must work on parameters created under torch.inference_mode().

    Reading param._version on an inference tensor raises RuntimeError
    ("Inference tensors do not track version counter"), so keying the FP32
    cache on _version must not happen for inference tensors.
    """
    with torch.inference_mode():
        norm = FP32LayerNorm(16, eps=1e-5, bias=False).to(torch.bfloat16)
        inputs = torch.randn(4, 16, dtype=torch.bfloat16)
        actual = norm(inputs)
        expected = F.layer_norm(
            inputs.float(),
            norm.normalized_shape,
            norm.weight.float(),
            None,
            norm.eps,
        ).to(inputs.dtype)
        torch.testing.assert_close(actual, expected)


def test_fp32_layernorm_weight_reload_cpu():
    """Output must follow reloaded weights, not a stale FP32 cache entry.

    A (data_ptr, _version) cache key alone goes stale when a replacement
    weight lands on the freed address with version 0, or when _apply()
    swaps param.data in place; both must recompute the FP32 copy.
    """
    norm = FP32LayerNorm(16, eps=1e-5, bias=False).to(torch.bfloat16)
    inputs = torch.randn(4, 16, dtype=torch.bfloat16)

    def reference(x):
        return F.layer_norm(
            x.float(), norm.normalized_shape, norm.weight.float(), None, norm.eps
        ).to(x.dtype)

    # A freshly loaded weight (load_state_dict(assign=True) / setattr) has
    # version 0, unlike the in-place-initialized constructor weight.
    norm.weight = nn.Parameter(
        torch.full((16,), 1.0, dtype=torch.bfloat16), requires_grad=False
    )
    with torch.no_grad():
        norm(inputs)

    # Free the old weight before allocating the replacement so the caching
    # allocator hands back the same address with version 0 (the stale-key
    # collision). Retry a few times; skip if the allocator never reuses it.
    replacement = None
    for _ in range(20):
        cached_ptr = norm.weight.data_ptr()
        del norm.weight
        candidate = torch.full((16,), 5.0, dtype=torch.bfloat16)
        if candidate.data_ptr() == cached_ptr:
            replacement = candidate
            break
        norm.weight = nn.Parameter(
            torch.full((16,), 1.0, dtype=torch.bfloat16), requires_grad=False
        )
        with torch.no_grad():
            norm(inputs)
    if replacement is None:
        pytest.skip("allocator never reused the freed weight address")
    norm.weight = nn.Parameter(replacement, requires_grad=False)
    with torch.no_grad():
        torch.testing.assert_close(norm(inputs), reference(inputs))

    # .to() replaces param.data in place via _apply(); the cache must not
    # survive the conversion.
    norm.to(torch.float16)
    inputs_fp16 = inputs.to(torch.float16)
    with torch.no_grad():
        torch.testing.assert_close(norm(inputs_fp16), reference(inputs_fp16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("param_name", ["weight", "bias"])
def test_fp32_layernorm_shared_buffer_cpu(param_name, dtype):
    """Deterministic stale-key collision: two torch.frombuffer views over one
    byte buffer share the same data_ptr and version 0 while being distinct
    Parameters, so only the Parameter identity check catches the replacement.
    No allocator address reuse is involved and this test can never skip.
    """
    norm = FP32LayerNorm(16, eps=1e-5).to(dtype)
    inputs = torch.randn(4, 16, dtype=dtype)
    nbytes = 16 * torch.empty((), dtype=dtype).element_size()

    def reference(x):
        return F.layer_norm(
            x.float(),
            norm.normalized_shape,
            norm.weight.float(),
            norm.bias.float(),
            norm.eps,
        ).to(x.dtype)

    buf = bytearray(nbytes)
    torch.frombuffer(buf, dtype=dtype).fill_(1.0)
    setattr(
        norm,
        param_name,
        nn.Parameter(torch.frombuffer(buf, dtype=dtype), requires_grad=False),
    )
    with torch.no_grad():
        torch.testing.assert_close(norm(inputs), reference(inputs))

    # Mutate the shared bytes through a throwaway view, then install a fresh
    # view: same (data_ptr, _version, device, dtype) key, new Parameter.
    torch.frombuffer(buf, dtype=dtype).fill_(5.0)
    setattr(
        norm,
        param_name,
        nn.Parameter(torch.frombuffer(buf, dtype=dtype), requires_grad=False),
    )
    with torch.no_grad():
        torch.testing.assert_close(norm(inputs), reference(inputs))
