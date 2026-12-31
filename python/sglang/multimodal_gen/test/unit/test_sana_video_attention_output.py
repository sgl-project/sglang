import torch

from sglang.multimodal_gen.runtime.models.dits.sana_video import (
    _normalize_attention_output,
)


def test_normalizer_multiply_preserves_rounding_and_projection_strides():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    scores = torch.randn(1, 2, 16, 137, device=device)
    edge = torch.tensor(
        [
            0,
            -2147483648,
            1,
            0x00800000,
            0x3F808000,
            0x3F818000,
            0x7F7FFFFF,
            0x7F800000,
            -8388608,
            0x7FA12345,
            0x7FC00001,
        ],
        device=device,
        dtype=torch.int32,
    ).view(torch.float32)
    scores[..., : edge.numel()] = edge
    normalizer = torch.randn(1, 2, 1, 137, device=device, dtype=dtype)
    normalizer[..., :6] = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf")], device=device
    )
    before = scores.clone()
    scale_before = normalizer.clone()
    with torch.inference_mode():
        expected = (scores * normalizer).flatten(1, 2).transpose(1, 2).to(dtype)
        actual = _normalize_attention_output(scores, normalizer, dtype)
        actual = actual.flatten(1, 2).transpose(1, 2).to(dtype)
    assert actual.stride() == expected.stride()
    assert torch.equal(
        actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)
    )
    assert torch.equal(scores.view(torch.int32), before.view(torch.int32))
    assert torch.equal(normalizer.view(torch.int16), scale_before.view(torch.int16))


def test_normalizer_multiply_retains_autograd():
    values = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 3).requires_grad_()
    scale = torch.tensor([1.0, -0.5, 1.5], dtype=torch.bfloat16).reshape(1, 1, 1, 3)
    _normalize_attention_output(values, scale, torch.bfloat16).sum().backward()
    torch.testing.assert_close(values.grad, scale.expand_as(values).float())


def test_normalizer_uses_reference_for_a_broadcast_expanding_the_context():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    context = torch.randn(1, 2, 3, 5, device=device)
    scale = torch.randn(4, 2, 1, 5, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = context * scale
        result = _normalize_attention_output(context, scale, torch.bfloat16)
    assert result.dtype == torch.float32
    assert result.stride() == expected.stride()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
