import pytest
import torch
from sgl_kernel import sgl_per_token_quant_fp8


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dispatch", ["cta", "warp"])
def test_per_token_quant_fp8_zero_rows(dtype, dispatch):
    """Zero rows must stay zero alongside a row with a nonzero scale."""
    warp_threshold = torch.cuda.get_device_properties().multi_processor_count * 16
    num_tokens = 2 if dispatch == "cta" else warp_threshold
    x = torch.zeros((num_tokens, 512), dtype=dtype, device="cuda")
    x[1, 0] = 448.0  # Unit scale for this row.
    output = torch.full_like(x, 1.0, dtype=torch.float8_e4m3fn)
    scale = torch.full((num_tokens, 1), -1.0, dtype=torch.float32, device=x.device)

    sgl_per_token_quant_fp8(input=x, output_q=output, output_s=scale)

    expected_scale = torch.zeros_like(scale)
    expected_scale[1] = 1.0
    assert torch.equal(scale.view(torch.uint8), expected_scale.view(torch.uint8))
    assert torch.equal(output.view(torch.uint8), x.to(output.dtype).view(torch.uint8))
