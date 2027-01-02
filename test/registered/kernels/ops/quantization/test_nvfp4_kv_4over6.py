"""NVFP4 KV cache: 4-over-6 block-scale search."""

import sys

import pytest
import torch

from sglang.kernels.ops.quantization.nvfp4_kv_4over6 import nvfp4_kv_quantize_triton
from sglang.srt.utils.device import is_sm100_supported, is_sm120_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30,
    stage="base-b-kernel-unit",
    runner_config="4-gpu-b200",
)

pytestmark = pytest.mark.skipif(
    not (is_sm100_supported() or is_sm120_supported()),
    reason="NVFP4 KV cache requires SM100 or SM120",
)

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequantize(packed: torch.Tensor, scales: torch.Tensor, global_scale: float):
    lut = torch.tensor(_E2M1, device=packed.device)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(
        packed.shape[0], -1
    )
    codes = codes.long()
    values = torch.where((codes & 8) != 0, -lut[codes & 7], lut[codes & 7])
    block_scales = scales.view(torch.float8_e4m3fn).float()
    return values * block_scales.repeat_interleave(16, dim=1) * global_scale


@torch.inference_mode()
@pytest.mark.parametrize("global_scale", [1.0, 0.05])
def test_default_search_matches_flashinfer(global_scale):
    """Without the search, the Triton kernel reproduces nvfp4_kv_quantize."""
    from flashinfer import nvfp4_kv_quantize

    torch.manual_seed(0)
    x = torch.randn(1024, 128, dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor([global_scale], device="cuda")
    ref_data, ref_scales = nvfp4_kv_quantize(x, scale)
    data, scales = nvfp4_kv_quantize_triton(x, scale)
    assert torch.equal(scales, ref_scales.view(torch.uint8))
    assert torch.equal(data, ref_data.view(torch.uint8))


@torch.inference_mode()
def test_4over6_never_increases_block_error():
    """Each block keeps the lower-error candidate, so no block gets worse."""
    torch.manual_seed(1)
    x = torch.randn(1024, 128, device="cuda") * torch.rand(1024, 1, device="cuda") * 30
    x = x.to(torch.bfloat16)
    scale = torch.tensor([1.0], device="cuda")
    ref = x.float()
    err6 = (_dequantize(*nvfp4_kv_quantize_triton(x, scale, False), 1.0) - ref) ** 2
    err4 = (_dequantize(*nvfp4_kv_quantize_triton(x, scale, True), 1.0) - ref) ** 2
    err6, err4 = err6.reshape(-1, 16).sum(1), err4.reshape(-1, 16).sum(1)
    assert bool((err4 <= err6 * (1 + 1e-6) + 1e-12).all())
    assert err4.mean() < 0.9 * err6.mean()


@torch.inference_mode()
@pytest.mark.parametrize("search", ["default", "4over6"])
def test_kv_store_uses_selected_scale_for_each_block(search):
    """The server flag must reach both K and V stores, including their scale bytes."""
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
        NVFP4KVCacheMethod,
    )
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path="dummy",
        kv_cache_dtype="nvfp4",
        nvfp4_kv_scale_search=search,
        attention_backend="trtllm_mha",
    )
    method = NVFP4KVCacheMethod(num_layers=1, device="cuda", native_scale_layout=False)
    method.configure_attention_backends_from_server_args(args)
    buffers = method.create_buffers(16, 1, 64, layer_num=1, device="cuda")
    # max/4 represents [6, -2.25, 4.5] exactly at scale 1.5.
    # The next block [6, 1] needs max/6 at scale 1. The last two are zero.
    k = torch.zeros((1, 1, 64), dtype=torch.bfloat16, device="cuda")
    k[0, 0, :3] = torch.tensor([6, -2.25, 4.5], device="cuda")
    k[0, 0, 16:18] = torch.tensor([6, 1], device="cuda")
    scale = torch.ones(1, device="cuda")
    method.quantize_and_store(
        buffers["k_buffer"][0],
        buffers["v_buffer"][0],
        buffers["k_scale_buffer"][0],
        buffers["v_scale_buffer"][0],
        torch.tensor([7], device="cuda"),
        k,
        k.roll(16, dims=-1),
        scale,
        scale,
    )
    for name, shift in (("k", 0), ("v", 1)):
        data = buffers[f"{name}_buffer"][0][7, 0].roll(-8 * shift)
        scales = buffers[f"{name}_scale_buffer"][0][7, 0].roll(-shift)
        assert data[:2].tolist() == (
            [0xB6, 0x05] if search == "4over6" else [0xC7, 0x06]
        )
        assert data[8].item() == 0x27
        assert scales.view(torch.float8_e4m3fn).float().tolist() == [
            1.5 if search == "4over6" else 1.0,
            1.0,
            0.0,
            0.0,
        ]


@torch.inference_mode()
def test_long_prefill_keeps_offsets_past_int32():
    """The last row used to read 2**31 elements before the input on signed wrap."""
    if torch.cuda.mem_get_info()[0] < 11 * 2**30:
        pytest.skip("needs 11 GiB for padded input and packed output")
    rows = (1 << 31) // 128
    # Left padding keeps a regressed kernel's wrapped read inside the allocation.
    x = torch.zeros((2 * rows + 1, 128), device="cuda", dtype=torch.bfloat16)[rows:]
    x[-1].fill_(6.0)
    scale = torch.ones(1, device="cuda")
    data, scales = nvfp4_kv_quantize_triton(x, scale, four_over_six=True)
    expected, expected_scales = nvfp4_kv_quantize_triton(
        x[-1:], scale, four_over_six=True
    )
    assert torch.equal(data[-1:], expected)
    assert torch.equal(scales[-1:], expected_scales)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
