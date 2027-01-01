"""Pure-torch reference for the DSA FP8 MLA K-cache quantizer."""

import torch


# Copied from original
def _quantize_k_cache_ref(
    input_k_cache: torch.Tensor,  # (num_blocks, block_size, h_k, d)
    dv: int = 512,
    tile_size: int = 128,
) -> torch.Tensor:
    """
    Quantize the k-cache
    Return a tensor with shape (num_blocks, block_size, h_k, dv + 4(dv/tile_size) + t(d-dv)) of dtype uint8_t, where t = input_k_cache.element_size()
    For more detail about the layout of K/V, please refer to comments in flash_mla_interface.py or README.md
    """
    assert dv % tile_size == 0
    num_tiles = dv // tile_size
    num_blocks, block_size, h_k, d = input_k_cache.shape
    assert h_k == 1
    input_k_cache = input_k_cache.squeeze(2)  # [num_blocks, block_size, d]
    input_elem_size = input_k_cache.element_size()

    result = torch.empty(
        (num_blocks, block_size, dv + num_tiles * 4 + input_elem_size * (d - dv)),
        dtype=torch.float8_e4m3fn,
        device=input_k_cache.device,
    )
    result_k_nope_part = result[..., :dv]
    result_k_scale_factor = result[..., dv : dv + num_tiles * 4].view(torch.float32)
    result_k_rope_part = result[..., dv + num_tiles * 4 :].view(input_k_cache.dtype)
    result_k_rope_part[:] = input_k_cache[..., dv:]

    for tile_idx in range(0, num_tiles):
        # Match the kernel: reduce in FP32 so tiny BF16 absmax / 448 does not
        # underflow the stored scale to zero.
        tile = input_k_cache[
            ..., tile_idx * tile_size : (tile_idx + 1) * tile_size
        ].float()
        cur_scale_factors_inv = tile.abs().max(dim=-1).values / 448.0
        result_k_scale_factor[:, :, tile_idx] = cur_scale_factors_inv

        cur_scale_factors_inv = cur_scale_factors_inv.unsqueeze(-1)
        # All-zero tiles have scale 0; define 0/0 as 0 instead of NaN so the
        # packed FP8 payload stays finite and dequantizes back to zeros.
        safe_scale = torch.where(
            cur_scale_factors_inv > 0,
            cur_scale_factors_inv,
            torch.ones_like(cur_scale_factors_inv),
        )
        cur_quantized_nope = torch.where(
            cur_scale_factors_inv > 0,
            tile / safe_scale,
            torch.zeros_like(tile),
        ).to(torch.float8_e4m3fn)
        result_k_nope_part[..., tile_idx * tile_size : (tile_idx + 1) * tile_size] = (
            cur_quantized_nope
        )

    result = result.view(num_blocks, block_size, 1, -1)
    return result
