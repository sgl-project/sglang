"""Pack DeepSeek-V4.1 PA_ND rows for Ascend FlashMLA at cache write time."""

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout


def pack_flashmla_kv(kv: torch.Tensor, layout: NPUDSV4KVLayout) -> torch.Tensor:
    """Produce one contiguous byte row per BF16 latent, including its scales."""
    assert kv.ndim == 2 and kv.shape[1] == 512
    assert layout.is_flashmla
    num_rows = kv.shape[0]
    groups = kv.float().reshape(num_rows, -1, layout.quant_group)
    amax = groups.abs().amax(dim=-1)
    if layout.is_compressed:
        import torch_npu

        from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
            _get_float4_e2m1fn_x2_dtype,
        )

        # FP4 E2M1, one E4M3 scale per group of 16. The native cast packs
        # adjacent values in a byte (even element in the low nibble).
        amax = torch.nan_to_num(amax, nan=float("inf"))
        scale = (amax / 6.0).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
        scale.view(torch.uint8).masked_fill_(torch.isinf(amax), 0x7F)
        normalized = (groups / scale.float().unsqueeze(-1)).reshape(num_rows, 512)
        payload = torch_npu.npu_dtype_cast(
            normalized.contiguous(), _get_float4_e2m1fn_x2_dtype()
        ).view(torch.uint8)
        return torch.cat(
            (payload.reshape(num_rows, 256), scale.view(torch.uint8)), dim=-1
        )

    # FP8 E4M3, one power-of-two UE8M0 scale per group of 32. Store the
    # exponent bytes directly (torch_npu's E8M0 conversion is bit-sensitive).
    scale = (amax / 448.0).clamp_min(1e-4).log2().ceil().exp2()
    payload = (groups / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    scale_bytes = (scale.view(torch.int32) // (1 << 23)).to(torch.uint8)
    return torch.cat(
        (payload.view(torch.uint8).reshape(num_rows, 512), scale_bytes), dim=-1
    )


def write_flashmla_kv(
    buf: torch.Tensor,
    slots: torch.Tensor,
    kv: torch.Tensor,
    layout: NPUDSV4KVLayout,
) -> None:
    packed = pack_flashmla_kv(kv, layout)
    rows = buf.view(torch.uint8).view(-1, buf.shape[-1])
    slots = slots.reshape(-1).long()
    # Page zero is reserved for padding. Route skipped writes to the same
    # zero row, retaining fixed scatter shapes during ACL graph replay.
    valid = slots > 0
    packed = packed.masked_fill(~valid[:, None], 0)
    rows.index_copy_(0, slots.clamp_min(0), packed)
