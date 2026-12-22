"""H128 v1 for arch22 V4.1 Indexer Q/K. The signs are part of the PD wire format."""

import torch

# Freeze the signs instead of drawing from the model RNG. Both workers must
# use the same basis, even if they start with different seeds.
_SIGNS = (
    "--+-++-+-+---+++--+---+--+--++-++-+---+++-+-+++---++++----+-+-+-"
    "+----++---+----+-+++-++++-+-++-+--++---+--++--+-++++++-++++++++-"
)


def make_h128_basis(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Create the two 32 KiB FP16 matrices once, outside graph capture."""
    with torch.device("cpu"):
        h = torch.ones((1, 1), dtype=torch.float32)
        while h.shape[0] < 128:
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        signs = torch.tensor(
            [1 if ch == "+" else -1 for ch in _SIGNS], dtype=torch.float32
        )
        h = h * signs[:, None]
        # H H^T = 128 I. Use powers of two to preserve Q K^T before rounding.
        q, k = (h / 8).half(), (h / 16).half()
    return q.to(device=device), k.to(device=device)


def quantize_h128(
    x: torch.Tensor, basis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform only newly projected post-RoPE rows, never historical pages."""
    import torch_npu

    if x.shape[-1] != 128 or x.dtype != torch.bfloat16:
        raise ValueError("H128 requires BF16 Indexer rows of width 128")
    rotated = torch.mm(x.reshape(-1, 128).half(), basis).view_as(x)
    codes, scales = torch_npu.npu_dynamic_quant(rotated, dst_type=torch.int8)
    return codes, scales.half()
