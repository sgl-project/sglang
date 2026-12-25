"""Minimal Ascend platform settings used by the vendored KV operators."""
import torch

class _Platform:
    is_npu = True
    fp8_sf_type = torch.int16

PLATFORM = _Platform()
