"""Compare the production mixed FIA paths on Ascend 950."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.attention.ascend_backend import _mixed_fia
from sglang.srt.hardware_backend.npu.utils import ASCEND_950_SOC_VERSION


@pytest.mark.parametrize("kv_heads", [8, 2])
def test_mixed_fia(kv_heads):
    if torch_npu.npu.get_soc_version() != ASCEND_950_SOC_VERSION:
        pytest.skip("Requires Ascend 950")

    torch.manual_seed(0)
    key = torch.randn(4, 128, kv_heads * 128, dtype=torch.bfloat16, device="npu")
    inputs = dict(
        query=torch.randn(35, 8, 128, dtype=key.dtype, device="npu"),
        key=key,
        value=torch.randn_like(key),
        num_heads=8,
        num_key_value_heads=kv_heads,
        input_layout="TND",
        block_size=128,
        block_table=torch.arange(4, dtype=torch.int32, device="npu").view(4, 1),
        atten_mask=torch.ones(2048, 2048, dtype=torch.int8, device="npu").triu(1),
        sparse_mode=3,
        actual_seq_lengths=[16, 33, 34, 35],
        actual_seq_lengths_kv=torch.tensor([64, 80, 81, 96], dtype=torch.int32),
        scale=128**-0.5,
    )
    single, _ = _mixed_fia(None, **inputs)
    split, _ = _mixed_fia(2, **inputs)
    torch.testing.assert_close(single, split, rtol=0, atol=0)
