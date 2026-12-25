"""Unit tests for Ascend 950 DeepSeek-V4.1 fused FlashMLA decode integration."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_model_ops


def _fake_forward_batch(*, decode=False, verify=False, dspark=False):
    mode = SimpleNamespace(
        is_decode=lambda: decode,
        is_target_verify=lambda: verify,
        is_extend_without_speculative=lambda: (not decode and not verify),
    )
    spec = SimpleNamespace(is_dspark=lambda: dspark) if dspark else None
    return SimpleNamespace(
        forward_mode=mode,
        spec_algorithm=spec,
        positions=torch.arange(4, dtype=torch.int32),
    )


def test_should_use_fused_flashmla_decode_gating():
    layer = SimpleNamespace(
        attn_mqa=SimpleNamespace(_v41f_fused_flashmla=True),
        use_npu_arch35_mxfp8_wo_a=True,
        _dsv41_npu_state=SimpleNamespace(use_wv_o_proj=False),
    )
    backend = SimpleNamespace(use_dsv41_flashmla=True)

    with patch.object(dsv41_model_ops, "is_cp_active", return_value=False):
        assert dsv41_model_ops.should_use_fused_flashmla_decode(
            layer, _fake_forward_batch(decode=True), backend
        )
        assert dsv41_model_ops.should_use_fused_flashmla_decode(
            layer, _fake_forward_batch(verify=True, dspark=True), backend
        )
        assert not dsv41_model_ops.should_use_fused_flashmla_decode(
            layer, _fake_forward_batch(verify=True, dspark=False), backend
        )
        assert not dsv41_model_ops.should_use_fused_flashmla_decode(
            layer, _fake_forward_batch(decode=False, verify=False), backend
        )
        assert not dsv41_model_ops.should_use_fused_flashmla_decode(
            layer,
            _fake_forward_batch(decode=True),
            SimpleNamespace(use_dsv41_flashmla=False),
        )

    with patch.object(dsv41_model_ops, "is_cp_active", return_value=True):
        assert not dsv41_model_ops.should_use_fused_flashmla_decode(
            layer, _fake_forward_batch(decode=True), backend
        )


def test_forward_low_ratio_attention_pads_tuple_preserving_mn_major_sf():
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend.use_dsv41_flashmla = True
    backend.forward_metadata = SimpleNamespace()
    backend.token_to_kv_pool = SimpleNamespace()
    backend._dsv41_flashmla_decode = lambda q, layer, fb, sink, ratio: (
        torch.ones((3, 8, 4096), dtype=torch.float8_e4m3fn),
        torch.empty_strided((3, 8, 64), (1, 16 * 64, 16), dtype=torch.int16).fill_(127),
    )

    q = torch.zeros((8, 64, 512), dtype=torch.bfloat16)
    fb = _fake_forward_batch(decode=True)
    out = backend._forward_low_ratio_attention(
        q, SimpleNamespace(), fb, None, compress_ratio=0
    )
    assert isinstance(out, tuple) and len(out) == 2
    fp8, sf = out
    assert fp8.shape == (8, 8, 4096)
    assert sf.shape == (8, 8, 64)
    assert sf.stride(0) == 1
    assert (sf[:3] == 127).all()
    assert (sf[3:] == 0).all()
    assert (fp8[3:].view(torch.uint8) == 0).all()
