"""Unit tests for Ascend 950 DeepSeek-V4.1 fused FlashMLA decode integration."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()  # must precede any import that pulls in torch_npu

from sglang.srt.environ import envs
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


class TestDsv41FusedFlashMLADecode(CustomTestCase):
    def test_gating_and_state_binding(self):
        state = dsv41_model_ops.Dsv41ModelState()
        state.use_fused_flashmla_decode = True
        attn_mqa = SimpleNamespace(_dsv41_npu_state=state)
        layer = SimpleNamespace(
            attn_mqa=attn_mqa,
            use_npu_arch35_mxfp8_wo_a=True,
            _dsv41_npu_state=state,
        )
        backend = SimpleNamespace(use_dsv41_flashmla=True)
        positions = torch.arange(4, dtype=torch.int32)

        with patch.object(dsv41_model_ops, "is_cp_active", return_value=False):
            self.assertTrue(
                dsv41_model_ops.bind_fused_flashmla_decode(
                    layer, positions, _fake_forward_batch(decode=True), backend
                )
            )
            self.assertTrue(dsv41_model_ops.is_fused_flashmla_decode_active(layer))
            self.assertIs(
                dsv41_model_ops.active_fused_flashmla_decode_state(attn_mqa), state
            )

            self.assertTrue(
                dsv41_model_ops.bind_fused_flashmla_decode(
                    layer,
                    positions,
                    _fake_forward_batch(verify=True, dspark=True),
                    backend,
                )
            )
            # Non-DSpark verify and extend must reset active state to False.
            self.assertFalse(
                dsv41_model_ops.bind_fused_flashmla_decode(
                    layer,
                    positions,
                    _fake_forward_batch(verify=True, dspark=False),
                    backend,
                )
            )
            self.assertFalse(dsv41_model_ops.is_fused_flashmla_decode_active(layer))
            self.assertIsNone(
                dsv41_model_ops.active_fused_flashmla_decode_state(attn_mqa)
            )

            self.assertFalse(
                dsv41_model_ops.should_use_fused_flashmla_decode(
                    layer, _fake_forward_batch(decode=False, verify=False), backend
                )
            )
            self.assertFalse(
                dsv41_model_ops.should_use_fused_flashmla_decode(
                    layer,
                    _fake_forward_batch(decode=True),
                    SimpleNamespace(use_dsv41_flashmla=False),
                )
            )

        with patch.object(dsv41_model_ops, "is_cp_active", return_value=True):
            self.assertFalse(
                dsv41_model_ops.should_use_fused_flashmla_decode(
                    layer, _fake_forward_batch(decode=True), backend
                )
            )

    def test_setup_respects_env_disable(self):
        state = dsv41_model_ops.Dsv41ModelState()
        layer = SimpleNamespace(
            is_dsv41=True,
            use_npu_arch35_mxfp8_wo_a=True,
            attn_tp_size=1,
            n_local_heads=64,
            head_dim=512,
            qk_rope_head_dim=64,
            n_local_groups=8,
            q_head_norm=False,
            eps=1e-20,
            layer_id=0,
            attn_mqa=SimpleNamespace(),
        )
        with envs.SGLANG_NPU_DSV41_FUSED_FLASHMLA_DECODE.override(False):
            dsv41_model_ops._setup_fused_flashmla_decode(layer, state)
        self.assertFalse(state.use_fused_flashmla_decode)

    def test_forward_low_ratio_attention_pads_tuple_preserving_mn_major_sf(self):
        backend = object.__new__(DeepseekV4AscendAttnBackend)
        backend.use_dsv41_flashmla = True
        backend.forward_metadata = SimpleNamespace()
        backend.token_to_kv_pool = SimpleNamespace()
        backend._dsv41_flashmla_decode = lambda q, layer, fb, sink, ratio: (
            torch.ones((3, 8, 4096), dtype=torch.float8_e4m3fn),
            torch.empty_strided((3, 8, 64), (1, 16 * 64, 16), dtype=torch.int16).fill_(
                127
            ),
        )

        q = torch.zeros((8, 64, 512), dtype=torch.bfloat16)
        fb = _fake_forward_batch(decode=True)
        out = backend._forward_low_ratio_attention(
            q, SimpleNamespace(), fb, None, compress_ratio=0
        )
        self.assertIsInstance(out, tuple)
        fp8, sf = out
        self.assertEqual(fp8.shape, (8, 8, 4096))
        self.assertEqual(sf.shape, (8, 8, 64))
        self.assertEqual(sf.stride(0), 1)
        self.assertTrue((sf[:3] == 127).all())
        self.assertTrue((sf[3:] == 0).all())
        self.assertTrue((fp8[3:].view(torch.uint8) == 0).all())


if __name__ == "__main__":
    unittest.main()
