"""Unit tests for NPU DCP helpers (dcp_metadata, attention.dcp) and NPUDSV4KVLayout."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention import dcp as dcp_mod
from sglang.srt.hardware_backend.npu.attention.dcp_metadata import (
    build_mla_dcp_mtp_mask,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
    get_a3_c2_state_bank_count,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestBuildMlaDcpMtpMask(CustomTestCase):
    def test_shape_and_values(self):
        local_lens = torch.tensor([1, 3], dtype=torch.int64)
        mask = build_mla_dcp_mtp_mask(local_lens, query_len=1, mask_width=3)
        self.assertEqual(mask.shape, (2, 1, 3))
        self.assertEqual(mask[0, 0].tolist(), [False, True, True])
        self.assertEqual(mask[1, 0].tolist(), [False, False, False])

    def test_query_len_expansion(self):
        local_lens = torch.tensor([0, 2], dtype=torch.int64)
        mask = build_mla_dcp_mtp_mask(local_lens, query_len=2, mask_width=2)
        self.assertEqual(mask.shape, (1, 2, 2))


class TestGetMlaDcpBackend(CustomTestCase):
    def test_prefers_full_attn_backend(self):
        inner = object()
        backend = SimpleNamespace(full_attn_backend=inner)
        self.assertIs(dcp_mod.get_mla_dcp_backend(backend), inner)

    def test_falls_back_to_self(self):
        backend = SimpleNamespace()
        self.assertIs(dcp_mod.get_mla_dcp_backend(backend), backend)


class TestForwardMlaAttentionNpu(CustomTestCase):
    def _module(self, attn_return):
        return SimpleNamespace(
            attn_mqa_for_dcp_decode=MagicMock(return_value=attn_return),
            attn_mqa=MagicMock(return_value=attn_return),
            num_local_heads=2,
            kv_lora_rank=4,
        )

    def test_no_dcp(self):
        module = self._module(torch.zeros(2, 2, 4))
        backend = SimpleNamespace(
            uses_dcp_partial_attention=MagicMock(return_value=False),
            dcp_size=1,
            use_dsa=False,
        )
        with patch.object(dcp_mod, "get_parallel"):
            out = dcp_mod.forward_mla_attention_npu(
                module, backend, object(), "q", "k", "qr", "kr"
            )
        self.assertEqual(out.shape, (2, 2, 4))
        module.attn_mqa.assert_called_once()

    def test_dcp_dsa_falls_back_without_triton_ascend(self):
        lse = torch.arange(8, dtype=torch.float32).view(2, 4)
        module = self._module((torch.zeros(2, 4, 4), lse))
        backend = SimpleNamespace(
            uses_dcp_partial_attention=MagicMock(return_value=True),
            dcp_size=2,
            use_dsa=True,
        )
        with (
            envs.SGLANG_ENABLE_NPU_DCP_TRITON_A2A.override(True),
            patch.object(dcp_mod, "is_triton_ascend_available", return_value=False),
            patch.object(dcp_mod, "dcp_a2a_reduce_npu_triton") as triton_merge,
            patch.object(
                dcp_mod, "cp_lse_ag_out_rs_mla_npu", return_value=torch.zeros(2, 2, 4)
            ) as merge,
            patch.object(
                dcp_mod, "get_parallel", return_value=SimpleNamespace(dcp_group="g")
            ),
        ):
            out = dcp_mod.forward_mla_attention_npu(
                module, backend, object(), "q", "k", "qr", "kr"
            )
        self.assertEqual(out.shape, (2, 2, 4))
        kwargs = module.attn_mqa_for_dcp_decode.call_args.kwargs
        self.assertTrue(kwargs["return_softmax_lse"])
        self.assertFalse(kwargs.get("return_raw_lse_stats", False))
        triton_merge.assert_not_called()
        merge.assert_called_once()
        torch.testing.assert_close(merge.call_args.args[1], lse)

    def test_dcp_dense_uses_a2a_reduce(self):
        module = self._module((torch.zeros(2, 4, 4), "lse"))
        backend = SimpleNamespace(
            uses_dcp_partial_attention=MagicMock(return_value=True),
            dcp_size=2,
            use_dsa=False,
        )
        with (
            patch.object(
                dcp_mod, "dcp_a2a_lse_reduce", return_value=torch.zeros(2, 2, 4)
            ) as merge,
            patch.object(
                dcp_mod, "get_parallel", return_value=SimpleNamespace(dcp_group="g")
            ),
        ):
            out = dcp_mod.forward_mla_attention_npu(
                module, backend, object(), "q", "k", "qr", "kr"
            )
        self.assertEqual(out.shape, (2, 2, 4))
        merge.assert_called_once()


class TestKvLayout(CustomTestCase):
    def test_is_compressed(self):
        self.assertFalse(NPUDSV4KVLayout.V4_BF16.is_compressed)
        self.assertFalse(NPUDSV4KVLayout.V4_FP8.is_compressed)
        self.assertFalse(NPUDSV4KVLayout.V41_SWA_FP8.is_compressed)
        self.assertTrue(NPUDSV4KVLayout.V41_CMP_FP4.is_compressed)

    def test_quant_group(self):
        self.assertIsNone(NPUDSV4KVLayout.V4_BF16.quant_group)
        self.assertIsNone(NPUDSV4KVLayout.V4_FP8.quant_group)
        self.assertEqual(NPUDSV4KVLayout.V41_SWA_FP8.quant_group, 32)
        self.assertEqual(NPUDSV4KVLayout.V41_CMP_FP4.quant_group, 16)

    def test_quant_mode(self):
        self.assertIsNone(NPUDSV4KVLayout.V4_BF16.quant_mode)
        self.assertIsNone(NPUDSV4KVLayout.V4_FP8.quant_mode)
        self.assertEqual(NPUDSV4KVLayout.V41_SWA_FP8.quant_mode, "mxfp8_bf16")
        self.assertEqual(NPUDSV4KVLayout.V41_CMP_FP4.quant_mode, "mxfp4_bf16")


class TestDSV4KVLayoutHelpers(CustomTestCase):
    def test_get_a3_c2_state_bank_count(self):
        with patch(
            "sglang.srt.layers.dp_attention.get_eager_max_batch_size",
            return_value=4,
        ) as fn:
            self.assertEqual(get_a3_c2_state_bank_count(8), 8)
            fn.assert_called_once_with(7)

        with patch(
            "sglang.srt.layers.dp_attention.get_eager_max_batch_size",
            return_value=16,
        ):
            self.assertEqual(get_a3_c2_state_bank_count(8), 16)


if __name__ == "__main__":
    unittest.main()
