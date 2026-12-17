"""DFLASH speculative decoding on the CPU device."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dflash_utils import can_dflash_slice_qkv_weight
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDFlashCPUVerifyMetadata(CustomTestCase):
    def test_block_extends_every_request_as_a_chain(self):
        forward_batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([5, 9]),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=make_draft_block_spec_info(draft_token_num=4, device="cpu"),
        )

        seq_lens, extend_seq_lens, extend_start_loc, tree_mask = (
            IntelAMXAttnBackend._build_extend_metadata(
                SimpleNamespace(device="cpu"), forward_batch
            )
        )

        self.assertEqual(seq_lens.tolist(), [9, 13])
        self.assertEqual(extend_seq_lens.tolist(), [4, 4])
        self.assertEqual(extend_start_loc.tolist(), [0, 4])
        self.assertIsNone(tree_mask)


class TestDFlashPackedQKV(CustomTestCase):
    def test_amx_packed_qkv_weight_is_not_sliced(self):
        qkv_proj = SimpleNamespace(
            quant_method=UnquantizedLinearMethod(),
            weight=torch.empty(48, 32, dtype=torch.bfloat16),
        )
        self.assertEqual(can_dflash_slice_qkv_weight(qkv_proj), (True, ""))

        qkv_proj.use_intel_amx_backend = True
        can_slice, reason = can_dflash_slice_qkv_weight(qkv_proj)
        self.assertFalse(can_slice)
        self.assertIn("AMX-packed", reason)


if __name__ == "__main__":
    unittest.main()
