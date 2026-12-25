"""DFLASH speculative decoding on the CPU device."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _handle_dflash
from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_utils import can_dflash_slice_qkv_weight
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDFlashCPUAdmission(CustomTestCase):
    def _args(self, **overrides):
        fields = dict(
            model_path="dummy",
            device="cpu",
            attention_backend="intel_amx",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            speculative_num_draft_tokens=16,
        )
        return ServerArgs(**(fields | overrides))

    def test_cpu_runs_synchronously_on_the_intel_amx_draft_backend(self):
        args = self._args()
        _handle_dflash(args)
        self.assertTrue(resolution_result(args, "disable_overlap_schedule"))
        self.assertEqual(
            resolution_result(args, "speculative_draft_attention_backend"),
            "intel_amx",
        )

    def test_other_cpu_attention_backends_fail_at_startup(self):
        for fields in (
            {"attention_backend": "torch_native"},
            {"decode_attention_backend": "torch_native"},
            {"speculative_draft_attention_backend": "triton"},
        ):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, "intel_amx attention backend"),
            ):
                _handle_dflash(self._args(**fields))

    def test_torch_compile_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, "--enable-torch-compile"):
            _handle_dflash(self._args(enable_torch_compile=True))

    def test_cuda_keeps_the_overlap_schedule(self):
        args = self._args(
            device="cuda",
            attention_backend=None,
            speculative_draft_attention_backend="flashinfer",
        )
        _handle_dflash(args)
        self.assertFalse(resolution_result(args, "disable_overlap_schedule"))


class TestDFlashCPUVerifyMetadata(CustomTestCase):
    def test_block_extends_every_request_as_a_chain(self):
        spec_info = make_draft_block_spec_info(draft_token_num=4, device="cpu")
        spec_info.custom_mask = torch.ones(1, dtype=torch.bool)
        forward_batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([5, 9]),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec_info,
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
