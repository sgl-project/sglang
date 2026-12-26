"""Exercise the optional NPU verify hook through EngramHasher.forward."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import model_ops
from sglang.srt.layers import engram
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEngramVerifyHash(CustomTestCase):
    def setUp(self):
        super().setUp()
        layout = SimpleNamespace(
            max_ngram_size=4, layer_ids=(5, 16), primes=(((17,) * 8,) * 3,) * 2
        )
        with patch.object(
            engram, "build_compressed_token_map", return_value=(list(range(32)), 32)
        ):
            self.hasher = engram.EngramHasher(layout, None, 0, 32)
        self.hasher.init_history(4, "cpu")
        self.hasher.history[2] = torch.tensor([7, 8, 9])
        self.hasher.image_token_id = 31
        self.ids = torch.arange(12)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor([2, 1], dtype=torch.int32),
            positions=torch.arange(12),
            spec_info=SimpleNamespace(draft_token_num=6),
            ragged_verify_layout=None,
        )
        self.model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )

    def _run(self, *, installed=True, published=True):
        before = self.hasher.history.clone()
        with (
            patch.object(engram, "_get_model_ops", return_value=model_ops),
            patch.object(model_ops, "get_dsv41_fused_op") as resolve,
            patch.object(model_ops, "get_context") as context,
            patch.object(
                model_ops, "process_model_config", return_value=self.model
            ) as config,
        ):
            context.return_value.is_config_namespace_published.return_value = published
            if not installed:
                resolve.return_value = None
            result = self.hasher(self.ids, self.batch)
            if not published or not installed:
                config.assert_not_called()
        self.assertTrue(torch.equal(self.hasher.history, before))
        return result, resolve

    def test_passes_original_history_and_slots_without_gather(self):
        result, resolve = self._run()
        resolve.assert_called_once_with("cpu", "embedding", "engram_verify_hash")
        operator = resolve.return_value
        self.assertIs(result, operator.return_value)
        operator.assert_called_once_with(
            self.ids,
            self.batch.positions,
            self.batch.req_pool_indices,
            self.hasher.history,
            self.hasher.token_map,
            self.hasher.multipliers,
            self.hasher.primes,
            self.hasher.offsets,
            self.hasher.pad_id,
            image_token_id=31,
            mm_pad_shift=engram.MM_PAD_SHIFT_VALUE,
        )

    def test_missing_operator_and_unrelated_models_fall_back(self):
        with patch.object(engram, "_get_model_ops", return_value=None):
            expected = self.hasher(self.ids, self.batch)
        torch.testing.assert_close(self._run(installed=False)[0], expected)
        torch.testing.assert_close(self._run(published=False)[0], expected)
        self.model.hf_config.model_type = "deepseek_v4"
        result, resolve = self._run()
        resolve.return_value.assert_not_called()
        torch.testing.assert_close(result, expected)

    def test_unsupported_layouts_and_short_blocks_use_torch(self):
        self.batch.positions = torch.arange(24)[::2]
        self._run()[1].return_value.assert_not_called()
        self.ids = self.ids[:6]
        self.batch.positions = torch.arange(6)
        self.batch.spec_info.draft_token_num = 3
        self._run()[1].return_value.assert_not_called()

    def test_compact_and_idle_do_not_resolve_the_hook(self):
        self.batch.ragged_verify_layout = SimpleNamespace(
            bs=2, qo_indptr_device=torch.tensor([0, 5, 12])
        )
        result, resolve = self._run()
        resolve.assert_not_called()
        self.assertEqual(result.shape, (12, 2, 24))
        self.batch.forward_mode = ForwardMode.IDLE
        result, resolve = self._run()
        resolve.assert_not_called()
        self.assertEqual(result.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
