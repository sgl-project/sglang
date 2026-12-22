"""Check the V4.1 MegaMoE boundary without entering an EP collective."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.moe import mega_moe


class TestMegaMoEInputs(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.states = torch.ones(3, 16, dtype=torch.bfloat16)
        self.ids = torch.tensor([[2, 3], [4, -1], [1, 1]], dtype=torch.int32)
        self.weights = torch.tensor([[0.25, 0.75], [1.0, 0.0], [0.0, 0.0]])
        self.model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )

    def _run(self, arch35, *, installed=True, published=True, capacity=4):
        with (
            patch.object(mega_moe, "get_dsv41_fused_op") as resolve,
            patch.object(mega_moe, "get_context") as context,
            patch.object(
                mega_moe, "process_model_config", return_value=self.model
            ) as config,
        ):
            if not installed:
                resolve.return_value = None
            context.return_value.is_config_namespace_published.return_value = published
            result = mega_moe._prepare_inputs(
                self.states, self.ids, self.weights, capacity, arch35
            )
            if not published or not installed:
                config.assert_not_called()
            return result, resolve.return_value

    def test_capacity_and_local_layouts(self):
        for arch35 in (False, True):
            result, prepare = self._run(arch35)
            self.assertIs(result, prepare.return_value)
            prepare.assert_called_once_with(
                self.states, self.ids, self.weights, capacity=None if arch35 else 4
            )

    def test_old_installation_preserves_activity_rules(self):
        for arch35 in (False, True):
            (states, ids, weights, mask), _ = self._run(arch35, installed=False)
            self.assertEqual(
                states[:, 0].tolist(), [1, 0, 0] if arch35 else [1, 1, 1, 0]
            )
            self.assertEqual(ids.tolist(), [[2, 3]] + [[0, 1]] * (2 if arch35 else 3))
            self.assertEqual(weights[0].tolist(), [0.25, 0.75])
            self.assertEqual(weights[1:].count_nonzero().item(), 0)
            if arch35:
                self.assertIsNone(mask)
            else:
                self.assertEqual(mask.dtype, torch.int8)
                self.assertEqual(mask.tolist(), [1, 0, 0, 0])

    def test_empty_local_rank_still_participates(self):
        self.states = self.states[:0]
        self.ids = self.ids[:0]
        self.weights = self.weights[:0]
        (states, ids, weights, mask), _ = self._run(True, installed=False)
        self.assertEqual(states.shape, (1, 16))
        self.assertEqual(ids.tolist(), [[0, 1]])
        self.assertEqual(weights.tolist(), [[0.0, 0.0]])
        self.assertIsNone(mask)
        _, prepare = self._run(True)
        prepare.assert_called_once_with(
            self.states, self.ids, self.weights, capacity=None
        )

    def test_empty_capacity_rank_preserves_mask(self):
        self.states = self.states[:0]
        self.ids = self.ids[:0]
        self.weights = self.weights[:0]
        (states, ids, weights, mask), _ = self._run(False, installed=False)
        self.assertEqual(states.shape, (4, 16))
        self.assertEqual(ids.tolist(), [[0, 1]] * 4)
        self.assertEqual(weights.count_nonzero().item(), 0)
        self.assertEqual(mask.tolist(), [0] * 4)
        _, prepare = self._run(False)
        prepare.assert_called_once_with(self.states, self.ids, self.weights, capacity=4)

    def test_missing_model_metadata_keeps_fallback(self):
        self.model = SimpleNamespace()
        self._run(False)[1].assert_not_called()
        self._run(True)[1].assert_not_called()

    def test_unsupported_inputs_and_other_models_keep_fallback(self):
        self._run(False, published=False)[1].assert_not_called()
        self._run(False, capacity=4097)[1].assert_not_called()
        self.model.hf_config.model_type = "deepseek_v4"
        self._run(True)[1].assert_not_called()
        self.model.hf_config.model_type = "deepseek_v41"
        self.states = self.states[:, ::2]
        self._run(False)[1].assert_not_called()
        self.states = self.states.float().contiguous()
        self._run(True)[1].assert_not_called()


if __name__ == "__main__":
    unittest.main()
