import unittest
from types import SimpleNamespace

import torch

from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.dllm.config import DllmConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _config(*, block_size=4, mask_id=0, threshold=0.95):
    return DllmConfig(
        algorithm="LowConfidence",
        algorithm_config={"threshold": threshold},
        block_size=block_size,
        mask_id=mask_id,
        max_running_requests=4,
    )


def _batch(input_ids, *, prompt_mask=None):
    return SimpleNamespace(
        batch_size=1,
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        dllm_prompt_mask=prompt_mask,
    )


class TestLowConfidence(unittest.TestCase):
    def test_step_device_suppresses_mask_id_when_mask_logit_dominates(self):
        algorithm = LowConfidence(_config(block_size=4, mask_id=0, threshold=0.95))
        batch = _batch([0, 0, 0, 0])
        original_tensor = batch.input_ids

        # mask_id=0 has the largest logit; token 2 is the best valid token.
        logits = torch.full((4, 5), -10.0)
        logits[:, 0] = 6.0
        logits[:, 2] = 1.0

        done = algorithm.step_device(batch, logits.clone(), {})
        self.assertEqual(done.tolist(), [False])
        self.assertIs(batch.input_ids, original_tensor)
        self.assertEqual(batch.input_ids.tolist(), [2, 2, 2, 2])
        done = algorithm.step_device(batch, logits.clone(), {})
        self.assertEqual(done.tolist(), [True])
        self.assertEqual(batch.input_ids.tolist(), [2, 2, 2, 2])

    def test_step_device_fallback_top1_never_selects_mask_id(self):
        algorithm = LowConfidence(_config(block_size=4, mask_id=0, threshold=0.99))
        batch = _batch([0, 0, 0, 0])

        # After suppressing mask_id=0, no position exceeds threshold=0.99,
        # so the top-1 fallback must unmask exactly one non-mask token.
        logits = torch.tensor(
            [
                [8.0, 0.2, 0.1, 0.0, 0.0],
                [8.0, 0.1, 1.0, 0.0, 0.0],
                [8.0, 0.1, 0.2, 0.0, 0.0],
                [8.0, 0.0, 0.1, 0.2, 0.0],
            ]
        )

        done = algorithm.step_device(batch, logits, {})
        self.assertEqual(done.tolist(), [False])
        self.assertEqual(batch.input_ids.tolist(), [0, 2, 0, 0])

    def test_step_preserves_prompt_mask_positions(self):
        algorithm = LowConfidence(_config(block_size=4, mask_id=0, threshold=0.95))
        prompt_mask = torch.tensor([[True, False, False, False]])
        batch = _batch([0, 0, 0, 0], prompt_mask=prompt_mask)
        states = algorithm.init_step_state(batch)

        logits = torch.full((4, 5), -10.0)
        logits[:, 0] = 6.0
        logits[:, 2] = 1.0

        self.assertEqual(algorithm.step(batch, logits.clone(), states), [False])
        self.assertEqual(batch.input_ids.tolist(), [0, 2, 2, 2])
        self.assertEqual(algorithm.step(batch, logits.clone(), states), [True])
        self.assertEqual(batch.input_ids.tolist(), [0, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
