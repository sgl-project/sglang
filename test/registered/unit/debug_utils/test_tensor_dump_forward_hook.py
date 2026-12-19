"""CPU tests for TensorDumper's handling of LogitsProcessorOutput."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from sglang.srt.debug_utils.tensor_dump_forward_hook import (
    register_forward_hook_for_model,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _LogitsProcessor(nn.Module):
    """Returns no logits when told to skip the LM head, like an autotune dummy run."""

    def forward(self, hidden_states: torch.Tensor, skip_lm_head: bool):
        if skip_lm_head:
            return LogitsProcessorOutput(next_token_logits=None)
        return LogitsProcessorOutput(next_token_logits=hidden_states * 2)


class _CausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Identity()
        self.logits_processor = _LogitsProcessor()

    def forward(self, hidden_states: torch.Tensor, skip_lm_head: bool = False):
        return self.logits_processor(self.model(hidden_states), skip_lm_head)


class TestTensorDumpLogitsProcessorOutput(CustomTestCase):
    def test_pass_without_logits_skips_the_logits_entry(self):
        model = _CausalLM()
        with tempfile.TemporaryDirectory() as temp_dir:
            dumper = register_forward_hook_for_model(
                model, Path(temp_dir) / "dump", None, 1, 0, 0
            )
            hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)

            # A pass whose LM head is skipped returns next_token_logits=None.
            output = model(hidden, skip_lm_head=True)
            self.assertIsNone(output.next_token_logits)
            model(hidden)
            # The top-level hook writes the previous pass when the next one runs.
            dumper.dump_current_tensors()

            dump_dir = Path(dumper.get_dump_dir())
            no_logits_pass = torch.load(dump_dir / "Pass00000.pt")
            logits_pass = torch.load(dump_dir / "Pass00001.pt")

        self.assertNotIn("logits_processor", no_logits_pass)
        torch.testing.assert_close(no_logits_pass["model"], hidden)
        torch.testing.assert_close(logits_pass["logits_processor"], hidden * 2)
        torch.testing.assert_close(logits_pass["model"], hidden)


if __name__ == "__main__":
    unittest.main()
