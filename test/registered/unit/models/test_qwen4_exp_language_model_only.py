"""`--language-model-only` on Qwen4-Exp: the text-only forward passes the 1-D
positions it is given to the language model, with M-RoPE off.

The real `__init__` and `forward` run on CPU. Only the text model, the LM head,
the logits processor and the vision tower are replaced, so whether M-RoPE is on
and which positions reach the text model are decided by the code under test.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.models import qwen3_vl
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The rope parameters of a Qwen4 MoE checkpoint (test_qwen4_config.py).
_ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default",
}


def _hf_config(*, language_model_only):
    return SimpleNamespace(
        architectures=None,
        language_model_only=language_model_only,
        tie_word_embeddings=False,
        vision_config=SimpleNamespace(deepstack_visual_indexes=[]),
        text_config=SimpleNamespace(
            rope_parameters=dict(_ROPE),
            rope_scaling=dict(_ROPE),
            vocab_size=64,
            hidden_size=16,
        ),
    )


class _RecordingTextModel(nn.Module):
    """Stands in for Qwen4ExpVLModel and records the positions it is called with."""

    last_hc_hidden_states = None

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.positions = []

    def forward(
        self,
        input_ids,
        forward_batch,
        positions,
        pp_proxy_tensors=None,
        input_embeds=None,
    ):
        self.positions.append(positions)
        return torch.zeros(input_ids.shape[0], 16)


class _VisionStub(nn.Module):
    deepstack_visual_indexes = []


class TestQwen4ExpLanguageModelOnlyPositions(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        # publish() leaves the pipeline group unset; __init__ reads is_last_rank.
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )
        for name, value in (
            ("ParallelLMHead", nn.Identity()),
            ("LogitsProcessor", lambda *args: args[1]),
            ("Qwen3VLMoeVisionModel", _VisionStub()),
        ):
            self.enterContext(patch.object(qwen3_vl, name, return_value=value))

    def _build(self, *, language_model_only):
        return Qwen4ExpForConditionalGeneration(
            _hf_config(language_model_only=language_model_only),
            language_model_cls=_RecordingTextModel,
        )

    def test_text_only_forward_passes_the_given_positions(self):
        model = self._build(language_model_only=True)
        self.assertIsNone(model.visual)
        self.assertFalse(model.is_mrope_enabled)

        positions = torch.arange(7, 11)
        model(torch.arange(4), positions, SimpleNamespace(mrope_positions=None))

        self.assertEqual(len(model.model.positions), 1)
        self.assertIs(model.model.positions[0], positions)

    def test_mrope_stays_on_without_the_flag(self):
        """Baseline for the test above: the same config keeps M-RoPE when the
        flag is off, so the test above sees the flag's effect."""
        model = self._build(language_model_only=False)
        self.assertTrue(model.is_mrope_enabled)


if __name__ == "__main__":
    unittest.main()
