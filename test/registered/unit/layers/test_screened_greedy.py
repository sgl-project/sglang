import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.screened_greedy import can_screen_decode, finish_screened_decode
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestScreenedDecode(CustomTestCase):
    def setUp(self):
        self.runner = SimpleNamespace(
            screened_greedy_head=Mock(),
            sampling_observer=None,
            forward_observer=None,
            canary_manager=None,
            model=Mock(),
        )
        self.batch = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.DECODE,
            beam=None,
            spec_info=None,
            return_logprob=False,
            is_prefill_only=False,
            return_hidden_states_before_norm=False,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            sampling_info=SamplingBatchInfo(
                vocab_size=4, is_all_greedy=True, device="cpu"
            ),
        )
        self.output = LogitsProcessorOutput(
            next_token_logits=None,
            deferred_head_input=torch.ones(1, 4, dtype=torch.bfloat16),
        )

    def test_only_plain_greedy_routes(self):
        matmul = torch.backends.cuda.matmul
        self.addCleanup(
            setattr,
            matmul,
            "allow_bf16_reduced_precision_reduction",
            matmul.allow_bf16_reduced_precision_reduction,
        )
        matmul.allow_bf16_reduced_precision_reduction = False
        self.assertTrue(can_screen_decode(self.runner, self.batch))
        for obj, fields in [
            (self.batch, dict(batch_size=2, beam=object(), return_logprob=True)),
            (self.runner, dict(sampling_observer=object(), screened_greedy_head=None)),
            (self.batch.sampling_info, dict(sampling_mask_batch_indices=[0])),
        ]:
            for key, value in fields.items():
                with self.subTest(key=key), patch.object(obj, key, value):
                    self.assertFalse(can_screen_decode(self.runner, self.batch))
        for field in (
            "grammars",
            "step_penalties",
            "watermark",
            "has_custom_logit_processor",
            "logit_bias",
            "sampling_seed",
        ):
            with (
                self.subTest(field=field),
                patch.object(self.batch.sampling_info, field, True),
            ):
                self.assertFalse(can_screen_decode(self.runner, self.batch))

    def test_certified_zero_survives_sampling(self):
        self.runner.screened_greedy_head.try_token.return_value = 0
        out = finish_screened_decode(self.runner, self.output, self.batch)
        ids = SamplingPipeline.sample(
            None, out, self.batch, observer=None, graph_token_ids=None
        )
        self.assertEqual(ids.tolist(), [0])
        self.assertIsNone(out.deferred_head_input)
        self.runner.model.logits_processor._get_logits.assert_not_called()

    def test_weight_update_invalidates_pack_before_mutation(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        model = ModelRunner._model_for_weight_update(self.runner)
        self.assertIs(model, self.runner.model)
        self.assertIsNone(self.runner.screened_greedy_head)
        self.assertFalse(can_screen_decode(self.runner, self.batch))

    def test_uncertain_call_uses_native_head(self):
        self.runner.screened_greedy_head.try_token.return_value = None
        with patch(
            "sglang.srt.layers.screened_greedy.LogitsMetadata.from_forward_batch"
        ) as metadata:
            out = finish_screened_decode(self.runner, self.output, self.batch)
        compute = self.runner.model.logits_processor._get_logits
        compute.assert_called_once_with(
            self.output.deferred_head_input,
            self.runner.model.lm_head,
            metadata.return_value,
        )
        self.assertIs(out.next_token_logits, compute.return_value)
        self.assertIsNone(out.screened_token_ids)
        self.assertIsNotNone(self.output.deferred_head_input)


if __name__ == "__main__":
    unittest.main()
