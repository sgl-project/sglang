import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.testing import assert_close

from sglang.srt.environ import envs
from sglang.srt.layers import sampler as sm
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestGreedyOutputLogprobs(CustomTestCase):
    def test_top_k_one_scores_with_per_request_temperature(self):
        logits = torch.tensor([[1.0, 3.0, -torch.inf]] * 2)
        info = SamplingBatchInfo.greedy(2, vocab_size=3, device="cpu")
        info.temperatures = torch.tensor([[0.5], [1.5]])
        sampler = sm.Sampler.__new__(sm.Sampler)
        torch.nn.Module.__init__(sampler)
        sampler.output_logprob_processor = sm.OutputLogprobProcessor()
        args = (info, True, [2, 2], [[2], [2]], torch.zeros(2))
        batch = SimpleNamespace(
            seq_lens=[1, 1],
            sampling_info=info,
            top_logprobs_nums=[],
            token_ids_logprobs=[],
        )

        for original in (False, True):
            with (
                self.subTest(original=original),
                patch.object(sm, "SGLANG_RETURN_ORIGINAL_LOGPROB", original),
                envs.SGLANG_RETURN_ORIGINAL_LOGPROB.override(original),
            ):
                scores = logits if original else logits / info.temperatures
                expected = scores.log_softmax(-1).clamp_min(
                    torch.finfo(scores.dtype).min
                )
                for pre_watermark in (None, logits):
                    selection = logits if pre_watermark is None else logits * 2
                    out = LogitsProcessorOutput(next_token_logits=selection)
                    ids = sampler(out, *args, logprob_logits=pre_watermark)
                    assert_close(ids.long(), torch.tensor([1, 1]))
                    assert_close(out.next_token_logprobs, expected[:, 1])
                    assert_close(
                        torch.stack(out.next_token_top_logprobs_val),
                        expected[:, [1, 0]],
                    )
                    masked = torch.stack(out.next_token_token_ids_logprobs_val)
                    assert_close(masked, expected[:, 2:])

                out = LogitsProcessorOutput(next_token_logits=logits)
                compute_spec_logprobs(batch, out, ids, chain_stride=1)
                assert_close(out.next_token_logprobs[:, 0], expected[:, 1])

        out = LogitsProcessorOutput(next_token_logits=logits)
        ids = sampler(out, info, False, [0, 0], [None, None], torch.zeros(2))
        assert_close(ids.long(), torch.tensor([1, 1]))
        self.assertIsNone(out.next_token_logprobs)


if __name__ == "__main__":
    unittest.main()
