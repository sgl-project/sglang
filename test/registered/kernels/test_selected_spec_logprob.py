import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


class TestSelectedSpecLogprob(unittest.TestCase):
    def test_selected_scores_match_fp64_with_temperature_and_partial_tile(self):
        torch.manual_seed(7)
        logits = torch.randn(8, 248321, device="cuda") * 0.5 + 128
        logits[:, 2048:4096] = -torch.inf
        ids = torch.tensor([0, 2047, 4096, 12, 248320, 8, 17, 95], device="cuda")
        indices = torch.tensor([[3, 0, 2, 1], [7, 5, 4, 6]], device="cuda")
        temperatures = torch.tensor([[0.75], [1.5]], device="cuda")
        batch = SimpleNamespace(
            seq_lens=[8, 13],
            sampling_info=SimpleNamespace(
                facts=SimpleNamespace(all_greedy=False), temperatures=temperatures
            ),
            top_logprobs_nums=[0, 0],
            token_ids_logprobs=[None, None],
        )
        output = SimpleNamespace()

        compute_spec_logprobs(
            batch, output, logits[indices.flatten()], ids[indices.flatten()], 4
        )

        order = indices.flatten()
        scaled = logits[order] / temperatures.repeat_interleave(4, dim=0)
        reference = scaled.double().log_softmax(dim=-1).gather(1, ids[order, None])
        torch.testing.assert_close(
            output.next_token_logprobs.flatten(),
            reference.flatten().float(),
            atol=2e-6,
            rtol=0,
        )

    def test_deterministic_mode_keeps_exact_log_softmax(self):
        logits = torch.rand(4, 1001, device="cuda")
        ids = torch.tensor([0, 1, 2, 3], device="cuda")
        batch = SimpleNamespace(
            seq_lens=[8, 13],
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
            top_logprobs_nums=[0, 0],
            token_ids_logprobs=[None, None],
        )
        output = SimpleNamespace()
        with patch(
            "sglang.srt.layers.logprob_processor._deterministic_inference_enabled",
            return_value=True,
        ):
            compute_spec_logprobs(batch, output, logits, ids, 2)
        reference = logits.log_softmax(dim=-1).gather(1, ids[:, None]).view(2, 2)
        torch.testing.assert_close(
            output.next_token_logprobs, reference, rtol=0, atol=0
        )

    def test_additional_requested_scores_use_full_distribution(self):
        logits = torch.arange(32, device="cuda", dtype=torch.float32).view(4, 8)
        ids = torch.tensor([0, 1, 2, 3], device="cuda")
        indices = torch.tensor([[1, 3], [0, 2]], device="cuda")
        batch = SimpleNamespace(
            seq_lens=[8, 13],
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
            top_logprobs_nums=[3, 0],
            token_ids_logprobs=[[0, 2], None],
        )
        output = SimpleNamespace()
        compute_spec_logprobs(
            batch, output, logits[indices.flatten()], ids[indices.flatten()], 2
        )

        order = indices.flatten()
        reference = logits[order].log_softmax(dim=-1)
        torch.testing.assert_close(
            output.next_token_logprobs.flatten(),
            reference.gather(1, ids[order, None]).flatten(),
        )
        expected_top = reference[0].topk(3)
        torch.testing.assert_close(
            output.next_token_top_logprobs_val[0], expected_top.values
        )
        torch.testing.assert_close(
            output.next_token_top_logprobs_idx[0], expected_top.indices
        )
        torch.testing.assert_close(
            output.next_token_token_ids_logprobs_val[0], reference[0, [0, 2]]
        )


if __name__ == "__main__":
    unittest.main()
