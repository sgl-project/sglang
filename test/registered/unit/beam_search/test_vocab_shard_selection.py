"""Compare TP beam candidates to the gathered vocabulary including ties and padding."""

import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.beam_search.coordinator import _rows_topk_logprobs, _select_vocab_shards
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _check_shards(rank, store):
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    try:
        torch.set_num_threads(1)
        group = SimpleNamespace(
            world_size=2,
            all_to_all_single=dist.all_to_all_single,
            all_gather_into_tensor=dist.all_gather_into_tensor,
        )
        for groups, width, vocab_size in [(2, 3, 127), (4, 4, 128)]:
            logits = torch.randn(
                groups * width, 128, generator=torch.Generator().manual_seed(31415)
            ).to(torch.bfloat16)
            logits[:, 59:69] = 8  # Tied candidates straddle the vocabulary boundary.
            logits[:, vocab_size:] = (
                1000  # Padding must not win or enter the denominator.
            )
            reference = logits.chunk(2, dim=1)[rank].contiguous()
            workspace = None
            local = reference
            if groups == 4:
                workspace = torch.empty(groups * width, vocab_size, dtype=torch.float32)
                local = (
                    workspace.view(reference.dtype)
                    .flatten()[: reference.numel()]
                    .view_as(reference)
                )
                local.copy_(reference)
            scores, tokens = _select_vocab_shards(
                local[:groups],
                local[groups:],
                width,
                vocab_size,
                group,
                workspace,
                use_row_logsumexp_kernel=False,
            )
            torch.testing.assert_close(local, reference, rtol=0, atol=0)
            full = logits[:, :vocab_size].float()
            for i in range(groups):
                tail = groups + i * (width - 1)
                expected_scores, expected_tokens = _rows_topk_logprobs(
                    (full[i : i + 1], full[tail : tail + width - 1]),
                    2 * width,
                    use_row_logsumexp_kernel=False,
                )
                torch.testing.assert_close(scores[i], expected_scores, rtol=0, atol=0)
                torch.testing.assert_close(tokens[i], expected_tokens)
    finally:
        dist.destroy_process_group()


class TestBeamVocabShardSelection(CustomTestCase):
    def test_both_ranks_receive_the_same_candidates_as_full_logits(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_check_shards, args=(directory + "/store",), nprocs=2)


if __name__ == "__main__":
    unittest.main()
