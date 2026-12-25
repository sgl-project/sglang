"""Sampled UNO verification on CPU: what a request commits must follow the target."""

import unittest
from types import SimpleNamespace

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.eagle_utils import eagle_sample
from sglang.srt.speculative.uno_utils import run_uno_sampling, sample_uno_candidates
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

VOCAB = 256
TEMPERATURE = 0.8
TOP_P = 0.9
# Top-p cuts the last two tokens; target and draft reverse the shares of the others.
TOKENS = torch.tensor([10, 90, 40, 200, 7])
TARGET = torch.tensor([0.46, 0.28, 0.18, 0.05, 0.03])
DRAFT = torch.tensor([0.18, 0.28, 0.46, 0.05, 0.03])


def _logits(probs, width):
    """Logits [width, VOCAB] whose row j gives `probs` to TOKENS rolled by j."""
    logits = torch.full((width, VOCAB), -100.0)
    for row in range(width):
        logits[row, TOKENS.roll(row)] = TEMPERATURE * probs.log()
    return logits


def _sampling_info(requests, top_k):
    return SamplingBatchInfo(
        vocab_size=VOCAB,
        device="cpu",
        temperatures=torch.full((requests, 1), TEMPERATURE),
        top_ks=torch.full((requests,), top_k, dtype=torch.int32),
        top_ps=torch.full((requests,), TOP_P),
        facts=SamplingFacts.from_top_ks(
            top_k, top_k, need_top_p=True, need_min_p=False
        ),
    )


class TestUnoSampledVerify(CustomTestCase):
    def test_linear_commits_follow_the_target(self):
        """A committed token is an accepted draft, a correction or the bonus; the
        three together have the target's shares."""
        requests = 20_000
        for path, top_k in (("compact", 4), ("dense", TOP_K_ALL)):
            for width in (1, 3):
                with self.subTest(path=path, width=width):
                    torch.manual_seed(0)
                    sampling = dict(
                        sampling_info=_sampling_info(requests, top_k),
                        max_top_k=min(top_k, VOCAB),
                    )
                    # Draft row j + 1 proposes the token that target row j scores.
                    draft = _logits(DRAFT, width).roll(1, dims=0)
                    candidates, distribution = sample_uno_candidates(
                        draft_logits=draft.expand(requests, -1, -1), **sampling
                    )

                    result = run_uno_sampling(
                        candidates=candidates,
                        next_token_logits=_logits(TARGET, width).repeat(requests, 1),
                        committed_frontiers=torch.zeros(requests, dtype=torch.int64),
                        draft_distribution=distribution,
                        **sampling,
                    )

                    for row in range(width):
                        # The clean root and `row` accepted drafts precede this token.
                        committed = result.accept_lens >= row + 2
                        tokens = result.output_ids[committed, row + 1]
                        self.assertGreater(len(tokens), requests // 10)
                        shares = tokens.bincount(minlength=VOCAB) / len(tokens)
                        want = torch.zeros(VOCAB)
                        want[TOKENS.roll(row)[:3]] = TARGET[:3] / TARGET[:3].sum()
                        torch.testing.assert_close(shares, want, atol=0.03, rtol=0)

    def test_tree_verify_samples_up_to_the_compact_top_k_limit(self):
        """Tokens 3 and 7 tie: argmax always commits 3, sampling commits both."""
        requests, nodes = 2_000, 2
        logits = torch.zeros(requests * nodes, VOCAB)
        logits[:, [3, 7]] = 20.0
        verify_input = SimpleNamespace(
            draft_token_num=nodes,
            max_tree_depth=nodes,
            tree_topk=2,
            draft_token=torch.zeros(requests * nodes, dtype=torch.int64),
            retrieve_index=torch.arange(requests * nodes).view(requests, nodes),
            retrieve_next_token=torch.tensor([[1, -1]] * requests),
            retrieve_next_sibling=torch.full((requests, nodes), -1),
        )
        batch = SimpleNamespace(
            device="cpu",
            seq_lens=torch.full((requests,), 4),
            forward_mode=ForwardMode.TARGET_VERIFY,
        )

        for top_k, share_of_argmax in ((128, 0.5), (129, 1.0)):
            with (
                self.subTest(top_k=top_k),
                get_context().override_server_args(
                    tp_size=1, speculative_use_rejection_sampling=False
                ),
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
            ):
                torch.manual_seed(0)
                predict, _, _ = eagle_sample(
                    verify_input,
                    batch,
                    LogitsProcessorOutput(next_token_logits=logits),
                    logits,
                    _sampling_info(requests, top_k),
                    watermark=False,
                    uno_target_max_top_k=top_k,
                )
                share = predict[::nodes].eq(3).float().mean().item()
                self.assertAlmostEqual(share, share_of_argmax, delta=0.05)


if __name__ == "__main__":
    unittest.main()
