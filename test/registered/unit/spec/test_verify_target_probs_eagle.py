"""Speculative verify target probabilities: selecting the top-k on the raw logits
and dividing only the selected values by the temperature must give the same
distribution as dividing the whole vocabulary first and running ``torch.topk``.

When several logits tie at a row's top-k boundary, which of them keep the mass
is chosen deterministically but may differ from ``torch.topk``; the kept count
and the probability values are the same."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_utils
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=45, stage="extra-a", runner_config="1-gpu-small")
from sglang.test.verify_probs_utils import (
    _random_logits,
    _sampler_min_p,
)


def test_eagle_dense_verify_applies_min_p():
    bs, width, vocab = 2, 3, 16
    probs = torch.softmax(_random_logits("cpu", bs * width, vocab, seed=31), dim=-1)
    info = SimpleNamespace(
        facts=SamplingFacts(need_min_p=True),
        min_ps=torch.tensor([0.2, 0.0]),
        temperatures=torch.ones((bs, 1)),
        sampling_seeds=None,
        penalties=None,
        logit_bias=None,
    )
    verify_input = SimpleNamespace(
        draft_token_num=width,
        max_tree_depth=width,
        tree_topk=1,
        draft_token=torch.zeros(bs * width, dtype=torch.int64),
        retrieve_index=torch.arange(bs * width).view(bs, width),
        retrieve_next_token=torch.tensor([[1, 2, -1]] * bs),
        retrieve_next_sibling=torch.full((bs, width), -1),
        draft_probs=None,
    )
    batch = SimpleNamespace(
        device="cpu",
        seq_lens=torch.tensor([4, 4]),
        sampling_info=info,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )
    logits_output = SimpleNamespace(
        next_token_logits=probs.log(), next_token_logits_layout=None
    )

    class _Stop(Exception):
        pass

    seen = []

    def sample(*, target_probs, **_):
        seen.append(target_probs.view(bs * width, vocab))
        raise _Stop

    with (
        patch.object(eagle_utils, "_is_cpu", False),
        patch.object(eagle_utils, "SUPPORTS_EXACT_NPU_TREE_ACCEPTANCE", True),
        patch.object(
            eagle_utils,
            "get_spec",
            return_value=SimpleNamespace(
                speculative_use_rejection_sampling=False,
                speculative_use_block_verification=False,
                speculative_accept_threshold_single=1.0,
                speculative_accept_threshold_acc=1.0,
            ),
        ),
        patch.object(eagle_utils, "tree_speculative_sampling_target_only", sample),
        pytest.raises(_Stop),
    ):
        eagle_utils.eagle_sample(
            verify_input,
            batch,
            logits_output,
            logits_output.next_token_logits,
            info,
            watermark=False,
        )
    want = _sampler_min_p(probs, torch.repeat_interleave(info.min_ps, width))
    assert torch.equal(seen[0] > 0, want > 0)
    torch.testing.assert_close(seen[0], want)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
