from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.speculative.dspark_components.dspark_verify import DsparkVerifyEpilogue
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def make_step(k):
    info = SimpleNamespace(
        facts=SimpleNamespace(all_greedy=True, custom_logit_processor=False),
        penalties=None,
    )
    batch = SimpleNamespace(
        seq_lens=[4, 8],
        sampling_info=info,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        return_logprob=True,
        top_logprobs_nums=[k, k],
        token_ids_logprobs=None,
    )
    return VerifyStep(batch=batch, rows=None, watermark=None)


def capture(k, device="cpu"):
    ep = DsparkVerifyEpilogue(
        max_bs=3,
        verify_num_draft_tokens=4,
        device=device,
        tp_sync=None,
        logprob_top_k=k,
    )
    ep.out_tokens_buf[:2].copy_(
        torch.tensor([[2, 0, 0, 0], [1, 3, 4, 5]], device=device)
    )
    logits = torch.arange(12 * 16, dtype=torch.float32, device=device).view(12, 16)
    logits[0, 2] = -torch.inf
    out = LogitsProcessorOutput(next_token_logits=logits)
    ep._capture_logprobs(out, 3)
    return ep, out


@pytest.mark.parametrize("k", [0, 5])
def test_padded_replay_matches_eager_and_owns_results(k):
    ep, out = capture(k)
    step = make_step(k)
    accept = ep.read_accept(2)
    accept.accept_lens.copy_(torch.tensor([1, 4]))
    ref = LogitsProcessorOutput(next_token_logits=out.next_token_logits[:8])
    step.commit(accept, logits_output=ref)
    selected, top = out.verify_graph_logprobs
    assert DSparkWorkerV2._publish_verify_graph_logprobs(step, out, 2)
    assert out.verify_graph_logprobs is None
    # A subsequent replay overwrites every borrowed output.
    selected.zero_()
    if top is not None:
        top[0].zero_()
        top[1].zero_()
    out.next_token_logits = None
    assert step.commit(accept, logits_output=out, logprobs_folded=True) is accept
    torch.testing.assert_close(out.next_token_logprobs, ref.next_token_logprobs)
    for field in ("next_token_top_logprobs_val", "next_token_top_logprobs_idx"):
        torch.testing.assert_close(getattr(out, field), getattr(ref, field))


@pytest.mark.parametrize(
    "ks,ids", [([0, 5], None), ([3, 3], None), ([5, 5], [None, [2]])]
)
def test_fallback(ks, ids):
    _, out = capture(5)
    step = make_step(5)
    step.batch.top_logprobs_nums = ks
    step.batch.token_ids_logprobs = ids
    assert not DSparkWorkerV2._publish_verify_graph_logprobs(step, out, 2)
    assert out.verify_graph_logprobs is None
    assert out.next_token_logprobs is None
