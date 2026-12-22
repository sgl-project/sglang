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


@pytest.mark.parametrize("k", [0, 3, 5])
def test_padded_replay_matches_eager_and_owns_results(k):
    ep, out = capture(k)
    step = make_step(k)
    accept = ep.read_accept(2)
    accept.accept_lens.copy_(torch.tensor([1, 4]))
    ref = LogitsProcessorOutput(next_token_logits=out.next_token_logits[:8])
    step.commit(accept, logits_output=ref)
    assert DSparkWorkerV2._publish_verify_graph_logprobs(step, out, 2)
    # A subsequent replay overwrites every borrowed output.
    selected, top = out.verify_graph_logprobs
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
    assert out.next_token_logprobs is None


@pytest.mark.parametrize(
    "k,rows,layout", [(-1, 12, None), (17, 12, None), (5, 8, None), (5, 12, object())]
)
def test_ineligible_capture(k, rows, layout):
    ep, _ = capture(0)
    ep.logprob_top_k = k
    out = LogitsProcessorOutput(
        next_token_logits=torch.zeros(rows, 16), next_token_logits_layout=layout
    )
    ep._capture_logprobs(out, 3)
    assert out.verify_graph_logprobs is None


@pytest.mark.parametrize("reason", ["disabled", "sampling", "watermark", "missing"])
def test_verify_step_fallback(reason):
    ep, out = capture(5)
    step = make_step(5)
    if reason == "disabled":
        step.batch.return_logprob = False
    elif reason == "sampling":
        step.batch.sampling_info.facts.all_greedy = False
        step.batch.sampling_info.temperatures = torch.ones(2, 1)
    elif reason == "watermark":
        committed = []
        step = VerifyStep(
            batch=step.batch,
            rows=None,
            watermark=SimpleNamespace(commit=committed.append),
        )
    else:
        out.verify_graph_logprobs = None
    assert not DSparkWorkerV2._publish_verify_graph_logprobs(step, out, 2)
    out.next_token_logits = out.next_token_logits[:8]
    accept = ep.read_accept(2)
    step.commit(accept, logits_output=out)
    if reason == "watermark":
        assert committed == [accept]
    if reason == "disabled":
        assert out.next_token_logprobs is None
    else:
        torch.testing.assert_close(
            out.next_token_logprobs, capture(5)[1].verify_graph_logprobs[0][:2]
        )


@pytest.mark.parametrize("k", [-1, 0, 5])
def test_static_capture_uses_final_bonus_without_kv_commit(k):
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync

    ep = DsparkVerifyEpilogue(
        max_bs=1,
        verify_num_draft_tokens=4,
        device="cpu",
        tp_sync=SpecTpSync(SimpleNamespace(world_size=1)),
        logprob_top_k=k,
    )
    runner = SimpleNamespace(
        model_runner=SimpleNamespace(is_draft_worker=False), ragged_verify_mode=False
    )
    batch = SimpleNamespace(
        batch_size=1,
        input_ids=torch.tensor([0, 1, 2, 3]),
        seq_lens=torch.tensor([8]),
        req_pool_indices=torch.tensor([0]),
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
    )
    logits = torch.zeros(4, 8)
    logits[0, 1] = 5
    logits[1, 6] = 7
    out = LogitsProcessorOutput(
        next_token_logits=logits, hidden_states=torch.zeros(4, 2)
    )
    ep.capture_hook(runner, out, batch, 4)
    assert ep.out_tokens_buf[0, :2].tolist() == [1, 6]
    if k < 0:
        assert out.verify_graph_logprobs is None
    else:
        selected, top = out.verify_graph_logprobs
        torch.testing.assert_close(
            selected[0, :2], logits.log_softmax(-1)[[0, 1], [1, 6]]
        )
        assert (top is None) == (k == 0)
