"""Static DSpark accept with eager proposals and per-rank DP padding."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_worker_v2 as mod
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_npu_ci(est_time=15, suite="extra-b-test-1-npu-a3")


def _worker(
    monkeypatch,
    *,
    model="kimi_k3",
    dp=True,
    pp=1,
    mode="static",
    graph=True,
    npu=True,
    device="cpu",
):
    parallel = NS(attn_dp_enabled=dp, pp_size=pp, attn_tp_rank=0, attn_dp_rank=0)
    config = NS(decode=NS(bs=[1, 2, 4]))
    monkeypatch.setattr(mod, "_is_npu", npu)
    monkeypatch.setattr(mod, "is_cuda", lambda: not npu)
    monkeypatch.setattr(mod, "get_parallel", lambda: parallel)
    monkeypatch.setattr(mod, "get_exec", lambda: NS(graph=NS(cuda_graph_config=config)))
    monkeypatch.setattr(
        mod,
        "get_spec",
        lambda: NS(
            speculative_use_block_verification=False,
            speculative_dflash_draft_kv_ring=False,
        ),
    )
    monkeypatch.setattr(mod, "bind_dspark_runtime", lambda *args: None)
    monkeypatch.setenv("SGLANG_OPT_DSV41_BLOCKWISE_REJECTION", "0")
    monkeypatch.setenv("SGLANG_DSPARK_FOLDED_PROPOSAL", "0")
    monkeypatch.setenv("SGLANG_OPT_DSV41_DSPARK_POST_FOLD", "1" if dp else "0")
    worker = mod.DSparkWorkerV2.__new__(mod.DSparkWorkerV2)
    worker.model_runner = NS(
        model_config=NS(hf_text_config=NS(model_type=model)),
        model=object(),
        capture_tail_hooks=[],
        decode_graph_runner_cls=None,
        device=device,
    )
    worker._target_worker = NS(model_runner=worker.model_runner)
    worker.device = device
    worker.draft_model = NS()
    worker._draft_is_moe = model != "kimi_k3"
    # A V4 pool would normally opt the verify graph into writing draft KV.
    pool = (
        NS(set_swa_key_buffer_radix_fused_norm_rope=object())
        if worker._draft_is_moe
        else NS()
    )
    worker.draft_model_runner = NS(token_to_kv_pool=pool)
    worker._verify_planner = NS(mode_value=mode, is_compact_mode=mode == "compact")
    worker._decode_graph_allowed = graph
    worker._tp_sync = SpecTpSync(NS(world_size=1))
    worker._simulated_num_correct_drafts = None
    worker._split_accept_group = None
    worker._simulate_acc_len = 0
    worker._kv_injector = None
    worker.gamma = 3
    worker.verify_num_draft_tokens = 4
    worker._block_pos_offsets = torch.arange(4, device=device)
    worker._init_verify()
    worker._bind_runtime()
    return worker


def _eligible(worker, *, folded=False, facts=None, sim_bonus=None):
    if facts is None:
        facts = SamplingFacts(all_greedy=True, any_greedy=True)
    return worker._greedy_graph_eligible(
        proposal_folded=folded,
        sampling_info=NS(facts=facts),
        edits_logits=facts.edits_logits,
        simulate_bonus_sampling_info=sim_bonus,
    )


@pytest.mark.parametrize("model", ["deepseek_v41", "deepseek_v4", "kimi_k3"])
@pytest.mark.parametrize("dp", [False, True])
def test_static_greedy_accept_does_not_require_draft_graph(monkeypatch, model, dp):
    monkeypatch.setenv("SGLANG_LOG_DECODE_GRAPH_KEY", "1")
    worker = _worker(monkeypatch, model=model, dp=dp)
    assert worker._log_dp_accept == dp
    epi = worker._verify_executor.verify_epilogue
    assert worker.model_runner.capture_tail_hooks == [epi.capture_hook]
    assert _eligible(worker) and _eligible(worker, folded=True)
    assert epi.folds_static_commit == (not dp and worker._draft_is_moe)
    if dp:
        assert epi.commit_ctx is None
        assert not epi._post_fold
        assert epi.future_relay is None
        assert not worker._static_epilogue_needs_draft_fold


def test_preserves_other_modes_and_fallbacks(monkeypatch):
    for options in (
        dict(pp=2),
        dict(graph=False),
        dict(mode="cap-accept"),
        dict(npu=False, model="deepseek_v41"),
    ):
        worker = _worker(monkeypatch, **options)
        assert not worker.model_runner.capture_tail_hooks
        assert not _eligible(worker)
    for options in (
        dict(mode="compact"),
        dict(npu=False, dp=False, model="deepseek_v41"),
    ):
        worker = _worker(monkeypatch, **options)
        assert not _eligible(worker)
        assert _eligible(worker, folded=True)

    worker = _worker(monkeypatch)
    assert not _eligible(worker, sim_bonus=object())
    for facts in (
        SamplingFacts(),
        SamplingFacts(any_greedy=True),
        SamplingFacts(all_greedy=True, grammar=True),
        SamplingFacts(all_greedy=True, logit_bias=True),
        SamplingFacts(all_greedy=True, sanitize=True),
    ):
        assert not _eligible(worker, facts=facts)
        assert not _eligible(worker, folded=True, facts=facts)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_padded_bucket_matches_live_eager_rows_after_idle(monkeypatch, device):
    if device == "npu" and not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires an Ascend NPU")
    worker = _worker(monkeypatch, model="deepseek_v4", device=device)
    executor = worker._verify_executor
    epi = executor.verify_epilogue
    assert _eligible(worker) and epi.commit_ctx is None
    # The proposal never populated the draft graph's buffer.
    epi.draft_tokens_buf.fill_(-1)
    ids = torch.tensor([[1, 2, 3, 4]] * 4, device=device)
    logits = torch.zeros(16, 4096, device=device)
    preds = torch.tensor(
        [[5, 6, 7, 8], [2, 6, 7, 8], [2, 3, 4, 8], [9, 9, 9, 9]], device=device
    )
    logits.scatter_(1, preds.reshape(-1, 1), 1.0)
    fb = NS(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=4,
        input_ids=ids.flatten(),
        seq_lens=torch.arange(10, 14, device=device),
        req_pool_indices=torch.arange(4, device=device),
        out_cache_loc=None,
        positions=None,
    )
    runner = NS(model_runner=NS(is_draft_worker=False), ragged_verify_mode=False)
    out = LogitsProcessorOutput(
        next_token_logits=logits, hidden_states=torch.zeros(16, 1, device=device)
    )

    def run():
        worker.model_runner.capture_tail_hooks[0](runner, out, fb, 16)

    replay = run
    if device == "npu":
        for _ in range(2):
            run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=True):
            run()
        replay = graph.replay

    for bs in (3, 0, 1, 3):
        if not bs:
            epi.begin_step(None, armed=False)
            replay()
            continue
        # Vary the inputs in place, including rows left over from a larger batch.
        ids[0, 1] = 5 if bs == 1 else 2
        fb.seq_lens.add_(1)
        # An accept-only graph does not arm commit gates on the active rank.
        replay()
        args = dict(
            bs=bs,
            verify_ids_2d=ids[:bs],
            target_logits=logits[: bs * 4],
            draft_block=NS(greedy_mask=None),
            sampling_info=NS(facts=SamplingFacts(all_greedy=True, any_greedy=True)),
            draft_input=None,
            layout=None,
            prefix_lens=fb.seq_lens[:bs],
            draft_tokens=ids[:bs, 1:],
        )
        actual = executor.accept_and_finalize(folded_accept=True, **args)
        expected = executor.accept_and_finalize(folded_accept=False, **args)
        assert actual.tokens.data_ptr() == epi.out_tokens_buf.data_ptr()
        for name in (
            "num_correct_drafts",
            "bonus_tokens",
            "accept_lens",
            "new_seq_lens",
            "tokens",
            "cap_trim_lens",
        ):
            assert torch.equal(getattr(actual, name), getattr(expected, name)), name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
