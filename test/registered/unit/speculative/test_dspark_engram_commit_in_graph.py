"""SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH: the static verify epilogue records the
engram history commit, gated per row, and reports it only when it was captured.
SGLANG_OPT_DSV41_DSPARK_POST_FOLD: it also scatters the accept into the relay."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    reason="needs CUDA or XPU",
)
def test_gated_kernel_skips_dead_rows_and_closed_gate():
    from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history

    dev = get_device()
    history = torch.arange(4 * 3, dtype=torch.int32, device=dev).view(4, 3)
    tokens = torch.arange(100, 112, dtype=torch.int64, device=dev).view(2, 6)
    slots = torch.tensor([1, 3], device=dev)
    commit = torch.tensor([2, 4], dtype=torch.int32, device=dev)
    ungated = history.clone()
    engram_commit_history(ungated, tokens, slots, commit)

    gated = history.clone()
    live = torch.tensor([6, 0], device=dev)  # row 1 is a padded capture row
    gate = torch.ones(1, dtype=torch.int32, device=dev)
    engram_commit_history(gated, tokens, slots, commit, live_rows=live, gate=gate)
    assert torch.equal(gated[1], ungated[1])
    assert torch.equal(gated[3], history[3])

    closed = history.clone()
    engram_commit_history(
        closed, tokens, slots, commit, live_rows=torch.full_like(live, 6), gate=gate * 0
    )
    assert torch.equal(closed, history)


def _commit_reference(history, tokens, slots, commit, live_rows, gate):
    """Anchor + accepted drafts into each live row's history (gate open)."""
    if int(gate[0]) == 0:
        return
    n = history.shape[1]
    for r in range(slots.numel()):
        if int(live_rows[r]) == 0:
            continue
        s = int(slots[r])
        window = torch.cat([history[s], tokens[r].to(history.dtype)])
        c = int(commit[r])
        history[s] = window[c : c + n]


def test_static_epilogue_commits_engram_history_and_relays_accept(monkeypatch):
    monkeypatch.setattr(dspark_verify, "engram_commit_history", _commit_reference)
    monkeypatch.setattr(dspark_verify, "offer_future_relay_buffers", lambda r: None)
    bs, stride, vocab = 5, 6, 64
    g = torch.Generator().manual_seed(7)
    target = torch.randint(0, vocab, (bs, stride), generator=g)
    logits = torch.randn(bs * stride, vocab, generator=g)
    logits[torch.arange(bs * stride), target.reshape(-1)] += 100.0
    candidates = torch.empty(bs, stride, dtype=torch.int64)
    candidates[:, 0] = torch.randint(0, vocab, (bs,), generator=g)
    candidates[:, 1:] = target[:, :-1]
    for b, stop in enumerate([0, 2, 5, 3, 1]):  # first mismatch column per row
        if stop < stride - 1:
            candidates[b, 1 + stop] = (target[b, stop] + 1) % vocab
    fb = SimpleNamespace(
        batch_size=bs,
        input_ids=candidates.reshape(-1),
        seq_lens=torch.randint(10, 100, (bs,), generator=g),
        req_pool_indices=torch.tensor([4, 0, 6, 2, 1]),
        out_cache_loc=torch.zeros(bs * stride, dtype=torch.int64),
        positions=torch.zeros(bs * stride, dtype=torch.int64),
    )
    out = SimpleNamespace(next_token_logits=logits, hidden_states=None)
    base = torch.randint(0, vocab, (8, 3), generator=g, dtype=torch.int64)
    verify_lens = torch.full((bs,), stride, dtype=torch.int64)
    verify_lens[-1] = 0  # a padded capture row
    for armed in (False, True):
        history = base.clone()
        with envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH.override(True):
            epi = dspark_verify.DsparkVerifyEpilogue(
                max_bs=bs,
                verify_num_draft_tokens=stride,
                device="cpu",
                tp_sync=SimpleNamespace(sync=lambda site, t: None),
                post_fold=True,
                # No fused-norm pool: the epilogue returns right after the relay.
                commit_ctx=dspark_verify.CommitInjectCtx(
                    draft_model=None,
                    block_pos_offsets=torch.arange(stride),
                    resolve_pool=lambda: object(),
                    resolve_req_to_token=lambda: torch.zeros(8, 1),
                    resolve_engram_hasher=lambda: SimpleNamespace(history=history),
                ),
            )
        epi.begin_step(verify_lens, armed=armed)
        epi._static_epilogue(out, fb)
        accept = epi.read_accept(bs)
        expected = base.clone()
        _commit_reference(
            expected,
            candidates,
            fb.req_pool_indices,
            accept.accept_lens,
            verify_lens,
            torch.tensor([int(armed)]),
        )
        assert torch.equal(history, expected)
        assert torch.equal(history, base) == (not armed)
        assert not epi.folds_engram_commit  # set only while capturing
        assert torch.equal(
            epi.read_block_accept_lens(bs), accept.accept_lens + accept.cap_trim_lens
        )
        rows = fb.req_pool_indices
        assert torch.equal(epi.future_relay.new_seq_lens[rows], accept.new_seq_lens)
        assert torch.equal(epi.future_relay.output_tokens[rows], accept.bonus_tokens)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
