"""Which batches replay the DFLASH selector accept graphs: the sampling the
graphs are captured for at load, and every batch they cannot serve falling
back to the eager accept."""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import dflash_selector_accept_graph as graph_mod
from sglang.srt.speculative.dflash_selector_accept_graph import (
    SelectorAcceptGraphs,
    resolve_capture_top_k,
)
from sglang.srt.speculative.dflash_utils import (
    _DFLASH_CHAIN_VERIFY_BUFFERS,
    _get_or_create_chain_verify_buffers,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _cpu_default_device():
    # Earlier tests in the same process may leave CUDA as the default device.
    with torch.device("cpu"):
        yield


BLOCK, VOCAB, SELECTOR_TOP_K, MAX_BS = 4, 16, 3, 2


@pytest.mark.parametrize(
    "params, expected",
    [
        (None, (None, None)),
        ({"temperature": 1.0, "top_p": 1.0, "top_k": 64}, (64, None)),
        # Preferences may carry keys SamplingParams does not take.
        ({"top_k": 64, "use_remaining_context": True}, (64, None)),
        ({"top_k": -1}, (None, None)),
        # Rows with a finite top_k are top-k rows even past the vocabulary.
        ({"top_k": 1 << 20}, (1 << 20, None)),
        ({"top_k": 1}, (None, "the preferred sampling is greedy")),
        # Requests treat a near-zero temperature as greedy.
        ({"temperature": 1e-7}, (None, "the preferred sampling is greedy")),
        ({"top_p": 0.95}, (None, "the preferred sampling truncates with top-p")),
        ({"min_p": 0.1}, (None, "the preferred sampling truncates with min-p")),
        ({"sampling_seed": 7}, (None, "the preferred sampling is seeded")),
    ],
)
def test_capture_follows_the_preferred_sampling(params, expected):
    assert resolve_capture_top_k(preferred_sampling_params=params) == expected


def _graphs(top_k, *, captured=(1, 2)):
    device = torch.device("cpu")
    graphs = SelectorAcceptGraphs(
        top_k=top_k,
        max_bs=MAX_BS,
        block_size=BLOCK,
        vocab_size=VOCAB,
        selector_top_k=SELECTOR_TOP_K,
        device=device,
        draft_probs=torch.zeros((MAX_BS, BLOCK - 1, VOCAB)),
        logits=torch.zeros((MAX_BS * BLOCK, VOCAB)),
        batched_small_copy=False,
        log_eager_reasons=True,
    )
    _get_or_create_chain_verify_buffers(bs=MAX_BS, draft_token_num=BLOCK, device=device)
    # Stand-ins for what capture() records, which needs CUDA.
    graphs._chain_buffers = _DFLASH_CHAIN_VERIFY_BUFFERS[(None, BLOCK)]
    graphs._graphs = {bs: None for bs in captured}
    return graphs


def _batch(bs=2, top_k=64, *, uniform=True, **facts):
    top_ks = [top_k] * bs if uniform else [top_k] + [1] * (bs - 1)
    sampling_info = SamplingBatchInfo(
        vocab_size=VOCAB,
        device="cpu",
        temperatures=torch.ones((bs, 1)),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        facts=SamplingFacts(need_top_k=top_k != TOP_K_ALL, **facts),
    )
    q_shape = (bs, BLOCK - 1, SELECTOR_TOP_K)
    return dict(
        candidates=torch.zeros((bs, BLOCK), dtype=torch.int64),
        next_token_logits=torch.zeros((bs * BLOCK, VOCAB)),
        candidate_ids=torch.zeros(q_shape, dtype=torch.int64),
        q_rows=torch.zeros(q_shape),
        sampling_info=sampling_info,
        draft_input=SimpleNamespace(
            max_top_k=max(top_ks), uniform_top_k_value=top_k if uniform else None
        ),
        cutoff_verify_lens=None,
    )


def _with(batch, **changes):
    return {**batch, **changes}


def test_only_the_captured_sampling_replays():
    graphs = _graphs(top_k=64)
    batch = _batch()
    assert graphs._eager_reason(**batch) is None
    seeded = _batch()
    seeded["sampling_info"].sampling_seeds = torch.zeros(2, dtype=torch.int64)
    eager = {
        "ragged verify": _with(batch, cutoff_verify_lens=torch.ones(2)),
        "batch size above the captured maximum": _batch(bs=3),
        "top-p or min-p sampling": _batch(need_top_p=True),
        "seeded sampling": seeded,
        "top-k use differs from the captured sampling": _batch(top_k=TOP_K_ALL),
        "top_k differs from the captured sampling": _batch(top_k=32),
        "input shapes or dtypes differ from the captured ones": _with(
            batch, q_rows=batch["q_rows"].bfloat16()
        ),
    }
    for reason, case in eager.items():
        assert graphs._eager_reason(**case) == reason
    # A batch mixing greedy rows masks top_k per row: a different graph.
    assert graphs._eager_reason(**_batch(uniform=False)) == (
        "top_k differs from the captured sampling"
    )
    # Graphs without top_k serve any batch that does not truncate.
    assert _graphs(top_k=None)._eager_reason(**_batch(top_k=TOP_K_ALL)) is None


def test_regrown_chain_buffers_retire_the_graphs():
    graphs = _graphs(top_k=64)
    _get_or_create_chain_verify_buffers(
        bs=MAX_BS + 1, draft_token_num=BLOCK, device=torch.device("cpu")
    )
    try:
        assert graphs._eager_reason(**_batch()) == (
            "the chain-verify buffers were regrown"
        )
    finally:
        _DFLASH_CHAIN_VERIFY_BUFFERS.pop((None, BLOCK))


def test_a_batch_without_a_graph_takes_the_eager_accept(monkeypatch, caplog):
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    calls = []

    def fake_accept_sampling(*, draft_probs, **kwargs):
        calls.append(draft_probs.clone())
        bs = draft_probs.shape[0]
        return torch.ones(bs), torch.full((bs,), 5), torch.zeros(bs)

    monkeypatch.setattr(graph_mod, "accept_sampling", fake_accept_sampling)
    worker = SimpleNamespace(
        _selector_accept_graphs=_graphs(top_k=64, captured=(1,)),
        _draft_probs_buf=None,
        _block_verification=False,
    )
    batch = _batch()
    batch["candidate_ids"][..., 0] = 7
    batch["q_rows"][..., 0] = 1.0
    with caplog.at_level(logging.INFO, logger=graph_mod.__name__):
        for _ in range(2):
            num_correct_drafts, bonus, _ = (
                worker_mod.DFlashWorkerV2._selector_sampling_accept(worker, **batch)
            )
    assert num_correct_drafts.dtype == torch.int32 and bonus.tolist() == [5, 5]
    # The eager accept saw the dense q and left the buffer clear.
    assert all(dense[..., 7].eq(1.0).all() for dense in calls) and len(calls) == 2
    assert not worker._draft_probs_buf.any()
    logged = [r.getMessage() for r in caplog.records]
    assert logged == [
        "DFLASH selector accept runs eagerly: batch size without a captured graph"
    ]


@pytest.mark.parametrize("cap_bs, expected_max_bs", [(3, 3), (64, 8)])
def test_capture_is_bounded_whatever_the_prewarm_batch(
    monkeypatch, cap_bs, expected_max_bs
):
    """The static inputs scale with the captured batch and come out of the KV
    budget, so a wide pre-warm batch must not widen the graphs past the cap."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    built = {}

    class FakeGraphs:
        def __init__(self, **kwargs):
            built.update(kwargs)

        def capture(self):
            pass

    monkeypatch.setattr(worker_mod, "SelectorAcceptGraphs", FakeGraphs)
    monkeypatch.setattr(
        worker_mod,
        "get_serving",
        lambda: SimpleNamespace(preferred_sampling_params={"top_k": 4}),
    )
    worker = SimpleNamespace(
        _use_aux_graph=True,
        selector=SimpleNamespace(top_k=SELECTOR_TOP_K),
        _selector_sampling_enabled=True,
        _block_verification=False,
        block_size=BLOCK,
        _draft_probs_buf=None,
        _batched_small_copy=False,
        _target_tp_rank=1,
        _selector_accept_graphs=None,
    )
    worker_mod.DFlashWorkerV2._capture_selector_accept_graphs(
        worker, cap_bs=cap_bs, vocab_size=VOCAB, device=torch.device("cpu")
    )
    assert graph_mod.SELECTOR_ACCEPT_GRAPH_MAX_BS == 8
    assert built["max_bs"] == expected_max_bs
    assert built["logits"].shape == (expected_max_bs * BLOCK, VOCAB)
    assert built["draft_probs"].shape[0] == expected_max_bs


@pytest.mark.parametrize(
    "change",
    [
        {"_use_aux_graph": False},
        {"selector": None},
        {"_selector_sampling_enabled": False},
        {"_block_verification": True},
    ],
)
def test_no_capture_where_the_aux_graphs_or_the_selector_accept_do_not_apply(
    monkeypatch, change
):
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    def fail(**kwargs):
        raise AssertionError("captured")

    monkeypatch.setattr(worker_mod, "SelectorAcceptGraphs", fail)
    monkeypatch.setattr(
        worker_mod, "get_serving", lambda: SimpleNamespace(preferred_sampling_params={})
    )
    worker = SimpleNamespace(
        _use_aux_graph=True,
        selector=SimpleNamespace(top_k=SELECTOR_TOP_K),
        _selector_sampling_enabled=True,
        _block_verification=False,
        block_size=BLOCK,
        _draft_probs_buf=None,
        _batched_small_copy=False,
        _target_tp_rank=0,
        _selector_accept_graphs=None,
    )
    for name, value in change.items():
        setattr(worker, name, value)
    worker_mod.DFlashWorkerV2._capture_selector_accept_graphs(
        worker, cap_bs=4, vocab_size=VOCAB, device=torch.device("cpu")
    )
    assert worker._selector_accept_graphs is None and worker._draft_probs_buf is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
