"""SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH: the captured sampling accept must equal the
eager one at the same generator state, and greedy / ineligible steps never route to it."""

import contextlib
import sys
from types import SimpleNamespace

import msgspec
import pytest
import torch

from sglang.srt.speculative.dspark_components import dspark_sampling_accept_graph as sag
from sglang.srt.speculative.dspark_components import (
    dspark_verify,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

STRIDE = 6
GAMMA = STRIDE - 1


def _tp_sync():
    sync = SpecTpSync.__new__(SpecTpSync)
    sync._sites = frozenset()
    return sync


# ---------------------------------------------------------------- GPU parity


def _gpu_case(*, bs, graph_bs, vocab, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    target = torch.randn(graph_bs * STRIDE, vocab, device=dev, generator=gen) * 3
    step_logits = torch.randn(8, GAMMA, vocab, device=dev, generator=gen) * 3
    candidates = torch.randint(0, vocab, (graph_bs, STRIDE), device=dev, generator=gen)
    temps = torch.rand(8, device=dev, generator=gen) * 1.5 + 0.25
    io = dspark_verify.StaticVerifyIO(
        candidates=candidates,
        logits=target,
        hidden=torch.zeros(graph_bs * STRIDE, 8, device=dev),
        seq_lens=torch.randint(
            100, 200, (graph_bs,), device=dev, dtype=torch.int64, generator=gen
        ),
        req_pool_indices=torch.arange(graph_bs, device=dev),
        out_cache_loc=torch.zeros(graph_bs * STRIDE, dtype=torch.int64, device=dev),
        positions=torch.zeros(graph_bs * STRIDE, dtype=torch.int64, device=dev),
    )
    # the block's step logits come from step_logits_rows (the Markov chain launch's
    # buffer where it drafted the block); the sampler's own buffer holds stale rows
    stale = torch.zeros_like(step_logits)
    sampler = SimpleNamespace(
        greedy_draft=False,
        step_logits=stale,
        step_logits_rows=lambda n: step_logits[:n],
        params=SimpleNamespace(
            temperatures=temps, greedy_mask=torch.zeros(8, dtype=torch.bool, device=dev)
        ),
    )
    epi = dspark_verify.DsparkVerifyEpilogue(
        max_bs=8, verify_num_draft_tokens=STRIDE, device=dev, tp_sync=_tp_sync()
    )
    epi.static_io[graph_bs] = io
    epi.begin_static_step(bs, armed=False)
    return io, sampler, epi


def _eager_reference(io, sampler, bs, rejection_noise=None):
    """The worker's eager sampling accept on the live rows only."""
    cand = io.candidates[:bs]
    params = sampler.params
    block = DraftBlockResult(
        draft_tokens=cand[:, 1:],
        corrected_logits=sampler.step_logits_rows(bs),
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=False,
    )
    info = sag.GraphSamplingInfo(temperatures=params.temperatures[:bs].view(bs, 1))
    correct_len, bonus, trim = dspark_verify.accept_draft_tokens(
        candidates=cand,
        target_logits=io.logits[: bs * STRIDE],
        draft_block=block,
        sampling_info=info,
        draft_input=None,
        gamma=GAMMA,
        verify_num_draft_tokens=STRIDE,
        rejection_noise=rejection_noise,
    )
    return dspark_verify.build_block_accept(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=trim,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=cand[:, 1:].contiguous(),
        gamma=GAMMA,
        verify_num_draft_tokens=STRIDE,
        tp_sync=_tp_sync(),
        sync_site=dspark_verify.SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
    )


@contextlib.contextmanager
def _single_rank_capture():
    yield SimpleNamespace(stream=torch.cuda.Stream())


def _graph(epi, sampler, monkeypatch, rejection_noise=None):
    monkeypatch.setattr(sag, "graph_capture", _single_rank_capture)
    return sag.DsparkSamplingAcceptGraph(
        epilogue=epi,
        resolve_draft_sampler=lambda: sampler,
        tp_sync=_tp_sync(),
        block_verification=False,
        device="cuda",
        rejection_noise=rejection_noise,
    )


_FIELDS = (
    "num_correct_drafts",
    "bonus_tokens",
    "accept_lens",
    "new_seq_lens",
    "tokens",
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [1, 3, 8])
def test_replay_equals_eager_at_same_seed(monkeypatch, bs):
    # Same batch size as the graph, so the generator draws have the same shapes.
    io, sampler, epi = _gpu_case(bs=bs, graph_bs=bs, vocab=2048, seed=bs)
    graph = _graph(epi, sampler, monkeypatch)
    for step in range(4):  # eager warm-up, capture + replay, then replays
        torch.cuda.manual_seed(1234 + step)
        ref = _eager_reference(io, sampler, bs)
        torch.cuda.manual_seed(1234 + step)
        out = graph.run(bs=bs, target_logits=io.logits)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_replay_survives_the_chain_buffers_growing(monkeypatch):
    """A region captured at batch 1 keeps writing the chain verify buffers it captured.
    A later eager accept at batch 8 grows the cache; the replay must still equal the
    eager accept and must not write into the memory that growth gave back."""
    from sglang.srt.speculative import dflash_utils

    monkeypatch.setattr(dflash_utils, "_DFLASH_CHAIN_VERIFY_BUFFERS", {})
    monkeypatch.setattr(dflash_utils, "_DFLASH_CHAIN_VERIFY_RETIRED", [])
    io, sampler, epi = _gpu_case(bs=1, graph_bs=1, vocab=2048, seed=21)
    graph = _graph(epi, sampler, monkeypatch)
    for step in range(2):  # eager warm-up, then capture + replay at capacity 1
        torch.cuda.manual_seed(4321 + step)
        graph.run(bs=1, target_logits=io.logits)
    dflash_utils._get_or_create_chain_verify_buffers(
        bs=8, draft_token_num=STRIDE, device=io.logits.device
    )
    # Small blocks that would take over whatever the growth gave back.
    sentinels = [
        torch.full((64,), -7, dtype=torch.int64, device="cuda") for _ in range(256)
    ]
    for step in range(2, 4):
        torch.cuda.manual_seed(4321 + step)
        ref = _eager_reference(io, sampler, 1)
        torch.cuda.manual_seed(4321 + step)
        out = graph.run(bs=1, target_logits=io.logits)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3
    assert all(bool((s == -7).all()) for s in sentinels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [3])
def test_blockwise_replay_equals_eager_at_same_counter(monkeypatch, bs):
    """SGLANG_OPT_DSV41_BLOCKWISE_REJECTION in the region: its draws depend only on (seed,
    device step counter, row, token), so a region replay equals the eager block-wise accept
    at the same counter; two noise objects from one seed advance once per step each."""
    from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
        make_rejection_noise,
    )

    io, sampler, epi = _gpu_case(bs=bs, graph_bs=bs, vocab=2048, seed=100 + bs)
    graph = _graph(epi, sampler, monkeypatch, make_rejection_noise(1234, "cuda"))
    ref_noise = make_rejection_noise(1234, "cuda")
    for step in range(4):  # eager warm-up, capture + replay, then replays
        ref = _eager_reference(io, sampler, bs, rejection_noise=ref_noise)
        out = graph.run(bs=bs, target_logits=io.logits)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
