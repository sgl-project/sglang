"""DFLASH sparse top-k verify (SGLANG_OPT_DFLASH_SPARSE_VERIFY) against the dense
selector verify: DFlashSparseVerify's support and accept vs accept_sampling."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import triton

from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_sampling
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative import dflash_utils
from sglang.srt.speculative.dflash_sparse_verify import DFlashSparseVerify
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# A vocab divisible by 8 TP ranks, Gemma-style softcap 20, 8 verify tokens, selector
# top_k 16, generation-config top_k 64.
VOCAB = 202048
BLOCK = 8
SELECTOR_TOP_K = 16
SOFTCAP = 20.0
GRAPH_BUCKET_BS = 4
# The lm_head rounds its vocabulary up to a multiple of this.
HEAD_PADDING = 128


class _SimulatedTpGroup:
    """The tp_group surface the support reads, for ``world`` ranks simulated on one
    GPU; the all-gather is rank-major, as NCCL's all_gather_into_tensor."""

    def __init__(self, world, rank, packed):
        self.world_size = world
        self.rank_in_group = rank
        self._packed = packed

    def all_gather_into_tensor(self, output, input):
        self._packed[self.rank_in_group] = input.clone()
        if len(self._packed) == self.world_size:
            output.copy_(torch.cat([self._packed[r] for r in range(self.world_size)]))
        else:
            output.zero_()


def _sparse_verify(world):
    return DFlashSparseVerify(softcap=SOFTCAP, vocab_size=VOCAB, tp_size=world)


def _make_case(
    *, bs, top_ks, temperature, seed, scale=3.0, noise=0.3, peak=0.0, top_ps=None
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = bs * BLOCK
    raw = torch.randn(rows, VOCAB, device="cuda", generator=gen) * scale
    if peak:
        spikes = torch.randint(0, VOCAB, (rows,), device="cuda", generator=gen)
        raw[torch.arange(rows, device="cuda"), spikes] += peak
    # Graph replay hands verify the first bs * block rows of a larger bucket's
    # buffer; bf16-rounded values put ties at the top-k boundary.
    bucket = torch.zeros(GRAPH_BUCKET_BS * BLOCK, VOCAB, device="cuda")
    bucket[:rows] = raw.bfloat16().float()
    raw = bucket[:rows]
    capped = (torch.tanh(raw / SOFTCAP) * SOFTCAP).view(bs, BLOCK, VOCAB)
    q_ids = torch.empty(bs, BLOCK - 1, SELECTOR_TOP_K, dtype=torch.int64, device="cuda")
    q_rows = torch.empty(bs, BLOCK - 1, SELECTOR_TOP_K, device="cuda")
    candidates = torch.empty(bs, BLOCK, dtype=torch.int64, device="cuda")
    candidates[:, 0] = torch.randint(0, VOCAB, (bs,), device="cuda", generator=gen)
    for slot in range(BLOCK - 1):
        noisy = (
            capped[:, slot]
            + torch.randn(bs, VOCAB, device="cuda", generator=gen) * noise
        )
        vals, ids = torch.topk(noisy, SELECTOR_TOP_K, dim=-1)
        q = torch.softmax(vals * 1.3, dim=-1)
        q_ids[:, slot] = ids
        q_rows[:, slot] = q
        pick = torch.multinomial(q, 1, generator=gen).squeeze(1)
        candidates[:, slot + 1] = ids.gather(1, pick[:, None]).squeeze(1)
    sampling_info = SamplingBatchInfo(
        temperatures=torch.full((bs, 1), temperature, device="cuda"),
        top_ps=torch.tensor(top_ps or [1.0] * bs, device="cuda"),
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device="cuda"),
        min_ps=torch.zeros(bs, device="cuda"),
        facts=SamplingFacts.from_top_ks(
            min(top_ks), max(top_ks), need_top_p=bool(top_ps), need_min_p=False
        ),
        vocab_size=VOCAB,
    )
    draft_input = SimpleNamespace(
        max_top_k=max(top_ks),
        uniform_top_k_value=top_ks[0] if len(set(top_ks)) == 1 else None,
    )
    return raw, candidates, q_ids, q_rows, sampling_info, draft_input


def _rank_shards(raw, world):
    """Each rank's logits shard in its own contiguous lm_head output buffer; verify
    reads the first bs * block rows of a larger graph bucket's buffer."""
    rows = raw.shape[0]
    shard = -(-VOCAB // HEAD_PADDING) * HEAD_PADDING // world
    shards = []
    for rank in range(world):
        # Padding columns would win every top-k if they were read.
        bucket = torch.full((GRAPH_BUCKET_BS * BLOCK, shard), 1e4, device=raw.device)
        tokens = raw[:, rank * shard : (rank + 1) * shard]
        bucket[:rows, : tokens.shape[1]] = tokens
        shards.append(bucket[:rows])
    return shards


def _support_on_every_rank(*, raw, world, sampling_info, draft_input):
    shards = _rank_shards(raw, world)
    sparse_verify = _sparse_verify(world)
    batch = SimpleNamespace(return_logprob=False, sampling_info=sampling_info)
    assert sparse_verify.eligible(
        verify=SamplingPipeline(sampler=None, watermark=None).bind_verify(
            batch,
            VerifyRows.block(
                torch.zeros(sampling_info.top_ks.shape[0], BLOCK, dtype=torch.long)
            ),
        ),
        max_top_k=draft_input.max_top_k,
        shard_width=shards[0].shape[1],
    )
    packed = {}
    # Pass 1 records every rank's packed shard; pass 2 gathers them all.
    for _ in range(2):
        supports = [
            sparse_verify.support(
                tp_group=_SimulatedTpGroup(world, rank, packed),
                logits_shard=shards[rank],
                max_top_k=draft_input.max_top_k,
                sampling_info=sampling_info,
            )
            for rank in range(world)
        ]
    return supports


def _dense_full_logits(raw, world):
    """finish_deferred_gather: the rank-major gather of the shards, softcapped."""
    shard = VOCAB // world
    gathered = torch.stack(
        [raw[:, r * shard : (r + 1) * shard] for r in range(world)]
    ).contiguous()
    full = torch.empty(raw.shape[0], VOCAB, dtype=torch.float32, device=raw.device)
    return gathered_softcap_logits(gathered, SOFTCAP, full)


def _dense_selector_accept(
    *, candidates, full, q_ids, q_rows, sampling_info, draft_input
):
    """The worker's dense selector accept: q scattered over the vocabulary."""
    bs, block = candidates.shape
    draft_probs = torch.zeros(bs, block - 1, VOCAB, device=candidates.device)
    draft_probs.scatter_(-1, q_ids, q_rows.float())
    accept_len, bonus, _ = accept_sampling(
        candidates=candidates,
        target_logits=full,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=draft_input,
        gamma=block - 1,
        verify_num_draft_tokens=block,
    )
    return accept_len.to(torch.int32), bonus.to(torch.int64)


def _topk_lowest_id_ties(scores, k):
    """Exact top-k keeping the lowest ids among ties at the k-th place, the sparse
    support's rule; FlashInfer's radix select may keep other tied ids."""
    vals, ids = torch.sort(scores, dim=-1, descending=True, stable=True)
    return vals[:, :k], ids[:, :k]


def _check_parity(*, world, bs, top_ks, temperature, trials, seed, **case_kw):
    stats = dict(all_accepted=0, rejected=0)
    for t in range(trials):
        raw, cands, q_ids, q_rows, sampling_info, draft_input = _make_case(
            bs=bs, top_ks=top_ks, temperature=temperature, seed=seed + t, **case_kw
        )
        supports = _support_on_every_rank(
            raw=raw, world=world, sampling_info=sampling_info, draft_input=draft_input
        )
        for other in supports[1:]:
            for a, b in zip(supports[0], other):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        sup_vals, _ = supports[0]
        full = _dense_full_logits(raw, world)
        k = draft_input.max_top_k
        # The merged support is the top-k of the full softcapped rows, sorted desc.
        torch.testing.assert_close(
            sup_vals[:, :k], torch.topk(full, k, dim=-1).values, rtol=0, atol=0
        )

        torch.cuda.manual_seed(1000 + t)
        with mock.patch.object(dflash_utils, "radix_topk", _topk_lowest_id_ties):
            dense = _dense_selector_accept(
                candidates=cands,
                full=full,
                q_ids=q_ids,
                q_rows=q_rows,
                sampling_info=sampling_info,
                draft_input=draft_input,
            )
        dense_probe = torch.rand(4, device="cuda")
        torch.cuda.manual_seed(1000 + t)
        sparse_verify = _sparse_verify(world)
        sparse = sparse_verify.accept(
            candidates=cands,
            support=supports[0],
            candidate_ids=q_ids,
            q_rows=q_rows,
            sampling_info=sampling_info,
            max_top_k=k,
        )
        sparse_probe = torch.rand(4, device="cuda")
        # /server_info reports this count; an e2e test asserts the sparse path ran.
        assert sparse_verify.verify_ct == 1
        msg = f"world={world} bs={bs} top_ks={top_ks} T={temperature} trial={t}"
        assert torch.equal(dense[0], sparse[0]), msg
        assert torch.equal(dense[1], sparse[1]), msg
        # Same draws in the same order: the sampler's RNG stream continues identically.
        assert torch.equal(dense_probe, sparse_probe), msg
        stats["all_accepted"] += int((dense[0] == BLOCK - 1).sum())
        stats["rejected"] += int((dense[0] < BLOCK - 1).sum())
    return stats


@pytest.mark.parametrize("world", [1, 2, 4, 8])
@pytest.mark.parametrize("bs", [1, 2, 3, 4])
@pytest.mark.parametrize("temperature", [0.6, 1.0, 1.3])
def test_top_k_64_matches_the_dense_verify(world, bs, temperature):
    stats = _check_parity(
        world=world,
        bs=bs,
        top_ks=[64] * bs,
        temperature=temperature,
        trials=6,
        seed=17 * world + 101 * bs,
    )
    assert stats["rejected"] > 0


def test_an_unpadded_head_matches_the_dense_verify(monkeypatch):
    monkeypatch.setitem(globals(), "HEAD_PADDING", 1)
    _check_parity(world=2, bs=3, top_ks=[64] * 3, temperature=1.0, trials=6, seed=5)


def test_long_accepts_sample_the_bonus_from_the_last_row():
    stats = _check_parity(
        world=8,
        bs=4,
        top_ks=[64] * 4,
        temperature=1.0,
        trials=40,
        seed=7,
        scale=1.0,
        noise=0.01,
        peak=10.0,
    )
    assert stats["all_accepted"] > 0 and stats["rejected"] > 0


def test_mixed_top_k_and_greedy_rows_match_the_dense_verify():
    # Non-uniform top_k masks ranks per row; top_k 1 is a greedy row.
    _check_parity(
        world=8,
        bs=4,
        top_ks=[64, 20, 1, 64],
        temperature=0.7,
        trials=30,
        seed=3,
        scale=2.0,
        noise=0.02,
        peak=6.0,
    )


@pytest.mark.parametrize("world", [1, 2, 8])
@pytest.mark.parametrize(
    "top_ks, top_ps, temperature",
    [
        ([64] * 4, [0.95] * 4, 1.0),
        ([64] * 4, [0.95, 1.0, 0.3, 1e-6], 0.7),
        ([64, 20, 1, 64], [0.9, 0.8, 0.5, 0.05], 1.0),
    ],
)
def test_top_p_matches_the_dense_verify(
    monkeypatch, world, top_ks, top_ps, temperature
):
    """The support's probabilities are the dense verify's, on the same tokens, except
    where the nucleus ends within rounding of top_p."""
    from sglang.srt.layers import sampling_renorm

    monkeypatch.setattr(sampling_renorm, "renorm_deterministic", lambda: True)
    bs, cut, accepts = len(top_ks), 0, 0
    for seed in range(12):
        # Peaked rows keep few tokens, flat ones all: their top-k holds little mass.
        raw, cands, q_ids, q_rows, info, draft_input = _make_case(
            bs=bs,
            top_ks=top_ks,
            top_ps=top_ps,
            temperature=temperature,
            seed=seed,
            scale=(1.0, 3.0, 12.0, 30.0)[seed % 4],
            peak=(0.0, 14.0, 40.0)[seed % 3],
        )
        supports = _support_on_every_rank(
            raw=raw, world=world, sampling_info=info, draft_input=draft_input
        )
        for other in supports[1:]:
            assert torch.equal(supports[0][0], other[0])
            assert torch.equal(supports[0][1], other[1])
        k = draft_input.max_top_k
        vals, ids = (t[:, :k] for t in supports[0])
        ks = info.top_ks.repeat_interleave(BLOCK)[:, None]
        vals = vals.masked_fill(torch.arange(k, device="cuda") >= ks, -torch.inf)
        got = torch.zeros(raw.shape, device="cuda").scatter_(
            1, ids.long(), torch.softmax(vals / temperature, dim=-1)
        )
        full = _dense_full_logits(raw, world)
        with mock.patch.object(dflash_utils, "radix_topk", _topk_lowest_id_ties):
            want = dflash_utils.build_speculative_verify_target_probs(
                next_token_logits=full,
                sampling_info=info,
                draft_token_num=BLOCK,
                bs=bs,
                max_top_k=k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
            ).view(-1, VOCAB)
        probs = torch.softmax(full.double() / temperature, dim=-1)
        top_p = info.top_ps.repeat_interleave(BLOCK).double()
        for row in torch.nonzero(((got > 0) != (want > 0)).any(1)).flatten().tolist():
            # Only a nucleus that ends at top_p itself may differ, by one token.
            fewer = torch.minimum(got[row], want[row]) > 0
            assert abs(float(probs[row][fewer].sum() - top_p[row])) < 1e-4
            got[row] = want[row]
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-6)
        cut += int((vals[:, : int(min(top_ks))] == -torch.inf).sum())

        torch.cuda.manual_seed(seed)
        with mock.patch.object(dflash_utils, "radix_topk", _topk_lowest_id_ties):
            dense = _dense_selector_accept(
                candidates=cands,
                full=full,
                q_ids=q_ids,
                q_rows=q_rows,
                sampling_info=info,
                draft_input=draft_input,
            )
        torch.cuda.manual_seed(seed)
        sparse = _sparse_verify(world).accept(
            candidates=cands,
            support=supports[0],
            candidate_ids=q_ids,
            q_rows=q_rows,
            sampling_info=info,
            max_top_k=k,
        )
        accepts += int(
            torch.equal(dense[0], sparse[0]) and torch.equal(dense[1], sparse[1])
        )
    if min(top_ks) > 1:
        assert cut > 0
    # Rounding at the edge of a nucleus or of the CDF may change a rare draw.
    assert accepts >= 11


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_verify_defers_the_vocab_shard_in_the_lm_head_dtype(dtype):
    """A quantized LM head returns bf16. Its shard is deferred like an fp32 one, and
    the finished gather has the bits of the undeferred one."""
    from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.test.test_utils import published_topology

    gen = torch.Generator(device="cuda").manual_seed(0)
    shards = (torch.randn(2, 6, 128, device="cuda", generator=gen) * 20).to(dtype)

    class Group:
        world_size, rank_in_group = 2, 0

        def all_gather_into_tensor(self, output, input):
            output.copy_(shards.reshape_as(output))

    with published_topology():
        lp = LogitsProcessor(SimpleNamespace(vocab_size=256))
        lp.do_tensor_parallel_all_gather = True
        lp.final_logit_softcapping = SOFTCAP
        lp._logits_gatherer = lambda shard: torch.cat(tuple(shards), dim=-1)
        lp._compute_lm_head = lambda *args, **kwargs: shards[0]
        meta = LogitsMetadata(forward_mode=ForwardMode.TARGET_VERIFY)
        hidden = torch.zeros(6, 4, device="cuda")
        with mock.patch(
            "sglang.srt.layers.logits_processor.get_parallel",
            return_value=SimpleNamespace(tp_group=Group()),
        ):
            want = lp._get_logits(hidden, None, meta)
            lp.defer_verify_gather = True
            shard = lp._get_logits(hidden, None, meta)
            got = lp.finish_deferred_gather(shard)
            # A captured graph brings the buffer that all graphs share.
            buffer = torch.zeros(8, 256, device="cuda")
            meta = LogitsMetadata(
                forward_mode=ForwardMode.TARGET_VERIFY,
                next_token_logits_buffer=buffer[:6],
            )
            shared = lp._get_logits(hidden, None, meta)
            same = torch.equal(shared, shards[0])
            refilled = lp.finish_deferred_gather(shared)
    assert shard.dtype == dtype and shard.data_ptr() == shards.data_ptr()
    assert want.dtype == torch.float32 and want.shape == (6, 256)
    assert torch.equal(got, want)
    assert same and shared.dtype == dtype and shared.data_ptr() == buffer.data_ptr()
    assert torch.equal(refilled, want)
    if dtype != torch.float32:
        assert refilled.data_ptr() == buffer.data_ptr()


@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("block", [8, 16])
def test_prewarm_compiles_every_kernel_a_step_launches(monkeypatch, world, block):
    """Triton compiles a kernel again for strides or counts it has not seen, so a
    warm-up with other shapes than a step's leaves that wait to the first requests."""
    from sglang.kernels.ops.speculative import dflash_sparse_verify as ops

    monkeypatch.setitem(globals(), "BLOCK", block)
    kernels = [
        k for k in vars(ops).values() if isinstance(k, triton.runtime.JITFunction)
    ]
    device = torch.cuda.current_device()

    def variants():
        return {k.__name__: set(k.device_caches[device][0]) for k in kernels}

    for rank in range(world):
        for kernel in kernels:
            kernel.device_caches.pop(device, None)
        _sparse_verify(world).prewarm(
            device=torch.device("cuda"),
            block_size=block,
            selector_top_k=SELECTOR_TOP_K,
            shard_width=-(-VOCAB // HEAD_PADDING) * HEAD_PADDING // world,
            tp_group=SimpleNamespace(rank_in_group=rank),
        )
        warm = variants()
        assert warm["_keep_nucleus_kernel"] and warm["_sparse_chain_accept_kernel"]
        for bs, top_ps in ((1, None), (3, None), (1, [0.95]), (4, [0.95] * 4)):
            raw, cands, q_ids, q_rows, info, draft_input = _make_case(
                bs=bs, top_ks=[64] * bs, top_ps=top_ps, temperature=1.0, seed=bs
            )
            verify = _sparse_verify(world)
            shard = _rank_shards(raw, world)[rank]
            packed = torch.zeros(
                bs * block, 256 + int(bool(top_ps)), dtype=torch.int32, device="cuda"
            )
            support = verify.support(
                tp_group=_SimulatedTpGroup(world, rank, [packed] * world),
                logits_shard=shard,
                max_top_k=64,
                sampling_info=info,
            )
            verify.accept(
                candidates=cands,
                support=support,
                candidate_ids=q_ids,
                q_rows=q_rows,
                sampling_info=info,
                max_top_k=64,
            )
            assert variants() == warm


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_greedy_argmax_on_the_shards_matches_the_gathered_logits(dtype):
    """A greedy batch reads only the argmax of the deferred shards; ties, frequent in
    bf16 and past the softcap, go to the lowest token as in the gathered row."""
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.test.test_utils import published_topology

    gen = torch.Generator(device="cuda").manual_seed(1)
    raw = (torch.randn(64, 256, device="cuda", generator=gen) * 8).round()
    raw[::4] *= 100.0
    shards = [shard.contiguous() for shard in raw.to(dtype).chunk(2, dim=1)]
    softcapped = torch.tanh(raw.to(dtype).float() / SOFTCAP) * SOFTCAP
    ties = (softcapped == softcapped.amax(dim=1, keepdim=True)).sum(dim=1)
    assert int((ties > 1).sum()) > 8

    with published_topology():
        lp = LogitsProcessor(SimpleNamespace(vocab_size=256))
        lp.final_logit_softcapping = SOFTCAP
        lp.use_row_gather = False
        rows = []
        for rank in range(2):
            group = SimpleNamespace(rank_in_group=rank)
            with mock.patch(
                "sglang.srt.layers.logits_processor.get_parallel",
                return_value=SimpleNamespace(tp_group=group),
            ):
                rows.append(lp.deferred_local_argmax(shards[rank]))
        group = SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            all_gather_into_tensor=lambda output, input: output.copy_(torch.cat(rows)),
        )
        with mock.patch(
            "sglang.srt.layers.logits_processor.get_parallel",
            return_value=SimpleNamespace(tp_group=group),
        ):
            got = lp.deferred_argmax(shards[0])
    # torch.argmax does not promise the first of equal values on CUDA.
    lowest = (softcapped == softcapped.amax(dim=1, keepdim=True)).int().cpu().argmax(1)
    assert torch.equal(got.cpu(), lowest)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
