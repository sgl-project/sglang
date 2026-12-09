"""Row-sharded DFLASH target verify across an attention-TP group of real ranks:
the row exchange rebuilds the stock vocab-gathered logits bit for bit, and the
per-rank greedy / selector accepts give the stock full-batch results.

Run with ``python3 <this file>`` (relaunches itself under torchrun)."""

import atexit
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_sampling
from sglang.srt.layers import sampling_renorm
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import verify_row_shard as vrs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="base-b", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    "LOCAL_RANK" not in os.environ, reason="run under torchrun (python3 <file>)"
)

_SHARD = 512  # vocab columns per rank
_BLOCK = 4  # verify rows per request (gamma = 3 draft tokens)
_K = 8  # selector candidates per draft position


class _Group:
    """The attention-TP group collectives verify_row_shard calls."""

    def __init__(self):
        self.world_size = dist.get_world_size()
        self.rank_in_group = dist.get_rank()

    def all_to_all_single(self, output, input):
        dist.all_to_all_single(output, input)

    def all_gather_into_tensor(self, output, input):
        dist.all_gather_into_tensor(output, input)


_GROUP = None


@pytest.fixture(autouse=True)
def group():
    global _GROUP
    if _GROUP is None:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        atexit.register(dist.destroy_process_group)
        _GROUP = _Group()
    # A TP group samples with the deterministic renorm (renorm_deterministic() is
    # True for tp_size > 1), so a request's probabilities do not depend on the
    # other rows of its batch.
    with (
        patch.object(vrs, "_attn_tp_group", return_value=_GROUP),
        patch.object(sampling_renorm, "renorm_deterministic", return_value=True),
    ):
        yield _GROUP


def _batch_sizes(world):
    # One request, fewer requests than ranks (padding ranks), exact and uneven splits.
    return sorted({1, max(1, world - 1), world, 2 * world + 1})


def _full_logits(bs, world, seed):
    """The verify batch's [bs * block, V] bf16 LM-head output, the same on every rank."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(
            bs * _BLOCK,
            world * _SHARD,
            generator=gen,
            device="cuda",
            dtype=torch.float32,
        )
        .mul(4)
        .to(torch.bfloat16)
    )


def _stock_logits(full, world, softcap):
    """The stock path: all-gather the vocab shards, then softcap + FP32 cast."""
    rows = full.shape[0]
    gathered = full.view(rows, world, _SHARD).transpose(0, 1).contiguous()
    out = torch.empty(rows, world * _SHARD, dtype=torch.float32, device="cuda")
    return gathered_softcap_logits(gathered, softcap, out)


def _row_shard(full, group, softcap, out=None):
    world, rank = group.world_size, group.rank_in_group
    shard = vrs.plan_row_shard(full.shape[0], _BLOCK, world, rank)
    mine = full[:, rank * _SHARD : (rank + 1) * _SHARD].contiguous()
    return vrs.row_all_to_all_logits(mine, shard, softcap=softcap, out=out), shard


@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("out_buffer", ["none", "graph", "wrong_dtype"])
def test_row_exchange_rebuilds_stock_logits(group, softcap, out_buffer):
    world = group.world_size
    for bs in _batch_sizes(world):
        full = _full_logits(bs, world, seed=bs)
        stock = _stock_logits(full, world, softcap)
        per_rank = -(-bs // world)
        out = {
            "none": None,
            # The decode graph's logits buffer: more rows than one rank needs.
            "graph": torch.full(
                (world * per_rank * _BLOCK, world * _SHARD), -7.0, device="cuda"
            ),
            "wrong_dtype": torch.empty(
                per_rank * _BLOCK, world * _SHARD, dtype=torch.bfloat16, device="cuda"
            ),
        }[out_buffer]
        local, shard = _row_shard(full, group, softcap, out)
        assert local.dtype == torch.float32
        assert local.shape == (per_rank * _BLOCK, world * _SHARD)
        lo = shard.first_request * _BLOCK
        n = shard.local_requests(bs) * _BLOCK
        assert torch.equal(local[:n], stock[lo : lo + n])
        # Graph padding rows are exchanged as zeros.
        assert not local[n:].any()
        assert torch.equal(vrs.gather_full_logits(local, shard, bs * _BLOCK), stock)
        if softcap is None:
            assert torch.equal(stock, full.float())
        else:
            torch.testing.assert_close(
                stock,
                torch.tanh(full.float() / softcap) * softcap,
                rtol=1e-5,
                atol=1e-4,
            )


def test_gather_request_values_keeps_request_order(group):
    world, rank = group.world_size, group.rank_in_group
    for bs in _batch_sizes(world):
        shard = vrs.plan_row_shard(bs * _BLOCK, _BLOCK, world, rank)
        per_rank = shard.requests_per_rank
        request = torch.arange(per_rank, device="cuda") + shard.first_request
        local = torch.stack([request * 10 + k for k in range(3)])  # [K, B]
        local = local[:, :, None] * 100 + torch.arange(2, device="cuda")  # [K, B, 2]
        got = vrs.gather_request_values(local, shard, bs)
        want = torch.arange(bs, device="cuda")
        want = torch.stack([want * 10 + k for k in range(3)])[:, :, None] * 100
        assert torch.equal(got, want + torch.arange(2, device="cuda"))


def test_greedy_and_forced_argmax_match_full_rows(group):
    world = group.world_size
    for bs in _batch_sizes(world):
        full = _full_logits(bs, world, seed=100 + bs)
        stock = _stock_logits(full, world, None).view(bs, _BLOCK, -1)
        local, shard = _row_shard(full, group, None)
        predict = vrs.local_greedy_predict(local, shard, bs)
        assert torch.equal(predict, stock.argmax(-1))
        for forced_row in range(_BLOCK):
            forced = vrs.local_forced_row_argmax(local, shard, bs, forced_row)
            gathered = vrs.gather_request_values(forced[None], shard, bs)[0]
            assert torch.equal(gathered, stock[:, forced_row].argmax(-1))


def _sampling_inputs(bs, vocab, mode, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    gamma = _BLOCK - 1
    # Distinct candidate ids per draft position; the draft token is the top one.
    base = torch.randint(0, vocab, (bs, gamma, 1), generator=gen, device="cuda")
    candidate_ids = (base + torch.arange(_K, device="cuda") * 7) % vocab
    # The draft token holds 0.3-0.9 of its row's q, so acceptance is a coin toss.
    q_logits = torch.rand(bs, gamma, _K, generator=gen, device="cuda")
    q_logits[..., 0] += 1.0 + 3.0 * torch.rand(bs, gamma, generator=gen, device="cuda")
    q_rows = q_logits.softmax(-1)
    root = torch.randint(0, vocab, (bs, 1), generator=gen, device="cuda")
    candidates = torch.cat([root, candidate_ids[:, :, 0]], dim=1)
    top_k = 20 if mode in ("top_k", "top_k_top_p") else TOP_K_ALL
    info = SamplingBatchInfo(
        vocab_size=vocab,
        temperatures=torch.rand(bs, 1, generator=gen, device="cuda") + 0.5,
        top_ps=torch.full((bs,), 0.9 if "top_p" in mode else 1.0, device="cuda"),
        top_ks=torch.full((bs,), top_k, dtype=torch.int32, device="cuda"),
        min_ps=torch.full((bs,), 0.05 if mode == "min_p" else 0.0, device="cuda"),
        sampling_seeds=None,
        facts=SamplingFacts(
            need_top_k=top_k != TOP_K_ALL,
            need_top_p="top_p" in mode,
            need_min_p=mode == "min_p",
            max_top_k=top_k if top_k != TOP_K_ALL else None,
        ),
    )
    draft_input = SimpleNamespace(
        max_top_k=top_k if top_k != TOP_K_ALL else 1,
        uniform_top_k_value=top_k if top_k != TOP_K_ALL else None,
    )
    return candidates, candidate_ids, q_rows, info, draft_input


def _boost_drafts(full, candidates, seed):
    """Raise each verify row's logit of the draft token it checks, so the target
    gives it a probability comparable to the draft's (partial acceptance)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bs, block = candidates.shape
    rows = (
        torch.arange(bs, device="cuda")[:, None] * block
        + torch.arange(block - 1, device="cuda")[None, :]
    ).flatten()
    boost = 4.0 + 6.0 * torch.rand(rows.numel(), generator=gen, device="cuda")
    full[rows, candidates[:, 1:].flatten()] += boost.to(full.dtype)
    return full


def _stock_accept(logits, candidates, candidate_ids, q_rows, info, draft_input, bv):
    bs, block = candidates.shape
    draft_probs = torch.zeros(bs, block - 1, logits.shape[-1], device="cuda")
    draft_probs.scatter_(-1, candidate_ids, q_rows.float())
    correct, bonus, _ = accept_sampling(
        candidates=candidates,
        target_logits=logits,
        draft_probs=draft_probs,
        sampling_info=info,
        draft_input=draft_input,
        gamma=block - 1,
        verify_num_draft_tokens=block,
        block_verification=bv,
    )
    return correct.to(torch.int64), bonus


@pytest.mark.parametrize("mode", ["plain", "top_p", "top_k", "top_k_top_p", "min_p"])
@pytest.mark.parametrize("block_verification", [False, True])
def test_selector_accept_matches_stock(group, mode, block_verification):
    world = group.world_size
    accepted = []
    for bs in _batch_sizes(world):
        inputs = _sampling_inputs(bs, world * _SHARD, mode, seed=300 + bs)
        candidates, candidate_ids, q_rows, info, draft_input = inputs
        full = _boost_drafts(_full_logits(bs, world, seed=200 + bs), candidates, bs)
        stock_logits = _stock_logits(full, world, None)
        torch.cuda.manual_seed(1234 + bs)
        want_correct, want_bonus = _stock_accept(
            stock_logits, *inputs, block_verification
        )

        local, shard = _row_shard(full, group, None)
        torch.cuda.manual_seed(1234 + bs)
        correct, bonus, _ = vrs.selector_sampling_accept_local(
            local_logits=local,
            shard=shard,
            candidates=candidates,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
            sampling_info=info,
            draft_input=draft_input,
            draft_probs_buf=None,
            block_verification=block_verification,
        )
        got = vrs.gather_request_values(torch.stack([correct, bonus]), shard, bs)
        assert torch.equal(got[0], want_correct), (bs, got[0], want_correct)
        assert torch.equal(got[1], want_bonus), (bs, got[1], want_bonus)
        accepted += want_correct.tolist()
    # Some request accepts part of its block: the coins decide the result.
    assert any(0 < c < _BLOCK - 1 for c in accepted), accepted


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4))
