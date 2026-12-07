"""Row-sharded DFLASH target-verify sampling (SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD):
the plan, who opts in, and which verify batches sample on row-sharded logits."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor as lp
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative import dflash_worker_v2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.verify_row_shard import (
    VerifyRowShard,
    _slice_sampling_info,
    plan_row_shard,
    row_shard_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_opt_in():
    assert not envs.SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD.get()
    assert not row_shard_enabled()
    with envs.SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD.override(True):
        assert row_shard_enabled()


@pytest.mark.parametrize(
    "bs, world, per_rank",
    [(1, 4, 1), (3, 4, 1), (4, 4, 1), (5, 4, 2), (8, 4, 2), (9, 8, 2), (16, 2, 8)],
)
def test_plan_splits_requests(bs, world, per_rank):
    block = 8
    plans = [plan_row_shard(bs * block, block, world, rank) for rank in range(world)]
    assert all(p.requests_per_rank == per_rank for p in plans)
    assert [p.first_request for p in plans] == [r * per_rank for r in range(world)]
    # Every real request belongs to exactly one rank; trailing ranks may hold
    # only graph padding.
    counts = [p.local_requests(bs) for p in plans]
    assert sum(counts) == bs
    assert all(0 <= c <= per_rank for c in counts)
    owner = [r for r, c in enumerate(counts) for _ in range(c)]
    assert owner == sorted(owner)


def test_plan_rejects_partial_blocks():
    with pytest.raises(ValueError, match="not a multiple of block"):
        plan_row_shard(17, 8, 4, 0)
    with pytest.raises(ValueError):
        plan_row_shard(16, 0, 4, 0)


def _logits_processor(**overrides):
    attrs = dict(
        use_attn_tp_group=True,
        do_tensor_parallel_all_gather=True,
        do_tensor_parallel_all_gather_dp_attn=False,
        return_full_logits=False,
        attn_tp_size=4,
        vocab_size=4 * 1024,
        verify_row_shard_block=0,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def test_logits_processor_opt_in_gates():
    eligible = _logits_processor()
    assert lp.LogitsProcessor.enable_verify_row_shard(
        eligible, block_size=8, shard_width=1024
    )
    assert eligible.verify_row_shard_block == 8
    refused = {
        "no block": (dict(), dict(block_size=0)),
        "LM head not on attention TP": (dict(use_attn_tp_group=False), dict()),
        "no vocab gather": (dict(do_tensor_parallel_all_gather=False), dict()),
        "DP-attention gather": (dict(do_tensor_parallel_all_gather_dp_attn=True), {}),
        "full logits": (dict(return_full_logits=True), dict()),
        "attention TP 1": (dict(attn_tp_size=1, vocab_size=1024), dict()),
        "shard does not tile vocab": (dict(vocab_size=4 * 1024 + 4), dict()),
    }
    for name, (attrs, call) in refused.items():
        owner = _logits_processor(**attrs, verify_row_shard_block=8)
        kwargs = dict(block_size=8, shard_width=1024)
        kwargs.update(call)
        assert not lp.LogitsProcessor.enable_verify_row_shard(owner, **kwargs), name
        assert owner.verify_row_shard_block == 0, name
    for flag in ("_is_npu", "_is_cpu"):
        with patch.object(lp, flag, True):
            owner = _logits_processor()
            assert not lp.LogitsProcessor.enable_verify_row_shard(
                owner, block_size=8, shard_width=1024
            ), flag
    # ROCm's stock accept takes a different (split-vocabulary) kernel.
    with patch.object(lp, "is_hip", return_value=True):
        owner = _logits_processor()
        assert not lp.LogitsProcessor.enable_verify_row_shard(
            owner, block_size=8, shard_width=1024
        )


def _metadata(verify=True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: verify)
    )


def test_logits_processor_plans_only_whole_verify_blocks():
    owner = _logits_processor(verify_row_shard_block=8)
    group = SimpleNamespace(world_size=4, rank_in_group=2)
    with patch.object(
        lp, "get_parallel", return_value=SimpleNamespace(attn_tp_group=group)
    ):
        plan = lp.LogitsProcessor._plan_verify_row_shard(
            owner, torch.empty(40, 16), None, _metadata()
        )
        assert plan == VerifyRowShard(requests_per_rank=2, rank=2, world=4, block=8)
        for states, sample_indices, metadata in (
            (torch.empty(40, 16), None, _metadata(verify=False)),
            (torch.empty(40, 16), torch.arange(5), _metadata()),
            (torch.empty(0, 16), None, _metadata()),
            (torch.empty(41, 16), None, _metadata()),
        ):
            assert (
                lp.LogitsProcessor._plan_verify_row_shard(
                    owner, states, sample_indices, metadata
                )
                is None
            )
    owner.verify_row_shard_block = 0
    assert (
        lp.LogitsProcessor._plan_verify_row_shard(
            owner, torch.empty(40, 16), None, _metadata()
        )
        is None
    )


def _verify(
    *,
    grammar=False,
    logprob=False,
    edits_logits=False,
    sampling_mask=None,
    all_greedy=True,
):
    facts = SimpleNamespace(edits_logits=edits_logits, all_greedy=all_greedy)
    info = SimpleNamespace(facts=facts, sampling_mask_batch_indices=sampling_mask)
    return SimpleNamespace(
        batch=SimpleNamespace(
            has_grammar=grammar, return_logprob=logprob, sampling_info=info
        )
    )


@pytest.mark.parametrize("sampling_kernel", [True, False])
def test_batches_that_read_full_rows_gather(sampling_kernel):
    worker = SimpleNamespace(_selector_sample=None)
    ok = DFlashWorkerV2._row_shard_sampling_ok
    with patch.object(
        dflash_worker_v2,
        "is_dflash_sampling_verify_available",
        return_value=sampling_kernel,
    ):
        assert ok(worker, _verify(), None)
        for kwargs in (
            dict(grammar=True),
            dict(logprob=True),
            dict(edits_logits=True),
            dict(sampling_mask=torch.arange(2)),
        ):
            assert not ok(worker, _verify(**kwargs), None), kwargs
        # A tree / cutoff verify layout reads full rows.
        assert not ok(worker, _verify(), object())
        # A sampled batch shards with the selector, or when the stock path
        # would verify it greedily (no sampling kernel).
        assert ok(worker, _verify(all_greedy=False), None) is not sampling_kernel
        worker._selector_sample = (torch.empty(0), torch.empty(0))
        assert ok(worker, _verify(all_greedy=False), None)


def _lm_head(shard_width=1024):
    head = Mock(spec=VocabParallelEmbedding)
    head.num_embeddings_per_partition = shard_width
    return head


def _worker(lm_head=None, **overrides):
    target_lp = Mock()
    target_lp.enable_verify_row_shard.return_value = True
    lm_head = _lm_head() if lm_head is None else lm_head
    attrs = dict(
        _target_logits_processor=target_lp,
        _verify_planner=None,
        lilicorr=None,
        _runtime=None,
        selector=None,
        _selector_sampling_enabled=True,
        _corrector_sampling_enabled=True,
        block_size=8,
        _target_tp_rank=1,
        target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(lm_head=lm_head))
        ),
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs), target_lp


def test_worker_opts_in_only_when_enabled():
    enable = DFlashWorkerV2._maybe_enable_verify_row_shard
    with patch.object(dflash_worker_v2, "unwrap_lora_layer", side_effect=lambda m: m):
        worker, target_lp = _worker()
        assert not enable(worker)  # off by default
        target_lp.enable_verify_row_shard.assert_not_called()
        with envs.SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD.override(True):
            assert enable(worker)
            target_lp.enable_verify_row_shard.assert_called_once_with(
                block_size=8, shard_width=1024
            )
            for attrs in (
                dict(_target_logits_processor=None),
                dict(_verify_planner=object()),
                dict(lilicorr=object()),
                dict(_runtime=object()),
            ):
                worker, target_lp = _worker(**attrs)
                assert not enable(worker), attrs
            worker, target_lp = _worker()
            target_lp.enable_verify_row_shard.return_value = False
            assert not enable(worker)
            # Only a vocab-parallel LM head has vocab shards to exchange.
            head = SimpleNamespace(num_embeddings_per_partition=1024)
            worker, target_lp = _worker(lm_head=head)
            assert not enable(worker)
            target_lp.enable_verify_row_shard.assert_not_called()


@pytest.mark.parametrize("sampling_kernel", [True, False])
def test_worker_warns_when_sampled_batches_cannot_shard(sampling_kernel):
    """Without a selector or corrector staging sampled candidates, a sampled batch
    always rebuilds the full logits; the opt-in still shards all-greedy batches."""
    enable = DFlashWorkerV2._maybe_enable_verify_row_shard
    stagers = {
        "corrector": dict(_corrector_sampling_enabled=True),
        "selector": dict(selector=object(), _corrector_sampling_enabled=False),
        "none": dict(_corrector_sampling_enabled=False),
        "selector, no sampling": dict(
            selector=object(),
            _selector_sampling_enabled=False,
            _corrector_sampling_enabled=False,
        ),
    }
    with (
        patch.object(dflash_worker_v2, "unwrap_lora_layer", side_effect=lambda m: m),
        patch.object(
            dflash_worker_v2,
            "is_dflash_sampling_verify_available",
            return_value=sampling_kernel,
        ),
        patch.object(
            dflash_worker_v2,
            "get_parallel",
            return_value=SimpleNamespace(attn_tp_size=8),
        ),
        envs.SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD.override(True),
    ):
        for name, attrs in stagers.items():
            worker, _ = _worker(_target_tp_rank=0, **attrs)
            with patch.object(dflash_worker_v2, "logger") as logger:
                assert enable(worker), name
            expect = sampling_kernel and name not in ("corrector", "selector")
            assert logger.warning.call_count == int(expect), name
            logger.info.assert_called_once()


def test_slice_sampling_info_keeps_a_sampling_batch_info():
    bs = 6
    info = SamplingBatchInfo(
        vocab_size=32,
        device="cpu",
        temperatures=torch.arange(bs, dtype=torch.float32).view(bs, 1),
        top_ps=torch.linspace(0.5, 1.0, bs),
        top_ks=torch.arange(bs, dtype=torch.int32),
        min_ps=torch.linspace(0.0, 0.1, bs),
        sampling_seeds=torch.arange(100, 100 + bs),
        facts=SamplingFacts(need_top_p=True),
    )
    got = _slice_sampling_info(info, 2, 5)
    assert type(got) is SamplingBatchInfo
    for name in ("temperatures", "top_ps", "top_ks", "min_ps", "sampling_seeds"):
        assert torch.equal(getattr(got, name), getattr(info, name)[2:5]), name
    for field in dataclasses.fields(SamplingBatchInfo):
        if field.name not in (
            "temperatures",
            "top_ps",
            "top_ks",
            "min_ps",
            "sampling_seeds",
        ):
            assert getattr(got, field.name) is getattr(info, field.name), field.name
    unseeded = _slice_sampling_info(
        dataclasses.replace(info, sampling_seeds=None), 0, 3
    )
    assert unseeded.sampling_seeds is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
