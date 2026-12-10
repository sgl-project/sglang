"""CPU-only unit tests for VerifyRowShardExchange and DFlashRowShardVerify."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.environ import envs
from sglang.srt.layers.logits_layout import LogitsLayout, RowSlice, VocabSlice
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import verify_row_shard as vrs
from sglang.srt.speculative.verify_row_shard import (
    DFlashRowShardVerify,
    VerifyRowShardExchange,
    row_shard_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_lp(**overrides):
    lp = object.__new__(LogitsProcessor)
    lp.use_attn_tp_group = True
    lp.do_tensor_parallel_all_gather = True
    lp.do_tensor_parallel_all_gather_dp_attn = False
    lp.return_full_logits = False
    lp.vocab_size = 4 * 16
    lp.valid_vocab_size = None
    lp._verify_exchange = None
    for k, v in overrides.items():
        setattr(lp, k, v)
    return lp


def _make_lm_head(group, *, shard_width=16, padded_added=0):
    head = Mock(spec=VocabParallelEmbedding)
    head.tp_group = group
    head.num_embeddings_per_partition = shard_width
    head.shard_indices = SimpleNamespace(num_added_elements_padded=padded_added)
    return head


def _make_group(world=4, rank=0, *, has_pynccl=True):
    return SimpleNamespace(
        world_size=world,
        rank_in_group=rank,
        get_available_pynccl_comm=lambda: object() if has_pynccl else None,
    )


def test_opt_in_env_default_false():
    assert not envs.SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD.get()
    assert not row_shard_enabled()
    with envs.SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD.override(True):
        assert row_shard_enabled()


def test_try_create_static_gates():
    group = _make_group(world=4, rank=0)
    lm_head = _make_lm_head(group, shard_width=16)

    with (
        patch.object(vrs, "is_cuda", return_value=True),
        patch.object(vrs, "is_hip", return_value=False),
        patch.object(vrs, "is_npu", return_value=False),
        patch.object(vrs, "is_cpu", return_value=False),
        patch.object(
            vrs, "get_parallel", return_value=SimpleNamespace(attn_tp_group=group)
        ),
    ):
        lp = _make_lp()
        ex = VerifyRowShardExchange.try_create(lp, lm_head, block_size=4)
        assert ex is not None
        assert lp._verify_exchange is ex

        # Refuses non-matching lm_head tp_group, padded added tokens, missing pynccl, and wrong vocab tiling.
        other_group = _make_group(world=4, rank=0)
        assert (
            VerifyRowShardExchange.try_create(
                _make_lp(), _make_lm_head(other_group), block_size=4
            )
            is None
        )
        assert (
            VerifyRowShardExchange.try_create(
                _make_lp(), _make_lm_head(group, padded_added=4), block_size=4
            )
            is None
        )
        assert (
            VerifyRowShardExchange.try_create(
                _make_lp(vocab_size=65), lm_head, block_size=4
            )
            is None
        )

    no_pynccl = _make_group(world=4, rank=0, has_pynccl=False)
    with (
        patch.object(vrs, "is_cuda", return_value=True),
        patch.object(vrs, "is_hip", return_value=False),
        patch.object(vrs, "is_npu", return_value=False),
        patch.object(vrs, "is_cpu", return_value=False),
        patch.object(
            vrs, "get_parallel", return_value=SimpleNamespace(attn_tp_group=no_pynccl)
        ),
    ):
        assert (
            VerifyRowShardExchange.try_create(
                _make_lp(), _make_lm_head(no_pynccl), block_size=4
            )
            is None
        )


def test_maybe_exchange_skips_small_buckets_and_runs_row_all_to_all():
    world, block, shard_w = 4, 2, 8
    vocab = world * shard_w
    meta = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)

    # Small bucket (bs=3 < world=4) falls through to stock gather.
    ex0 = VerifyRowShardExchange(
        group=_make_group(world=world, rank=0),
        block_size=block,
        shard_width=shard_w,
        vocab_size=vocab,
    )
    assert (
        ex0.maybe_exchange(
            torch.zeros(3 * block, shard_w), None, meta, softcap=None, out=None
        )
        is None
    )
    # Non-verify or partial block falls through too.
    assert (
        ex0.maybe_exchange(
            torch.zeros(4 * block + 1, shard_w), None, meta, softcap=None, out=None
        )
        is None
    )
    assert (
        ex0.maybe_exchange(
            torch.zeros(4 * block, shard_w),
            None,
            SimpleNamespace(forward_mode=ForwardMode.DECODE),
            softcap=None,
            out=None,
        )
        is None
    )

    # Full bs=5 across world=4 -> per_rank=2 (padded_rows=16). Verify exact all-to-all transpose + softcap.
    torch.manual_seed(0)
    full = torch.randn(5 * block, vocab, dtype=torch.bfloat16)
    shards = [full[:, r * shard_w : (r + 1) * shard_w] for r in range(world)]
    padded_shards = [
        torch.cat([s, torch.zeros((3 * block, shard_w), dtype=s.dtype)], dim=0)
        for s in shards
    ]
    want_full = 20.0 * torch.tanh(full.float() / 20.0)

    for rank in range(world):
        local_rows = 2 * block

        class _FakeA2AGroup:
            world_size = world
            rank_in_group = rank

            def all_to_all_single(self, recv_flat, send_flat):
                # Rank `rank` receives chunk `rank` from every peer `p`.
                chunks = [
                    padded_shards[p][rank * local_rows : (rank + 1) * local_rows]
                    for p in range(world)
                ]
                recv_flat.copy_(torch.stack(chunks, dim=0).reshape(-1))

        ex = VerifyRowShardExchange(
            group=_FakeA2AGroup(),
            block_size=block,
            shard_width=shard_w,
            vocab_size=vocab,
        )
        got_logits, got_layout = ex.maybe_exchange(
            shards[rank], None, meta, softcap=20.0, out=None
        )
        assert got_layout.kind == "rows"
        assert got_layout.rows == RowSlice(
            first_request=rank * 2, requests=2, rows_per_request=block
        )
        trimmed = got_layout.trim_to_batch(got_logits, 5 * block)
        lo_tok = min(rank * 2, 5) * block
        hi_tok = min((rank + 1) * 2, 5) * block
        torch.testing.assert_close(trimmed, want_full[lo_tok:hi_tok])


def test_eligible_excludes_heterogeneous_topk_and_full_row_readers():
    helper = DFlashRowShardVerify(
        exchange=VerifyRowShardExchange(
            group=_make_group(world=4, rank=0),
            block_size=4,
            shard_width=8,
            vocab_size=32,
        ),
        block_size=4,
        block_verification=False,
    )

    def _verify(
        *,
        grammar=False,
        logprob=False,
        edits_logits=False,
        sampling_mask=None,
        all_greedy=True,
        need_top_k=False,
    ):
        facts = SimpleNamespace(
            edits_logits=edits_logits,
            all_greedy=all_greedy,
            need_top_k=need_top_k,
        )
        info = SimpleNamespace(facts=facts, sampling_mask_batch_indices=sampling_mask)
        return SimpleNamespace(
            batch=SimpleNamespace(
                has_grammar=grammar, return_logprob=logprob, sampling_info=info
            )
        )

    draft_no_max = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
    draft_with_max = SimpleNamespace(max_top_k=16, uniform_top_k_value=None)

    with patch.object(vrs, "is_dflash_sampling_verify_available", return_value=True):
        assert helper.eligible(
            _verify(all_greedy=True),
            None,
            has_selector_sample=False,
            draft_input=draft_no_max,
        )
        assert not helper.eligible(
            _verify(all_greedy=False),
            None,
            has_selector_sample=False,
            draft_input=draft_no_max,
        )
        assert helper.eligible(
            _verify(all_greedy=False, need_top_k=False),
            None,
            has_selector_sample=True,
            draft_input=draft_no_max,
        )
        # Heterogeneous top-k without max_top_k is refused; with max_top_k is allowed.
        assert not helper.eligible(
            _verify(all_greedy=False, need_top_k=True),
            None,
            has_selector_sample=True,
            draft_input=draft_no_max,
        )
        assert helper.eligible(
            _verify(all_greedy=False, need_top_k=True),
            None,
            has_selector_sample=True,
            draft_input=draft_with_max,
        )
        for bad in (
            dict(grammar=True),
            dict(logprob=True),
            dict(edits_logits=True),
            dict(sampling_mask=torch.arange(2)),
        ):
            assert not helper.eligible(
                _verify(**bad), None, has_selector_sample=True, draft_input=draft_no_max
            )
        assert not helper.eligible(
            _verify(), object(), has_selector_sample=True, draft_input=draft_no_max
        )


def test_accept_selector_sample_preserves_rng_on_trailing_ranks():
    # bs=5 across world=4 (per_rank=2): rank 3 holds 0 real requests and must
    # still advance RNG identically and receive the exact gathered results.
    world, bs, block, vocab = 4, 5, 4, 24
    gamma = block - 1
    torch.manual_seed(0)
    full_logits = torch.randn(bs * block, vocab)
    candidates = torch.randint(0, vocab, (bs, block))
    candidate_ids = torch.randint(0, vocab, (bs, gamma, 2))
    q_rows = torch.full((bs, gamma, 2), 0.5)
    prefix_lens = torch.full((bs,), 10, dtype=torch.int64)
    sinfo = SimpleNamespace(
        temperatures=torch.ones(bs, 1),
        top_ps=torch.full((bs,), 0.9),
        top_ks=torch.zeros(bs, dtype=torch.int32),
        min_ps=None,
        sampling_seeds=None,
        facts=SamplingFacts(need_top_p=True),
    )
    draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

    def fake_chain(
        *,
        predicts,
        accept_index,
        accept_token_num,
        uniform_samples,
        uniform_samples_for_final_sampling,
        **_,
    ):
        for i in range(uniform_samples.shape[0]):
            cl = int(uniform_samples[i, 0].item() * block) % block
            accept_token_num[i] = cl
            accept_index[i, cl] = i
            predicts[i] = (
                int(uniform_samples_for_final_sampling[i].item() * 1000) % vocab
            )

    gathered_slots = {}
    rng_after = []

    with patch.object(dspark_accept, "chain_speculative_sampling_triton", fake_chain):
        # Reference full-batch accept
        torch.manual_seed(9)
        draft_probs_full = torch.zeros((bs, gamma, vocab), dtype=torch.float32)
        draft_probs_full.scatter_(-1, candidate_ids, q_rows)
        ref_cl, ref_bonus, _ = [
            x.clone()
            for x in dspark_accept.accept_sampling(
                candidates=candidates,
                target_logits=full_logits,
                draft_probs=draft_probs_full,
                sampling_info=sinfo,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=block,
            )
        ]
        ref_next = torch.rand(1)

        # Simulate all 4 ranks (rank 3 has 0 real requests).
        for rank in range(world):

            class _FakeGatherGroup:
                world_size = world
                rank_in_group = rank

                def all_gather(self, x, dim=0):
                    gathered_slots[rank] = x.clone()
                    if len(gathered_slots) < world:
                        return torch.zeros(
                            (world * x.shape[0],) + x.shape[1:], dtype=x.dtype
                        )
                    return torch.cat([gathered_slots[r] for r in range(world)], dim=0)

            ex = VerifyRowShardExchange(
                group=_FakeGatherGroup(),
                block_size=block,
                shard_width=vocab // world,
                vocab_size=vocab,
            )
            helper = DFlashRowShardVerify(
                exchange=ex, block_size=block, block_verification=False
            )
            layout = LogitsLayout(
                kind="rows",
                group="attn_tp",
                vocab=VocabSlice(start=0, valid=vocab, vocab_size=vocab),
                rows=RowSlice(
                    first_request=rank * 2, requests=2, rows_per_request=block
                ),
            )
            lo = min(rank * 2, bs) * block
            hi = min((rank + 1) * 2, bs) * block
            torch.manual_seed(9)
            accept, _ = helper.accept_selector_sample(
                local_logits=full_logits[lo:hi],
                layout=layout,
                candidates=candidates,
                candidate_ids=candidate_ids,
                q_rows=q_rows,
                sampling_info=sinfo,
                draft_input=draft_input,
                draft_probs_buf=None,
                prefix_lens=prefix_lens,
                bs=bs,
            )
            rng_after.append(torch.rand(1))

    for rank, nxt in enumerate(rng_after):
        assert torch.equal(nxt, ref_next), f"RNG diverged on rank {rank}"
    assert torch.equal(accept.num_correct_drafts, ref_cl)
    assert torch.equal(accept.bonus_tokens, ref_bonus)
