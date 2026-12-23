"""Sampler TP token-ID sync broadcasts the leader's tokens and lets follower proxies skip sampling."""

import datetime
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarObject,
    FollowerGrammarProxy,
)
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskStatus,
)
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
    reset_context,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.layers.sampler import Sampler, _SamplingMaskCapture

register_cpu_ci(est_time=35, suite="base-a-test-cpu")

_GRAMMAR_BATCH = SimpleNamespace(grammars=[BaseGrammarObject()])


def _sampler(group) -> Sampler:
    # Keeps Sampler.__new__ coverage: _sync_token_ids_across_tp must still derive
    # the global leader rank when tp_sync_src was not initialized by __init__.
    s = Sampler.__new__(Sampler)
    s.tp_sync_group = group
    return s


def _make_real_sampler(
    group,
    first_rank: int,
    rank: int,
    *,
    dp_attention: bool = False,
    sampling_mask_max_tokens: int = 4,
) -> Sampler:
    reset_context()
    tp_coord = SimpleNamespace(
        device_group=group,
        first_rank=first_rank,
        is_first_rank=(rank == first_rank),
    )
    with (
        get_context().override_server_args(
            sampling_mask_max_tokens=sampling_mask_max_tokens,
        ),
        get_parallel().override(
            tp_group=tp_coord,
            attn_tp_group=tp_coord,
            attn_cp_size=1,
        ),
        get_flags().dp.override(enabled=dp_attention),
    ):
        return Sampler()


def _two_rank_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        # 1. Leader-rank broadcast (unbiased: rank 0 wins even when rank 1 is smaller).
        ids = torch.tensor([5, 1, 7]) if rank == 0 else torch.tensor([3, 4, 7])
        _sampler(dist.group.WORLD)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        assert ids.tolist() == [5, 1, 7], f"rank {rank} got {ids.tolist()}"

        # 2. Follower proxy skips sampling and matches both int64 and int32 leader outputs.
        sampler = _make_real_sampler(dist.group.WORLD, first_rank=0, rank=rank)
        vocab = 16
        logits = torch.zeros((2, vocab), dtype=torch.float32)
        if rank == 0:
            logits[0, 11] = 10.0
            logits[1, 14] = 10.0
            grammars = [BaseGrammarObject(), None]
        else:
            # Distinct logits that would pick [2, 3] if sampled locally.
            logits[0, 2] = 10.0
            logits[1, 3] = 10.0
            grammars = [FollowerGrammarProxy(), None]
        sampling_info = SimpleNamespace(
            grammars=grammars,
            sampling_mask_batch_indices=None,
            sampling_support_logprobs_capture_indices=None,
            facts=SimpleNamespace(all_greedy=True),
        )
        positions = torch.tensor([0, 0], dtype=torch.int32)

        def _forbid_argmax(_logits):
            raise AssertionError("Follower proxy must not execute local sampling")

        if rank == 0:
            out_i64 = sampler.forward(
                LogitsProcessorOutput(next_token_logits=logits.clone()),
                sampling_info,
                return_logprob=False,
                top_logprobs_nums=[0, 0],
                token_ids_logprobs=[None, None],
                positions=positions,
            )
        else:
            with patch(
                "sglang.srt.layers.sampler.sampler_argmax", side_effect=_forbid_argmax
            ):
                out_i64 = sampler.forward(
                    LogitsProcessorOutput(next_token_logits=logits.clone()),
                    sampling_info,
                    return_logprob=False,
                    top_logprobs_nums=[0, 0],
                    token_ids_logprobs=[None, None],
                    positions=positions,
                )
        assert out_i64.dtype == torch.int64
        assert out_i64.tolist() == [11, 14], f"rank {rank} got {out_i64.tolist()}"

        # Simulate int32 backend (FlashInfer / AITER / Ascend) on leader vs int64 follower buffer.
        if rank == 0:
            with patch(
                "sglang.srt.layers.sampler.sampler_argmax",
                side_effect=lambda x: torch.argmax(x, dim=-1).to(torch.int32),
            ):
                out_i32_norm = sampler.forward(
                    LogitsProcessorOutput(next_token_logits=logits.clone()),
                    sampling_info,
                    return_logprob=False,
                    top_logprobs_nums=[0, 0],
                    token_ids_logprobs=[None, None],
                    positions=positions,
                )
        else:
            with patch(
                "sglang.srt.layers.sampler.sampler_argmax", side_effect=_forbid_argmax
            ):
                out_i32_norm = sampler.forward(
                    LogitsProcessorOutput(next_token_logits=logits.clone()),
                    sampling_info,
                    return_logprob=False,
                    top_logprobs_nums=[0, 0],
                    token_ids_logprobs=[None, None],
                    positions=positions,
                )
        assert out_i32_norm.dtype == torch.int64
        assert out_i32_norm.tolist() == [11, 14]

        # 3. Sampling-mask status broadcast with grammar vs all_reduce(MAX) without grammar.
        tokens = torch.tensor([0], dtype=torch.int64)
        weights = torch.zeros((1, 16), dtype=torch.float32)
        if rank == 0:
            weights[0, :2] = 0.5  # 2 <= sampling_mask_max_tokens (4) -> OK
        else:
            weights[0, :8] = 0.125  # 8 > 4 -> locally OVERFLOW (unmasked follower)
        capture = _SamplingMaskCapture(
            weights=weights,
            token_ids=None,
            selected_weight=None,
            batch_rows=torch.tensor([0], dtype=torch.int64),
        )
        mask_grammar = sampler._build_sampling_mask_output(
            tokens, capture, None, broadcast_tp_status=True
        )
        assert mask_grammar.statuses.tolist() == [int(SamplingMaskStatus.OK)]

        mask_no_grammar = sampler._build_sampling_mask_output(
            tokens, capture, None, broadcast_tp_status=False
        )
        assert mask_no_grammar.statuses.tolist() == [int(SamplingMaskStatus.OVERFLOW)]

        # 4. Non-greedy unseeded grammar draws must NOT drift the shared default RNG:
        # consecutive grammar steps advance randomness independently while a following
        # plain non-greedy step (with SYNC_TOKEN_IDS_ACROSS_TP=False, no broadcast)
        # still draws identical tokens across TP ranks.
        torch.manual_seed(2026)
        ng_batch, ng_vocab = 8, 128
        ng_logits = torch.zeros((ng_batch, ng_vocab), dtype=torch.float32)
        if rank == 0:
            ng_logits[:, :64] = -1e9  # leader grammar masks lower half
            ng_grammars = [BaseGrammarObject()] * ng_batch
        else:
            ng_grammars = [FollowerGrammarProxy()] * ng_batch
        ng_info = SimpleNamespace(
            grammars=ng_grammars,
            temperatures=torch.ones((ng_batch, 1), dtype=torch.float32),
            sampling_seeds=None,
            sampling_mask_batch_indices=None,
            sampling_support_logprobs_capture_indices=None,
            facts=SimpleNamespace(all_greedy=False, truncates=False),
        )
        ng_positions = torch.zeros((ng_batch,), dtype=torch.int32)
        ng_step1 = sampler.forward(
            LogitsProcessorOutput(next_token_logits=ng_logits.clone()),
            ng_info,
            return_logprob=False,
            top_logprobs_nums=[0] * ng_batch,
            token_ids_logprobs=[None] * ng_batch,
            positions=ng_positions,
        )
        ng_step2 = sampler.forward(
            LogitsProcessorOutput(next_token_logits=ng_logits.clone()),
            ng_info,
            return_logprob=False,
            top_logprobs_nums=[0] * ng_batch,
            token_ids_logprobs=[None] * ng_batch,
            positions=ng_positions,
        )
        assert all(64 <= t < ng_vocab for t in ng_step1.tolist())
        assert all(64 <= t < ng_vocab for t in ng_step2.tolist())
        assert ng_step1.tolist() != ng_step2.tolist(), (
            "Consecutive grammar draws must advance their isolated RNG stream"
        )
        # Verify both ranks agreed on each grammar step.
        gathered_steps = [None, None]
        dist.all_gather_object(gathered_steps, (ng_step1.tolist(), ng_step2.tolist()))
        assert gathered_steps[0] == gathered_steps[1]

        # 5. return_logprob=True with FollowerGrammarProxy: follower runs local path
        # without crashing, both ranks agree on broadcasted token IDs, leader emits
        # valid logprobs, and the shared default RNG STILL stays identical across ranks.
        lp_out_obj = LogitsProcessorOutput(next_token_logits=ng_logits.clone())
        lp_tokens = sampler.forward(
            lp_out_obj,
            ng_info,
            return_logprob=True,
            top_logprobs_nums=[2] * ng_batch,
            token_ids_logprobs=[None] * ng_batch,
            positions=ng_positions,
        )
        assert all(64 <= t < ng_vocab for t in lp_tokens.tolist())
        assert lp_out_obj.next_token_logprobs is not None
        assert lp_out_obj.next_token_logprobs.shape == (ng_batch,)
        gathered_lp = [None, None]
        dist.all_gather_object(gathered_lp, lp_tokens.tolist())
        assert gathered_lp[0] == gathered_lp[1]

        # Follow immediately with a plain (non-grammar) non-greedy draw and zero
        # collective sync: both ranks must still draw identical tokens.
        plain_logits = torch.zeros((ng_batch, ng_vocab), dtype=torch.float32)
        plain_info = SimpleNamespace(
            grammars=None,
            temperatures=torch.ones((ng_batch, 1), dtype=torch.float32),
            sampling_seeds=None,
            sampling_mask_batch_indices=None,
            sampling_support_logprobs_capture_indices=None,
            facts=SimpleNamespace(all_greedy=False, truncates=False),
        )
        with patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False):
            plain_tokens = sampler.forward(
                LogitsProcessorOutput(next_token_logits=plain_logits),
                plain_info,
                return_logprob=False,
                top_logprobs_nums=[0] * ng_batch,
                token_ids_logprobs=[None] * ng_batch,
                positions=ng_positions,
            )
        gathered_plain = [None, None]
        dist.all_gather_object(gathered_plain, plain_tokens.tolist())
        assert gathered_plain[0] == gathered_plain[1], (
            f"Plain non-greedy draw diverged across TP ranks: {gathered_plain}"
        )

        # 6. With return_logprob=True, every rank scores the synced token it returns,
        # not its own pre-sync draw: the leader picks 0, the follower would pick 1.
        lp_vocab = 16
        lp_logits = torch.zeros((2, lp_vocab), dtype=torch.float32)
        lp_logits[:, 0 if rank == 0 else 1] = 10.0
        expected_lp = torch.log_softmax(lp_logits, dim=-1)[:, 0]
        follower_grammars = (
            ("grammar", BaseGrammarObject()),
            ("proxy", FollowerGrammarProxy()),
        )
        for case, follower_grammar in follower_grammars:
            grammar = BaseGrammarObject() if rank == 0 else follower_grammar
            greedy_info = SimpleNamespace(
                grammars=[grammar, grammar],
                sampling_mask_batch_indices=None,
                sampling_support_logprobs_capture_indices=None,
                facts=SimpleNamespace(all_greedy=True),
            )
            scored = LogitsProcessorOutput(next_token_logits=lp_logits.clone())
            scored_ids = sampler.forward(
                scored,
                greedy_info,
                return_logprob=True,
                top_logprobs_nums=[0, 0],
                token_ids_logprobs=[None, None],
                positions=torch.zeros((2,), dtype=torch.int32),
            )
            assert scored_ids.tolist() == [0, 0], f"{case} rank {rank}: {scored_ids}"
            assert torch.allclose(scored.next_token_logprobs, expected_lp), (
                f"{case} rank {rank} scored {scored.next_token_logprobs}, "
                f"expected token 0 logprob {expected_lp}"
            )
        dist.barrier()
    finally:
        reset_context()
        dist.destroy_process_group()


def _four_rank_dp_attn_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        g0 = dist.new_group([0, 1], backend="gloo")
        g1 = dist.new_group([2, 3], backend="gloo")
        own_group = g0 if rank < 2 else g1
        first_rank = 0 if rank < 2 else 2

        sampler = _make_real_sampler(
            own_group, first_rank=first_rank, rank=rank, dp_attention=True
        )
        per_rank = {
            0: [9, 8],
            1: [1, 2],
            2: [7, 6],
            3: [0, 3],
        }
        ids = torch.tensor(per_rank[rank], dtype=torch.int64)
        sampler._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        expected = [9, 8] if rank < 2 else [7, 6]
        assert ids.tolist() == expected, f"rank {rank} got {ids.tolist()}"

        # Verify Sampler.__new__ fallback on non-zero first_rank subgroup too.
        ids2 = torch.tensor(per_rank[rank], dtype=torch.int64)
        _sampler(own_group)._sync_token_ids_across_tp(ids2, _GRAMMAR_BATCH)
        assert ids2.tolist() == expected, f"rank {rank} fallback got {ids2.tolist()}"
        dist.barrier()
    finally:
        reset_context()
        dist.destroy_process_group()


class TestSamplerTokenIdSync(CustomTestCase):
    def test_two_rank_broadcast_proxy_skip_and_sampling_mask_status(self):
        with tempfile.TemporaryDirectory(prefix="sampler-tp-sync-") as folder:
            mp.spawn(
                _two_rank_worker,
                args=(str(Path(folder) / "rdzv"),),
                nprocs=2,
                join=True,
            )

    def test_dp_attention_subgroups_broadcast_from_each_group_leader(self):
        with tempfile.TemporaryDirectory(prefix="sampler-dp-tp-sync-") as folder:
            mp.spawn(
                _four_rank_dp_attn_worker,
                args=(str(Path(folder) / "rdzv"),),
                nprocs=4,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
