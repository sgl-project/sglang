"""The gfx942 form of Muse Spark's expert placement: once from the prefill rows, once more with the other batches'."""

import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.rocm_muse_spark import expert_placement as ep
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

EXPERTS, RANKS, HIDDEN, TOPK = 16, 2, 8, 2


def _moe(rank: int, preshuffled: bool):
    """One rank's half of a small MoE; both ranks draw the same weights."""
    gen = torch.Generator().manual_seed(0)
    n = EXPERTS // RANKS
    w13 = torch.randint(0, 255, (EXPERTS, 4, HIDDEN), generator=gen).to(torch.uint8)
    w2 = torch.randint(0, 255, (EXPERTS, 2, HIDDEN), generator=gen).to(torch.uint8)
    local = slice(rank * n, (rank + 1) * n)
    scale = torch.randint(0, 255, (2, EXPERTS, 4), generator=gen).to(torch.uint8)
    w13, w2 = w13[local].clone(), w2[local].clone()
    w13_scale, w2_scale = (s[local].clone() for s in scale)
    empty = torch.empty(0, dtype=torch.uint8)
    if preshuffled:
        experts = SimpleNamespace(
            a4w4_weights=(w13, w2, w13_scale, w2_scale),
            native_dropped=True,
            w13_weight=empty,
            w2_weight=empty,
        )
    else:
        experts = SimpleNamespace(
            w13_weight=w13,
            w2_weight=w2,
            w13_weight_scale=w13_scale,
            w2_weight_scale=w2_scale,
        )
    router = torch.randn(HIDDEN, EXPERTS, generator=gen)
    # The first rank's experts draw most of the rows.
    bias = torch.linspace(4.0, -4.0, EXPERTS)
    return SimpleNamespace(
        experts=experts,
        num_local_experts=n,
        router=SimpleNamespace(weight=router),
        expert_bias=bias,
        expert_load=torch.zeros(EXPERTS, dtype=torch.int32),
        expert_load_verify=torch.zeros(EXPERTS, dtype=torch.int32),
    )


def _forward(moe, rank: int, x: torch.Tensor, prefill: bool = True) -> torch.Tensor:
    ids = (x @ moe.router.weight + moe.expert_bias).topk(TOPK, dim=-1).indices
    n = moe.num_local_experts
    flat = ids.reshape(-1)
    if prefill:
        if moe.expert_load is not None:
            moe.expert_load += torch.bincount(flat, minlength=EXPERTS).int()
    else:  # the finalize kernel: this rank's experts only
        local = flat[flat // n == rank]
        moe.expert_load_verify += torch.bincount(local, minlength=EXPERTS).int()
    weights = getattr(moe.experts, "a4w4_weights", None) or (
        moe.experts.w13_weight,
        moe.experts.w2_weight,
        moe.experts.w13_weight_scale,
        moe.experts.w2_weight_scale,
    )
    out = torch.zeros(x.shape[0], dtype=torch.int64)
    for row, routed in enumerate(ids.tolist()):
        for e in routed:
            if e // n == rank:
                out[row] += sum(
                    int(w[e % n].sum()) * 7**k for k, w in enumerate(weights)
                )
    dist.all_reduce(out)
    return out


def _batch(tokens: int, mode=ForwardMode.EXTEND):
    return SimpleNamespace(input_ids=torch.zeros(tokens), forward_mode=mode)


def _run_rank(rank: int, port: int, preshuffled: bool, prefill_first: bool):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=RANKS
    )
    group = SimpleNamespace(
        rank_in_group=rank, ranks=list(range(RANKS)), device_group=None
    )
    parallel = SimpleNamespace(tp_group=group, attn_dp_size=1)
    gen = torch.Generator().manual_seed(1)
    prompt = torch.randn(256, HIDDEN, generator=gen)
    # Decode rows route differently from the prompt's.
    decode = torch.randn(256, HIDDEN, generator=gen) - 0.7
    with (
        mock.patch.object(ep, "get_parallel", lambda: parallel),
        mock.patch.object(torch.cuda, "synchronize", lambda: None),
    ):
        moe = _moe(rank, preshuffled)
        n = moe.num_local_experts
        placement = ep.ExpertPlacement([moe], local_rows=True)
        placement.on_forward_end(_batch(1))  # warmup: counts dropped
        address = moe.router.weight.data_ptr()

        def heaviest(x):
            ids = (x @ moe.router.weight + moe.expert_bias).topk(TOPK, dim=-1).indices
            return int(torch.bincount(ids.reshape(-1) // n, minlength=RANKS).max())

        want = _forward(moe, rank, prompt), _forward(moe, rank, decode, prefill=False)
        load = heaviest(prompt)
        if prefill_first:
            weight = moe.router.weight.clone()
            placement.on_forward_end(_batch(ep.MIN_TOKENS - 1))
            assert not placement.placed and torch.equal(moe.router.weight, weight)
            placement.on_forward_end(_batch(1 << 13))
            assert placement.placed and not placement.done
            assert heaviest(prompt) < load
            # Its counts follow the experts; the other batches' start again.
            ids = (prompt @ moe.router.weight + moe.expert_bias).topk(TOPK).indices
            counts = torch.bincount(ids.reshape(-1), minlength=EXPERTS)
            assert torch.equal(moe.expert_load, counts.int())
            assert not moe.expert_load_verify.any()
            _forward(moe, rank, decode, prefill=False)
        else:
            moe.expert_load.zero_()

        load = heaviest(decode)
        weight = moe.router.weight.clone()
        placement.on_forward_end(_batch(ep.MIN_VERIFY_ROWS - 1, ForwardMode.DECODE))
        assert not placement.done and torch.equal(moe.router.weight, weight)
        placement.on_forward_end(_batch(1, ForwardMode.TARGET_VERIFY))
        assert placement.done and moe.expert_load is None
        assert heaviest(decode) <= load
        if not prefill_first:
            assert heaviest(decode) < load

        assert moe.router.weight.data_ptr() == address
        assert torch.equal(_forward(moe, rank, prompt), want[0])
        assert torch.equal(_forward(moe, rank, decode, prefill=False), want[1])
    dist.destroy_process_group()


class TestMuseExpertPlacementLocalRows(CustomTestCase):
    def test_output_is_kept(self):
        for preshuffled in (False, True):
            for prefill_first in (False, True):
                with self.subTest(preshuffled=preshuffled, prefill_first=prefill_first):
                    with socket.socket() as s:
                        s.bind(("127.0.0.1", 0))
                        port = s.getsockname()[1]
                    fork_ranks(
                        _run_rank,
                        args=(port, preshuffled, prefill_first),
                        nprocs=RANKS,
                    )


if __name__ == "__main__":
    unittest.main()
