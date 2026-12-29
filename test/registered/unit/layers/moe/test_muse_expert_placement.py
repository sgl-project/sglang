"""The gfx942 form of Muse Spark's expert placement: one placement, from the prefill rows alone."""

import copy
import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

EXPERTS, RANKS, HIDDEN, TOPK = 16, 2, 8, 2


def _moe(rank: int, preshuffled: bool):
    """One rank's half of a small MoE; both ranks draw the same weights."""
    gen = torch.Generator().manual_seed(0)
    n = EXPERTS // RANKS
    w13 = torch.randint(0, 255, (EXPERTS, 4, HIDDEN), generator=gen).to(torch.uint8)
    w2 = torch.randint(0, 255, (EXPERTS, 2, HIDDEN), generator=gen).to(torch.uint8)
    local = slice(rank * n, (rank + 1) * n)
    w13, w2 = w13[local].clone(), w2[local].clone()
    empty = torch.empty(0, dtype=torch.uint8)
    if preshuffled:
        experts = SimpleNamespace(
            a4w4_weights=(w13, w2),
            native_dropped=True,
            w13_weight=empty,
            w2_weight=empty,
        )
    else:
        experts = SimpleNamespace(w13_weight=w13, w2_weight=w2)
    router = torch.randn(HIDDEN, EXPERTS, generator=gen)
    # The first rank's experts draw most of the rows.
    bias = torch.linspace(4.0, -4.0, EXPERTS)
    return SimpleNamespace(
        experts=experts,
        num_local_experts=n,
        router=SimpleNamespace(weight=router),
        expert_bias=bias,
        expert_load=torch.zeros(EXPERTS, dtype=torch.int32),
        expert_load_verify=None,
    )


def _forward(moe, rank: int, x: torch.Tensor) -> torch.Tensor:
    ids = (x @ moe.router.weight + moe.expert_bias).topk(TOPK, dim=-1).indices
    if moe.expert_load is not None:
        flat = ids.reshape(-1)
        moe.expert_load.index_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    weights = getattr(moe.experts, "a4w4_weights", None) or (
        moe.experts.w13_weight,
        moe.experts.w2_weight,
    )
    n = moe.num_local_experts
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


def _run_rank(rank: int, port: int, preshuffled: bool):
    from sglang.srt.rocm_muse_spark import expert_placement as ep

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=RANKS
    )
    group = SimpleNamespace(
        rank_in_group=rank, ranks=list(range(RANKS)), device_group=None
    )
    parallel = SimpleNamespace(tp_group=group, attn_dp_size=1)
    x = torch.randn(256, HIDDEN, generator=torch.Generator().manual_seed(1))
    with (
        mock.patch.object(ep, "get_parallel", lambda: parallel),
        mock.patch.object(torch.cuda, "synchronize", lambda: None),
    ):
        moe = _moe(rank, preshuffled)
        placement = ep.ExpertPlacement([moe], prefill_only=True)
        placement.on_forward_end(_batch(1))  # warmup: counts dropped
        before = _forward(moe, rank, x)
        n = moe.num_local_experts
        load = moe.expert_load.reshape(RANKS, n).sum(1)
        weight = copy.deepcopy(moe.router.weight)
        address = moe.router.weight.data_ptr()

        # Decode steps and short prefills never trigger it.
        placement.on_forward_end(_batch(1 << 20, ForwardMode.DECODE))
        placement.on_forward_end(_batch(ep.SP_MIN_TOKENS - 1))
        assert not placement.done and torch.equal(moe.router.weight, weight)

        placement.on_forward_end(_batch(ep.MIN_TOKENS))
        assert placement.done and moe.expert_load is None
        assert not torch.equal(moe.router.weight, weight)
        assert moe.router.weight.data_ptr() == address

        assert torch.equal(_forward(moe, rank, x), before)
        moe.expert_load = torch.zeros(EXPERTS, dtype=torch.int32)
        _forward(moe, rank, x)
        after = moe.expert_load.reshape(RANKS, n).sum(1)
        assert after.max() < load.max(), (load, after)

        # Done: a verify batch as wide as the gfx1250 form waits for changes nothing.
        weight = copy.deepcopy(moe.router.weight)
        placement.on_forward_end(_batch(1 << 20, ForwardMode.TARGET_VERIFY))
        assert torch.equal(moe.router.weight, weight)
    dist.destroy_process_group()


class TestMuseExpertPlacementPrefillOnly(CustomTestCase):
    def _run(self, preshuffled: bool):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        fork_ranks(_run_rank, args=(port, preshuffled), nprocs=RANKS)

    def test_same_output_stored_layout(self):
        self._run(False)

    def test_same_output_preshuffled_layout(self):
        self._run(True)


if __name__ == "__main__":
    unittest.main()
