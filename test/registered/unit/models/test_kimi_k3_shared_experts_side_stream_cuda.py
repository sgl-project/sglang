"""Kimi-K3 attention-TP shared experts on a side stream: the result matches
the serial order, eagerly and under CUDA graph capture with changed-input
replay, and the side-stream collectives never run beside MegaMoE.

One process emulates an attention-TP group of _N ranks: the K3 SP all-gather
and reduce-scatter are replaced by single-GPU maps over the same row counts,
and MegaMoE by a stub. Each stub spins first (torch.cuda._sleep), so a missing
cross-stream wait shows up as a wrong result or an out-of-order stamp."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.communication import k3_sp_collective
from sglang.srt.models.kimi_k3 import KimiK3MoE, _add3
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

_N = 4  # emulated attention-TP size
_H = 256
_LATENT = 64
_SHARED_I = 128  # this rank's 1/_N of the shared intermediate size
_SPIN = 1 << 21  # cycles, ~1 ms
_PEER_SCALES = (1.0, -0.5, 0.25, 2.0)  # stand-ins for the other ranks' rows

# Stamp slots: the order the stubs reach their marked points.
_AG_END, _MEGA_START, _MEGA_END, _RS_START, _RS_END = range(5)


class _Stamps:
    def __init__(self):
        self.clock = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.log = torch.full((5,), -1, dtype=torch.int64, device="cuda")

    def reset(self):
        self.clock.zero_()
        self.log.fill_(-1)

    def mark(self, slot: int):
        self.log[slot : slot + 1].copy_(self.clock)
        self.clock.add_(1)


def _weights(seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return (
            torch.randn(*shape, generator=gen, device="cuda", dtype=torch.float32)
            .mul(shape[-1] ** -0.5)
            .to(torch.bfloat16)
        )

    return SimpleNamespace(
        gate_up=randn(2 * _SHARED_I, _H),
        down=randn(_H, _SHARED_I),
        router=randn(8, _H),
        latent_down=randn(_LATENT, _H),
        latent_up=randn(_H, _LATENT),
    )


def _shared_mlp(w, x):
    gate, up = F.linear(x, w.gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, w.down)


def _all_gather(x):
    """[T, H] -> [_N * T, H], this rank's rows first."""
    return torch.cat([x * s for s in _PEER_SCALES])


def _reduce_scatter(y):
    """[_N * T, H] -> [T, H]; reads every row of the partial sums."""
    return y.view(_N, -1, y.shape[-1]).sum(0)


def _routed(w, x, topk_weights):
    return F.linear(x, w.latent_down) * topk_weights.sum(-1, keepdim=True)


def _make_owner(w, stamps: _Stamps, *, merged_front: bool):
    def topk_weights(x):
        return F.linear(x, w.router).float().softmax(-1).topk(2).values

    def shared_experts(x):
        torch.cuda._sleep(_SPIN)  # a slow side stream
        return _shared_mlp(w, x)

    def forward_mega_experts(routed_input, topk_output, *, valid_token_count=None):
        stamps.mark(_MEGA_START)
        torch.cuda._sleep(_SPIN)  # a slow main stream
        out = routed_input * topk_output.sum(-1, keepdim=True).to(routed_input.dtype)
        stamps.mark(_MEGA_END)
        return out

    owner = SimpleNamespace(
        _se_stream=torch.cuda.Stream(),
        _shared_experts_tp_group=SimpleNamespace(world_size=_N),
        layer_idx=0,
        shared_experts=shared_experts,
        _ep_front_overlap=lambda x: None,
        gate=lambda x: F.linear(x, w.router).float(),
        topk=lambda x, logits: logits.softmax(-1).topk(2).values,
        routed_expert_down_proj=lambda x: (F.linear(x, w.latent_down), None),
        _forward_mega_experts=forward_mega_experts,
        _reduce_latent=lambda latent: latent * 0.5,
        routed_expert_up_proj=lambda latent: (F.linear(latent, w.latent_up), None),
    )
    if merged_front:
        owner._ep_front = lambda x: (topk_weights(x), F.linear(x, w.latent_down))
    else:
        owner._ep_front = lambda x: None
    return owner


def _serial(w, x, prefix_sum):
    """The same layer with every step in program order on one stream."""
    shared = _reduce_scatter(_shared_mlp(w, _all_gather(x)))
    topk = F.linear(x, w.router).float().softmax(-1).topk(2).values
    routed = F.linear(x, w.latent_down)
    expert = routed * topk.sum(-1, keepdim=True).to(routed.dtype)
    out = F.linear(expert * 0.5, w.latent_up)
    return _add3(out, shared, prefix_sum)


def _patched_collectives(stamps: _Stamps):
    def all_gather(x):
        torch.cuda._sleep(_SPIN)
        out = _all_gather(x)
        stamps.mark(_AG_END)
        return out

    def reduce_scatter_res(y, residual):
        assert residual is None
        stamps.mark(_RS_START)
        torch.cuda._sleep(_SPIN)
        out = _reduce_scatter(y)
        stamps.mark(_RS_END)
        return out

    return (
        patch.object(k3_sp_collective, "all_gather", all_gather),
        patch.object(k3_sp_collective, "reduce_scatter_res", reduce_scatter_res),
    )


class TestKimiK3SharedExpertsSideStream(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")

    def setUp(self):
        self.w = _weights(0)
        self.stamps = _Stamps()
        ag, rs = _patched_collectives(self.stamps)
        for p in (ag, rs):
            p.start()
            self.addCleanup(p.stop)

    def _inputs(self, rows: int, with_prefix_sum: bool):
        x = torch.empty(rows, _H, device="cuda", dtype=torch.bfloat16)
        prefix = (
            torch.empty(rows, _H, device="cuda", dtype=torch.bfloat16)
            if with_prefix_sum
            else None
        )
        return x, prefix

    def _refill(self, x, prefix):
        # A late write on the main stream: a side stream that does not wait
        # for it reads the previous input.
        torch.cuda._sleep(2 * _SPIN)
        x.normal_(std=0.5)
        if prefix is not None:
            prefix.normal_(std=0.5)

    def _check_order(self):
        log = self.stamps.log.tolist()
        self.assertNotIn(-1, log, log)
        # MegaMoE launches only after the all-gather is done, and the
        # reduce-scatter starts only after MegaMoE is done.
        self.assertLess(log[_AG_END], log[_MEGA_START], log)
        self.assertLess(log[_MEGA_END], log[_RS_START], log)
        self.assertLess(log[_RS_START], log[_RS_END], log)

    def test_eager_matches_serial(self):
        forward = KimiK3MoE._forward_unfused_se_side_stream
        for merged_front in (True, False):
            owner = _make_owner(self.w, self.stamps, merged_front=merged_front)
            for rows in (1, 7, 64):
                for with_prefix_sum in (False, True):
                    with self.subTest(
                        merged_front=merged_front,
                        rows=rows,
                        prefix_sum=with_prefix_sum,
                    ):
                        x, prefix = self._inputs(rows, with_prefix_sum)
                        self._refill(x, prefix)
                        self.stamps.reset()
                        out = forward(owner, x, prefix_sum=prefix)
                        torch.cuda.synchronize()
                        self._check_order()
                        self.assertTrue(torch.equal(out, _serial(self.w, x, prefix)))

    def test_capture_replay_matches_serial(self):
        forward = KimiK3MoE._forward_unfused_se_side_stream
        for merged_front in (True, False):
            for rows, with_prefix_sum in ((1, True), (7, False), (64, True)):
                with self.subTest(
                    merged_front=merged_front, rows=rows, prefix_sum=with_prefix_sum
                ):
                    owner = _make_owner(self.w, self.stamps, merged_front=merged_front)
                    x, prefix = self._inputs(rows, with_prefix_sum)
                    self._refill(x, prefix)
                    # Warm up allocations / JIT outside capture.
                    forward(owner, x, prefix_sum=prefix)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = forward(owner, x, prefix_sum=prefix)
                    for _ in range(3):
                        # Changed inputs expose stale reads or missing waits.
                        self._refill(x, prefix)
                        self.stamps.reset()
                        graph.replay()
                        torch.cuda.synchronize()
                        self._check_order()
                        self.assertTrue(
                            torch.equal(captured, _serial(self.w, x, prefix))
                        )

    def test_refused_collective_raises(self):
        owner = _make_owner(self.w, self.stamps, merged_front=True)
        x, _ = self._inputs(4, False)
        self._refill(x, None)
        for name in ("all_gather", "reduce_scatter_res"):
            with (
                self.subTest(collective=name),
                patch.object(k3_sp_collective, name, lambda *args: None),
                self.assertRaisesRegex(RuntimeError, "refused a covered batch"),
            ):
                KimiK3MoE._forward_unfused_se_side_stream(owner, x, prefix_sum=None)
            torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
