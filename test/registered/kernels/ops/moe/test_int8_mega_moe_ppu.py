"""SM80 INT8 MegaMoE numerics and graph replay on SAIL.

Run directly for one PPU, or use torchrun --standalone --nproc-per-node=2
to exercise remote routes and an idle source rank with active local experts.
"""

import os
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.fp8_mega_moe import SingleRankGroup, record_mega_moe_counts
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=210, suite="extra-test-1-gpu-ppu")

_TOP_K = 8
_ROUTE_SCALE = 2.5
_GATE_UP_SCALE = 0.007
_DOWN_SCALE = 0.009


def _make_experts(count, hidden, intermediate, rank, world, used):
    from sglang.srt.hardware_backend.sail.moe.mega_moe_sm80 import (
        build_sm80_mega_moe_experts_weights,
    )

    # A per-expert seed lets each rank reconstruct its own remote routes
    # without gathering the full banks or allocating them on every device.
    local = count // world
    w1 = torch.empty((local, 2 * intermediate, hidden), device="cuda", dtype=torch.int8)
    w2 = torch.empty((local, hidden, intermediate), device="cuda", dtype=torch.int8)
    raw = {}
    rng = torch.Generator(device="cuda")
    for expert in range(count):
        index = expert - rank * local
        if 0 <= index < local:
            gate_up, down = w1[index], w2[index]
        elif expert in used:
            gate_up, down = torch.empty_like(w1[0]), torch.empty_like(w2[0])
        else:
            continue
        rng.manual_seed(42 + expert)
        gate_up.random_(-32, 32, generator=rng)
        down.random_(-32, 32, generator=rng)
        if expert in used:
            raw[expert] = gate_up.cpu(), down.cpu()

    experts = SimpleNamespace(
        _mega_moe_weights_built=False,
        num_experts=count,
        w13_weight=w1,
        w2_weight=w2,
        w13_weight_scale=torch.full(
            (local, 2 * intermediate, 1), _GATE_UP_SCALE, device="cuda"
        ),
        w2_weight_scale=torch.full((local, hidden, 1), _DOWN_SCALE, device="cuda"),
    )
    build_sm80_mega_moe_experts_weights(experts)
    return experts, raw


def _quantize(rows, nearest_even=False):
    rows = rows.float()
    scales = rows.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127
    scaled = rows / scales
    quantized = scaled.round() if nearest_even else scaled.trunc()
    return quantized.clamp(-128, 127), scales


def _reference(x, ids, weights, raw, limit):
    # Input quantization rounds to nearest-even. The BF16 activation scratch
    # is truncated when requantizing for the down projection.
    xq, xs = _quantize(x.cpu(), nearest_even=True)
    result = torch.zeros_like(xq)
    for expert in ids.unique().tolist():
        token, slot = torch.where(ids == expert)
        w1, w2 = raw[expert]
        gate, up = ((xq[token] @ w1.float().T) * xs[token] * _GATE_UP_SCALE).chunk(
            2, -1
        )
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        aq, scales = _quantize((F.silu(gate) * up).bfloat16())
        output = ((aq @ w2.float().T) * scales * _DOWN_SCALE).bfloat16()
        result.index_add_(0, token, output.float() * weights[token, slot, None])
    return result.bfloat16()


@unittest.skipUnless(
    is_sail() and torch.cuda.is_available(),
    "INT8 MegaMoE requires a SAIL SM80 device",
)
class TestSm80Int8MegaMoeKernel(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        if torch.cuda.get_device_capability() != (8, 0):
            raise unittest.SkipTest("INT8 MegaMoE requires SAIL SM80")

        if not dist.is_initialized():
            if "RANK" in os.environ:
                dist.init_process_group("nccl")
                cls.addClassCleanup(dist.destroy_process_group)
            else:
                group = SingleRankGroup()
                cls.addClassCleanup(group.close)
                group.open()
        cls.group = dist.group.WORLD

        # Large thread pools dominate the CPU reference's small batches.
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_e32_h2048_i256(self):
        self._exercise_geometry(32, 2048, 256)

    def test_e256_h6144_i2048(self):
        self._exercise_geometry(256, 6144, 2048)

    def test_e288_h4096_i2048(self):
        self._exercise_geometry(288, 4096, 2048, limits=(None, 10.0))

    @torch.inference_mode()
    def _exercise_geometry(self, count, hidden, intermediate, limits=(None,)):
        from sglang.srt.hardware_backend.sail.moe import mega_moe
        from sglang.srt.runtime_context import get_parallel

        rank, world = self.group.rank(), self.group.size()
        self.assertEqual(count % world, 0)
        # Straddle the rank boundary. Overlapping windows limit the CPU copy
        # to 16 experts while covering both mixed and all-remote token rows.
        boundary = (rank + 1) * (count // world)
        routes = (
            boundary - _TOP_K // 2 + torch.arange(9)[:, None] + torch.arange(_TOP_K)
        ) % count
        experts, raw = _make_experts(
            count, hidden, intermediate, rank, world, set(routes.flatten().tolist())
        )
        rng = torch.Generator(device="cuda").manual_seed(1234 + rank)
        x = torch.randn((9, hidden), device="cuda", dtype=torch.bfloat16, generator=rng)
        cache = mega_moe._MEGA_MOE_SYMM_BUFFER
        existing = set(cache)
        try:
            with (
                get_parallel().override(
                    moe_ep_group=SimpleNamespace(device_group=self.group)
                ),
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(64),
            ):
                for limit in limits:
                    for rows in (1, 9, 0 if rank == 0 else 7):
                        with self.subTest(rank=rank, rows=rows, limit=limit):
                            self._check_batch(
                                experts,
                                raw,
                                x[:rows].clone(),
                                routes[:rows],
                                intermediate,
                                limit,
                            )
        finally:
            torch.cuda.synchronize()
            for key in list(cache):
                if key not in existing:
                    cache.pop(key).destroy()

    def _check_batch(self, experts, raw, x, ids, intermediate, limit):
        from sglang.srt.hardware_backend.sail.moe import mega_moe

        rows, hidden = x.shape
        routes = ids.cuda()
        weights = torch.full((rows, _TOP_K), 1 / _TOP_K, device="cuda")

        def run(eplb_load_row=None):
            return mega_moe.run_mega_routed_experts(
                experts,
                x,
                routes,
                weights,
                hidden_size=hidden,
                intermediate_size=intermediate,
                top_k=_TOP_K,
                num_tokens=rows,
                routed_scaling_factor=_ROUTE_SCALE,
                activation_clamp=limit,
                eplb_load_row=eplb_load_row,
            )

        if rows:
            expected = _reference(x, ids, weights.cpu() * _ROUTE_SCALE, raw, limit)
        if self.group.size() > 1:
            # The idle rank skips the CPU oracle. Let its peers finish before
            # launching the device-side all-to-all.
            dist.barrier(device_ids=[torch.cuda.current_device()])
        for _ in range(3):
            actual = run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = run()
        graph.replay()
        first_replay = replay.clone()

        # Replaying with different activations catches a stale symmetric buffer.
        # Complete both EP launches before any rank checks its local result.
        x.neg_()
        changed = run()
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(actual.shape, x.shape)
        torch.testing.assert_close(first_replay, actual, rtol=0, atol=0)
        torch.testing.assert_close(replay, changed, rtol=0, atol=0)
        if experts.num_experts == 32:
            # Local receives include peer routes even on an idle source rank.
            counts = (
                torch.bincount(ids.flatten(), minlength=experts.num_experts)
                .int()
                .cuda()
            )
            dist.all_reduce(counts, group=self.group)
            expected_counts = torch.zeros_like(counts)
            rank, world = self.group.rank(), self.group.size()
            expected_counts.chunk(world)[rank].copy_(counts.chunk(world)[rank])
            moe = SimpleNamespace(experts=experts, num_fused_shared_experts=0)
            with record_mega_moe_counts(self.group, experts.num_experts) as recorder:
                local_row = mega_moe._local_eplb_load_row(moe)
                self.assertIsNotNone(local_row)
                counted = run(local_row)
                torch.testing.assert_close(counted, changed, rtol=0, atol=0)
                torch.testing.assert_close(
                    recorder.get_current_pass_count_buffer(), expected_counts
                )
        if rows:
            error = (actual.cpu().float() - expected.float()).abs().mean()
            self.assertLess((error / expected.float().abs().mean()).item(), 0.05)
            self.assertFalse(torch.equal(changed, actual))


if __name__ == "__main__":
    unittest.main()
