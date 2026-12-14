"""TP4 column-split finalize + all-reduce (gfx950) bitwise parity across M=1..1024,
skewed routing, -0.0 sentinels, run_a4w4_allreduce, and mixed-M HIP-graph replay.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: gfx950 HIP IPC over 4 GPUs
register_amd_ci(est_time=90, suite="base-c-test-large-8-gpu-amd-mi35x")

WORLD = 4


def _make_inputs(m, rank, dev, seed=1234, mode="random"):
    g = torch.Generator(device=dev).manual_seed(seed + rank * 1000)
    gs = torch.Generator(device=dev).manual_seed(seed)

    gamma = torch.randn((4096,), dtype=torch.bfloat16, device=dev, generator=gs) * 0.5
    scores = torch.rand((m, 8), dtype=torch.float32, device=dev, generator=gs)
    if mode == "random":
        y = (
            torch.randn((m * 8, 4096), dtype=torch.bfloat16, device=dev, generator=g)
            * 1.5
        )
        ids = (
            torch.rand((m, 256), dtype=torch.float32, device=dev, generator=gs)
            .topk(8, dim=-1)
            .indices.to(torch.int32)
            .contiguous()
        )
    elif mode == "all_rank0":
        y = (
            torch.randn((m * 8, 4096), dtype=torch.bfloat16, device=dev, generator=g)
            * 1.5
        )
        ids = torch.randint(0, 64, (m, 8), dtype=torch.int32, device=dev, generator=gs)
    elif mode == "all_rank3":
        y = (
            torch.randn((m * 8, 4096), dtype=torch.bfloat16, device=dev, generator=g)
            * 1.5
        )
        ids = torch.randint(
            192, 256, (m, 8), dtype=torch.int32, device=dev, generator=gs
        )
    elif mode == "neg_zero":
        y = (
            torch.randn((m * 8, 4096), dtype=torch.bfloat16, device=dev, generator=g)
            * 1.5
        )
        yu = y.view(torch.uint16)
        yu[:, ::5] = 0x8000
        yu[0, :] = 0x8000
        gamma = torch.full((4096,), -0.0, dtype=torch.bfloat16, device=dev)
        gamma[::2] = 0.25
        scores[0, :] = -0.0
        ids = (
            torch.rand((m, 256), dtype=torch.float32, device=dev, generator=gs)
            .topk(8, dim=-1)
            .indices.to(torch.int32)
            .contiguous()
        )
    elif mode == "all_zero":
        y = torch.zeros((m * 8, 4096), dtype=torch.bfloat16, device=dev)
        ids = (
            torch.rand((m, 256), dtype=torch.float32, device=dev, generator=gs)
            .topk(8, dim=-1)
            .indices.to(torch.int32)
            .contiguous()
        )
    elif mode == "large":
        y = (
            torch.randn((m * 8, 4096), dtype=torch.bfloat16, device=dev, generator=g)
            * 500.0
        )
        ids = (
            torch.rand((m, 256), dtype=torch.float32, device=dev, generator=gs)
            .topk(8, dim=-1)
            .indices.to(torch.int32)
            .contiguous()
        )
    else:
        raise ValueError(mode)
    return y, gamma, scores, ids


def _bitwise_diffs(a, b):
    a_u16 = a.view(torch.uint16).int()
    b_u16 = b.view(torch.uint16).int()
    a_u16 = torch.where(a_u16 == 0x8000, torch.zeros_like(a_u16), a_u16)
    b_u16 = torch.where(b_u16 == 0x8000, torch.zeros_like(b_u16), b_u16)
    return int((a_u16 != b_u16).sum().item())


def _all_ranks_equal(t):
    parts = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(parts, t)
    return sum(
        int((parts[0].view(torch.uint16) != parts[r].view(torch.uint16)).sum().item())
        for r in range(1, WORLD)
    )


def _worker(rank, port):
    from sglang.srt.rocm_muse_spark.finalize_allreduce import (
        MuseFinalizeAllreduce,
        run_a4w4_allreduce,
    )
    from sglang.srt.rocm_muse_spark.mxfp4_moe import (
        _finalize_per_slot,
        prepare_a4w4_weights,
        run_a4w4,
    )

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    try:
        cpu_group = dist.new_group(backend="gloo")
        op = MuseFinalizeAllreduce(cpu_group, dev, max_rows=1024, tp4_cols=True)
        assert op.tp4_cols and op.max_rows == 1024
        assert op.applies(1) and op.applies(1024) and not op.applies(1025)

        def ref_rank_order(y, gamma, scores, ids):
            part = _finalize_per_slot(y, gamma, scores, ids, rank * 64, 64, 1e-6, 1.0)
            parts = [torch.empty_like(part) for _ in range(WORLD)]
            dist.all_gather(parts, part)
            acc = parts[0].float()
            for r in range(1, WORLD):
                acc = acc + parts[r].float()
            return acc.to(torch.bfloat16)

        # 1. Sweep M = 1..1024 (1-shot M<=32 and 2-stage M>32, including non-multiples of 4)
        for m in (1, 7, 8, 16, 24, 32, 33, 48, 64, 128, 256, 512, 640, 1024):
            y, gamma, scores, ids = _make_inputs(m, rank, dev, seed=100 + m)
            ref = ref_rank_order(y, gamma, scores, ids)
            out = op(y, gamma, scores, ids, rank * 64, 64, 1e-6, 1.0)
            torch.cuda.synchronize()
            assert _bitwise_diffs(out, ref) == 0, f"mismatch at M={m}"
            assert _all_ranks_equal(out) == 0, f"cross-rank mismatch at M={m}"

        # 2. Skewed routing, -0.0 sentinel, zeros, and large magnitudes
        for mode in ("all_rank0", "all_rank3", "neg_zero", "all_zero", "large"):
            for m in (16, 64, 640):
                y, gamma, scores, ids = _make_inputs(
                    m, rank, dev, seed=500 + m, mode=mode
                )
                ref = ref_rank_order(y, gamma, scores, ids)
                out = op(y, gamma, scores, ids, rank * 64, 64, 1e-6, 1.0)
                torch.cuda.synchronize()
                assert _bitwise_diffs(out, ref) == 0, f"mismatch {mode} M={m}"
                assert _all_ranks_equal(out) == 0, f"cross-rank mismatch {mode} M={m}"

        # 3. run_a4w4_allreduce E2E parity at M = 640
        e_local, h, inter = 64, 4096, 2048
        gw = torch.Generator(device=dev).manual_seed(777 + rank * 97)
        experts = SimpleNamespace(
            num_local_experts=e_local,
            expert_hidden_size=h,
            intermediate_size=inter,
            w13_weight=torch.nn.Parameter(
                torch.randint(
                    0,
                    256,
                    (e_local, 2 * inter, h // 2),
                    dtype=torch.uint8,
                    device=dev,
                    generator=gw,
                ),
                requires_grad=False,
            ),
            w2_weight=torch.nn.Parameter(
                torch.randint(
                    0,
                    256,
                    (e_local, h, inter // 2),
                    dtype=torch.uint8,
                    device=dev,
                    generator=gw,
                ),
                requires_grad=False,
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.randint(
                    120,
                    128,
                    (e_local, 2 * inter, h // 32),
                    dtype=torch.uint8,
                    device=dev,
                    generator=gw,
                ),
                requires_grad=False,
            ),
            w2_weight_scale=torch.nn.Parameter(
                torch.randint(
                    120,
                    128,
                    (e_local, h, inter // 32),
                    dtype=torch.uint8,
                    device=dev,
                    generator=gw,
                ),
                requires_grad=False,
            ),
            native_dropped=False,
        )
        prepare_a4w4_weights(experts, keep_native=False)
        m = 640
        gs = torch.Generator(device=dev).manual_seed(9640)
        x = torch.randn((m, h), dtype=torch.bfloat16, device=dev, generator=gs) * 0.5
        gamma = torch.randn((h,), dtype=torch.bfloat16, device=dev, generator=gs) * 0.5
        scores = torch.rand((m, 8), dtype=torch.float32, device=dev, generator=gs)
        ids = (
            torch.rand((m, 256), dtype=torch.float32, device=dev, generator=gs)
            .topk(8, dim=-1)
            .indices.to(torch.int32)
            .contiguous()
        )
        part_ref = run_a4w4(x, scores, ids, experts, rank * 64, gamma, 1e-6, 1.0)
        parts = [torch.empty_like(part_ref) for _ in range(WORLD)]
        dist.all_gather(parts, part_ref)
        acc = parts[0].float()
        for r in range(1, WORLD):
            acc = acc + parts[r].float()
        ref = acc.to(torch.bfloat16)
        out = run_a4w4_allreduce(
            op, x, scores, ids, experts, rank * 64, gamma, 1e-6, 1.0
        )
        torch.cuda.synchronize()
        assert _bitwise_diffs(out, ref) == 0
        assert _all_ranks_equal(out) == 0

        # 4. Mixed-M HIP-graph replay with rotating inputs and arrival skew
        stress_ms = (16, 48, 64, 256, 512, 640, 1024)
        graphs, static_in, static_out, rot_inputs, rot_refs = {}, {}, {}, {}, {}
        for m in stress_ms:
            rot_inputs[m] = [
                _make_inputs(m, rank, dev, seed=2000 + m * 10 + s) for s in range(3)
            ]
            rot_refs[m] = [ref_rank_order(*rot_inputs[m][s]) for s in range(3)]
            y0, g0, sc0, id0 = [t.clone() for t in rot_inputs[m][0]]
            static_in[m] = (y0, g0, sc0, id0)
            _ = op(y0, g0, sc0, id0, rank * 64, 64, 1e-6, 1.0)
            torch.cuda.synchronize()
            dist.barrier()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                out_buf = op(y0, g0, sc0, id0, rank * 64, 64, 1e-6, 1.0)
            graphs[m] = cg
            static_out[m] = out_buf
        torch.cuda.synchronize()
        dist.barrier()

        skew_a = torch.randn((512, 4096), dtype=torch.bfloat16, device=dev)
        skew_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        for step in range(210):
            m = stress_ms[step % len(stress_ms)]
            rot = (step // len(stress_ms)) % 3
            do_check = (step % 21 == 0) or (step >= 203)
            if do_check or step < 21:
                for dst, src in zip(static_in[m], rot_inputs[m][rot]):
                    dst.copy_(src)
            if rank == 0 and (step % 13 == 0):
                _ = torch.mm(skew_a, skew_b)
            graphs[m].replay()
            if do_check:
                torch.cuda.synchronize()
                assert _bitwise_diffs(static_out[m], rot_refs[m][rot]) == 0
                assert _all_ranks_equal(static_out[m]) == 0
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(
    is_hip() and is_gfx95_supported() and torch.cuda.device_count() >= WORLD,
    "requires 4 gfx950 GPUs",
)
class TestMuseTp4ColsFinalizeAr(CustomTestCase):
    def test_tp4_cols_finalize_allreduce(self):
        mp.spawn(_worker, args=(get_open_port(),), nprocs=WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
