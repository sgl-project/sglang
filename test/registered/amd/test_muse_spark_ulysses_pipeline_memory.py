"""The pipelined Ulysses all-to-alls of the ROCm Muse Spark prefill must free their buffers in stream order.

``_ulysses_attention_pipelined`` moves row chunks of the QKV and output all-to-alls on a side stream. When it kept
those buffers alive with ``record_stream`` (and took the output-side receive buffers from the side stream's pool),
the caching allocator could reuse none of them until the side stream had caught up. Long prefills queue many calls
without a host sync, so reserved memory grew with every call until HIP had no room left and the server aborted
(hipErrorLaunchOutOfResources / HSA_STATUS_ERROR_OUT_OF_RESOURCES).

Each rank holds its GPU in a spin kernel, queues ``CALLS`` pipelined calls behind it (the host runs ahead of the GPU,
as in a long prefill) and checks, on 2 and 4 ranks, that the allocator's reserved bytes stay where the first call
left them (growth over all calls below one call's QKV receive buffer; before the fix they grew by every call's
buffers) and that every output is bit-identical to the unchunked path. The FP8 QKV / O projections are the real
ones; attention, q/k norm-rope and the output norm-gate are row-local stand-ins.
"""

import json
import multiprocessing
import types
import unittest

import torch
import torch.distributed as dist

from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: the FP8 Ulysses prefill path is gfx950 (aiter CK FP8 GEMM); the suite's MI35x box has the GPUs
register_amd_ci(est_time=60, suite="base-c-test-large-8-gpu-amd-mi35x")

ROWS = 4096  # token-shard rows per rank: pipelined, two chunks, QKV side skewed
HIDDEN = 2048
Q_SIZE = 512  # this rank's q heads (and output gate) width
KV_SIZE = 128
CALLS = 8  # calls queued behind the stalled GPU
STALL_MS = 2000  # long enough for the host to queue every call first


class _NormGate:
    def quant_fp8_heads_applies(self, heads, gate):
        return False

    def forward(self, heads, gate):
        return (heads.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)


class _Attention:
    q_size = Q_SIZE
    kv_size = KV_SIZE
    _fused_o_norm_gate = _NormGate()

    def qk_norm_rope(self, positions, q, k):
        return q, k

    def attn(self, q, k, v, forward_batch):
        rep = Q_SIZE // KV_SIZE
        mix = q.float() + 0.5 * k.float().repeat(1, rep) - v.float().repeat(1, rep)
        return mix.to(torch.bfloat16)


def _stall(ms):
    """Hold the current stream for about ``ms`` milliseconds; returns an event recorded after the hold."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(1_000_000)
    end.record()
    end.synchronize()
    torch.cuda._sleep(int(1_000_000 * ms / start.elapsed_time(end)))
    held = torch.cuda.Event()
    held.record()
    return held


def _run_pipelined(rank, world, port):
    from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_weight
    from sglang.srt.rocm_muse_spark import sequence_parallel as sp

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    try:
        sp._ULYSSES_PIPELINE = True
        # same weights on every rank
        gen = torch.Generator(device=device).manual_seed(1234)
        width = Q_SIZE + 2 * KV_SIZE + Q_SIZE
        qkv_w = torch.randn((world * width, HIDDEN), device=device, generator=gen)
        o_w = torch.randn((HIDDEN, world * Q_SIZE), device=device, generator=gen)
        attn = _Attention()
        attn.ulysses_qkv_weight = attn.ulysses_o_weight = None
        attn.ulysses_qkv_fp8 = quantize_weight((qkv_w * 0.02).to(torch.bfloat16))
        attn.ulysses_o_fp8 = quantize_weight((o_w * 0.02).to(torch.bfloat16))
        del qkv_w, o_w
        gen = torch.Generator(device=device).manual_seed(99 + rank)  # this rank's shard
        x = torch.randn((ROWS, HIDDEN), device=device, generator=gen).to(torch.bfloat16)
        shape = sp.SPShape(num_tokens=world * ROWS - 5, padded=world * ROWS)
        positions = torch.arange(shape.num_tokens, device=device)
        group = types.SimpleNamespace(
            world_size=world, rank_in_group=rank, device_group=dist.group.WORLD
        )
        plan = sp._ulysses_chunk_plan(attn, ROWS)
        assert plan is not None and len(plan[1]) >= 2, plan

        qkv = sp._qkv_projection(attn, x, None).view(ROWS, world, -1)
        ref = sp._ulysses_attention_local_gate(
            attn, qkv, positions, None, shape, group
        ).view(torch.int16)
        del qkv
        mismatches = torch.zeros((), dtype=torch.int64, device=device)

        def call():
            out = sp._ulysses_attention_pipelined(
                attn, x, None, positions, None, shape, group, plan
            )
            mismatches.add_((out.view(torch.int16) != ref).sum())

        for _ in range(2):  # compile, connect and fill the allocator's pools
            call()
            torch.cuda.synchronize()
        dist.barrier()

        held = _stall(STALL_MS)
        reserved = []
        for _ in range(CALLS):
            call()
            reserved.append(torch.cuda.memory_reserved(device))
        queued_ahead = not held.query()
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()

    # one call's QKV receive buffer; every queued call added more than that before the fix
    bound = world * ROWS * (Q_SIZE + 2 * KV_SIZE) * 2
    result = {
        "rank": rank,
        "world": world,
        "queued_ahead": queued_ahead,
        "reserved_mib": [round(r / 2**20, 1) for r in reserved],
        "mismatches": int(mismatches),
    }
    print("ulysses_pipeline_memory " + json.dumps(result), flush=True)
    assert max(reserved) - reserved[0] < bound, (
        f"rank {rank}: reserved memory grew over {CALLS} queued calls: "
        f"{result['reserved_mib']} MiB"
    )
    assert queued_ahead, f"rank {rank}: the GPU caught up before every call was queued"
    assert result["mismatches"] == 0, (
        f"rank {rank}: {result['mismatches']} values differ from the unchunked path"
    )


class TestMuseSparkUlyssesPipelineMemory(CustomTestCase):
    def _run(self, world):
        self.assertGreaterEqual(torch.cuda.device_count(), world)
        context = multiprocessing.get_context("spawn")
        port = get_open_port()
        procs = [
            context.Process(target=_run_pipelined, args=(rank, world, port))
            for rank in range(world)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=600)
        hung = [proc for proc in procs if proc.is_alive()]
        for proc in hung:
            proc.kill()
        self.assertFalse(hung, "a rank hung")
        self.assertEqual([proc.exitcode for proc in procs], [0] * world)

    def test_reserved_memory_flat_on_two_ranks(self):
        self._run(2)

    def test_reserved_memory_flat_on_four_ranks(self):
        self._run(4)


if __name__ == "__main__":
    unittest.main()
