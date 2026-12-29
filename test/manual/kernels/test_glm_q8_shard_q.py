"""Check single/dual-bank attention after exchanging query rows and output heads.

Run with torchrun --standalone --nproc-per-node=8 on an SM90 NVLink node.
Set PYTHONPATH=python:test/registered/kernels/ops/attention from the repo root.
"""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from test_q8kv8_dsa_nope_bf16_prefill import SM_SCALE
from test_q8kv8_dsa_nope_bf16_prefill import _make_backend as make_backend
from test_q8kv8_dsa_nope_bf16_prefill import _torch_reference

from sglang.srt.layers.attention.dsa.glm_q8_shard_q import (
    GlmQ8ShardQ,
    node_local_attention_group,
)
from sglang.test.kernels.dsa_k_cache_reference import _quantize_k_cache_ref


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    coordinator = SimpleNamespace(
        device_group=dist.group.WORLD,
        cpu_group=dist.new_group(backend="gloo"),
        world_size=world,
        rank_in_group=rank,
        ranks=list(range(world)),
    )
    group = node_local_attention_group(coordinator)
    assert node_local_attention_group(coordinator) is group
    shard = GlmQ8ShardQ(group, min_rows=1)
    assert shard.exchange is not None
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
        attn_cp_metadata=None,
    )
    # Empty shards, uneven rows, both banks, packed KV, and per-rank Top-K order.
    cases = [
        (3, False, False, False),
        (17, False, False, False),
        (17, True, False, False),
        (17, True, True, False),
        (65, True, False, True),
    ]
    for rows, dual, packed, permuted in cases:
        torch.manual_seed(71)
        n, count, width = (4096, 4096, 2048) if permuted else (193, 161, 128)
        banks = [
            (torch.randn(n, 1, 576, device="cuda") * 0.4).bfloat16() for _ in range(2)
        ]
        ids = torch.randperm(n, device="cuda")[:count].int()
        keys = torch.randperm(count, device="cuda")[:width].int()
        pi = keys.expand(rows, -1).clone()
        ci = torch.randint(count, (rows, 128), device="cuda", dtype=torch.int32)
        if not permuted:
            pi[:, 11::13], ci[:, 3::7] = -1, -1
            pi[0], ci[1] = -1, -1
        torch.manual_seed(901 + rank)
        q = (torch.randn(rows, 4, 576, device="cuda") * 0.25).bfloat16()
        if permuted:
            pi = pi[:, torch.randperm(width, device="cuda")].contiguous()
        pools = (
            [_quantize_k_cache_ref(b[:, None]).flatten(0, 1) for b in banks]
            if packed
            else banks
        )
        backend = make_backend()
        backend.dsa_kv_cache_store_fp8 = packed
        kwargs = dict(
            q_nope=q[..., :512],
            q_rope=q[..., 512:],
            kv_bf16=None,
            paged_kv_cache=pools[0],
            page_table_1_flattened=ids,
            page_table_1=pi,
            v_head_dim=512,
            sm_scale=SM_SCALE,
            forward_batch=batch,
            extra_bank=(pools[1], ids, ci) if dual else None,
        )
        backend._glm_q8_shard_q = None
        ref = backend._forward_flashmla_sparse_q8kv8(**kwargs).clone()
        backend._glm_q8_shard_q = shard
        out = backend._forward_flashmla_sparse_q8kv8(**kwargs).clone()
        if permuted:
            # FP8 P ordering varies; compare both paths to mathematical softmax.
            kv = torch.cat(
                [b[ids.long(), 0].to(torch.float8_e4m3fn).float() for b in banks]
            )
            indices = torch.cat((pi, ci + count), dim=-1)
            expected = _torch_reference(q.to(torch.float8_e4m3fn), kv, indices)[
                ..., :512
            ]
            norm = expected.square().mean().sqrt()
            for value in (ref, out):
                assert torch.isfinite(value).all()
                assert ((value.float() - expected).square().mean().sqrt() / norm) < 0.05
        else:
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            # Reuse exchange buffers and consume an already-quantized Q once.
            backend._q8kv8_born_q_buf = torch.nn.functional.pad(q, (0, 0, 0, 60)).to(
                torch.float8_e4m3fn
            )
            backend._q8kv8_born_q_stash = (rows, None)
            out = backend._forward_flashmla_sparse_q8kv8(**kwargs)
            assert backend._q8kv8_born_q_stash is None
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
    assert not shard.eligible(64, 65, batch)
    batch.forward_mode.is_extend_without_speculative = lambda: False
    assert not shard.eligible(4, 8192, batch)
    batch.forward_mode.is_extend_without_speculative = lambda: True
    batch.attn_cp_metadata = object()
    assert not shard.eligible(4, 8192, batch)
    dist.barrier()
    if rank == 0:
        print("PASS: 5 ShardQ scenarios, buffer/Q reuse, and eligibility guards")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
