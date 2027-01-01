# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ascend NPU Ulysses destination-major QKV packing."""

from __future__ import annotations

import os
import socket
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_pack_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, world_size: int
) -> torch.Tensor:
    rows, global_heads, head_size = q.shape
    local_heads = global_heads // world_size
    out = torch.empty(
        (world_size, rows, local_heads, 3 * head_size),
        dtype=q.dtype,
        device=q.device,
    )
    for idx, tensor in enumerate((q, k, v)):
        shards = tensor.reshape(rows, world_size, local_heads, head_size).permute(
            1, 0, 2, 3
        )
        out[..., idx * head_size : (idx + 1) * head_size].copy_(shards)
    return out


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "rows,global_heads,head_size,world_size",
    [
        (1, 8, 64, 2),
        (17, 12, 96, 4),
        (64, 24, 128, 1),
        (257, 40, 128, 2),
        (512, 48, 128, 8),
        (64, 16, 256, 4),
        (16, 6, 80, 3),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("strided", [False, True])
def test_pack_qkv_destination_major_npu_bit_exact(
    rows: int,
    global_heads: int,
    head_size: int,
    world_size: int,
    dtype: torch.dtype,
    strided: bool,
) -> None:
    from sglang.kernels.ops.diffusion.layout.ulysses_qkv_npu_triton import (
        can_use_pack_qkv_destination_major_npu,
        pack_qkv_destination_major_npu,
    )
    from sglang.kernels.ops.diffusion.layout.ulysses_qkv_triton import (
        pack_qkv_destination_major,
    )

    dev = torch.device("npu")
    torch.manual_seed(42)
    if strided:
        qkv = torch.randn((rows, 3, global_heads, head_size), device=dev, dtype=dtype)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    else:
        q = torch.randn((rows, global_heads, head_size), device=dev, dtype=dtype)
        k = torch.randn((rows, global_heads, head_size), device=dev, dtype=dtype)
        v = torch.randn((rows, global_heads, head_size), device=dev, dtype=dtype)

    ref = _eager_pack_qkv(q, k, v, world_size)
    with torch.no_grad():
        assert can_use_pack_qkv_destination_major_npu(q, k, v, world_size)
        out_npu = pack_qkv_destination_major_npu(q, k, v, world_size)
        out_dispatch = pack_qkv_destination_major(q, k, v, world_size)
        staging = torch.empty_like(ref)
        out_staging = pack_qkv_destination_major(q, k, v, world_size, out=staging)

    assert torch.equal(out_npu, ref)
    assert torch.equal(out_dispatch, ref)
    assert out_staging.data_ptr() == staging.data_ptr()
    assert torch.equal(out_staging, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_pack_qkv_destination_major_npu_long_sequence() -> None:
    from sglang.kernels.ops.diffusion.layout.ulysses_qkv_npu_triton import (
        pack_qkv_destination_major_npu,
    )

    dev = torch.device("npu")
    torch.manual_seed(7)
    rows, global_heads, head_size, world_size = 70000, 8, 64, 2
    q = torch.randn((rows, global_heads, head_size), device=dev, dtype=torch.bfloat16)
    k = torch.randn((rows, global_heads, head_size), device=dev, dtype=torch.bfloat16)
    v = torch.randn((rows, global_heads, head_size), device=dev, dtype=torch.bfloat16)
    ref = _eager_pack_qkv(q, k, v, world_size)
    with torch.no_grad():
        out = pack_qkv_destination_major_npu(q, k, v, world_size)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_pack_qkv_destination_major_npu_guards_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.kernels.ops.diffusion.layout.ulysses_qkv_npu_triton import (
        MAX_FUSED_HEAD_SIZE,
        can_use_pack_qkv_destination_major_npu,
        pack_qkv_destination_major_npu,
    )
    from sglang.kernels.ops.diffusion.layout.ulysses_qkv_triton import (
        pack_qkv_destination_major,
    )

    dev = torch.device("npu")
    q = torch.randn((16, 8, 64), device=dev, dtype=torch.bfloat16)
    k = torch.randn((16, 8, 64), device=dev, dtype=torch.bfloat16)
    v = torch.randn((16, 8, 64), device=dev, dtype=torch.bfloat16)

    # Active under NPU BF16 autocast (pure data permutation)
    with torch.no_grad(), torch.amp.autocast("npu", dtype=torch.bfloat16):
        assert can_use_pack_qkv_destination_major_npu(q, k, v, 2)
        out_amp = pack_qkv_destination_major_npu(q, k, v, 2)
        assert torch.equal(out_amp, _eager_pack_qkv(q, k, v, 2))

    # Disabled under autograd
    with torch.enable_grad():
        assert not can_use_pack_qkv_destination_major_npu(q, k, v, 2)

    with torch.no_grad():
        # Disabled under torch.compile
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not can_use_pack_qkv_destination_major_npu(q, k, v, 2)
        monkeypatch.undo()

        # Non-unit last stride rejected
        q_bad = torch.randn((16, 8, 128), device=dev, dtype=torch.bfloat16)[..., ::2]
        assert not can_use_pack_qkv_destination_major_npu(q_bad, q_bad, q_bad, 2)

        # Head size == MAX_FUSED_HEAD_SIZE boundary accepted
        qmax = torch.randn(
            (4, 4, MAX_FUSED_HEAD_SIZE), device=dev, dtype=torch.bfloat16
        )
        kmax = torch.randn(
            (4, 4, MAX_FUSED_HEAD_SIZE), device=dev, dtype=torch.bfloat16
        )
        vmax = torch.randn(
            (4, 4, MAX_FUSED_HEAD_SIZE), device=dev, dtype=torch.bfloat16
        )
        assert can_use_pack_qkv_destination_major_npu(qmax, kmax, vmax, 2)
        assert torch.equal(
            pack_qkv_destination_major_npu(qmax, kmax, vmax, 2),
            _eager_pack_qkv(qmax, kmax, vmax, 2),
        )

        # Repeated identical signature across no_grad -> enable_grad must preserve autograd
        out1 = pack_qkv_destination_major(q, k, v, 2)
        out2 = pack_qkv_destination_major(q, k, v, 2)
        assert torch.equal(out1, out2)

    with torch.enable_grad():
        qg = q.detach().clone().requires_grad_(True)
        kg = k.detach().clone().requires_grad_(True)
        vg = v.detach().clone().requires_grad_(True)
        out_g = pack_qkv_destination_major(qg, kg, vg, 2)
        assert out_g.requires_grad
        out_g.sum().backward()
        assert qg.grad is not None and kg.grad is not None and vg.grad is not None

    with torch.no_grad():
        # Head size > MAX_FUSED_HEAD_SIZE rejected by Triton guard, handled via eager fallback in dispatcher
        big_d = MAX_FUSED_HEAD_SIZE + 16
        qb = torch.randn((4, 4, big_d), device=dev, dtype=torch.bfloat16)
        kb = torch.randn((4, 4, big_d), device=dev, dtype=torch.bfloat16)
        vb = torch.randn((4, 4, big_d), device=dev, dtype=torch.bfloat16)
        assert not can_use_pack_qkv_destination_major_npu(qb, kb, vb, 2)
        out_fb = pack_qkv_destination_major(qb, kb, vb, 2)
        assert torch.equal(out_fb, _eager_pack_qkv(qb, kb, vb, 2))

        # Empty tensors handled cleanly
        qe = torch.empty((0, 8, 64), device=dev, dtype=torch.bfloat16)
        out_e = pack_qkv_destination_major_npu(qe, qe, qe, 2)
        assert out_e.shape == (2, 0, 4, 192) and out_e.dtype == qe.dtype

        # CPU tensors rejected
        assert not can_use_pack_qkv_destination_major_npu(q.cpu(), k.cpu(), v.cpu(), 2)

    with pytest.raises(ValueError, match="same NPU device"):
        pack_qkv_destination_major_npu(q.cpu(), k.cpu(), v.cpu(), 2)
    with pytest.raises(ValueError, match="Unsupported head_size"):
        pack_qkv_destination_major_npu(qb, kb, vb, 2)
    with pytest.raises(ValueError, match="divide global_heads"):
        pack_qkv_destination_major_npu(q, k, v, 3)


def _hccl_packed_qkv_worker(rank: int, world_size: int, port: int) -> None:
    from sglang.kernels.ops.diffusion.layout.ulysses_qkv_triton import (
        pack_qkv_destination_major,
    )

    torch.npu.set_device(rank)
    dev = torch.device(f"npu:{rank}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    try:
        s_local, h_global, head_size = 256, 16, 128
        h_local = h_global // world_size
        torch.manual_seed(100 + rank)
        q = torch.randn(
            (s_local, h_global, head_size), device=dev, dtype=torch.bfloat16
        )
        k = torch.randn(
            (s_local, h_global, head_size), device=dev, dtype=torch.bfloat16
        )
        v = torch.randn(
            (s_local, h_global, head_size), device=dev, dtype=torch.bfloat16
        )

        with torch.no_grad():
            packed = pack_qkv_destination_major(q, k, v, world_size)
            recv = torch.empty_like(packed)
            dist.all_to_all_single(recv, packed)
            q_p, k_p, v_p = recv.reshape(
                world_size * s_local, h_local, 3 * head_size
            ).split(head_size, dim=-1)

            ref_outs = []
            for t in (q, k, v):
                send_t = (
                    t.view(s_local, world_size, h_local, head_size)
                    .permute(1, 0, 2, 3)
                    .contiguous()
                )
                recv_t = torch.empty_like(send_t)
                dist.all_to_all_single(recv_t, send_t)
                ref_outs.append(
                    recv_t.reshape(world_size * s_local, h_local, head_size)
                )

        assert torch.equal(q_p, ref_outs[0])
        assert torch.equal(k_p, ref_outs[1])
        assert torch.equal(v_p, ref_outs[2])
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_usp_npu_staging_buffer_and_packed_qkv_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sglang.multimodal_gen.runtime.layers.attention.parallel.usp as usp

    dev = torch.device("npu")
    usp.drop_a2a_staging_buffers()
    try:
        with torch.no_grad():
            buf1 = usp._a2a_staging_buffer(
                "test_npu_role", (2, 8, 4, 128), torch.bfloat16, dev
            )
            buf2 = usp._a2a_staging_buffer(
                "test_npu_role", (2, 8, 4, 128), torch.bfloat16, dev
            )
            assert buf1.data_ptr() == buf2.data_ptr()

            monkeypatch.setattr(usp, "_is_stream_capturing", lambda _d: True)
            buf_cap = usp._a2a_staging_buffer(
                "test_npu_role", (2, 8, 4, 128), torch.bfloat16, dev
            )
            assert buf_cap.data_ptr() != buf1.data_ptr()
            monkeypatch.undo()

            qkv = torch.randn((1, 16, 3, 8, 64), device=dev, dtype=torch.bfloat16)
            q4, k4, v4 = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            # 4D NPU Ulysses intentionally stays on 3x contiguous HCCL collectives
            assert not usp._can_use_packed_qkv_a2a_4d(q4, k4, v4, 2)

            # 3D _usp_input_all_to_all_packed_qkv dispatches fused NPU packer + staging buffer in 1 collective
            q3, k3, v3 = q4.squeeze(0), k4.squeeze(0), v4.squeeze(0)
            collectives = 0

            def _fake_a2a(x: torch.Tensor, role: str | None = None) -> torch.Tensor:
                nonlocal collectives
                collectives += 1
                return x.clone()

            monkeypatch.setattr(usp, "get_ulysses_parallel_world_size", lambda: 2)
            monkeypatch.setattr(usp, "_usp_all_to_all_single", _fake_a2a)
            qo, ko, vo = usp._usp_input_all_to_all_packed_qkv(q3, k3, v3)
            assert collectives == 1
            expected = _eager_pack_qkv(q3, k3, v3, 2).reshape(32, 4, 192)
            eq, ek, ev = expected.split(64, dim=-1)
            assert torch.equal(qo, eq)
            assert torch.equal(ko, ek)
            assert torch.equal(vo, ev)
    finally:
        usp.drop_a2a_staging_buffers()


@pytest.mark.skipif(
    not (_has_npu() and torch.npu.device_count() >= 2),
    reason="At least 2 Ascend NPUs required for HCCL Ulysses test",
)
def test_pack_qkv_destination_major_npu_hccl_two_rank_bit_exact() -> None:
    mp.spawn(_hccl_packed_qkv_worker, args=(2, _free_local_port()), nprocs=2, join=True)
