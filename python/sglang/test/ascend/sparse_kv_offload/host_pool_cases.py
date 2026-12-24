"""Single-rank MemFabric HostKVPool copy checks for NPU sparse KV offload."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_pool import (
    HostKVPool,
)
from sglang.test.ascend.sparse_kv_offload.graph_utils import exact_close, replay
from sglang.test.ascend.sparse_kv_offload.mf_utils import (
    cleanup_host_pool,
    single_rank_mf_group,
)


def _make_pool(widths, dtype):
    pytest.importorskip("memfabric_hybrid")
    torch.npu.set_device(0)
    return HostKVPool(
        tokens=128,
        layers=1,
        page_size=128,
        head_num=1,
        widths=widths,
        dtype=dtype,
        device="npu",
        group=single_rank_mf_group(),
    )


def _check_alignment(pool):
    alignment = 2 * 1024 * 1024
    for component in pool.buffers:
        for tensor in component:
            assert tensor.data_ptr() % alignment == 0


def test_host_kv_pool_bf16_copy_graph_and_alignment():
    torch.manual_seed(1703)
    pool = _make_pool((512, 64), torch.bfloat16)
    try:
        _check_alignment(pool)
        payload = [
            torch.randn((64, 1, width), dtype=torch.bfloat16, device="npu")
            for width in (512, 64)
        ]
        host = tuple(component[0] for component in pool.buffers)
        src = torch.arange(64, device="npu")
        dst = (src * 3) % 128
        valid = src % 5 != 0
        src = torch.where(valid, src, -1)
        dst = torch.where(valid, dst, -1)
        for component in host:
            component.zero_()
        output = [torch.full_like(component, -17) for component in payload]

        def transport():
            pool.copy_rows(payload, host, src, dst, valid)
            pool.publish()
            pool.copy_rows(host, output, dst, torch.arange(64, device="npu"), valid)
            return output

        def transport_reference():
            return [
                torch.where(
                    valid[:, None, None],
                    component,
                    torch.full_like(component, -17),
                )
                for component in payload
            ]

        exact_close(transport(), transport_reference())
        graph, outputs = replay(transport, transport_reference)
        for component in payload:
            component.add_(1)
        graph.replay()
        torch.npu.synchronize()
        exact_close(outputs, transport_reference())
    finally:
        cleanup_host_pool(pool)


@pytest.mark.skip(
    reason="A5 HostKVPool MemFabric Scene.SHARED initialize hangs with a single-rank "
    "group in CI; temporarily skipped until A5 MemFabric environment/single-rank "
    "initialization is confirmed"
)
def test_host_kv_pool_fp8_packed_copy_and_alignment():
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        pytest.skip("Packed FP8 HostKVPool requires arch35 (A5)")
    from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
        copy_fp8_kv_rows,
    )

    torch.manual_seed(1704)
    packed_width = 656
    pool = _make_pool((packed_width,), torch.int8)
    try:
        _check_alignment(pool)
        payload = torch.randint(
            -60,
            60,
            (64, 1, packed_width),
            device="npu",
        ).to(torch.int8)
        host = tuple(component[0] for component in pool.buffers)
        src = torch.arange(64, device="npu")
        dst = (src * 5) % 128
        valid = src % 7 != 0
        src = torch.where(valid, src, -1)
        dst = torch.where(valid, dst, -1)
        for component in host:
            component.zero_()
        output = torch.full_like(payload, -17)
        output_dst = torch.arange(64, device="npu")

        def transport():
            copy_fp8_kv_rows(payload, host[0], src, dst, valid)
            pool.publish()
            copy_fp8_kv_rows(host[0], output, dst, output_dst, valid)
            return [output]

        def transport_reference():
            return [
                torch.where(
                    valid[:, None, None],
                    payload,
                    torch.full_like(payload, -17),
                )
            ]

        exact_close(transport(), transport_reference())
        graph, outputs = replay(transport, transport_reference)
        payload.add_(1)
        graph.replay()
        torch.npu.synchronize()
        exact_close(outputs, transport_reference())
    finally:
        cleanup_host_pool(pool)


