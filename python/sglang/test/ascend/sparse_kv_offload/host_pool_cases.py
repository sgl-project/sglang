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


def test_fp8_packed_kv_copy_and_acl_host_memory():
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        pytest.skip("Packed FP8 KV copy requires arch35 (A5)")
    from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
        copy_fp8_kv_rows,
    )
    from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
        register_acl_host_memory,
        uninitialize_host_memory,
    )
    from sgl_kernel_npu.sparsity_driven_kv_offload import unidex_copy_inplace

    torch.npu.set_device(0)
    torch.manual_seed(1704)
    packed_width = 656

    payload = torch.randint(
        -60,
        60,
        (64, 1, packed_width),
        device="npu",
    ).to(torch.int8)
    mapped = torch.full_like(payload, -17)
    src = torch.arange(64, device="npu")
    dst = (src * 5) % 64
    valid = src % 7 != 0
    src = torch.where(valid, src, -1)
    dst = torch.where(valid, dst, -1)

    def transport():
        copy_fp8_kv_rows(payload, mapped, src, dst, valid)
        return [mapped]

    def transport_reference():
        expected = torch.full_like(payload, -17)
        expected[dst[valid]] = payload[src[valid]]
        return [expected]

    exact_close(transport(), transport_reference())
    graph, outputs = replay(transport, transport_reference)
    payload.add_(1)
    graph.replay()
    torch.npu.synchronize()
    exact_close(outputs, transport_reference())

    host = torch.empty((128, 1, packed_width), dtype=torch.int8)
    mapping = register_acl_host_memory(host)
    try:
        host_rows = host.view(-1, packed_width)
        payload_rows = payload.view(-1, packed_width)
        src_idx = torch.tensor([0, 1, 2, 3, 4, 5], device="npu", dtype=torch.int64)
        dst_idx = torch.tensor([10, 1, 20, 3, 30, 5], device="npu", dtype=torch.int64)
        mask = torch.tensor(
            [True, False, True, True, False, True], device="npu"
        )
        host_rows.zero_()
        unidex_copy_inplace(
            payload_rows,
            host_rows,
            src_idx,
            dst_idx,
            mask,
            1,
            1,
            dst_ptr=mapping.device_ptr,
        )
        torch.npu.synchronize()
        src_cpu = src_idx.cpu()
        dst_cpu = dst_idx.cpu()
        mask_cpu = mask.cpu()
        payload_cpu = payload_rows.cpu()
        expected_host = torch.zeros_like(host_rows)
        expected_host[dst_cpu[mask_cpu]] = payload_cpu[src_cpu[mask_cpu]]
        torch.testing.assert_close(host_rows, expected_host, rtol=0, atol=0)

        gathered = torch.full_like(payload_rows, -17)
        unidex_copy_inplace(
            host_rows,
            gathered,
            dst_idx,
            src_idx,
            mask,
            1,
            1,
            src_ptr=mapping.device_ptr,
        )
        torch.npu.synchronize()
        expected_gathered = torch.full_like(payload_cpu, -17)
        expected_gathered[src_cpu[mask_cpu]] = expected_host[dst_cpu[mask_cpu]]
        torch.testing.assert_close(
            gathered.cpu(), expected_gathered, rtol=0, atol=0
        )
    finally:
        torch.npu.synchronize()
        uninitialize_host_memory()


