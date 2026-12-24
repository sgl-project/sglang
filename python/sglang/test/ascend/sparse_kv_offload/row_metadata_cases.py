"""Current-API parity and graph replay tests for NPU sparse KV row metadata."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.mem_cache.copy_rows_metadata import (
    copy_rows_metadata,
)
from sgl_kernel_npu.operators.mem_cache.prefill_plan import prefill_plan

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.prefill_kv_plan import (
    make_fused_prefill_plan,
)
from sglang.test.ascend.sparse_kv_offload.graph_utils import exact_close, replay
from sglang.test.ascend.sparse_kv_offload.reference_kv_mapping import (
    copy_rows_reference,
    mapping_device_reference,
    prefill_host_plan_reference,
)



def test_copy_rows_metadata_parity_and_graph_replay(
    sizes=None, graph_sizes=None
):
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    device = "npu"
    torch.manual_seed(1703)
    if sizes is None:
        sizes = (1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 8192)
    if graph_sizes is None:
        graph_sizes = (31, 32, 33, 63, 64, 65, 127, 128, 129)
    for n in sizes:
        sources = [
            torch.empty((32, 1, w), dtype=torch.bfloat16, device=device)
            for w in (512, 64)
        ]
        destinations = [torch.empty_like(source) for source in sources]
        src = torch.arange(n, device=device, dtype=torch.int32) % 32
        dst = src.flip(0).long()
        valid = torch.arange(n, device=device) % 3 != 0
        src[::3], dst[::3] = -1, -1
        ref = lambda: copy_rows_reference(
            sources, destinations, src, dst, valid
        )

        def fused():
            return copy_rows_metadata(sources, destinations, src, dst, valid)

        exact_close(fused(), ref())
        if n in graph_sizes:
            graph, output = replay(fused, ref)
            src.clamp_(min=0)
            dst.clamp_(min=0)
            for _ in range(3):
                src.add_(1).remainder_(32)
                dst.add_(3).remainder_(32)
                valid.logical_not_()
                graph.replay()
                torch.npu.synchronize()
                exact_close(output, ref())

    # Strided logical inputs.
    sources = [
        torch.empty((32, 1, w), dtype=torch.bfloat16, device=device)
        for w in (512, 64)
    ]
    destinations = [torch.empty_like(source) for source in sources]
    # Keep non-contiguous stride inputs while keeping every valid row address
    # inside the 32-row tensor.
    src = (torch.arange(66, device=device, dtype=torch.int32) % 32)[::2]
    dst = (torch.arange(99, device=device, dtype=torch.int64) % 32)[::3]
    valid = torch.arange(132, device=device)[::4] % 3 != 0
    exact_close(
        copy_rows_metadata(sources, destinations, src, dst, valid),
        copy_rows_reference(sources, destinations, src, dst, valid),
    )


@pytest.mark.parametrize(
    "req,lens",
    [
        ([1, 2], [4, 4]),
        ([1, 2], [3, 4]),
        ([1, -1, 2, 0], [3, 2, 4, 1]),
        ([1, 2], [0, 4]),
    ],
)
def test_prefill_plan_host_mapping(req, lens):
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    device = "npu"
    request_rows, context_len = 32, 16
    table = (torch.arange(request_rows * context_len, device=device).reshape(
        request_rows, context_len
    ) * 7) % 127
    total = sum(length for r, length in zip(req, lens) if r >= 0 and length > 0)
    source, dest, valid, current_mapping = prefill_plan(
        torch.tensor(req, device=device, dtype=torch.int32),
        torch.tensor(lens, device=device, dtype=torch.int32),
        table,
        total,
        max(lens),
        request_rows,
        context_len,
    )
    assert current_mapping is None
    expected_source, expected_dest, expected_valid = prefill_host_plan_reference(
        req, lens, table.cpu()
    )
    exact_close(
        (source.cpu().long(), dest.cpu().long(), valid.cpu()),
        (expected_source, expected_dest, expected_valid),
    )


@pytest.mark.parametrize(
    "batch_size,length,width",
    [(1, 64000, 1024), (1, 63999, 1024), (16, 64000, 4)],
)
def test_prefill_plan_large_context(batch_size, length, width):
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    device = torch.device("npu:0")
    lens = [length - r for r in range(batch_size)]
    req = list(range(1, batch_size + 1))
    prefixes = [length - width for length in lens]
    table = torch.arange(
        (batch_size + 1) * length, device=device, dtype=torch.int32
    ).reshape(batch_size + 1, length)
    total = sum(lens)
    batch = SimpleNamespace(
        req_pool_indices=torch.tensor(req, device=device, dtype=torch.int32),
        req_pool_indices_cpu=torch.tensor(req, dtype=torch.int32),
        seq_lens=torch.tensor(lens, device=device, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(lens, dtype=torch.int32),
        extend_seq_lens=torch.tensor(
            [width] * batch_size, device=device, dtype=torch.int32
        ),
        extend_prefix_lens=torch.tensor(
            prefixes, device=device, dtype=torch.int32
        ),
        extend_seq_lens_cpu=[width] * batch_size,
        extend_prefix_lens_cpu=prefixes,
    )
    manager = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        actual_request_rows=batch_size + 1,
        logical_max_context_len=length,
    )
    current_valid = torch.ones(
        batch_size * width, device=device, dtype=torch.bool
    )
    plan = make_fused_prefill_plan(batch, manager, current_valid=current_valid)
    expected_source, expected_dest, expected_valid = prefill_host_plan_reference(
        req, lens, table.cpu()
    )
    exact_close(
        (plan.source.cpu().long(), plan.destination.cpu().long(), plan.valid.cpu()),
        (expected_source, expected_dest, expected_valid),
    )
    assert plan.total_tokens == total
    starts = [sum(lens[:r]) for r in range(batch_size)]
    dst = torch.cat(
        [
            torch.arange(
                start + prefix,
                start + prefix + width,
                dtype=torch.long,
                device=device,
            )
            for start, prefix in zip(starts, prefixes)
        ]
    )
    eligible = torch.ones(
        batch_size * width, device=device, dtype=torch.bool
    )
    expected_mapping = mapping_device_reference(
        plan, current_valid, dst, eligible
    )
    for actual, expected in zip(plan.current_mapping, expected_mapping):
        exact_close(actual, expected)

    # Graph replay with flipped current_valid for the large single-request
    # chunks (covers aligned and non-aligned tails plus large current overlay).
    if batch_size == 1 and length in (63999, 64000):
        metadata = torch.tensor(
            [0] + prefixes + [width] * 2,
            device=device,
            dtype=torch.long,
        )

        def candidate():
            return prefill_plan(
                batch.req_pool_indices,
                batch.seq_lens,
                table,
                total,
                max(lens),
                manager.actual_request_rows,
                manager.logical_max_context_len,
                current_valid=current_valid,
                current_metadata=metadata,
                max_current_width=width,
            )[3]

        def reference():
            return mapping_device_reference(
                plan, current_valid, dst, eligible
            )

        graph, output = replay(candidate, reference)
        current_valid[::2] = False
        graph.replay()
        torch.npu.synchronize()
        exact_close(output, reference())
        current_valid.fill_(True)


def test_make_fused_prefill_plan_current_mapping_and_graph():
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    device = torch.device("npu:0")
    batch_size, context, width = 2, 32, 4
    lens = [16, 9]
    prefixes = [length - width for length in lens]
    req = [1, 2]
    table = torch.arange(
        (batch_size + 1) * context, device=device, dtype=torch.int32
    ).reshape(batch_size + 1, context)
    total = sum(lens)
    starts = [sum(lens[:r]) for r in range(batch_size)]
    physical = torch.cat(
        [table[r, prefix : prefix + width] for r, prefix in zip(req, prefixes)]
    ).to(torch.long)
    batch = SimpleNamespace(
        req_pool_indices=torch.tensor(req, device=device, dtype=torch.int32),
        req_pool_indices_cpu=torch.tensor(req, dtype=torch.int32),
        seq_lens=torch.tensor(lens, device=device, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(lens, dtype=torch.int32),
        extend_seq_lens=torch.tensor([width] * batch_size, device=device, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(prefixes, device=device, dtype=torch.int32),
        extend_seq_lens_cpu=[width] * batch_size,
        extend_prefix_lens_cpu=prefixes,
        out_cache_loc=physical,
    )
    manager = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        actual_request_rows=batch_size + 1,
        logical_max_context_len=context,
    )
    current_valid = torch.ones(
        batch_size * width, device=device, dtype=torch.bool
    )
    plan = make_fused_prefill_plan(batch, manager, current_valid=current_valid)
    expected_source, expected_dest, expected_valid = (
        prefill_host_plan_reference(req, lens, table.cpu())
    )
    exact_close(
        (plan.source.cpu().long(), plan.destination.cpu().long(), plan.valid.cpu()),
        (expected_source, expected_dest, expected_valid),
    )
    assert plan.total_tokens == total
    dst = torch.cat(
        [
            torch.arange(
                start + prefix, start + prefix + width, device=device
            )
            for start, prefix in zip(starts, prefixes)
        ]
    )
    eligible = torch.ones(
        batch_size * width, device=device, dtype=torch.bool
    )
    expected_mapping = mapping_device_reference(
        plan, current_valid, dst, eligible
    )
    for actual, expected in zip(plan.current_mapping, expected_mapping):
        exact_close(actual, expected)

    # Device mapping graph replay (direct native op with static metadata).
    metadata = torch.tensor(
        [r * width for r in range(batch_size)]
        + prefixes
        + [width] * (2 * batch_size),
        device=device,
        dtype=torch.long,
    )

    def candidate():
        return prefill_plan(
            batch.req_pool_indices,
            batch.seq_lens,
            table,
            total,
            max(lens),
            manager.actual_request_rows,
            manager.logical_max_context_len,
            current_valid=current_valid,
            current_metadata=metadata,
            max_current_width=width,
        )[3]

    def reference():
        return mapping_device_reference(plan, current_valid, dst, eligible)

    graph, output = replay(candidate, reference)
    current_valid[::2] = False
    graph.replay()
    torch.npu.synchronize()
    exact_close(output, reference())
    current_valid.fill_(True)


