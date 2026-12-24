"""NPUGraph replay checks for ``fused_prepare_lim_metadata`` on Ascend NPU."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators.indexer.fused_prepare_lim_metadata import (
    fused_prepare_lim_metadata,
)




@pytest.mark.parametrize("active_rows", [16, 9])
@pytest.mark.parametrize("capacity", [16384, 8192])
@pytest.mark.parametrize(
    "slot_dtype,length_dtype",
    [(torch.int32, torch.int32), (torch.int64, torch.int64)],
)
@pytest.mark.parametrize(
    "src_cols,dst_cols", [(32, 512), (500, 513), (513, 513)]
)
@pytest.mark.parametrize("query_width", [1, 4])
def test_npu_graph_replay_matches_torch_reference(
    active_rows,
    capacity,
    slot_dtype,
    length_dtype,
    src_cols,
    dst_cols,
    query_width,
):
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    device = torch.device("npu:0")
    batch, rows, resident_rows = 16, 64, 18
    # Active request ids are intentionally > resident_rows to catch kernels
    # that use request slots directly instead of consulting request_to_resident.
    slot_base = 40
    slots = torch.zeros(batch, dtype=slot_dtype, device=device)
    # Input seq_lens follow production: decode passes the new total length,
    # verify passes the prefix length before the query block.
    seq_lens = torch.zeros(batch, dtype=length_dtype, device=device)
    positions = torch.zeros(
        batch * query_width, dtype=torch.int64, device=device
    )
    last_prefix = torch.full(
        (resident_rows + 1,), -1, dtype=torch.int32, device=device
    )
    request_to_resident = torch.zeros(rows, dtype=torch.int32, device=device)
    src_table = torch.full(
        (batch, src_cols), -777777, dtype=torch.int32, device=device
    )
    out_table = torch.empty((batch, dst_cols), dtype=torch.int32, device=device)
    safe = torch.empty(batch, dtype=torch.int32, device=device)
    resident_safe = torch.empty(batch, dtype=torch.int32, device=device)
    out_len = torch.empty(batch, dtype=torch.int32, device=device)
    sparse = torch.empty(batch, dtype=torch.bool, device=device)
    valid = torch.empty(batch, dtype=torch.bool, device=device)
    state = torch.empty(batch, dtype=torch.int32, device=device)
    next_prefix = torch.empty(batch, dtype=torch.int32, device=device)
    cache_size = torch.empty(batch, dtype=torch.int32, device=device)

    def launch():
        fused_prepare_lim_metadata(
            seq_lens=seq_lens,
            positions=positions,
            request_slots=slots,
            last_prefix=last_prefix,
            block_table=src_table,
            out_block_table=out_table,
            safe_slots=safe,
            lengths=out_len,
            sparse_rows=sparse,
            valid_rows=valid,
            request_states=state,
            next_prefixes=next_prefix,
            cache_sizes=cache_size,
            capacity=capacity,
            request_rows=rows,
            query_width=query_width,
            resident_safe_slots=resident_safe,
            request_to_resident=request_to_resident,
            resident_rows=resident_rows,
        )

    current_mapping_cpu = [0] * rows

    def resident_slot(slot: int) -> int:
        if slot <= 0 or slot >= rows:
            return resident_rows
        mapped = current_mapping_cpu[slot]
        return mapped if 0 < mapped < resident_rows else resident_rows

    # Compile and initialize outside capture; a successful import is not a
    # successful graph test.
    for _ in range(3):
        launch()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch()

    def expected():
        host_slots = slots.cpu().tolist()
        host_seq_lens = seq_lens.cpu().tolist()
        host_positions = positions.cpu().view(batch, query_width).tolist()
        last_prefix_values = last_prefix.cpu().tolist()
        host_src = src_table.cpu()
        exp_safe, exp_resident_safe, exp_len = [], [], []
        exp_sparse, exp_valid, exp_state = [], [], []
        exp_next, exp_cache = [], []
        for i, (slot, seq_len) in enumerate(zip(host_slots, host_seq_lens)):
            last_pos = host_positions[i][-1] if query_width else -1
            visible = last_pos + 1 if query_width else 0
            ok = slot > 0 and slot < rows and seq_len > 0 and visible > 0
            ln = visible if ok else 0
            pre = ln
            sp = ok and pre >= capacity
            res_slot = resident_slot(slot) if ok else resident_rows
            old = last_prefix_values[res_slot]
            warm = sp and old >= 0 and pre >= old
            exp_safe.append(slot if ok else rows)
            exp_resident_safe.append(res_slot)
            exp_len.append(ln)
            exp_sparse.append(sp)
            exp_valid.append(ok)
            exp_state.append(-1 if warm else (-2 if sp else -3))
            exp_next.append(pre if sp else -1)
            exp_cache.append(capacity if sp else 0)
        return (
            exp_safe,
            exp_resident_safe,
            exp_len,
            exp_sparse,
            exp_valid,
            exp_state,
            exp_next,
            exp_cache,
            host_src,
        )

    def check(actual):
        (
            exp_safe,
            exp_resident_safe,
            exp_len,
            exp_sparse,
            exp_valid,
            exp_state,
            exp_next,
            exp_cache,
            host_src,
        ) = expected()
        pairs = [
            (safe, exp_safe),
            (resident_safe, exp_resident_safe),
            (out_len, exp_len),
            (sparse, exp_sparse),
            (valid, exp_valid),
            (state, exp_state),
            (next_prefix, exp_next),
            (cache_size, exp_cache),
        ]
        for tensor, exp in pairs:
            torch.testing.assert_close(
                tensor.cpu(),
                torch.tensor(exp, dtype=tensor.dtype),
                rtol=0,
                atol=0,
            )
        actual_table = out_table.cpu()
        assert torch.equal(actual_table[:, :src_cols], host_src)
        if src_cols >= 128:
            # Check values on both sides of the 128-page tile boundary and
            # at the final source page, including the non-tile-aligned tail.
            for boundary in (127, 128, src_cols - 1):
                assert torch.equal(
                    actual_table[:, boundary], host_src[:, boundary]
                )
        assert torch.count_nonzero(actual_table[:, src_cols:]) == 0

    for replay in range(5):
        slot_values = [
            slot_base + i + replay for i in range(active_rows)
        ] + [0] * (batch - active_rows)
        length_values = [
            capacity + ((i + replay) % 3) * 128 for i in range(active_rows)
        ] + [0] * (batch - active_rows)
        if replay == 3:
            # Shrink a reused request, enter the nonsparse path, and reject
            # negative/out-of-range request slots without reading outside state.
            length_values[0] = capacity - 1
            slot_values[1] = -1
            slot_values[2] = rows
            slot_values[3] = rows + 1
        elif replay == 4:
            length_values[0] = 0
        elif replay == 2 and src_cols == 500:
            # 500 pages cover exactly the native fixture's 64,000-token
            # context; destination columns 500..512 are stride padding.
            length_values[0] = src_cols * 128

        # Non-identity, replay-dependent request->resident permutation: every
        # 16 consecutive request slots map to 16 distinct resident rows 1..16.
        mapping_cpu = torch.zeros(rows, dtype=torch.int32)
        mapping_cpu[slot_base:] = (
            (torch.arange(rows - slot_base, dtype=torch.int32) + replay * 3)
            % 16
        ) + 1
        current_mapping_cpu[:] = mapping_cpu.tolist()
        request_to_resident.copy_(mapping_cpu.to(device))

        slots.copy_(
            torch.tensor(slot_values, dtype=slot_dtype, device=device)
        )
        seq_lens.copy_(
            torch.tensor(
                [
                    length
                    if query_width == 1
                    else max(0, length - query_width)
                    for length in length_values
                ],
                dtype=length_dtype,
                device=device,
            )
        )
        pos_cpu = torch.zeros(batch * query_width, dtype=torch.int64)
        for i, length in enumerate(length_values):
            if length > 0:
                start = max(0, length - query_width)
                pos_cpu[i * query_width : (i + 1) * query_width] = torch.arange(
                    start, start + query_width, dtype=torch.int64
                )
        positions.copy_(pos_cpu.to(device))
        src_values = (
            torch.arange(batch * src_cols, dtype=torch.int32, device=device)
            .view(batch, src_cols)
            + replay * 10000
        )
        src_table.copy_(src_values)
        # Seed state independently of the current slot inputs, which may be
        # invalid in the boundary replay above.
        last_prefix.fill_(-1)
        for i, slot in enumerate(slot_values[:active_rows]):
            res_slot = resident_slot(slot)
            if i % 4 == 0:
                last_prefix[res_slot] = length_values[i] - 128
            elif i % 4 == 1:
                # Boundary: last_prefix == visible length still counts as warm.
                last_prefix[res_slot] = length_values[i]
            # Odd remaining rows keep -1 (cold sparse).
        if replay == 3 and active_rows > 4:
            res_slot = resident_slot(slot_values[4])
            last_prefix[res_slot] = length_values[4] + 128
        graph.replay()
        torch.npu.synchronize()
        check(None)


