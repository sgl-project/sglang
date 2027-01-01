"""Device checks for fused prefill gather plans and workspace boundaries."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_manager import (
    FusedSparseKVCacheManager,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.prefill_kv_plan import (
    make_fp8_prefill_plan,
    make_fused_prefill_plan,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_context
from sglang.test.ascend.sparse_kv_offload.batch_builder import make_extend_batch
from sglang.test.ascend.sparse_kv_offload.fixtures import (
    IndexPool,
    bind_budget,
    cleanup_manager,
    make_budget,
    single_rank_parallel_context,
)
from sglang.test.ascend.sparse_kv_offload.reference_kv_mapping import (
    mapping_device_reference,
    prefill_host_plan_reference,
)


@contextmanager
def _prefill_manager(*, workspace_tokens=512):
    torch.npu.set_device(0)
    device = "npu"
    context = 1024
    pages = 2 * context // 128
    key = torch.zeros((pages, 128, 1, 128), dtype=torch.bfloat16, device=device)
    pool = ReqToTokenPool(2, context, device, False)
    pool.req_to_token[1, :context] = torch.arange(context, device=device)
    pool.req_to_token[2, :context] = torch.arange(context, 2 * context, device=device)
    index_pool = IndexPool(key, num_layers=1)
    budget = make_budget(
        request_rows=3,
        context_len=context,
        cache_tokens=2048,
        num_layers=1,
        copy_sfa_query_heads=4,
        max_query_width=1,
        prefill_workspace_tokens=workspace_tokens,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FusedSparseKVCacheManager(pool, 2048, index_k_pool=index_pool)
            yield manager, pool
    finally:
        cleanup_manager(manager)


def test_fused_prefill_plan_matches_host_and_current_mapping_oracle():
    with _prefill_manager() as (manager, pool):
        device = "npu"
        width = 4
        lens = [130, 70]
        prefixes = [length - width for length in lens]
        batch = make_extend_batch(
            req_ids=[1, 2],
            seq_lens=lens,
            prefixes=prefixes,
            extends=[width, width],
            out_cache_loc=list(range(2 * width)),
            device=device,
        )
        current_valid = torch.tensor(
            [True, True, False, True, True, False, True, True],
            dtype=torch.bool,
            device=device,
        )
        plan = make_fused_prefill_plan(batch, manager, current_valid=current_valid)
        table = pool.req_to_token.cpu()
        expected_source, expected_dest, expected_valid = prefill_host_plan_reference(
            [1, 2], lens, table
        )
        torch.testing.assert_close(
            plan.source.cpu().long(), expected_source, rtol=0, atol=0
        )
        torch.testing.assert_close(
            plan.destination.cpu().long(), expected_dest, rtol=0, atol=0
        )
        torch.testing.assert_close(plan.valid.cpu(), expected_valid, rtol=0, atol=0)
        assert plan.total_tokens == sum(lens)
        starts = [0, lens[0]]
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
        eligible = torch.ones(2 * width, dtype=torch.bool, device=device)
        expected_mapping = mapping_device_reference(plan, current_valid, dst, eligible)
        assert plan.current_mapping is not None
        for actual, expected in zip(plan.current_mapping, expected_mapping):
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_prefill_get_forward_kv_uses_host_and_current_overlay():
    with _prefill_manager() as (manager, pool):
        device = "npu"
        width = 4
        lens = [130, 70]
        prefixes = [length - width for length in lens]
        table = pool.req_to_token.cpu()
        current_positions = [
            table[row_idx + 1, prefix : prefix + width].tolist()
            for row_idx, prefix in enumerate(prefixes)
        ]
        batch = make_extend_batch(
            req_ids=[1, 2],
            seq_lens=lens,
            prefixes=prefixes,
            extends=[width, width],
            out_cache_loc=current_positions[0] + current_positions[1],
            device=device,
        )
        host_tokens = 2 * 1024
        host_payload = torch.zeros((host_tokens, 576), dtype=torch.bfloat16)
        token_ids = torch.arange(host_tokens, dtype=torch.int32)
        host_payload[:, 0] = ((token_ids % 64) + 1).to(torch.bfloat16)
        host_payload[:, 1] = (((token_ids // 64) % 64) + 1).to(torch.bfloat16)
        host_payload[:, 2] = 7
        # Poison the host copy of current positions so reading stale host KV
        # instead of the current overlay causes an exact mismatch.
        for positions in current_positions:
            host_payload[positions] = -99
        manager.host_k_buffer[0].view(-1, 512).copy_(host_payload[:, :512])
        manager.host_v_buffer[0].view(-1, 64).copy_(host_payload[:, 512:])

        current_valid = torch.tensor(
            [True, True, False, True, True, True, True, False],
            dtype=torch.bool,
            device=device,
        )
        current_nope = torch.empty(
            (2 * width, 1, 512), dtype=torch.bfloat16, device=device
        )
        current_rope = torch.empty(
            (2 * width, 1, 64), dtype=torch.bfloat16, device=device
        )
        for row in range(2 * width):
            current_nope[row].fill_(100 + row)
            current_rope[row].fill_(200 + row)
        plan = make_fused_prefill_plan(batch, manager, current_valid=current_valid)
        manager.prefill_nope.fill_(-77)
        manager.prefill_rope.fill_(-77)
        nope, rope = manager.get_forward_kv(
            0,
            batch,
            plan=plan,
            current=(
                (current_nope, current_rope),
                torch.zeros(2 * width, dtype=torch.long, device=device),
                current_valid,
            ),
        )
        torch.npu.synchronize()
        cur_n = current_nope.cpu().reshape(2 * width, 512)
        cur_r = current_rope.cpu().reshape(2 * width, 64)
        # Build the expected gather result purely from business inputs: the
        # per-request physical mapping, prefixes, lengths and current KV.
        expected = torch.cat(
            [
                host_payload[table[1, : lens[0]].long()],
                host_payload[table[2, : lens[1]].long()],
            ],
            dim=0,
        ).clone()
        starts = [0, lens[0]]
        valid_cpu = current_valid.cpu().bool()
        for row, prefix in enumerate(prefixes):
            for col in range(width):
                src = row * width + col
                dst = starts[row] + prefix + col
                if valid_cpu[src]:
                    expected[dst, :512] = cur_n[src]
                    expected[dst, 512:] = cur_r[src]
        torch.testing.assert_close(
            nope.cpu().reshape(expected.shape[0], 512),
            expected[:, :512],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            rope.cpu().reshape(expected.shape[0], 64),
            expected[:, 512:],
            rtol=0,
            atol=0,
        )


def test_prefill_get_forward_kv_workspace_matches_fallback_after_host_publication():
    with _prefill_manager() as (manager, pool):
        device = "npu"
        width = 4
        lens = [130, 70]
        prefixes = [length - width for length in lens]
        table = pool.req_to_token.cpu()
        current_positions = [
            table[row_idx + 1, prefix : prefix + width].tolist()
            for row_idx, prefix in enumerate(prefixes)
        ]
        batch = make_extend_batch(
            req_ids=[1, 2],
            seq_lens=lens,
            prefixes=prefixes,
            extends=[width, width],
            out_cache_loc=current_positions[0] + current_positions[1],
            device=device,
        )
        host_tokens = 2 * 1024
        host_payload = torch.zeros((host_tokens, 576), dtype=torch.bfloat16)
        token_ids = torch.arange(host_tokens, dtype=torch.int32)
        host_payload[:, 0] = ((token_ids % 64) + 1).to(torch.bfloat16)
        host_payload[:, 1] = (((token_ids // 64) % 64) + 1).to(torch.bfloat16)
        # Simulate offload_v2 publishing current token KV to host before the
        # prefill gather (fallback path reads the same host publication).
        for row_idx, prefix in enumerate(prefixes):
            physical = table[row_idx + 1, prefix : prefix + width].tolist()
            for col, position in enumerate(physical):
                host_payload[position] = 100 + row_idx * width + col
        manager.host_k_buffer[0].view(-1, 512).copy_(host_payload[:, :512])
        manager.host_v_buffer[0].view(-1, 64).copy_(host_payload[:, 512:])

        plan = make_fused_prefill_plan(batch, manager)
        nope_ws, rope_ws = manager.get_forward_kv(0, batch, plan=plan, current=None)
        nope_fb, rope_fb = manager.get_forward_kv(0, batch, plan=None)
        torch.npu.synchronize()
        expected = torch.cat(
            [
                host_payload[table[1, : lens[0]].long()],
                host_payload[table[2, : lens[1]].long()],
            ],
            dim=0,
        )
        for nope, rope in ((nope_ws, rope_ws), (nope_fb, rope_fb)):
            torch.testing.assert_close(
                nope.cpu().reshape(expected.shape[0], 512),
                expected[:, :512],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                rope.cpu().reshape(expected.shape[0], 64),
                expected[:, 512:],
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            nope_ws.cpu().reshape(expected.shape[0], 512),
            nope_fb.cpu().reshape(expected.shape[0], 512),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            rope_ws.cpu().reshape(expected.shape[0], 64),
            rope_fb.cpu().reshape(expected.shape[0], 64),
            rtol=0,
            atol=0,
        )


def test_prepare_forward_kv_plan_capacity_boundaries():
    with _prefill_manager(workspace_tokens=512) as (manager, _pool):

        def make_batch(total_tokens):
            return make_extend_batch(
                req_ids=[1, 0],
                seq_lens=[total_tokens, 0],
                prefixes=[0, 0],
                extends=[total_tokens, 0],
                out_cache_loc=list(range(total_tokens)),
            )

        plan_at_capacity = manager.prepare_forward_kv_plan(make_batch(512))
        assert plan_at_capacity is not None
        assert plan_at_capacity.total_tokens == 512
        assert manager.prepare_forward_kv_plan(make_batch(513)) is None
        assert manager.prepare_forward_kv_plan(make_batch(0)) is None

        original = manager.budget.prefill_workspace_tokens
        manager.budget.prefill_workspace_tokens = 0
        try:
            assert manager.prepare_forward_kv_plan(make_batch(512)) is None
        finally:
            manager.budget.prefill_workspace_tokens = original


def test_fp8_long_context_keeps_resident_table_compact():
    """A 1M context plus decode headroom grows only the source table."""
    if not is_npu_arch35():
        pytest.skip("FP8 sparse KV requires arch35 (A5)")
    budget = make_budget(
        request_rows=3,
        context_len=2**20 + 135,
        cache_tokens=16000,
        max_query_width=4,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=656,
        copy_sfa_query_heads=64,
    )
    assert budget.adapter_buffers["block_table"].shape == (3, 8194)
    assert budget.manager_buffers["planner_hbm_block_table"].shape == (3, 125)


def test_fp8_prefill_plan_page_table_and_valid_mask():
    if not is_npu_arch35():
        pytest.skip("FP8 prefill plan requires arch35 (A5)")
    device = "npu"
    page_size = 128
    batch = SimpleNamespace(
        batch_size=3,
        seq_lens=torch.tensor([1, 129, 0], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([1, 129, 0], dtype=torch.int32),
    )
    host_block_table = torch.tensor(
        [[5, -1, -1], [3, 1, -1], [0, 0, 0]],
        dtype=torch.int32,
        device=device,
    )
    plan = make_fp8_prefill_plan(batch, host_block_table, page_size)
    # Oracle: counts [1, 2, 0], total_pages 3, compact block table starts [0, 1].
    expected_counts = [1, 2, 0]
    expected_lengths = [1, 129, 0]
    expected_starts = [0, 1, 3]
    expected_host_pages = [5, 3, 1]
    expected_source, expected_valid = [], []
    for page, host_page in enumerate(expected_host_pages):
        row = 0 if page == 0 else 1
        logical_page = 0 if page != 2 else 1
        remaining = expected_lengths[row] - logical_page * page_size
        for offset in range(page_size):
            expected_source.append(host_page * page_size + offset)
            expected_valid.append(offset < remaining)
    assert plan.total_pages == 3
    torch.testing.assert_close(
        plan.source.cpu(),
        torch.tensor(expected_source, dtype=plan.source.dtype),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        plan.destination.cpu(),
        torch.arange(3 * page_size, dtype=plan.destination.dtype),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        plan.valid.cpu(),
        torch.tensor(expected_valid, dtype=torch.bool),
        rtol=0,
        atol=0,
    )
    max_pages = max(expected_counts)
    expected_table = torch.zeros(
        (len(expected_counts), max(1, max_pages)), dtype=torch.int32
    )
    for row, count in enumerate(expected_counts):
        for page in range(max_pages):
            expected_table[row, page] = (
                expected_starts[row] + page if page < count else 0
            )
    torch.testing.assert_close(plan.block_table.cpu(), expected_table, rtol=0, atol=0)


def test_fp8_prefill_plan_empty_batch():
    if not is_npu_arch35():
        pytest.skip("FP8 prefill plan requires arch35 (A5)")
    device = "npu"
    batch = SimpleNamespace(
        batch_size=2,
        seq_lens=torch.tensor([0, 0], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([0, 0], dtype=torch.int32),
    )
    host_block_table = torch.zeros((2, 2), dtype=torch.int32, device=device)
    plan = make_fp8_prefill_plan(batch, host_block_table, 128)
    assert plan.total_pages == 0
    assert plan.source.numel() == 0
    assert plan.destination.numel() == 0
    assert plan.valid.numel() == 0
    assert plan.block_table.cpu().tolist() == [[0], [0]]
