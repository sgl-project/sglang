"""Cross-request resident-row reuse and poison-KV isolation checks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_attention import (
    forward_fused_sparse_kv_offload,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ascend.sparse_kv_offload.reference_attention import (
    reference_attention,
)
from sglang.test.ascend.sparse_kv_offload.resident_cases import compact_pd_manager


PAGE_SIZE = 128


def _write_host_payload(manager, layer_id, payload):
    rows = payload.shape[0]
    manager.host_k_buffer[layer_id].view(-1, 512)[:rows].copy_(payload[:, :512])
    manager.host_v_buffer[layer_id].view(-1, 64)[:rows].copy_(payload[:, 512:])


def _payload_pattern(length, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(length, 576, generator=generator).to(torch.bfloat16)


def _page_perm(pages, req_id):
    shift = {4: 13, 5: 0, 6: 7}[req_id] % pages
    return (torch.arange(pages, dtype=torch.int32) + shift) % pages


def _physical_rows(perm, logical_ids):
    logical = torch.as_tensor(logical_ids, dtype=torch.long)
    return perm[logical // PAGE_SIZE].long() * PAGE_SIZE + logical % PAGE_SIZE


def test_cross_request_resident_row_reuse_has_no_stale_kv():
    torch.manual_seed(9200)
    device = "npu"
    heads = 4
    capacity = 2048
    length = capacity + 1
    context = 4096
    pages = context // PAGE_SIZE

    with compact_pd_manager() as (manager, pool):
        torch.npu.set_device(0)
        perms = {}
        for req_id in (4, 5, 6):
            perm = _page_perm(pages, req_id)
            perms[req_id] = perm
            pool.req_to_token[req_id, :context] = _physical_rows(
                perm, torch.arange(context, dtype=torch.long)
            ).to(device)
        key = torch.full(
            (pages, PAGE_SIZE, 1, 128), -8.0, dtype=torch.bfloat16, device=device
        )
        table = torch.zeros((2, pages), dtype=torch.int32, device=device)
        layer = SimpleNamespace(
            layer_id=0,
            tp_k_head_num=1,
            tp_q_head_num=heads,
            scaling=576**-0.5,
        )
        resident = manager.resident_pool
        lifecycle = pool.resident_row_lifecycle
        resident_row = None
        previous_req = None
        expected_ids = set(range(capacity - 1)) | {length - 1}

        def write_key_for_perm(perm):
            key_rows = key.view(-1, 128)
            key_rows[:, 0] = -8.0
            for logical, value in (
                (list(range(capacity - 1)), 16.0),
                ([length - 1], 32.0),
            ):
                physical = _physical_rows(perm, logical).to(device)
                key_rows[physical, 0] = value

        for step, req_id in enumerate((5, 6, 4, 5)):
            if previous_req is not None:
                lifecycle.release(previous_req)
                # Stale request-indexed and resident-indexed state must be
                # cleared when the new request reuses the same resident row.
                resident.short_resident_end[:, req_id] = 13
                lifecycle.admit([req_id])
                assert resident.request_to_resident[req_id].cpu().item() == resident_row
                assert resident.request_to_resident[previous_req].cpu().item() == 0
                assert resident.short_resident_end[:, req_id].cpu().tolist() == [-1]
                assert torch.all(resident.device_slot_map[0][resident_row].cpu() == -1)
                assert resident.last_prefix[resident_row].cpu().item() == -1
            else:
                lifecycle.admit([req_id])
                resident_row = int(resident.request_to_resident[req_id].cpu())
                assert resident_row > 0

            perm = perms[req_id]
            table[0] = perm.to(device)
            table[1] = perm.to(device)
            write_key_for_perm(perm)
            current_physical = int(_physical_rows(perm, [length - 1])[0])
            payload = _payload_pattern(context, 7000 + step)
            _write_host_payload(manager, 0, payload)
            expected_payload = payload.clone()
            fresh = torch.randn(2, 1, 576, dtype=torch.bfloat16, device=device)
            query = torch.randn(
                2, heads, 512, dtype=torch.bfloat16, device=device
            )
            rope = torch.randn(2, heads, 64, dtype=torch.bfloat16, device=device)
            iq = torch.zeros(2, 32, 128, dtype=torch.bfloat16, device=device)
            iq[:, :, 0] = 1
            weights = torch.full(
                (2, 32), 1.0 / 32.0, dtype=torch.bfloat16, device=device
            )
            inputs = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor(
                    [req_id, 0], dtype=torch.int32, device=device
                ),
                seq_lens=torch.tensor(
                    [length, 0], dtype=torch.int32, device=device
                ),
                positions=torch.tensor(
                    [length - 1, 0], dtype=torch.int64, device=device
                ),
                out_cache_loc=torch.tensor(
                    [current_physical, -1], dtype=torch.int64, device=device
                ),
                spec_info=None,
            )
            backend = SimpleNamespace(
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )
            plan = manager.lim_adapter.select(
                query=iq,
                weights=weights,
                key=key,
                block_table=table,
                forward_batch=inputs,
                slot_pool=resident.device_slot_map[0],
            )
            manager.prepare_copy_sfa_plan(plan)
            backend.forward_metadata.sparse_kv_lim_plan = plan
            output = forward_fused_sparse_kv_offload(
                backend,
                query,
                fresh[..., :512].contiguous(),
                None,
                layer,
                inputs,
                q_rope=rope,
                k_rope=fresh[..., 512:].contiguous(),
                topk_indices=plan.source_ids,
            ).clone()
            torch.npu.synchronize()
            expected_payload[current_physical] = fresh[0, 0].cpu()
            ids = plan.source_ids[0].cpu().long()
            assert ids.numel() == capacity
            assert torch.unique(ids).numel() == capacity
            assert set(ids.tolist()) == expected_ids
            physical_ids = _physical_rows(perm, ids)
            expected = reference_attention(
                query[0].cpu(),
                rope[0].cpu(),
                expected_payload[:context],
                physical_ids,
                layer.scaling,
            )
            torch.testing.assert_close(
                output.cpu().view(2, heads, 512)[0].float(),
                expected,
                rtol=0.025,
                atol=0.025,
            )
            assert plan.miss_counts.cpu().tolist() == [capacity, 0]
            assert manager.lim_adapter._pre_states[0].cpu().item() == -2
            previous_req = req_id
