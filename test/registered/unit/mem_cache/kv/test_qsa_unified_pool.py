"""QSA/NEXTN production planning, arena ownership and verify rollback on CPU."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.layers.attention.qsa.kernel import average_pool_qsa_keys
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseMultiStepDraftBackend,
)
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.mem_cache.kv.build import plan_request_parts
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.qsa_kv_pool import QSAUnifiedKVCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.qsa_unified_fixtures import (
    build_qsa_storage,
    qsa_configurator,
    qsa_runner_ids,
    relocate_qsa_requests,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.fixture(params=[torch.bfloat16, torch.float8_e4m3fn])
def pools(request):
    # CPU tests remain CPU tests even on a CUDA CI worker.
    previous = get_fused_op_backend()
    set_fused_op_backend(KernelBackend.TORCH)
    try:
        with qsa_configurator(request.param) as cfg:
            yield cfg, *build_qsa_storage(cfg)
    finally:
        set_fused_op_backend(previous)


def test_production_discovery_nextn_pricing_and_alignment(pools):
    cfg, storage, plan, caches = pools
    target = plan_kv_storage(cfg._kv_layer_decls(fused_draft=None), page_size=64)
    assert len(target.owner().spec.parts) == 2
    assert len(plan.owner().spec.parts) == 4
    dtype = caches[0].qsa_compressed_dtype
    assert (
        plan.owner().spec.page_bytes()
        == 64 * 3 * 2 * 128 * 2 * 2 + 3 * 16 * 128 * dtype.itemsize
    )
    assert plan.owner().spec.page_bytes() > target.owner().spec.page_bytes()
    full = plan.owner().spec
    for part in full.parts:
        if part.name.endswith("compressed_k"):
            assert part.alignment() == 16
            assert full.offsets()[part.name] % 16 == 0
    spec = plan.requests()[0].spec
    names = [p.name for p in spec.parts]
    assert names.index("mamba.replayssm_is_flush") < names.index("mamba.qsa_pending_k")
    assert not any("draft" in p.name for p in target.requests()[0].spec.parts)
    layout = spec.entry_layout()
    for part in spec.parts:
        if part.name.endswith("pending_k"):
            assert (part.name, 16) in spec.row_alignments
            assert layout.offsets[part.name] % 16 == 0
            assert layout.layer_strides[part.name] % 16 == 0
    assert spec.entry_bytes() % 16 == 0
    for cache in caches:
        for view in (
            cache.get_key_buffer(0),
            cache.get_value_buffer(0),
            cache.get_qsa_key_state_buffer(0),
            cache.get_qsa_compressed_k_buffer(0),
        ):
            assert view.data_ptr() % 16 == 0
            assert all(s * view.element_size() % 16 == 0 for s in view.stride()[:2])
        rope = cache.qsa_rope_position_buffer
        assert (
            rope.data_ptr() % 8 == 0 and rope.stride(0) * rope.element_size() % 8 == 0
        )
    placement = cfg._fused_draft_decision().placement
    with pytest.raises(ValueError, match="use QSA attention"):
        QSAUnifiedKVCache.storage_parts(
            (0, 2),
            parse_qsa_profile(cfg.model_config.hf_config),
            dtype,
            page_size=64,
            fused_draft=placement,
            draft_profile=None,
        )
    cfg.spec_aux_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace()
    )
    with pytest.raises(ValueError, match="use QSA attention"):
        cfg._kv_layer_decls(fused_draft=placement)
    assert storage.accounting_violations() == []


def test_arena_snapshot_relocation_compaction_and_zero_reuse(pools):
    _, storage, plan, caches = pools
    a = storage.allocator
    owner = a.full_attn_allocator
    rows = storage.take_rows(2)
    row_ids = torch.tensor(rows)
    ids = a.request_id_spaces()[plan.requests()[0].name]
    units = ids.ids(row_ids)
    assert not torch.equal(units, row_ids)
    parts = plan_request_parts(plan, a.arena)
    # Part declarations supply each tensor's row axis; no shape heuristics.
    declarations = plan.requests()[0].spec.parts
    for tag, decl in enumerate(declarations, 1):
        part = parts[decl.name.removeprefix("mamba.")]
        part.select(decl.row_axis, int(units[0])).fill_(tag)
    pages = list(a.alloc(3 * 64).split(64))
    before = owner.ids.translate(pages[0]).clone()
    for tag, cache in enumerate(caches, 1):
        for view, value in (
            (cache.get_key_buffer(0), tag),
            (cache.get_value_buffer(0), -tag),
        ):
            view[before // 64, before % 64] = value
        cache.set_qsa_compressed_k_buffer(
            0, before[::4] // 4, torch.ones(16, 1, 128) * tag
        )
    saved = a.get_cpu_copy(pages[0], req_pool_index=rows[0])
    a.load_cpu_copy(saved, pages[1], req_pool_index=rows[1])
    request_entries = a.arena.entries(plan.requests()[0].name)
    expected_request = request_entries[units[0]].clone()
    torch.testing.assert_close(
        request_entries[units[1]], expected_request, rtol=0, atol=0
    )
    moved = relocate_qsa_requests(storage, plan, row_ids)
    for unit in moved:
        torch.testing.assert_close(
            request_entries[unit], expected_request, rtol=0, atol=0
        )
    a.free(pages[2])
    assert torch.equal(owner.ids.translate(pages[0]), before)
    owner.flush_for_allocation()
    after = owner.ids.translate(pages[0])
    assert not torch.equal(after, before)
    for page in pages[:2]:
        loc = owner.ids.translate(page)
        for tag, cache in enumerate(caches, 1):
            assert (cache.get_key_buffer(0)[loc // 64, loc % 64] == tag).all()
            assert (cache.get_value_buffer(0)[loc // 64, loc % 64] == -tag).all()
            ck = cache.get_qsa_compressed_k_buffer(0).float()
            assert (ck[loc[::4] // 64, loc[::4] % 64 // 4] == tag).all()
    for page in pages[:2]:
        a.free(page)
    storage.release_rows(rows)
    reused = storage.take_rows(2)
    assert set(reused) == set(rows)
    assert (request_entries[ids.ids(torch.tensor(reused))] == 0).all()
    storage.release_rows(reused)
    assert storage.accounting_violations() == []
    assert a.request_allocators[plan.requests()[0].name].allocated_count() == 0


def test_indexer_verify_reject_overwrite_after_compaction(pools):
    cfg, storage, _, caches = pools
    a, cache = storage.allocator, caches[0]
    row = storage.take_rows(1)[0]
    req = torch.tensor([row])
    runner = qsa_runner_ids(storage, cache)
    unit = runner.request_ids().ids(req)
    pages = list(a.alloc(3 * 64).split(64))
    logical = torch.cat(pages[:2])
    storage.requests.req_to_token[row, :128] = logical.int()
    rotary = MRotaryEmbedding(
        128, 128, 256, 10000, True, torch.bfloat16, mrope_section=[16, 24, 24]
    )
    indexer = QSAIndexer(cfg.model_config.hf_config, layer_id=0, rotary_emb=rotary)
    indexer.k_layernorm.to(dtype=torch.bfloat16)
    keys = torch.randn(12, 1, 128, dtype=torch.bfloat16)
    committed = keys.clone()
    committed[7:11] = torch.randn(4, 1, 128, dtype=torch.bfloat16)

    def compress(start, stop, source, end):
        positions = torch.arange(start, stop)
        md = SimpleNamespace(
            token_to_kv_pool=cache,
            req_pool_indices=req,
            pending_ring_indices=unit,
            token_to_batch_idx=torch.zeros_like(positions),
            sequence_lengths=torch.tensor([stop]),
            compress_member_rows=None,
            compress_group_positions=torch.tensor([end]),
            compress_sequence_ids=torch.tensor([0]),
            compress_group_ring_locs=None,
            write_locs=a.full_attn_allocator.ids.translate(logical[end : end + 1]) // 4,
            is_cuda_graph=False,
        )
        indexer.update_key_state_and_compress(source, positions, positions, md)

    compress(0, 6, keys[:6], 3)
    compress(6, 10, keys[6:10], 7)
    compress(7, 11, committed[7:11], 7)
    torch.testing.assert_close(
        cache.get_qsa_key_state_buffer(0)[int(unit), 4:7], keys[4:7]
    )
    before = a.full_attn_allocator.ids.translate(logical).clone()
    a.free(pages[2])
    a.full_attn_allocator.flush_for_allocation()
    after = a.full_attn_allocator.ids.translate(logical)
    assert not torch.equal(before, after)
    compress(11, 12, committed[11:12], 11)
    ck = cache.get_qsa_compressed_k_buffer(0)
    for start in (0, 4, 8):
        expected = indexer.normalize_compressed_keys(
            average_pool_qsa_keys(committed[start : start + 4].unsqueeze(0)),
            torch.tensor([start]),
        ).to(ck.dtype)
        loc = after[start] // 4
        torch.testing.assert_close(
            ck[loc // 16, loc % 16].float(), expected[0].float(), rtol=0, atol=0
        )
    assert storage.accounting_violations() == []


def test_target_verify_uses_real_page_and_request_unit_translation(pools):
    cfg, storage, plan, caches = pools
    a = storage.allocator
    row = storage.take_rows(1)[0]
    pages = list(a.alloc(3 * 64).split(64))
    logical = torch.cat(pages[:2])
    storage.requests.req_to_token[row, :128] = logical.int()
    req = torch.tensor([row])
    unit = relocate_qsa_requests(storage, plan, req)
    a.free(pages[2])
    a.full_attn_allocator.flush_for_allocation()
    physical = a.full_attn_allocator.ids.translate(logical)
    target_ids = qsa_runner_ids(storage, caches[0])
    draft_ids = qsa_runner_ids(storage, caches[1], draft=True)
    backend = QwenSparseMultiStepDraftBackend(
        SimpleNamespace(
            runner_ids=draft_ids,
            device="cpu",
            token_to_kv_pool=caches[1],
            req_to_token_pool=storage.requests,
            model_config=SimpleNamespace(
                context_len=256, hf_config=cfg.model_config.hf_config
            ),
        ),
        topk=1,
        speculative_num_steps=3,
    )
    draft_ids.bind_and_verify_backends([backend])
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(topk=1, draft_token_num=4),
        seq_lens=torch.tensor([63]),
        seq_lens_cpu=torch.tensor([63]),
        req_pool_indices=req,
        extend_seq_lens=torch.tensor([4]),
        positions=torch.arange(63, 67),
        out_cache_loc=physical[63:67],
    )
    iteration = target_ids.plan(
        req_pool_indices=req,
        seq_lens=batch.seq_lens,
        seq_lens_cpu=batch.seq_lens_cpu,
        write_virtual=logical[63:67],
        read_extent=4,
    )
    iteration.bind(batch, draft_ids)
    md = backend.attn_backends[0]._metadata_from_forward_batch(batch)
    assert md.row_req_pool_indices.tolist() == [row] * 4
    torch.testing.assert_close(
        md.token_slot_table[:, :67], physical[:67].int().expand(4, -1), rtol=0, atol=0
    )
    assert (
        md.indexer_metadata.pending_ring_slots.tolist()
        == (unit * 8 + torch.arange(63, 67) % 8).tolist()
    )
    assert md.indexer_metadata.write_locs.tolist() == [int(physical[63] // 4), 0, 0, 0]
    assert storage.accounting_violations() == []
