"""QSA target and fused draft indexes follow the same FULL page without aliasing."""

from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import torch

from sglang.srt.layers.attention.qsa.config import QSAProfile
from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseMultiStepDraftBackend,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import MHAGeometry, StateGeometry, kv_layer_decls
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    DenseDraftRegion,
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.qsa_kv_pool import (
    QSAUnifiedKVCache,
    qsa_cache_factory,
    with_qsa_storage,
)
from sglang.srt.mem_cache.unified_draft_pool import bind_fused_draft
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def test_qsa_relocation_keeps_target_and_draft_indexes_distinct():
    setup_allocator_context()
    try:
        _check_qsa_relocation()
    finally:
        reset_context()


def _check_qsa_relocation():
    page_size, ratio = 64, 8
    profile = QSAProfile(
        n_heads=8, kv_heads=1, head_dim=8, budget=4096, compress_ratio=ratio
    )
    placement = FusedDraftPlacement.from_counts(
        counts={"full": [1, 1]},
        regions={
            "full": DenseDraftRegion(
                lane_num=2, head_num=1, head_dim=8, store_dtype=torch.bfloat16
            )
        },
    )
    decls = kv_layer_decls(
        full_layer_ids=(7,),
        full_geometry=MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        ),
        state_layer_ids=(8,),
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        ),
        checkpoint_interval=page_size,
    )
    plan = plan_kv_storage(decls, page_size=page_size, fused_draft=placement)
    short_ratio = msgspec.structs.replace(profile, compress_ratio=2)
    for target, draft in ((short_ratio, profile), (profile, short_ratio)):
        with pytest.raises(ValueError, match="maximum speculative verify width"):
            with_qsa_storage(
                plan,
                target,
                torch.bfloat16,
                draft_profile=draft,
                max_verify_tokens=4,
            )
    plan = with_qsa_storage(
        plan,
        profile,
        torch.bfloat16,
        draft_profile=profile,
        max_verify_tokens=4,
    )
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=640,
            state_slots=16,
            max_running_requests=2,
            context_len=128,
            req_to_token_row_width=128,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=7,
            end_layer=9,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            state_cache_params=SimpleNamespace(layers=(8,)),
            cache_factory=qsa_cache_factory(profile),
        ),
    )
    allocator = storage.allocator
    arena = allocator.arena
    draft_model = RadixAttention(
        num_heads=8, head_dim=8, scaling=1.0, num_kv_heads=1, layer_id=7
    )
    draft_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            indexer_n_heads=profile.n_heads,
            indexer_kv_heads=profile.kv_heads,
            indexer_head_dim=profile.head_dim,
            indexer_budget=profile.budget,
            indexer_compress_ratio=ratio,
        )
    )
    with pytest.raises(ValueError, match="request scratch"):
        qsa_cache_factory(profile)()
    with pytest.raises(ValueError, match="FULL lanes"):
        QSAUnifiedKVCache(
            profile=profile,
            request_parts=storage.scratch.tensors,
            draft_runner=0,
            owner="full",
            layer_maps=[("window", None, {7: 0})],
        )

    drafts = [
        bind_fused_draft(
            placement=placement,
            runner=runner,
            arena=arena,
            plan=plan,
            owner="full",
            target_state=allocator.state,
            model=draft_model,
            model_config=draft_config,
            req_to_token_pool=storage.requests,
            page_size=page_size,
            cache_factory=qsa_cache_factory(
                profile, draft_runner=runner, request_parts=storage.scratch.tensors
            ),
        ).token_to_kv_pool
        for runner in (0, 1)
    ]
    logical_pages = [allocator.alloc(page_size) for _ in range(3)]
    owner = allocator.full_attn_allocator
    physical_before = owner.ids.translate(logical_pages[2])
    compressed_before = physical_before[::ratio] // ratio
    pending_slots = torch.arange(2 * ratio, 4 * ratio)
    caches = (allocator.get_kvcache(), *drafts)
    for tag, cache in enumerate(caches, start=1):
        cache.get_key_buffer(7)[physical_before] = tag
        cache.get_value_buffer(7)[physical_before] = -tag
        cache.set_qsa_compressed_k_buffer(
            7, compressed_before, torch.full((page_size // ratio, 1, 8), 10 * tag)
        )
        cache.set_qsa_key_state_buffer(
            7, pending_slots, torch.full((2 * ratio, 1, 8), 20 * tag)
        )
        cache.set_qsa_rope_position_buffer(pending_slots, torch.full((2 * ratio,), tag))

    allocator.free(logical_pages[1])
    owner.flush_for_allocation()
    physical_after = owner.ids.translate(logical_pages[2])
    assert not torch.equal(physical_before, physical_after)
    for tag, cache in enumerate(caches, start=1):
        assert (cache.get_key_buffer(7)[physical_after] == tag).all()
        assert (cache.get_value_buffer(7)[physical_after] == -tag).all()
        compressed_after = physical_after[::ratio] // ratio
        assert (
            cache.get_qsa_compressed_k_buffer(7)[compressed_after] == 10 * tag
        ).all()
        assert (cache.get_qsa_key_state_buffer(7)[pending_slots] == 20 * tag).all()
        assert (cache.get_qsa_rope_position_buffer(pending_slots) == tag).all()

    # The first draft step closes a compression group, and the next step
    # crosses to a different page. Both must use the post-compaction mapping.
    logical = torch.cat((logical_pages[2], logical_pages[0]))
    physical = owner.ids.translate(logical)
    req_to_token = storage.requests.req_to_token
    req_to_token[1, : logical.numel()] = logical.int()
    target_ids = RunnerIds(
        req_to_token=req_to_token,
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=caches[0],
        page_size=page_size,
        device="cpu",
    )
    draft_ids = RunnerIds(
        req_to_token=req_to_token,
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=drafts[0],
        page_size=page_size,
        device="cpu",
        is_draft_worker=True,
    )
    draft_backend = QwenSparseMultiStepDraftBackend(
        SimpleNamespace(
            runner_ids=draft_ids,
            device="cpu",
            model_config=SimpleNamespace(
                context_len=128, hf_config=draft_config.hf_config
            ),
            token_to_kv_pool=drafts[0],
            req_to_token_pool=storage.requests,
        ),
        topk=1,
        speculative_num_steps=3,
    )
    length = page_size - 1
    batch = SimpleNamespace(
        req_pool_indices=torch.tensor([1]),
        seq_lens=torch.tensor([length]),
        seq_lens_cpu=torch.tensor([length]),
        positions=torch.tensor([length]),
    )
    iteration = target_ids.plan(
        req_pool_indices=batch.req_pool_indices,
        seq_lens=batch.seq_lens,
        seq_lens_cpu=batch.seq_lens_cpu,
        write_virtual=logical[length : length + 3],
        read_extent=3,
    )
    iteration.bind(batch, draft_ids)
    for step, backend in enumerate(draft_backend.attn_backends):
        step_batch = draft_backend._make_step_forward_batch(batch, step)
        metadata = backend._metadata_from_forward_batch(step_batch)
        pos = length + step
        assert torch.equal(metadata.token_slot_table[0], physical[: pos + 1])
        write_loc = backend._cache_write_loc(step_batch)
        assert write_loc.physical and write_loc.loc.item() == physical[pos].item()
        expected_index = physical[pos].item() // ratio if step == 0 else 0
        assert metadata.indexer_metadata.write_locs.tolist() == [expected_index]


def test_qsa_verify_gathers_each_requests_physical_pages():
    page_ids = torch.tensor([[5, 12, 3], [8, 18, 6]], dtype=torch.int32)
    iteration_ids = object()
    read_table = Mock(return_value=SimpleNamespace(ids=page_ids, entry_page_size=64))
    runner = SimpleNamespace(
        runner_ids=SimpleNamespace(reads_are_translated=True, read_table=read_table),
        device="cpu",
        model_config=SimpleNamespace(
            context_len=256,
            hf_config=SimpleNamespace(indexer_compress_ratio=8),
        ),
        token_to_kv_pool=SimpleNamespace(
            qsa_compress_ratio=8,
            qsa_block_topk=512,
            qsa_compressed_page_size=8,
            qsa_pending_ring_size=16,
        ),
    )
    draft = QwenSparseMultiStepDraftBackend(runner, topk=1, speculative_num_steps=3)
    assert draft.runner_ids is runner.runner_ids
    assert all(
        backend.runner_ids is runner.runner_ids for backend in draft.attn_backends
    )
    backend = draft.attn_backends[0]
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(topk=1, draft_token_num=3),
        seq_lens=torch.tensor([71, 127]),
        seq_lens_cpu=torch.tensor([71, 127]),
        req_pool_indices=torch.tensor([9, 4]),
        extend_seq_lens=torch.tensor([2, 3]),
        positions=torch.tensor([71, 72, 127, 128, 129]),
        out_cache_loc=torch.tensor([775, 776, 1215, 384, 385]),
        iteration_ids=iteration_ids,
    )

    metadata = backend._metadata_from_forward_batch(batch)

    read_table.assert_called_once_with(iteration_ids, rows=2)
    assert metadata.row_req_pool_indices.tolist() == [9, 9, 4, 4, 4]
    assert metadata.token_slot_table[:, ::64].tolist() == [
        [320, 768, 192],
        [320, 768, 192],
        [512, 1152, 384],
        [512, 1152, 384],
        [512, 1152, 384],
    ]
    assert metadata.indexer_metadata.write_locs.tolist() == [96, 151, 0, 0, 0]


def test_qsa_backend_new_instance_defaults_to_untranslated_reads():
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )

    req_to_token = torch.arange(16, dtype=torch.int32).view(2, 8)
    row_req = torch.tensor([1, 0], dtype=torch.int32)
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    metadata = SimpleNamespace(row_req_pool_indices=row_req)
    batch = SimpleNamespace(req_pool_indices=torch.zeros_like(row_req))

    assert not backend._reads_are_translated
    table, rows = backend._cache_read_source(metadata, batch)
    assert table is req_to_token
    assert rows is row_req


def test_qsa_pending_ring_preserves_committed_keys_after_rejection():
    ratio = 4
    ring_size = 2 * ratio
    req_pool_indices = torch.tensor([1])
    ring = torch.full((2 * ring_size,), -1)

    def store(positions, keys):
        slots = build_pending_ring_slots(
            token_to_batch_idx=torch.zeros_like(positions),
            req_pool_indices=req_pool_indices,
            sequence_lengths=positions[-1:] + 1,
            logical_positions=positions,
            compress_ratio=ratio,
            is_extend=False,
            ring_size=ring_size,
        )
        ring[slots] = keys

    group = build_group_ring_slots(
        req_pool_indices=req_pool_indices,
        group_end_positions=torch.tensor([7]),
        sequence_ids=torch.tensor([0]),
        compress_ratio=ratio,
        ring_size=ring_size,
    )[0]

    # Length 6: positions 4 and 5 belong to the committed partial group.
    # Verify reaches positions 8 and 9 before compressing the group ending at 7.
    store(torch.arange(4, 6), torch.tensor([4, 5]))
    store(torch.arange(6, 10), torch.tensor([6, 7, 8, 9]))
    assert ring[group].tolist() == [4, 5, 6, 7]

    # Verify accepted through 6. The next window rewrites position 7 with
    # a different token before recompressing, without losing positions 4-6.
    store(torch.arange(7, 11), torch.tensor([70, 80, 90, 100]))
    assert ring[group].tolist() == [4, 5, 6, 70]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
