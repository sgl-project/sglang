"""QSA/NEXTN production planning, arena ownership and verify rollback on CPU."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.layers.attention.qsa.kernel import average_pool_qsa_keys
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_pending_ring_slots,
)
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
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
    for cache, part_name in zip(
        caches, ("qsa_compressed_k", "qsa_draft_0_compressed_k")
    ):
        router = cache.layer_router
        buffers = router.part_view(part_name)
        assert buffers is not None
        assert cache.qsa_compressed_k_buffer_pool is buffers
        assert set(router.part_indices(part_name)) == set(router.layer_ids())
        for layer_id in router.layer_ids():
            route = router.read(layer_id, part_name)
            assert route.route.sub_pool == plan.owner().name
            assert route.view is buffers
            assert (
                cache.get_qsa_compressed_k_buffer(layer_id)
                is route.view[route.view_layer_id]
            )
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
    with mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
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


@pytest.mark.parametrize("replayssm_spec", [False, True])
def test_verify_scratch_coexists_with_qsa_pending_and_padding_sink(replayssm_spec):
    with qsa_configurator(replayssm_spec=replayssm_spec) as cfg:
        storage, plan, caches = build_qsa_storage(cfg)
        request = plan.requests()[0]
        parts = plan_request_parts(plan, storage.allocator.arena)
        assert ("intermediate_ssm" in parts) is not replayssm_spec
        assert "intermediate_conv_window.0" in parts
        assert "accept_count" in parts
        for prefix in ("qsa", "qsa_draft_0"):
            assert f"{prefix}_pending_k" in parts
            assert f"{prefix}_pending_rope" in parts
        assert set(request.layer_ids) == {0, 1, 2}
        runner = qsa_runner_ids(storage, caches[0])
        sink = plan.request_padding_unit(request)
        assert sink > 0
        assert runner.request_ids().ids(torch.tensor([0])).item() == sink
        backend = QwenSparseAttnBackend()
        assert backend._request_padding_unit(torch.device("cpu")) == 0
        backend.runner_ids = runner
        padding_unit = backend._request_padding_unit(torch.device("cpu"))
        assert padding_unit.tolist() == [sink]
        with mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
            rotary = MRotaryEmbedding(
                128, 128, 256, 10000, True, torch.bfloat16, mrope_section=[16, 24, 24]
            )
        indexer = QSAIndexer(cfg.model_config.hf_config, layer_id=0, rotary_emb=rotary)
        entries = storage.allocator.arena.entries(request.name)
        rows = storage.take_rows(1)
        unit = runner.request_ids().ids(torch.tensor(rows)).item()
        assert unit != sink
        parts["intermediate_conv_window.0"][:, unit].fill_(7)
        # The dummy request's scratch and pending ring never alias token/state padding.
        owner = plan.owner()
        owner_bytes = owner.unit * owner.spec.entry_bytes()
        assert sink * request.spec.entry_bytes() >= owner_bytes
        assert (storage.allocator.arena.raw[:owner_bytes] == 0).all()
        ring_size, compress_ratio = 8, 4
        for length in (8, 10):
            positions = torch.arange(length)
            token_to_batch_idx = torch.zeros(length, dtype=torch.int64)
            sequence_lengths = torch.tensor([length])
            discarded = positions < (length // compress_ratio) * compress_ratio
            expected = (
                torch.where(discarded, sink * ring_size, unit * ring_size)
                + positions % ring_size
            )
            for padding in (sink, padding_unit.squeeze(0), padding_unit):
                metadata = QSAIndexerMetadata(
                    sequence_lengths=sequence_lengths,
                    token_to_batch_idx=token_to_batch_idx,
                    token_slot_table=storage.requests.req_to_token[rows],
                    out_cache_loc=torch.empty(0, dtype=torch.int64),
                    token_to_kv_pool=caches[0],
                    compress_ratio=compress_ratio,
                    block_topk=indexer.block_topk,
                    req_pool_indices=torch.tensor(rows),
                    pending_ring_indices=torch.tensor([unit]),
                    pending_ring_padding_unit=padding,
                )
                direct_slots = build_pending_ring_slots(
                    token_to_batch_idx=token_to_batch_idx,
                    req_pool_indices=metadata.pending_ring_indices,
                    sequence_lengths=sequence_lengths,
                    logical_positions=positions,
                    compress_ratio=compress_ratio,
                    ring_size=ring_size,
                    is_extend=True,
                    padding_request_id=padding,
                )
                indexer_slots = indexer._pending_ring_slots(
                    metadata, positions, is_extend=True
                )
                for slots in (direct_slots, indexer_slots):
                    torch.testing.assert_close(slots, expected, rtol=0, atol=0)
                    assert (slots[discarded] >= ring_size).all()
                    indices = slots // ring_size, slots % ring_size
                    for prefix in ("qsa", "qsa_draft_0"):
                        pending_k = parts[f"{prefix}_pending_k"]
                        pending_rope = parts[f"{prefix}_pending_rope"]
                        pending_k[:, indices[0], indices[1]] = 11
                        pending_rope[indices] = 13
                        assert (pending_k[:, indices[0], indices[1]] == 11).all()
                        assert (pending_rope[indices] == 13).all()
                        assert (parts["intermediate_conv_window.0"][:, unit] == 7).all()
                        assert (storage.allocator.arena.raw[:owner_bytes] == 0).all()
        storage.release_rows(rows)
        reused = storage.take_rows(1)
        reused_unit = runner.request_ids().ids(torch.tensor(reused)).item()
        assert (entries[reused_unit] == 0).all()
        storage.release_rows(reused)
        assert storage.accounting_violations() == []


@pytest.mark.parametrize("reverse", [False, True])
def test_pending_ring_declaration_order_matches_router(reverse):
    import msgspec

    original = QSAUnifiedKVCache.storage_parts

    def declare(*args, **kwargs):
        pages, requests = original(*args, **kwargs)
        if reverse:
            requests = tuple(
                msgspec.structs.replace(part, layer_ids=tuple(reversed(part.layer_ids)))
                if part.name == "qsa_pending_k"
                else part
                for part in requests
            )
        return pages, requests

    with (
        qsa_configurator() as cfg,
        mock.patch.object(QSAUnifiedKVCache, "storage_parts", side_effect=declare),
    ):
        if reverse:
            with pytest.raises(
                ValueError, match="pending-ring declaration layer order"
            ):
                build_qsa_storage(cfg)
        else:
            _, _, caches = build_qsa_storage(cfg)
            cache = caches[0]
            first, second = (cache.get_qsa_key_state_buffer(layer) for layer in (0, 2))
            first.zero_()
            second.fill_(17)
            assert cache.layer_router.route(2).index == 1
            assert cache.qsa_key_state_buffer_pool[1] is second
            assert (first == 0).all() and (second == 17).all()
            for cache in caches:
                assert (
                    cache.qsa_compressed_page_size
                    == cache.get_qsa_compressed_k_buffer(0).shape[1]
                )


def test_planned_read_table_rejects_short_shape_before_expansion():
    backend = QwenSparseAttnBackend()
    ids = torch.tensor([[3, 7], [9, 2]], dtype=torch.int32)
    backend.runner_ids = SimpleNamespace(
        reads_are_translated=True,
        read_table=lambda *args, **kwargs: SimpleNamespace(ids=ids, entry_page_size=64),
    )
    batch = SimpleNamespace(req_pool_indices=torch.tensor([1, 2]), iteration_ids=None)
    with pytest.raises(ValueError, match="2 page columns.*129 tokens require 3"):
        backend._token_slot_table(batch, batch.req_pool_indices, 129)
    table = backend._token_slot_table(batch, batch.req_pool_indices, 65)
    torch.testing.assert_close(table[:, 0], ids[:, 0] * 64, rtol=0, atol=0)
    torch.testing.assert_close(table[:, 64], ids[:, 1] * 64, rtol=0, atol=0)


@pytest.mark.parametrize("translated", [False, True])
@pytest.mark.parametrize("rows", [1, 2])
def test_sm120_direct_decode_requires_static_pool(monkeypatch, translated, rows):
    from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa

    backend = QwenSparseAttnBackend()
    backend.runner_ids = SimpleNamespace(reads_are_translated=translated)
    backend.forward_metadata = mock.Mock(row_req_pool_indices=None)
    backend.req_to_token_pool = mock.Mock()
    backend.token_to_kv_pool = mock.Mock()
    kv = backend.token_to_kv_pool.layer_router.read.return_value
    kv.view = SimpleNamespace(use_hnd=not translated, page_size=64, head_num=2)
    # Composite pages are token-first within a page, static HND is head-first.
    shape = (2, 64, 2, 256) if translated else (2, 2, 64, 256)
    buf = torch.randn(shape, dtype=torch.bfloat16)
    kv.key.return_value = kv.value.return_value = buf
    monkeypatch.setattr(qsa, "_sm120_fp4_sparse_decode", lambda: True)
    monkeypatch.setattr(qsa, "sm120_qwen_request_rows", lambda: 1)
    monkeypatch.setattr(qsa, "_resolve_trtllm_sparse_decode", lambda: mock.sentinel.trt)
    q = mock.Mock(is_cuda=True, shape=(rows, 16, 256), dtype=torch.bfloat16)
    layer = SimpleNamespace(layer_id=0, scaling=0.0625)
    batch = SimpleNamespace(req_pool_indices=torch.arange(rows))
    with (
        mock.patch(
            "sglang.kernels.ops.attention.qsa_fp4_sparse_decode.qsa_fp4_sparse_decode"
        ) as direct,
        mock.patch.object(backend, "_forward_trtllm_sparse") as gather,
    ):
        backend._forward_paged_attention(q, layer, batch, torch.zeros((rows, 1)))
        use_direct = not translated and rows <= qsa.sm120_qwen_request_rows()
        assert direct.call_count == int(use_direct)
        assert gather.call_count == int(not use_direct)
        if use_direct:
            assert direct.call_args.args[1] is buf
        else:
            passed_k = gather.call_args.args[1]
            assert passed_k.shape == (2, 64, 2, 256)
            assert passed_k.data_ptr() == buf.data_ptr()
            if not translated:
                torch.testing.assert_close(passed_k[1, 3], buf[1, :, 3])


def test_compressed_page_size_is_cached(pools):
    _, _, _, caches = pools
    for cache in caches:
        with mock.patch.object(
            cache.layer_router, "part_view", wraps=cache.layer_router.part_view
        ) as pv:
            for _ in range(8):
                assert cache.qsa_compressed_page_size == 16
            assert pv.call_count == 1


def test_nextn_lazy_checkpoint_prefix_continuation():
    from array import array

    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.decode_tracking import (
        plan_verify_tracking,
        settle_decode_tracking,
    )
    from sglang.srt.speculative.verify_progress import VerifyProgress
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.kv.advance import TrackingAdvance
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.sampling.sampling_params import SamplingParams

    previous = get_fused_op_backend()
    set_fused_op_backend(KernelBackend.TORCH)
    try:
        with qsa_configurator(extra_buffer_lazy=True, mamba_track_interval=128) as cfg:
            storage, _, caches = build_qsa_storage(cfg, extra_buffer_lazy=True)
            a, table = storage.allocator, storage.requests
            state = a.state
            tree = UnifiedRadixCache(
                CacheInitParams(
                    disable=False,
                    req_to_token_pool=table,
                    token_to_kv_pool_allocator=a,
                    page_size=64,
                    tree_slots=storage.tree_slots(),
                    enable_mamba_extra_buffer=True,
                    enable_mamba_extra_buffer_lazy=True,
                    tree_core_backend="python",
                )
            )
            logical = a.alloc(128)
            prefix = logical[:64]
            physical = a.full_attn_allocator.ids.translate(logical)
            with mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
                rotary = MRotaryEmbedding(
                    128,
                    128,
                    256,
                    10000,
                    True,
                    torch.bfloat16,
                    mrope_section=[16, 24, 24],
                )
            consumers = []
            for cache in caches:
                indexer = QSAIndexer(
                    cfg.model_config.hf_config, layer_id=0, rotary_emb=rotary
                )
                indexer.k_layernorm.to(dtype=torch.bfloat16)
                keys = torch.randn(128, 1, 128, dtype=torch.bfloat16)
                kv = keys.expand(-1, 2, -1).contiguous()
                cache.set_kv_buffer(
                    SimpleNamespace(layer_id=0),
                    KVWriteLoc(physical[:64], physical=True),
                    kv[:64],
                    -kv[:64],
                )
                compressed = indexer.normalize_compressed_keys(
                    average_pool_qsa_keys(keys[:64].reshape(16, 4, 1, 128)),
                    torch.arange(0, 64, 4),
                )
                cache.set_qsa_compressed_k_buffer(0, physical[:64:4] // 4, compressed)
                consumers.append((cache, indexer, keys, kv, compressed.clone()))
            checkpoint = state.slots.alloc(1)
            state_tensors = (
                *state.pool.mamba_cache.conv,
                state.pool.mamba_cache.temporal,
            )

            def state_row(slot):
                return int(a.state_ids(state.sub_pool).ids(slot.reshape(1))[0])

            for tensor in state_tensors:
                tensor[:, state_row(checkpoint)].fill_(3)
            tokens = array("q", range(128))
            tree.insert(
                InsertParams(
                    key=RadixKey(tokens[:64]), value=prefix, mamba_value=checkpoint
                )
            )
            req = Req(
                rid="qsa-lazy-prefix",
                origin_input_text="",
                origin_input_ids=tokens[:126],
                sampling_params=SamplingParams(temperature=0, max_new_tokens=8),
            )
            req.init_next_round_input(tree)
            assert req.prefix_len == 64
            assert torch.equal(req.kv.mamba_cow_src_index, checkpoint)
            storage.acquire([req])
            row = req.kv.req_pool_idx
            table.write((row, slice(0, 128)), logical)
            kept_pos = req.kv.mamba_next_track_idx
            kept_slot = req.kv.mamba_ping_pong_track_buffer[kept_pos].clone()
            assert req.kv.mamba_ping_pong_empty == [False, True]
            for slot in (req.kv.mamba_pool_idx, kept_slot):
                storage.copy_state(state.sub_pool, checkpoint, slot.reshape(1))
                for tensor in state_tensors:
                    assert (tensor[:, state_row(slot)] == 3).all()
            storage.advance(
                req, tracking=TrackingAdvance(boundary=64, last_position=kept_pos)
            )
            req.kv.kv_committed_len = 126
            req.kv.kv_allocated_len = 128
            unit = (
                qsa_runner_ids(storage, caches[0])
                .request_ids()
                .ids(torch.tensor([row]))
            )

            def update(consumer, start, stop, extend):
                cache, indexer, keys, kv, _ = consumer
                cache.set_kv_buffer(
                    SimpleNamespace(layer_id=0),
                    KVWriteLoc(physical[start:stop], physical=True),
                    kv[start:stop],
                    -kv[start:stop],
                )
                positions = torch.arange(start, stop)
                ends = torch.arange((start // 4 + 1) * 4 - 1, stop, 4)
                md = SimpleNamespace(
                    token_to_kv_pool=cache,
                    req_pool_indices=torch.tensor([row]),
                    pending_ring_indices=unit,
                    token_to_batch_idx=torch.zeros_like(positions),
                    sequence_lengths=torch.tensor([stop]),
                    compress_member_rows=ends - 3 - start if extend else None,
                    extend_rope_matrix=None,
                    compress_group_positions=ends,
                    compress_sequence_ids=torch.zeros_like(ends),
                    compress_group_ring_locs=None,
                    write_locs=physical[ends] // 4,
                    is_cuda_graph=False,
                )
                indexer.update_key_state_and_compress(
                    keys[start:stop], positions, positions, md
                )

            # The aligned 64-token prefix is reused; the suffix stops mid-group.
            for consumer in consumers:
                update(consumer, 64, 126, True)
                cache, _, keys, _, _ = consumer
                ring = cache.get_qsa_key_state_buffer(0)
                torch.testing.assert_close(ring[int(unit), 4:6], keys[124:126])
            batch = ScheduleBatch(reqs=[req])
            batch.req_to_token_pool, batch.token_to_kv_pool_allocator = table, a
            batch.tree_cache = tree
            available = state.slots.available_size()
            batch.decode_tracking = plan_verify_tracking(
                batch, mamba_track_interval=128, max_span=4
            )
            assert state.slots.available_size() == available - 1
            next_pos = batch.decode_tracking.positions[0]
            assert next_pos != kept_pos
            new_slot = req.kv.mamba_ping_pong_track_buffer[next_pos]
            # Plan first, then decode across the 128-token compression/checkpoint boundary.
            for consumer in consumers:
                update(consumer, 126, 127, False)
                update(consumer, 127, 128, False)
                cache, indexer, keys, kv, saved_prefix = consumer
                ck = cache.get_qsa_compressed_k_buffer(0)
                locs = physical[::4] // 4
                expected = indexer.normalize_compressed_keys(
                    average_pool_qsa_keys(keys.reshape(32, 4, 1, 128)),
                    torch.arange(0, 128, 4),
                )
                torch.testing.assert_close(
                    ck[locs // 16, locs % 16], expected, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    ck[locs[:16] // 16, locs[:16] % 16], saved_prefix, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    cache.get_key_buffer(0)[physical // 64, physical % 64],
                    kv,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    cache.get_value_buffer(0)[physical // 64, physical % 64],
                    -kv,
                    rtol=0,
                    atol=0,
                )
            req.kv.kv_committed_len = 128
            for tensor in state_tensors:
                assert (tensor[:, state_row(kept_slot)] == 3).all()
                tensor[:, state_row(req.kv.mamba_pool_idx)].fill_(7)
            storage.copy_state(
                state.sub_pool, req.kv.mamba_pool_idx.reshape(1), new_slot.reshape(1)
            )
            settle_decode_tracking(
                tree,
                req,
                batch,
                0,
                verify=VerifyProgress(start=126, end=128, device_end=128),
            )
            assert req.kv.mamba_last_track_seqlen == 128
            assert req.kv.mamba_last_track_idx == next_pos
            assert req.kv.mamba_ping_pong_empty[kept_pos]
            for tensor in state_tensors:
                assert (tensor[:, state_row(checkpoint)] == 3).all()
                assert (tensor[:, state_row(new_slot)] == 7).all()
            tree.sanity_check()
            assert storage.accounting_violations() == []
    finally:
        set_fused_op_backend(previous)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
