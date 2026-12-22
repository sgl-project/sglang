"""CUDA consumers run on real ReplaySSM -> QSA -> NEXTN arena declarations."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.qsa_unified_fixtures import (
    build_qsa_storage,
    qsa_configurator,
    qsa_runner_ids,
    relocate_qsa_requests,
)

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class NoArenaCopies(TorchDispatchMode):
    """Reject materialization of arena views, including hidden contiguous copies."""

    def __init__(self, arena):
        super().__init__()
        self.pointer = arena.raw.untyped_storage().data_ptr()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.clone.default, torch.ops.aten._to_copy.default):
            assert args[0].untyped_storage().data_ptr() != self.pointer, (
                "copied an arena view"
            )
        return func(*args, **(kwargs or {}))


@pytest.fixture(params=[torch.bfloat16, torch.float8_e4m3fn])
def pools(request):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("NVIDIA CUDA required")
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("Hopper or newer required for FP8 MMA")
    torch.manual_seed(54731)
    with qsa_configurator(request.param) as cfg:
        storage, plan, caches = build_qsa_storage(cfg, "cuda")
        storage.allocator.arena.raw.zero_()
        yield storage, plan, caches


def tensor(values, dtype=torch.int32):
    return torch.tensor(values, device="cuda", dtype=dtype)


def equal(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)


def test_fused_indexer_survives_request_relocation_and_lazy_page_compaction(pools):
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    storage, plan, caches = pools
    a = storage.allocator
    row = storage.take_rows(1)[0]
    req = tensor([row], torch.int64)
    ids = qsa_runner_ids(storage, caches[0])
    pages = list(a.alloc(3 * 64).split(64))
    logical = torch.cat(pages[:2])
    rotary = MRotaryEmbedding(
        128, 128, 256, 10000, True, torch.bfloat16, mrope_section=[16, 24, 24]
    ).to(device="cuda")
    axis = torch.cat((torch.zeros(16), torch.ones(24), 2 * torch.ones(24))).to(
        device="cuda", dtype=torch.int32
    )
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
    consumers = ((caches[0], 0), (caches[0], 2), (caches[1], 0))
    saved = {}

    def check_saved():
        unit = int(ids.request_ids().ids(req)[0])
        loc = (
            a.full_attn_allocator.ids.translate(logical[tensor([3, 67], torch.int64)])
            // 4
        )
        for cache, layer in consumers:
            key, rope, compressed = saved[(id(cache), layer)]
            equal(cache.get_qsa_key_state_buffer(layer)[unit], key)
            equal(cache.qsa_rope_position_buffer[unit], rope)
            ck = cache.get_qsa_compressed_k_buffer(layer)
            equal(ck[loc // 16, loc % 16], compressed)

    def run(stage):
        unit = int(ids.request_ids().ids(req)[0])
        loc = (
            a.full_attn_allocator.ids.translate(logical[tensor([3, 67], torch.int64)])
            // 4
        )
        for cache, layer in consumers:
            keys = cache.get_qsa_key_state_buffer(layer)
            rope = cache.qsa_rope_position_buffer
            ck = cache.get_qsa_compressed_k_buffer(layer)
            assert keys.data_ptr() % 16 == 0 and ck.data_ptr() % 16 == 0
            assert not keys.is_contiguous() and not ck.is_contiguous()
            ring = keys.shape[1]
            slots = torch.arange(ring, device="cuda") + unit * ring
            groups = slots.int().view(2, 4)
            positions = torch.arange(stage * ring, (stage + 1) * ring, device="cuda")
            positions = torch.stack((positions, positions + 7, positions + 13))
            qk = torch.randn(ring, 5 * 128, device="cuda", dtype=torch.bfloat16)
            flat_keys = torch.zeros(
                keys.shape[0] * ring, 1, 128, device="cuda", dtype=keys.dtype
            )
            flat_rope = torch.zeros(
                rope.shape[0] * ring, 3, device="cuda", dtype=rope.dtype
            )
            flat_ck = torch.zeros(
                ck.shape[0] * 16, 1, 128, device="cuda", dtype=ck.dtype
            )
            expected_q = qsa_index_q_norm_rope_store(
                qk,
                positions,
                rotary.cos_sin_cache,
                axis,
                weight,
                slots,
                flat_keys,
                flat_rope,
                4,
                128,
                1e-6,
                True,
                out_dtype=ck.dtype,
            )
            qsa_index_k_compress_store(
                flat_keys,
                groups,
                flat_rope,
                rotary.cos_sin_cache,
                axis,
                weight,
                loc.int(),
                flat_ck,
                4,
                128,
                1e-6,
                True,
            )
            with NoArenaCopies(a.arena):
                actual_q = qsa_index_q_norm_rope_store(
                    qk,
                    positions,
                    rotary.cos_sin_cache,
                    axis,
                    weight,
                    slots,
                    keys,
                    rope,
                    4,
                    128,
                    1e-6,
                    True,
                    out_dtype=ck.dtype,
                )
                qsa_index_k_compress_store(
                    keys,
                    groups,
                    rope,
                    rotary.cos_sin_cache,
                    axis,
                    weight,
                    loc.int(),
                    ck,
                    4,
                    128,
                    1e-6,
                    True,
                )
            equal(actual_q, expected_q)
            equal(keys[unit], flat_keys.view(keys.shape)[unit])
            equal(rope[unit], flat_rope.view(rope.shape)[unit])
            equal(ck[loc // 16, loc % 16], flat_ck.float()[loc])
            saved[(id(cache), layer)] = (
                keys[unit].clone(),
                rope[unit].clone(),
                flat_ck.float()[loc],
            )

    run(0)
    relocate_qsa_requests(storage, plan, req)
    check_saved()
    run(1)
    before = a.full_attn_allocator.ids.translate(logical).clone()
    a.free(pages[2])
    equal(a.full_attn_allocator.ids.translate(logical), before)
    a.full_attn_allocator.flush_for_allocation()
    assert not torch.equal(a.full_attn_allocator.ids.translate(logical), before)
    check_saved()
    run(2)
    torch.cuda.synchronize()
    assert storage.accounting_violations() == []


def test_indexer_rejects_unaligned_addresses_and_byte_strides_on_host(pools):
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )

    _, _, caches = pools
    cache = caches[0]
    keys, rope = cache.get_qsa_key_state_buffer(0), cache.qsa_rope_position_buffer
    ck = cache.get_qsa_compressed_k_buffer(0)
    qk = torch.randn(1, 5 * 128, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(16, 128, device="cuda")
    axis, weight = (
        torch.zeros(64, device="cuda", dtype=torch.int32),
        torch.zeros(128, device="cuda", dtype=torch.bfloat16),
    )

    def malformed(shape, dtype, kind):
        # Deliberately invalid API inputs only; positive cases use KVArena views.
        units, slots, _, dim = shape
        if kind == "base":
            return torch.empty(units * slots * dim + 1, device="cuda", dtype=dtype)[
                1:
            ].view(shape)
        if kind == "unit":
            return torch.empty(units, slots * dim + 1, device="cuda", dtype=dtype)[
                :, :-1
            ].unflatten(1, (slots, 1, dim))
        return torch.empty(units, slots, 1, dim + 1, device="cuda", dtype=dtype)[
            ..., :-1
        ]

    for kind in ("base", "unit", "slot"):
        bad = malformed(keys.shape, keys.dtype, kind)
        with pytest.raises(RuntimeError, match="key_state_buffer.*aligned"):
            qsa_index_q_norm_rope_store(
                qk,
                tensor([0], torch.int64),
                cos,
                axis,
                weight,
                tensor([0], torch.int64),
                bad,
                rope,
                4,
                128,
                1e-6,
                True,
            )
        with pytest.raises(RuntimeError, match="key_state_buffer.*aligned"):
            qsa_index_k_compress_store(
                bad,
                tensor([[0, 1, 2, 3]]),
                rope,
                cos,
                axis,
                weight,
                tensor([0]),
                ck,
                4,
                128,
                1e-6,
                True,
            )
        with pytest.raises(RuntimeError, match="compressed_k_buffer.*aligned"):
            qsa_index_k_compress_store(
                keys,
                tensor([[0, 1, 2, 3]]),
                rope,
                cos,
                axis,
                weight,
                tensor([0]),
                malformed(ck.shape, ck.dtype, kind),
                4,
                128,
                1e-6,
                True,
            )
    # A rejected launch must not poison the CUDA context.
    torch.cuda.synchronize()
    assert (torch.ones(1, device="cuda") + 1).item() == 2


def test_full_kv_write_and_compact_on_composite_pages(pools):
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        qwen_sparse_kv_extraction_compact_triton,
    )

    storage, _, caches = pools
    a = storage.allocator
    logical = a.alloc(6 * 64)
    physical = a.full_attn_allocator.ids.translate(logical)
    mapping = physical.view(2, 192).int()
    for cache in caches:
        k, v = cache.get_key_buffer(0), cache.get_value_buffer(0)
        flat_k = torch.zeros(k.shape[0] * 64, 2, 128, device="cuda", dtype=k.dtype)
        flat_v = torch.zeros_like(flat_k)
        nk = torch.randn(384, 2, 128, device="cuda", dtype=k.dtype)
        nv = torch.randn_like(nk)
        with NoArenaCopies(a.arena):
            cache.set_kv_buffer(
                SimpleNamespace(layer_id=0), KVWriteLoc(physical, physical=True), nk, nv
            )
        flat_k[physical], flat_v[physical] = nk, nv
        equal(k[physical // 64, physical % 64], nk)
        equal(v[physical // 64, physical % 64], nv)
        for width in (1, 4):
            req = torch.arange(2, device="cuda").int().repeat_interleave(width)
            lens = tensor(list(range(129, 129 + width)) * 2)
            indices = tensor([0, 63, 64, 127, 128, -1]).repeat(2 * width, 1)
            indices[:, 4] = lens - 1
            compacted = []
            for kc, vc in ((flat_k, flat_v), (k, v)):
                pk = torch.empty(2 * width * 64, 2, 128, device="cuda", dtype=k.dtype)
                pv = torch.empty_like(pk)
                with NoArenaCopies(a.arena):
                    qwen_sparse_kv_extraction_compact_triton(
                        kc,
                        vc,
                        mapping,
                        req,
                        indices,
                        lens,
                        torch.arange(2 * width + 1, device="cuda").int() * 64,
                        pk,
                        pv,
                        2 * width,
                        6,
                        zero_fill_cols=64,
                    )
                compacted.append((pk, pv))
            for actual, expected in zip(compacted[1], compacted[0]):
                equal(actual, expected)


def test_compressed_gather_and_both_tilelang_decode_kernels(pools):
    from sglang.srt.layers.attention.qsa import mqa
    from sglang.srt.layers.attention.qsa.kernel import gather_qsa_compressed_keys

    if not mqa.HAS_TILELANG:
        pytest.skip("TileLang unavailable")
    storage, _, caches = pools
    a = storage.allocator
    logical = a.alloc(6 * 64)
    physical = a.full_attn_allocator.ids.translate(logical)
    mapping = physical.view(2, 192).int()
    pages = physical[::64] // 64
    table = pages.view(2, 3).repeat_interleave(4, 0).int()
    lens = tensor([29, 30, 31, 32, 37, 38, 39, 40])
    cu = tensor([0, 33, 74])
    for cache in caches:
        ck = cache.get_qsa_compressed_k_buffer(0)
        flat = torch.zeros(ck.shape, device="cuda", dtype=ck.dtype)
        values = torch.randn(6, 16, 1, 128, device="cuda", dtype=torch.bfloat16).to(
            ck.dtype
        )
        ck.view(torch.uint8)[pages] = values.view(torch.uint8)
        flat.view(torch.uint8)[pages] = values.view(torch.uint8)
        with NoArenaCopies(a.arena):
            gathered = gather_qsa_compressed_keys(ck, mapping, cu, 74, 41, 4)
        equal(
            gathered,
            gather_qsa_compressed_keys(flat.view(-1, 1, 128), mapping, cu, 74, 41, 4),
        )
        q = torch.randn(8, 8, 128, device="cuda", dtype=torch.bfloat16).to(ck.dtype)
        q[:, 4:] = 0
        with NoArenaCopies(a.arena):
            actual = mqa.tilelang_qsa_mqa_decode(q, ck, table, lens, 48)
        expected = mqa.tilelang_qsa_mqa_decode(q, flat, table, lens, 48)
        equal(actual, expected)
        kernel = mqa._tilelang_qsa_mqa_decode_grouped_kernel(
            heads=8,
            head_dim=128,
            page_size=16,
            ctas_per_row=2,
            dtype=mqa._TILELANG_DTYPES[ck.dtype],
        )
        outputs = []
        for keys in (flat, ck):
            out = torch.full((8, 48), -float("inf"), device="cuda")
            with NoArenaCopies(a.arena):
                kernel(q.unsqueeze(1), keys.squeeze(2), table, lens, out, 128**0.5)
            outputs.append(out)
        equal(outputs[1], outputs[0])
        torch.testing.assert_close(outputs[1], expected, rtol=2e-3, atol=2e-3)


def test_compact_kv_does_not_recompile_on_varying_slot_table_stride(pools):
    """Translated UM slot tables change stride(0) each page; _compact_kv must not recompile."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        _compact_kv,
        qwen_sparse_kv_extraction_compact_triton,
    )

    storage, _, caches = pools
    a = storage.allocator
    k_cache, v_cache = caches[0].get_kv_buffer(0)
    page_size = k_cache.shape[1]
    heads, dim = k_cache.shape[-2:]
    num_pages = min(6, k_cache.shape[0] - 1)
    pages = torch.arange(1, num_pages + 1, device="cuda", dtype=torch.int32).unsqueeze(
        0
    )
    offsets = torch.arange(page_size, device="cuda", dtype=torch.int32)
    req_idx = torch.zeros(1, device="cuda", dtype=torch.int32)
    topk = 16
    indices = torch.arange(topk, device="cuda", dtype=torch.int32).unsqueeze(0)
    cu_k = torch.tensor([0, topk], device="cuda", dtype=torch.int32)
    out_k = torch.empty((topk, heads, dim), device="cuda", dtype=torch.bfloat16)
    out_v = torch.empty((topk, heads, dim), device="cuda", dtype=torch.bfloat16)

    def _run(max_length: int):
        p = pages[:, : (max_length + page_size - 1) // page_size]
        slot_table = (p.unsqueeze(-1) * page_size + offsets).flatten(1)[:, :max_length]
        seq_lens = torch.tensor([max_length], device="cuda", dtype=torch.int32)
        with NoArenaCopies(a.arena):
            qwen_sparse_kv_extraction_compact_triton(
                k_cache,
                v_cache,
                slot_table,
                req_idx,
                indices,
                seq_lens,
                cu_k,
                out_k,
                out_v,
                1,
                topk,
            )
        return slot_table.stride(0)

    strides = []
    strides.append(_run(page_size))
    compiled_after_warmup = sum(len(c[0]) for c in _compact_kv.device_caches.values())
    for mult in (2, 3, 4):
        strides.append(_run(page_size * mult))
    compiled_after_growth = sum(len(c[0]) for c in _compact_kv.device_caches.values())
    assert len(set(strides)) == 4
    assert compiled_after_growth == compiled_after_warmup


def test_backend_static_hnd_above_sm120_row_limit(monkeypatch):
    from types import SimpleNamespace
    from unittest import mock

    from sglang.srt.layers.attention import qwen_sparse_attn_backend as module

    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA required")
    torch.manual_seed(54731)
    flat_k, flat_v = (
        torch.randn(512, 2, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    )
    hnd_k, hnd_v = (
        buf.view(8, 64, 2, 256).permute(0, 2, 1, 3).contiguous()
        for buf in (flat_k, flat_v)
    )
    slots = torch.tensor(
        [[0, 63, 64, 127, 128, 255, 448, 511]] * 2, device="cuda", dtype=torch.int32
    )
    backend = module.QwenSparseAttnBackend()
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.arange(512, device="cuda", dtype=torch.int32)[None].repeat(
            2, 1
        )
    )
    backend.forward_metadata = SimpleNamespace(
        sequence_lengths=torch.full((2,), 512, device="cuda", dtype=torch.int32),
        row_req_pool_indices=None,
        is_cuda_graph=False,
    )
    kv = SimpleNamespace(
        view=SimpleNamespace(use_hnd=True, page_size=64, head_num=2),
        key=lambda: hnd_k,
        value=lambda: hnd_v,
    )
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: kv)
    )
    captured = {}

    def capture_packed(**kwargs):
        captured["k"], captured["v"] = kwargs["k"].clone(), kwargs["v"].clone()
        return torch.empty_like(kwargs["q"])

    monkeypatch.setattr(module, "_sm120_fp4_sparse_decode", lambda: True)
    monkeypatch.setattr(module, "sm120_qwen_request_rows", lambda: 1)
    monkeypatch.setattr(module, "_resolve_trtllm_sparse_decode", lambda: None)
    monkeypatch.setattr(module, "_resolve_flydsl_sparse_decode", lambda: None)
    monkeypatch.setattr(module, "_resolve_fa3_sparse_decode", lambda: None)
    monkeypatch.setattr(
        module, "_resolve_flash_attn_varlen_func", lambda: capture_packed
    )
    q = torch.randn(2, 4, 256, device="cuda", dtype=torch.bfloat16)
    with mock.patch(
        "sglang.kernels.ops.attention.qsa_fp4_sparse_decode.qsa_fp4_sparse_decode"
    ) as direct:
        backend._forward_paged_attention(
            q,
            SimpleNamespace(layer_id=0, scaling=0.0625),
            SimpleNamespace(
                req_pool_indices=torch.arange(2, device="cuda", dtype=torch.int32)
            ),
            slots,
        )
    assert direct.call_count == 0
    torch.testing.assert_close(
        captured["k"], flat_k[slots.long()].flatten(0, 1), rtol=0, atol=0
    )
    torch.testing.assert_close(
        captured["v"], flat_v[slots.long()].flatten(0, 1), rtol=0, atol=0
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
