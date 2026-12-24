# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Post-capture KV sizing on the unified hybrid-SWA byte pool.

With post-capture sizing the shared arena is reserved as CUDA virtual memory
before graph capture: only the slot-0 sink is physically backed, the graphs
capture the final tensor address, and ``finalize_backing`` backs the measured
byte budget in place. ``ChainAllocator.resize`` then
re-derives every capacity the sub-allocators and sub-pools expose.

The oracle is the eagerly-allocated pool of the same final size: a resized pool
must hand out exactly the capacity it would have had if it had been built at
that size, without moving the tensor the graphs captured.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import (
    FullLifetime,
    MHAGeometry,
    MLAGeometry,
    StateLifetime,
    WindowLifetime,
)
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.layout.token_major import draft_rows
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    largest_take,
    setup_allocator_context,
)

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")

_RESERVED_BYTES = 64 << 20
_FINAL_BYTES = 16 << 20
_PAGE_SIZE = 4


def _bundle(
    *,
    total_bytes: int,
    post_capture_active: bool,
    chain="swa",
    fused_draft=None,
    head_dim=8,
    max_num_reqs=1,
):
    has_state = chain in ("state", "tri")
    has_window = chain in ("swa", "tri")
    return build_test_unified_pools(
        device="cuda",
        kv_cache_dtype=torch.float16,
        head_num=2,
        head_dim=head_dim,
        v_head_dim=head_dim,
        swa_head_num=2,
        swa_head_dim=head_dim,
        swa_v_head_dim=head_dim,
        page_size=_PAGE_SIZE,
        start_layer=0,
        end_layer=4,
        swa_attention_layer_ids=[1, 3] if has_window else [],
        mamba_layer_ids=[1, 3] if has_state else [],
        mamba2_cache_params=SimpleNamespace(
            layers=[1, 3],
            shape=SimpleNamespace(conv=[(3, 8)], temporal=(1, 4, 8)),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        )
        if has_state
        else None,
        max_mamba_cache_size=16 if has_state else 0,
        speculative_num_draft_tokens=2 if has_state else None,
        full_attention_layer_ids=[0, 2],
        total_bytes=total_bytes,
        fused_draft=fused_draft,
        enable_memory_saver=False,
        post_capture_active=post_capture_active,
        need_sort=False,
        model_context_len=256,
        req_to_token_row_width=256,
        max_num_reqs=max_num_reqs,
        sliding_window_size=64,
    )


def _final_config(bundle):
    storage = bundle.token_to_kv_pool_allocator.storage
    sized = size_plan(
        storage.plan,
        KVSizingInputs(
            budget_bytes=_FINAL_BYTES,
            context_len=256,
            req_to_token_row_width=256,
            floor_window=64,
            max_running_requests=1,
            state_slots=16,
            alignment=1,
        ),
        frozen=storage.sized,
    )
    return SimpleNamespace(
        unified_memory_pool_bytes=sized.total_bytes,
        unified_full_cap_tokens=sized.full_cap_tokens,
        full_max_total_num_tokens=sized.full_tokens,
        swa_max_total_num_tokens=sized.window_tokens,
    )


def _capacities(bundle) -> dict:
    """Every capacity-derived value a resize must keep consistent."""
    shared = bundle.arena
    kvcache = bundle.token_to_kv_pool
    allocator = bundle.token_to_kv_pool_allocator
    out = {
        "total_bytes": shared.total_bytes,
        "active_allocation_bytes": shared.accessible_bytes,
        "buf_lens": kvcache.get_contiguous_buf_infos()[1],
        "kvcache.size": kvcache.size,
        "allocator.size": allocator.size,
        "allocator.available_size": allocator.available_size(),
        "allocator.full_available_size": allocator.full_available_size(),
        "allocator.swa_available_size": allocator.swa_available_size(),
    }
    for name, sub, pool in (
        ("full", allocator.full_attn_allocator, kvcache.layer_router.view("full")),
        ("swa", allocator.swa_attn_allocator, kvcache.layer_router.view("swa")),
    ):
        out[f"{name}.max_slots"] = shared.num_entries(sub.sub_pool_name)
        out[f"{name}.sub.max_slots"] = sub.max_slots
        out[f"{name}.sub.num_pages"] = sub.num_pages
        out[f"{name}.sub.ids.num_virtual_ids"] = sub.ids.num_virtual_ids
        out[f"{name}.sub.available_size"] = sub.available_size()
        out[f"{name}.pool.size"] = pool.size
        out[f"{name}.pool.host_capacity_tokens"] = pool.host_capacity_tokens
        out[f"{name}.pool.host_capacity_bytes"] = pool.host_capacity_bytes
    return out


def _mla_draft_bundle(
    dcp_size,
    *,
    latent_dim=8,
    rope_dim=8,
    total_bytes=1 << 20,
    draft_layers=1,
    post_capture_active=False,
):
    from transformers import PretrainedConfig

    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.mem_cache.layout.fused_draft import (
        PlacementContext,
        draft_kv_profile,
        place_fused_draft,
    )

    mc = SimpleNamespace(
        hf_config=PretrainedConfig(architectures=["BailingMoeForCausalLMNextN"]),
        is_hybrid_swa=False,
        num_nextn_predict_layers=None,
        attention_arch=AttentionArch.MLA,
        kv_lora_rank=latent_dim,
        qk_rope_head_dim=rope_dim,
        linear_attn_registry_result=None,
    )
    placement = place_fused_draft(
        profile=draft_kv_profile(
            mc, num_layers=draft_layers, attn_tp_size=1, dcp_size=dcp_size
        ),
        num_runners=1,
        ctx=PlacementContext(
            target_lifetimes=(FullLifetime(), StateLifetime()), dcp_size=dcp_size
        ),
        store_dtype=torch.float16,
    ).placement
    return build_test_unified_pools(
        device="cuda",
        kv_cache_dtype=torch.float16,
        page_size=64,
        start_layer=0,
        end_layer=2,
        full_attention_layer_ids=[0],
        head_num=1,
        head_dim=8,
        use_mla_backend=True,
        kv_lora_rank=latent_dim,
        qk_rope_head_dim=rope_dim,
        mamba_layer_ids=[1],
        max_mamba_cache_size=16,
        mamba2_cache_params=SimpleNamespace(
            layers=[1],
            shape=SimpleNamespace(conv=[(3, 8)], temporal=(1, 4, 8)),
            dtype=SimpleNamespace(conv=torch.float16, temporal=torch.float32),
        ),
        total_bytes=total_bytes,
        max_num_reqs=2,
        model_context_len=512,
        req_to_token_row_width=512,
        fused_draft=placement,
        lazy_compaction=True,
        post_capture_active=post_capture_active,
    )


def _flashinfer_draft_backend(reader, max_context_len, steps=3):
    from flashinfer.mla import BatchMLAPagedAttentionWrapper

    from sglang.kernels.ops.speculative.cache_locs import (
        generate_draft_decode_kv_indices,
    )
    from sglang.srt.layers.attention.flashinfer_mla_backend import (
        FlashInferMLAAttnBackend,
        FlashInferMLAIndicesUpdaterDecode,
        FlashInferMLAMultiStepDraftBackend,
    )

    multi = object.__new__(FlashInferMLAMultiStepDraftBackend)
    multi.topk = 1
    multi.speculative_num_steps = steps
    multi.runner_ids = reader
    multi.page_size = 64
    multi.max_kv_len = max_context_len
    multi.kv_indptr = torch.zeros((steps, 3), dtype=torch.int32, device="cuda")
    multi.generate_draft_decode_kv_indices = generate_draft_decode_kv_indices
    multi.attn_backends = []
    for _ in range(steps - 1):
        backend = object.__new__(FlashInferMLAAttnBackend)
        updater = object.__new__(FlashInferMLAIndicesUpdaterDecode)
        updater.scaling = 576**-0.5
        updater.num_local_heads = 16
        updater.kv_lora_rank = 512
        updater.qk_rope_head_dim = 64
        updater.data_type = torch.float16
        updater.attn_backend = backend
        updater.q_indptr = torch.arange(3, device="cuda", dtype=torch.int32)
        updater.kv_indptr = torch.zeros(3, device="cuda", dtype=torch.int32)
        backend.runner_ids = reader
        backend.indices_updater_decode = updater
        backend.device = "cuda"
        backend.q_indptr_decode = updater.q_indptr
        backend.kv_indptr = updater.kv_indptr
        backend.decode_cuda_graph_metadata = {}
        backend.workspace_buffer = torch.empty(
            128 << 20, dtype=torch.uint8, device="cuda"
        )
        backend.decode_wrapper = BatchMLAPagedAttentionWrapper(
            backend.workspace_buffer, backend="auto"
        )
        multi.attn_backends.append(backend)
    return multi


def _assert_host_scalar(tensor, *args, **kwargs):
    if tensor.is_cuda:
        raise AssertionError("draft replay metadata must not read GPU scalars")
    return _tensor_item(tensor, *args, **kwargs)


_tensor_item = torch.Tensor.item


def _run_draft_mla(multi, query, cache):
    return [
        backend.forward_metadata.decode_wrapper.run(
            query[..., :512], query[..., 512:], cache[..., :512], cache[..., 512:]
        )
        for backend in multi.attn_backends
    ]


def _draft_mla_reference(reader, table, query, cache, factor, rank):
    outputs = []
    for step in range(2):
        rows = []
        for row, length in enumerate((8, 11), start=1):
            ids = table[row, : length + step + 1]
            ids = ids[ids % factor == rank]
            physical = reader.translate_dcp_read_ids(ids).long()
            kv = cache[physical, 0].float()
            scores = query[row - 1].float() @ kv.T * (576**-0.5)
            rows.append((scores.softmax(-1) @ kv[:, :512]).half())
        outputs.append(torch.stack(rows))
    return outputs


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestUnifiedPostCaptureSizing(CustomTestCase):
    def test_mla_window_context_writes_use_the_window_physical_rows(self):
        """Full and window MLA lanes use independent physical locations on replay."""
        from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool
        from sglang.srt.models.dflash import DFlashMLAAttention

        region = MLAGeometry(
            kv_lora_rank=8, qk_rope_head_dim=8, kv_cache_dtype=torch.float16
        )
        bundle = _bundle(
            total_bytes=1 << 20,
            post_capture_active=False,
            fused_draft=FusedDraftPlacement.from_counts(
                counts={"full": [1], "draft_swa": [1]},
                geometries={"full": region, "draft_swa": region},
                lifetimes={"draft_swa": WindowLifetime(window=32)},
            ),
        )
        a = bundle.token_to_kv_pool_allocator
        virtual = a.alloc(16)
        self.assertIsNotNone(virtual)
        full_ids = a.full_attn_allocator.ids.translate_write(virtual).long()
        window_ids = (
            a.window_allocators["draft_swa"].ids.translate_write(virtual).long()
        )
        self.assertFalse(torch.equal(full_ids, window_ids))
        pool = routed_draft_pool(
            arena=bundle.arena,
            plan=bundle.storage.plan,
            owner="full",
            page_size=4,
            lanes_by_host={"full": {0: 0}, "draft_swa": {1: 0}},
        )
        bundle.arena.raw.zero_()
        full_entries = bundle.arena.entries("full")
        full_entries[full_ids] = 23
        full_before = full_entries[full_ids].clone()
        window = pool.get_key_buffer(1)
        loc = full_ids[:6].reshape(2, 3).clone()
        swa_loc = window_ids[:6].reshape(2, 3).clone()
        lens = torch.tensor([2, 1], device="cuda")
        nope = torch.arange(48, device="cuda", dtype=torch.float16).reshape(6, 1, 8)
        rope = nope + 64
        attn = SimpleNamespace(
            attn_mqa=SimpleNamespace(layer_id=1),
            project_context_kv=lambda *args: (nope, rope),
        )
        for prefix in (False, True):

            def write():
                DFlashMLAAttention.write_context_kv(
                    attn,
                    pool=pool,
                    positions=loc.flatten(),
                    hidden_states=nope[:, 0],
                    cache_loc=loc.flatten(),
                    swa_cache_loc=swa_loc.flatten(),
                    cache_loc_2d=loc if prefix else None,
                    commit_lens=lens if prefix else None,
                )

            window[window_ids] = -7
            write()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                write()
            for replay in (False, True):
                if replay:
                    loc.copy_(full_ids[4:10].reshape(2, 3))
                    swa_loc.copy_(window_ids[4:10].reshape(2, 3))
                    lens.copy_(torch.tensor([0, 3], device="cuda"))
                    nope.add_(1)
                    window[window_ids] = -7
                    graph.replay()
                expected = torch.full_like(window[window_ids], -7)
                mask = torch.ones((2, 3), dtype=torch.bool, device="cuda")
                if prefix:
                    mask = torch.arange(3, device="cuda") < lens[:, None]
                positions = torch.searchsorted(window_ids, swa_loc[mask])
                expected[positions] = torch.cat((nope, rope), dim=-1)[mask.flatten()]
                torch.testing.assert_close(window[window_ids], expected)
                torch.testing.assert_close(full_entries[full_ids], full_before)
            loc.copy_(full_ids[:6].reshape(2, 3))
            swa_loc.copy_(window_ids[:6].reshape(2, 3))
            lens.copy_(torch.tensor([2, 1], device="cuda"))
        a.free(virtual)
        self.assertEqual(a.verify_byte_accounting(), [])

    def test_mla_state_registration_after_backing_shrink(self):
        """Shared MLA and state registrations end at the backed prefix."""
        bundle = _mla_draft_bundle(
            1, total_bytes=_RESERVED_BYTES, post_capture_active=True
        )
        config = _final_config(bundle)
        bundle.token_to_kv_pool.finalize_backing(config)
        bundle.token_to_kv_pool_allocator.resize(config)
        self.assertLess(bundle.arena.accessible_bytes, bundle.arena.raw.numel())
        regions = set()
        for view in bundle.token_to_kv_pool_allocator.views.values():
            pointers, lengths, _ = view.get_contiguous_buf_infos()
            regions.update(zip(pointers, lengths))
        self.assertEqual(
            regions,
            {(bundle.arena.raw.data_ptr(), bundle.arena.accessible_bytes)},
        )

    def test_dflash_mla_prefix_store_preserves_masked_rows_on_graph_replay(self):
        """Accepted prefixes reach their draft lane without touching rejected rows."""
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool
        from sglang.srt.models.dflash import DFlashMLAAttention

        bundle = _mla_draft_bundle(1, draft_layers=2)
        routed = routed_draft_pool(
            arena=bundle.arena,
            plan=bundle.storage.plan,
            owner="full",
            page_size=64,
            lanes_by_host={"full": {0: 1, 1: 0}},
        )
        plain = MLATokenToKVPool(
            size=256,
            page_size=64,
            dtype=torch.float16,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            layer_num=2,
            device="cuda",
            enable_memory_saver=False,
        )
        target = bundle.token_to_kv_pool_allocator.get_kvcache().get_key_buffer(0)
        target.fill_(23)
        for pool in (plain, routed):
            with self.subTest(pool=type(pool).__name__):
                loc = torch.tensor([[64, 65, 66], [128, 129, 130]], device="cuda")
                lens = torch.tensor([2, 1], device="cuda")
                nope = torch.arange(48, device="cuda", dtype=torch.float16).reshape(
                    6, 1, 8
                )
                rope = nope + 64
                attn = SimpleNamespace(
                    attn_mqa=SimpleNamespace(layer_id=1),
                    project_context_kv=lambda *args: (nope, rope),
                )

                def write():
                    DFlashMLAAttention.write_context_kv(
                        attn,
                        pool=pool,
                        positions=loc.flatten(),
                        hidden_states=nope[:, 0],
                        cache_loc=loc.flatten(),
                        cache_loc_2d=loc,
                        commit_lens=lens,
                    )

                buffers = [pool.get_key_buffer(layer) for layer in range(2)]
                for buf in buffers:
                    buf.fill_(-7)
                write()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    write()
                for replay in (False, True):
                    if replay:
                        loc.add_(4)
                        lens.copy_(torch.tensor([0, 3], device="cuda"))
                        nope.add_(1)
                        for buf in buffers:
                            buf.fill_(-7)
                        graph.replay()
                    expected = torch.full_like(buffers[1], -7)
                    mask = torch.arange(3, device="cuda") < lens[:, None]
                    expected[loc[mask]] = torch.cat((nope, rope), dim=-1)[
                        mask.flatten()
                    ]
                    torch.testing.assert_close(buffers[1], expected)
                    self.assertTrue(torch.all(buffers[0] == -7))
                    self.assertTrue(torch.all(target == 23))

    def test_mla_draft_dcp_reader_matches_writes_after_relocation(self):
        """DCP readers and graph writes must agree on a draft's moved KV pages."""
        from sglang.srt.layers.attention.cutedsl_mla_backend import CuteDslMLABackend
        from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.mem_cache.kv.layout.mla import DraftMLAView

        for factor in (1, 2, 4):
            for rank in range(factor):
                with (
                    self.subTest(dcp=factor, rank=rank),
                    get_parallel().override(
                        attn_dcp_size=factor,
                        attn_dcp_rank=rank,
                        dcp_size=factor,
                        dcp_rank=rank,
                        dcp_enabled=factor > 1,
                    ),
                ):
                    bundle = _mla_draft_bundle(factor)
                    alloc = bundle.token_to_kv_pool_allocator
                    first = alloc.alloc(64 * factor)
                    live = alloc.alloc(64 * factor)
                    table = torch.zeros(
                        (2, live.numel()), dtype=torch.int32, device="cuda"
                    )
                    table[1] = live.int()
                    view = DraftMLAView(
                        arena=bundle.arena,
                        host_spec=bundle.storage.plan.owner().spec,
                        layer_lanes={0: 0},
                        page_size=64,
                    )
                    runner = RunnerIds(
                        req_to_token=table,
                        token_to_kv_pool_allocator=alloc,
                        token_to_kv_pool=view,
                        page_size=64,
                        device="cuda",
                        is_draft_worker=True,
                    )
                    k = torch.arange(live.numel(), device="cuda", dtype=torch.float32)
                    k = (
                        (k % 31)
                        .to(torch.float16)[:, None, None]
                        .expand(-1, 1, 16)
                        .contiguous()
                    )
                    layer = SimpleNamespace(layer_id=0)
                    req = torch.tensor([1], dtype=torch.int64, device="cuda")
                    lens = torch.tensor([64], dtype=torch.int32, device="cuda")
                    backends = [
                        object.__new__(cls)
                        for cls in (TRTLLMMLABackend, CuteDslMLABackend)
                    ]
                    outputs = [
                        torch.zeros((1, 64), dtype=torch.int32, device="cuda")
                        for _ in backends
                    ]
                    for backend in backends:
                        backend.page_size, backend.req_to_token, backend.runner_ids = (
                            64,
                            table,
                            runner,
                        )

                    def write_and_read():
                        loc = runner.ids_in("full", live)
                        view.set_mla_kv_buffer(
                            layer,
                            KVWriteLoc(loc, physical=True),
                            k[..., :8],
                            k[..., 8:],
                        )
                        for backend, output in zip(backends, outputs):
                            backend._fill_dcp_block_kv_indices(output, req, lens)

                    write_and_read()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        write_and_read()
                    before = runner.ids_in("full", live)[rank].item()
                    alloc.free(first)
                    alloc.full_attn_allocator.flush_for_allocation()
                    k.add_(7)
                    graph.replay()
                    torch.cuda.synchronize()
                    after = runner.ids_in("full", live)[rank].item()
                    self.assertNotEqual(before, after)
                    for output in outputs:
                        rows = output[0, 0].long() * 64 + torch.arange(
                            64, device="cuda"
                        )
                        torch.testing.assert_close(
                            view.kv_buffer[0][rows], k[rank::factor]
                        )
                    alloc.free(live)
                    self.assertEqual(alloc.verify_byte_accounting(), [])

    def setUp(self):
        setup_allocator_context()

    def test_host_retraction_restores_every_retained_window(self):
        """Host retraction must preserve both window payloads at new device slots."""
        from unittest.mock import patch

        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.runtime_context import get_memory
        from sglang.srt.server_args import ServerArgs

        # One or two draft windows beside the target's: two or three window
        # sub-pools, each with a host pool of its own.
        for draft_windows in (
            {"window_32": 32},
            {"window_96": 96},
            {"window_96": 96, "window_16": 16},
        ):
            with self.subTest(draft_windows=draft_windows):
                placement = FusedDraftPlacement.from_counts(
                    counts={name: [1] for name in draft_windows},
                    geometries={
                        name: MHAGeometry(
                            head_num=1,
                            head_dim=64,
                            v_head_dim=64,
                            kv_cache_dtype=torch.float16,
                        )
                        for name in draft_windows
                    },
                    lifetimes={
                        name: WindowLifetime(window=window)
                        for name, window in draft_windows.items()
                    },
                )
                bundle = _bundle(
                    total_bytes=1 << 20,
                    post_capture_active=False,
                    chain="swa",
                    fused_draft=placement,
                    head_dim=64,
                )
                a = bundle.token_to_kv_pool_allocator
                params = CacheInitParams(
                    disable=False,
                    req_to_token_pool=bundle.storage.requests,
                    token_to_kv_pool_allocator=a,
                    page_size=4,
                    sliding_window_size=64,
                    tree_slots=bundle.storage.tree_slots(),
                    tree_core_backend="python",
                )
                cache = UnifiedRadixCache(params)
                with (
                    get_memory().override(
                        hicache_ratio=1.0,
                        hicache_size=0,
                        hicache_mem_layout="layer_first",
                    ),
                    patch("torch.distributed.get_world_size", return_value=1),
                ):
                    cache.init_hicache(ServerArgs(model_path="dummy"), params)
                self.addCleanup(cache.release_host_resources)
                # Stands in for the scheduler's forward-stream fence.
                cache.cache_controller.write_fence_stream = torch.cuda.current_stream()
                req = SimpleNamespace(rid="window-backup", seqlen=130, kv=ReqKvInfo())
                req.kv.req_pool_idx = 0
                source = a.alloc(132)
                self.assertIsNotNone(source)
                bundle.storage.requests.req_to_token[0, :132] = source.int()
                # Give each band recognizable bytes, including the padded last page.
                expected = {}
                for i, band in enumerate(a.members):
                    rows = band.ids.translate(source)
                    a.arena.entries(band.sub_pool_name)[rows] = i + 11
                    expected[band.sub_pool_name] = i + 11
                backup = cache.backup_kv_cache(req)
                self.assertIsNotNone(backup)
                # Window host pools go by their sub-pools' names.
                self.assertEqual(
                    {t.name for t in backup.pool_transfers},
                    {"window_64", *draft_windows},
                )
                a.free(source)
                blocker = a.alloc(132)
                destination = a.alloc(132)
                self.assertIsNotNone(destination)
                bundle.storage.requests.req_to_token[0, :132] = destination.int()
                for band in a.members:
                    rows = band.ids.translate(destination)
                    a.arena.entries(band.sub_pool_name)[rows] = 0
                cache.restore_kv_cache(req, backup)
                cache._finish_restore(req.kv)
                for band in a.members:
                    window = {"full": 132, "window_64": 64, **draft_windows}[
                        band.sub_pool_name
                    ]
                    start = max(0, 129 - window) // 4 * 4
                    rows = band.ids.translate(destination[start:132])
                    self.assertTrue(
                        torch.all(
                            a.arena.entries(band.sub_pool_name)[rows]
                            == expected[band.sub_pool_name]
                        )
                    )
                    if start:
                        discarded = band.ids.translate(destination[:start])
                        self.assertTrue(
                            torch.all(
                                a.arena.entries(band.sub_pool_name)[discarded] == 0
                            )
                        )
                a.free(blocker)
                a.free(destination)
                self.assertEqual(bundle.storage.accounting_violations(), [])

    def test_every_window_host_pool_attaches_to_its_own_cache_component(self):
        """Separately retained draft windows must survive final HiCache
        attachment, each in a host pool named by its sub-pool."""
        from unittest.mock import patch

        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as host
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.runtime_context import get_memory

        region = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16
        )
        draft_windows = {"window_32": 32, "window_16": 16}
        placement = FusedDraftPlacement.from_counts(
            counts={name: [1] for name in draft_windows},
            geometries={name: region for name in draft_windows},
            lifetimes={
                name: WindowLifetime(window=window)
                for name, window in draft_windows.items()
            },
        )
        bundle = _bundle(
            total_bytes=1 << 20,
            post_capture_active=False,
            chain="swa",
            fused_draft=placement,
        )
        a = bundle.token_to_kv_pool_allocator
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=bundle.storage.requests,
            token_to_kv_pool_allocator=a,
            page_size=4,
            sliding_window_size=64,
            tree_slots=bundle.storage.tree_slots(),
            tree_core_backend="python",
        )
        cache = UnifiedRadixCache(params)
        # The IO controller starts background transfer workers; keep the real
        # device/host layouts, component tree and final attachment in this test.
        controller = SimpleNamespace(layer_done_counter=None, transfer_layer_id_max=4)
        with (
            get_memory().override(
                hicache_ratio=1.0, hicache_size=0, hicache_mem_layout="layer_first"
            ),
            patch.object(host, "HybridCacheController", return_value=controller),
        ):
            host.attach_hybrid_pool_to_unified_cache(
                cache, params, None, load_cache_event=None
            )
        windows = cache.window_slots()
        self.assertEqual(len(windows), 3)
        self.assertNotIn(ComponentType.SWA, windows)
        pools = [cache.components[ct]._swa_kv_pool_host for ct in windows]
        for pool in (cache.full_kv_pool_host, *pools):
            self.addCleanup(pool.destroy)
        # Each window's host pool lives on its own component; none is the
        # cache's single-window pool.
        self.assertFalse(hasattr(cache, "swa_kv_pool_host"))
        self.assertEqual(len({id(pool) for pool in pools}), 3)
        self.assertEqual(
            [cache.components[ct].pool_name for ct in windows],
            ["window_64", *draft_windows],
        )
        self.assertEqual(
            {str(e.name) for e in cache.host_pool_group.entries},
            {"kv", "window_64", *draft_windows},
        )
        for pool in pools:
            ids = pool.alloc(4)
            self.assertIsNotNone(ids)
            pool.free(ids)

    def test_flashinfer_idle_spec_inputs_use_dummy_decode_metadata(self):
        """Padded idle target and draft ranks must plan without prepared draft CSR."""
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput

        inputs = (
            EagleVerifyInput.create_idle_input(1, 3, 4, "cuda"),
            EagleDraftInput.create_idle_input(
                "cuda", 8, torch.float16, 1, CaptureHiddenMode.LAST
            ),
        )
        for spec_info in inputs:
            with self.subTest(input_type=type(spec_info).__name__):
                pool = MLATokenToKVPool(
                    size=256,
                    page_size=64,
                    dtype=torch.float16,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    layer_num=1,
                    device="cuda",
                    enable_memory_saver=False,
                )
                reader = RunnerIds(
                    req_to_token=torch.zeros(
                        (2, 128), dtype=torch.int32, device="cuda"
                    ),
                    token_to_kv_pool_allocator=None,
                    token_to_kv_pool=pool,
                    page_size=64,
                    device="cuda",
                )
                multi = _flashinfer_draft_backend(reader, 128)
                backend = multi.attn_backends[0]
                batch = SimpleNamespace(
                    batch_size=1,
                    forward_mode=ForwardMode.IDLE,
                    spec_info=spec_info,
                    seq_lens=torch.ones(1, dtype=torch.int32, device="cuda"),
                    seq_lens_cpu=torch.ones(1, dtype=torch.int32),
                    seq_lens_sum=1,
                    req_pool_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
                    positions=torch.zeros(1, dtype=torch.int64, device="cuda"),
                    iteration_ids=None,
                    ragged_verify_layout=None,
                )
                cache = pool.kv_buffer[0].view(-1, 1, 576)
                cache.zero_()
                query = torch.zeros((1, 16, 576), device="cuda", dtype=torch.float16)
                backend.init_forward_metadata(batch)
                output = backend.forward_metadata.decode_wrapper.run(
                    query[..., :512],
                    query[..., 512:],
                    cache[..., :512],
                    cache[..., 512:],
                )
                torch.testing.assert_close(output, torch.zeros_like(output))
                multi.init_cuda_graph_state(2, 2)
                backend.init_forward_metadata_out_graph(batch, in_capture=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = backend.forward_metadata.decode_wrapper.run(
                        query[..., :512],
                        query[..., 512:],
                        cache[..., :512],
                        cache[..., 512:],
                    )
                backend.init_forward_metadata_out_graph(batch)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, torch.zeros_like(output))

    def test_flashinfer_draft_reads_moved_kv_in_eager_and_graph(self):
        """Real MLA planning and kernels must retain each draft step after relocation."""
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.mem_cache.kv.layout.mla import DraftMLAView
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        for factor in (1, 2, 4):
            for rank in range(factor):
                with (
                    self.subTest(dcp=factor, rank=rank),
                    get_parallel().override(
                        attn_dcp_size=factor,
                        attn_dcp_rank=rank,
                        dcp_size=factor,
                        dcp_rank=rank,
                        dcp_enabled=factor > 1,
                    ),
                ):
                    bundle = _mla_draft_bundle(
                        factor, latent_dim=512, rope_dim=64, total_bytes=32 << 20
                    )
                    alloc = bundle.token_to_kv_pool_allocator
                    gap = alloc.alloc(64 * factor)
                    live = alloc.alloc(128 * factor)
                    table = torch.zeros(
                        (3, 64 * factor), dtype=torch.int32, device="cuda"
                    )
                    table[1:] = live.reshape(2, -1).int()
                    view = DraftMLAView(
                        arena=bundle.arena,
                        host_spec=bundle.storage.plan.owner().spec,
                        layer_lanes={0: 0},
                        page_size=64,
                    )
                    reader = RunnerIds(
                        req_to_token=table,
                        token_to_kv_pool_allocator=alloc,
                        token_to_kv_pool=view,
                        page_size=64,
                        device="cuda",
                        is_draft_worker=True,
                    )
                    req = torch.tensor([1, 2], device="cuda")
                    lens = torch.tensor([8, 11], device="cuda", dtype=torch.int32)
                    fb = ForwardBatch(
                        forward_mode=ForwardMode.DECODE,
                        batch_size=2,
                        input_ids=req,
                        req_pool_indices=req,
                        seq_lens=lens,
                        out_cache_loc=live[:2],
                        seq_lens_sum=19,
                        seq_lens_cpu=lens.cpu(),
                        positions=lens,
                        spec_info=EagleDraftInput(),
                        iteration_ids=reader.plan(
                            req_pool_indices=req,
                            seq_lens=lens,
                            seq_lens_cpu=lens.cpu(),
                            write_virtual=None,
                            read_extent=3,
                        ),
                    )
                    multi = _flashinfer_draft_backend(reader, 64 * factor)
                    cache = view.kv_buffer[0].view(-1, 1, 576)
                    cache.normal_(std=0.2)
                    query = torch.randn(
                        (2, 16, 576), device="cuda", dtype=torch.float16
                    )
                    multi.init_forward_metadata(fb)
                    eager = _run_draft_mla(multi, query, cache)
                    expected = _draft_mla_reference(
                        reader, table, query, cache, factor, rank
                    )
                    for actual, reference in zip(eager, expected):
                        torch.testing.assert_close(
                            actual, reference, atol=2e-3, rtol=2e-3
                        )
                    multi.init_cuda_graph_state(2, 2)
                    multi.init_forward_metadata_out_graph(fb, in_capture=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = _run_draft_mla(multi, query, cache)
                    graph.replay()
                    for actual, reference in zip(captured, expected):
                        torch.testing.assert_close(
                            actual, reference, atol=2e-3, rtol=2e-3
                        )
                    before = reader.translate_dcp_read_ids(table[1, :1]).clone()
                    alloc.free(gap)
                    alloc.full_attn_allocator.flush_for_allocation()
                    self.assertFalse(
                        torch.equal(before, reader.translate_dcp_read_ids(table[1, :1]))
                    )
                    with patch.object(torch.Tensor, "item", _assert_host_scalar):
                        multi.init_forward_metadata_out_graph(fb)
                    graph.replay()
                    for actual, reference in zip(captured, expected):
                        torch.testing.assert_close(
                            actual, reference, atol=2e-3, rtol=2e-3
                        )
                    torch.testing.assert_close(fb.seq_lens, lens)
                    self.assertEqual(fb.seq_lens_cpu.tolist(), [8, 11])
                    alloc.free(live)
                    self.assertEqual(alloc.verify_byte_accounting(), [])

    def test_static_flashinfer_draft_replay_uses_host_lengths(self):
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        setup_allocator_context()
        for factor in (2, 4):
            for rank in range(factor):
                with (
                    self.subTest(dcp=factor, rank=rank),
                    get_parallel().override(
                        attn_dcp_size=factor,
                        attn_dcp_rank=rank,
                        dcp_size=factor,
                        dcp_rank=rank,
                        dcp_enabled=True,
                    ),
                ):
                    pool = MLATokenToKVPool(
                        size=256,
                        page_size=64,
                        dtype=torch.float16,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        layer_num=1,
                        device="cuda",
                        enable_memory_saver=False,
                    )
                    table = torch.zeros((3, 64), dtype=torch.int32, device="cuda")
                    table[1:] = torch.arange(
                        64 * factor, 64 * factor + 128, device="cuda"
                    ).reshape(2, 64)
                    reader = RunnerIds(
                        req_to_token=table,
                        token_to_kv_pool_allocator=None,
                        token_to_kv_pool=pool,
                        page_size=64,
                        device="cuda",
                        is_draft_worker=True,
                    )
                    req = torch.tensor([1, 2], device="cuda")
                    multi = _flashinfer_draft_backend(reader, 64, steps=4)
                    multi.init_cuda_graph_state(2, 2)
                    for replay, lengths in enumerate(([8, 11], [9, 12], [10, 13])):
                        lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
                        fb = ForwardBatch(
                            forward_mode=ForwardMode.DECODE,
                            batch_size=2,
                            input_ids=req,
                            req_pool_indices=req,
                            seq_lens=lens,
                            seq_lens_sum=sum(lengths),
                            seq_lens_cpu=torch.tensor(lengths),
                            out_cache_loc=table[1, :2],
                            positions=lens,
                            spec_info=EagleDraftInput(),
                        )
                        if replay == 0:
                            multi.init_forward_metadata_out_graph(fb, in_capture=True)
                        with patch.object(torch.Tensor, "item", _assert_host_scalar):
                            multi.init_forward_metadata_out_graph(fb)
                        for step in range(3):
                            rows = []
                            for row, length in enumerate(lengths, start=1):
                                ids = table[row, : length + step + 1]
                                rows.append(ids[ids % factor == rank] // factor)
                            expected = torch.cat(rows).int()
                            torch.testing.assert_close(
                                multi.cuda_graph_kv_indices[step, : len(expected)],
                                expected,
                            )
                            self.assertEqual(
                                multi.kv_indptr[step].tolist(),
                                [0, len(rows[0]), len(expected)],
                            )

    def _post_capture_bundle(self, total_bytes=_RESERVED_BYTES):
        return _bundle(total_bytes=total_bytes, post_capture_active=True)

    def test_resize_keeps_the_request_sub_pool(self):
        """Post-capture resizing reaches every band, the request sub-pool's too:
        it has no view of its own and keeps its request-row id space, so rows
        bound after the resize still take units."""
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
        from sglang.srt.mem_cache.kv.decl import (
            MHAGeometry,
            StateGeometry,
            StateReplay,
            kv_layer_decls,
            with_state_replay,
        )
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage

        setup_allocator_context()
        state = with_state_replay(
            StateGeometry(
                conv_state_shapes=((8, 8),),
                conv_dtype=torch.float16,
                temporal_state_shape=(1, 4, 8),
                temporal_dtype=torch.float32,
            ),
            StateReplay(
                decode=False, speculative=True, is_kda=False, cache_len=16, key_heads=1
            ),
            layer_ids=(1,),
            speculative_num_draft_tokens=3,
        )
        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16
                ),
                state_layer_ids=(1,),
                state_geometry=state,
            ),
            page_size=4,
            speculative_num_draft_tokens=3,
        )
        (request,) = plan.requests()
        inputs = KVSizingInputs(
            budget_bytes=1 << 22,
            max_running_requests=4,
            radix_cache=False,
            context_len=16,
            req_to_token_row_width=16,
            alignment=1,
        )
        captured = size_plan(plan, inputs)
        storage = build_kv_storage(
            plan,
            captured,
            UnifiedBuildContext(
                device="cuda",
                start_layer=0,
                end_layer=2,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=4,
                state_cache_params=SimpleNamespace(layers=(1,)),
                speculative_num_draft_tokens=3,
                post_capture_active=True,
            ),
        )
        a = storage.allocator
        band = a.request_allocators[request.name]
        rows = band.ids.num_virtual_ids
        self.assertEqual(rows, captured.request_rows)
        final = size_plan(
            plan,
            msgspec.structs.replace(inputs, budget_bytes=(1 << 22) - (1 << 20)),
            frozen=captured,
        )
        config = SimpleNamespace(
            unified_memory_pool_bytes=final.total_bytes,
            unified_full_cap_tokens=final.full_cap_tokens,
            full_max_total_num_tokens=final.full_tokens,
            swa_max_total_num_tokens=final.window_tokens,
        )
        a.get_kvcache().finalize_backing(config)
        a.resize(config)
        self.assertEqual(band.ids.num_virtual_ids, rows)
        taken = storage.take_rows(2)
        self.assertIsNotNone(taken)
        units = a.request_id_spaces()[request.name].ids(
            torch.tensor(taken, device="cuda")
        )
        self.assertTrue(bool((units > 0).all()))
        storage.release_rows(taken)

    def test_auto_state_shrink_preserves_captured_buffers(self):
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
        from sglang.srt.mem_cache.kv.decl import (
            MHAGeometry,
            StateGeometry,
            kv_layer_decls,
        )
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage

        setup_allocator_context()
        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16
                ),
                state_layer_ids=(1,),
                state_geometry=StateGeometry(
                    conv_state_shapes=((8, 8),),
                    conv_dtype=torch.float16,
                    temporal_state_shape=(1, 4, 8),
                    temporal_dtype=torch.float32,
                ),
            ),
            page_size=4,
            speculative_num_draft_tokens=3,
        )
        captured = size_plan(
            plan,
            KVSizingInputs(
                budget_bytes=1 << 20,
                max_running_requests=10,
                radix_cache=False,
                context_len=16,
                req_to_token_row_width=16,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            plan,
            captured,
            UnifiedBuildContext(
                device="cuda",
                start_layer=0,
                end_layer=2,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=10,
                state_cache_params=SimpleNamespace(layers=(1,)),
                speculative_num_draft_tokens=3,
                post_capture_active=True,
            ),
        )
        a = storage.allocator
        buffers = [
            a.arena.raw,
            storage.requests.req_to_token,
        ]
        buffers.extend(
            t
            for b in a.members
            for t in (b.ids.virtual_to_physical, b.ids.physical_to_virtual)
        )
        identities = [(t.data_ptr(), tuple(t.shape)) for t in buffers]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            a.arena.raw[:1].fill_(7)
        # Only five state slots plus their minimum token demand fit now.
        state_bytes = plan.sub_pool("mamba").spec.entry_bytes()
        budget = (
            captured.fixed_bytes
            + plan.sink_bytes()
            + 5 * state_bytes
            + 16 * plan.owner().spec.entry_bytes()
        )
        final = size_plan(
            plan,
            KVSizingInputs(
                budget_bytes=budget,
                max_running_requests=10,
                radix_cache=False,
                context_len=16,
                req_to_token_row_width=16,
                alignment=1,
            ),
            frozen=captured,
        )
        self.assertLess(final.max_running_requests, captured.max_running_requests)
        self.assertGreater(final.max_running_requests, 0)
        self.assertEqual(final.units("mamba"), final.max_running_requests)
        self.assertEqual(final.fixed, captured.fixed)
        config = SimpleNamespace(
            unified_memory_pool_bytes=final.total_bytes,
            unified_full_cap_tokens=final.full_cap_tokens,
            full_max_total_num_tokens=final.full_tokens,
            swa_max_total_num_tokens=final.window_tokens,
        )
        a.get_kvcache().finalize_backing(config)
        a.resize(config)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(a.arena.raw[0].item(), 7)
        self.assertEqual([(t.data_ptr(), tuple(t.shape)) for t in buffers], identities)
        slots = a.alloc_state_slots(final.max_running_requests)
        self.assertIsNotNone(slots)
        tokens = a.alloc(
            -(-2 * final.max_running_requests // a.page_size) * a.page_size
        )
        self.assertIsNotNone(tokens)
        a.free(tokens)
        a.state_slots.free(slots)
        self.assertEqual(storage.accounting_violations(), [])

    def test_reservation_backs_only_the_sink_before_capture(self):
        """Before sizing, the arena is address space: the sink is resident and
        only it may be handed to transfer engines, not the reserved bound."""
        bundle = self._post_capture_bundle()
        shared = bundle.arena
        self.assertTrue(bundle.token_to_kv_pool.post_capture_active)
        self.assertEqual(
            shared.total_bytes
            + bundle.token_to_kv_pool_allocator.storage.sized.fixed_bytes,
            _RESERVED_BYTES,
        )
        self.assertGreater(shared.accessible_bytes, 0)
        self.assertLessEqual(shared.accessible_bytes, shared.backed_bytes)
        self.assertLess(shared.backed_bytes, _RESERVED_BYTES)
        _, buf_lens, _ = bundle.token_to_kv_pool.get_contiguous_buf_infos()
        self.assertEqual(buf_lens, [shared.accessible_bytes])

    def test_finalize_and_resize_match_the_eager_pool_of_the_final_size(self):
        bundle = self._post_capture_bundle()
        shared = bundle.arena
        allocator = bundle.token_to_kv_pool_allocator
        captured_ptr = shared.raw.data_ptr()
        tables = [
            table
            for sub in (allocator.full_attn_allocator, allocator.swa_attn_allocator)
            for table in (sub.ids.virtual_to_physical, sub.ids.physical_to_virtual)
        ]
        table_ptrs = [table.data_ptr() for table in tables]
        # The memory clip prices an empty pool of the reserved size, then of
        # the final size: what it priced before the resize is not kept.
        clip = dict(
            token_capacity=10**7,
            sliding_window_size=64,
            chunk_size=None,
            prefill_retire_lag=0,
            eviction_interval=1,
        )
        prompts = (1000, 60000, 120000, 250000)

        def clipped(allocator):
            return [
                allocator.max_new_tokens_for_memory(prompt, 100000, **clip)
                for prompt in prompts
            ]

        reserved = clipped(allocator)

        config = _final_config(bundle)
        bundle.token_to_kv_pool.finalize_backing(config)
        allocator.resize(config)

        # Graphs captured these addresses; sizing may not move them.
        self.assertEqual(shared.raw.data_ptr(), captured_ptr)
        self.assertEqual([table.data_ptr() for table in tables], table_ptrs)
        self.assertGreaterEqual(shared.backed_bytes, shared.accessible_bytes)
        # The whole advertised span is resident, not just the sink.
        last = shared.raw[shared.accessible_bytes - 1]
        last.fill_(7)
        torch.cuda.synchronize()
        self.assertEqual(int(last.item()), 7)

        eager = _bundle(total_bytes=_FINAL_BYTES, post_capture_active=False)
        self.assertEqual(_capacities(bundle), _capacities(eager))
        self.assertEqual(allocator.verify_byte_accounting(), [])
        final = clipped(allocator)
        self.assertEqual(final, clipped(eager.token_to_kv_pool_allocator))
        self.assertNotEqual(final, reserved)

        # The resized capacity is fully allocatable and accounted.
        n = largest_take(allocator)
        self.assertGreater(n, 0)
        self.assertIsNotNone(allocator.alloc(n))
        self.assertEqual(largest_take(allocator), 0)

    def test_retraction_restores_complete_entries_at_new_dcp_coordinates(self):
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [2]},
            geometries={
                "full": MHAGeometry(
                    head_num=1, head_dim=3, v_head_dim=5, kv_cache_dtype=torch.bfloat16
                )
            },
        )
        for dcp in (1, 2, 4):
            for rank in range(dcp):
                with (
                    self.subTest(dcp=dcp, rank=rank),
                    get_parallel().override(attn_dcp_size=dcp, attn_dcp_rank=rank),
                    patch(
                        "sglang.srt.mem_cache.kv.memory.snapshot._COPY_CHUNK_BYTES", 256
                    ),
                ):
                    bundle = _bundle(
                        total_bytes=_FINAL_BYTES,
                        post_capture_active=False,
                        chain="state",
                        fused_draft=placement,
                    )
                    allocator = bundle.token_to_kv_pool_allocator
                    source = allocator.alloc(16 * dcp)
                    old_state = allocator.alloc_state_slots(1)
                    target = allocator.alloc(16 * dcp)
                    new_state = allocator.alloc_state_slots(1)
                    for band in allocator.members:
                        virtual = old_state if band.sub_pool_name == "mamba" else source
                        physical = band.ids.translate_write(virtual.to(torch.int64))
                        physical = physical[physical > 0]
                        allocator.arena.entries(band.sub_pool_name)[physical] = 79
                    saved = allocator.get_cpu_copy(source, mamba_indices=old_state)
                    allocator.load_cpu_copy(saved, target, mamba_indices=new_state)
                    for band in allocator.members:
                        virtual = new_state if band.sub_pool_name == "mamba" else target
                        physical = band.ids.translate_write(virtual.to(torch.int64))
                        physical = physical[physical > 0]
                        self.assertTrue(
                            torch.all(
                                allocator.arena.entries(band.sub_pool_name)[physical]
                                == 79
                            )
                        )

    def test_capacities_count_whole_pages_of_the_backed_bytes(self):
        """A trailing partial page holds nothing allocatable: neither an eager
        pool nor a resized one counts it, so both agree on every capacity."""
        for chain in ("full", "swa", "state"):
            # 3 entries of the 128-byte FULL entry past a page boundary.
            total = _FINAL_BYTES + 3 * 128
            with self.subTest(chain=chain):
                eager = _bundle(
                    total_bytes=total, post_capture_active=False, chain=chain
                )
                for band in eager.token_to_kv_pool_allocator.members:
                    page = band.pool_page_size
                    entries = eager.arena.num_entries(band.sub_pool_name)
                    self.assertEqual(entries % page, 0)
                    self.assertEqual(band.max_slots, band.num_pages * page)
                    self.assertEqual(band.max_slots, entries)
                resized = _bundle(
                    total_bytes=_RESERVED_BYTES, post_capture_active=True, chain=chain
                )
                config = _final_config(resized)
                config.unified_memory_pool_bytes = eager.arena.accessible_bytes
                resized.token_to_kv_pool.finalize_backing(config)
                resized.token_to_kv_pool_allocator.resize(config)
                for a, b in zip(
                    eager.token_to_kv_pool_allocator.members,
                    resized.token_to_kv_pool_allocator.members,
                ):
                    self.assertEqual(
                        (a.sub_pool_name, a.max_slots, a.num_pages, a.size),
                        (b.sub_pool_name, b.max_slots, b.num_pages, b.size),
                    )

    def test_every_chain_retains_captured_and_fixed_addresses(self):
        for chain, dcp in (
            ("full", 1),
            ("swa", 1),
            ("state", 1),
            ("tri", 1),
            ("state", 2),
            ("state", 4),
            ("swa", 2),
            ("swa", 4),
            ("tri", 2),
            ("tri", 4),
        ):
            with (
                self.subTest(chain=chain, dcp=dcp),
                get_parallel().override(attn_dcp_size=dcp),
            ):
                bundle = _bundle(
                    total_bytes=_RESERVED_BYTES, post_capture_active=True, chain=chain
                )
                allocator = bundle.token_to_kv_pool_allocator
                storage = allocator.storage
                tensors = [bundle.arena.raw, storage.requests.req_to_token]
                for band in allocator.members:
                    tensors.extend(
                        (band.ids.virtual_to_physical, band.ids.physical_to_virtual)
                    )
                pointers = [t.data_ptr() for t in tensors]
                shapes = [tuple(t.shape) for t in tensors]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    bundle.arena.raw[:1].fill_(9)
                config = _final_config(bundle)
                bundle.token_to_kv_pool.finalize_backing(config)
                allocator.resize(config)
                if allocator.has_window_pool:
                    full_rows = config.full_max_total_num_tokens
                    window_rows = config.swa_max_total_num_tokens
                    if chain == "swa":
                        full_rows = (
                            allocator.full_attn_allocator.available_size() // dcp
                        )
                        window_rows = (
                            allocator.swa_attn_allocator.available_size() // dcp
                        )
                        self.assertGreater(full_rows, config.full_max_total_num_tokens)
                    self.assertEqual(allocator.size_full, full_rows * dcp)
                    self.assertEqual(allocator.size_swa, window_rows * dcp)
                    for band, rows in (
                        (
                            allocator.full_attn_allocator,
                            full_rows,
                        ),
                        *((b, window_rows) for b in allocator._windows),
                    ):
                        view = allocator.views[band.sub_pool_name]
                        self.assertEqual(view.host_capacity_tokens, rows)
                        self.assertEqual(
                            view.host_capacity_bytes, rows * band.entry_bytes
                        )
                        self.assertEqual(
                            storage.host_layout(band.sub_pool_name).capacity, rows * dcp
                        )
                graph.replay()
                torch.cuda.synchronize()
                self.assertEqual(bundle.arena.raw[0].item(), 9)
                self.assertEqual([t.data_ptr() for t in tensors], pointers)
                self.assertEqual([tuple(t.shape) for t in tensors], shapes)
                eager = _bundle(
                    total_bytes=_FINAL_BYTES, post_capture_active=False, chain=chain
                )
                self.assertEqual(
                    allocator.available_size(),
                    eager.token_to_kv_pool_allocator.available_size(),
                )
                self.assertEqual(allocator.verify_byte_accounting(), [])
                for band in allocator.members:
                    self.assertEqual(
                        band.max_slots, bundle.arena.num_entries(band.sub_pool_name)
                    )
                    if band.sub_pool_name not in allocator.views:
                        continue  # a request sub-pool reads through its parts
                    view = allocator.views[band.sub_pool_name]
                    self.assertEqual(view.size, band.max_slots - band.pool_page_size)
                if allocator.state is not None:
                    state = allocator.state.pool
                    self.assertEqual(allocator.state_slots.size, state.size)
                    self.assertEqual(allocator.state_slots.available_size(), state.size)
                    self.assertEqual(state.host_capacity_tokens, state.size)
                    self.assertEqual(
                        state.host_capacity_bytes,
                        state.size * allocator.mamba_allocator.entry_bytes,
                    )

    def test_short_draft_rows_store_and_replay_without_touching_host(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                region = MHAGeometry(
                    head_num=1, head_dim=3, v_head_dim=5, kv_cache_dtype=dtype
                )
                bundle = _bundle(
                    total_bytes=1 << 20,
                    post_capture_active=False,
                    fused_draft=FusedDraftPlacement.from_counts(
                        counts={"full": [2]}, geometries={"full": region}
                    ),
                )
                arena = bundle.arena
                spec = bundle.storage.plan.owner().spec
                view = DraftMHAView(
                    arena=arena,
                    host_spec=spec,
                    layer_lanes={0: 0, 1: 1},
                    page_size=_PAGE_SIZE,
                )
                arena.raw.fill_(11)
                before = arena.raw.clone()
                loc = torch.tensor([8, 13], device="cuda", dtype=torch.int64)
                k = (
                    torch.arange(6, device="cuda", dtype=torch.float32)
                    .view(2, 1, 3)
                    .to(dtype)
                )
                v = (
                    torch.arange(10, device="cuda", dtype=torch.float32)
                    .view(2, 1, 5)
                    .to(dtype)
                )
                layer = SimpleNamespace(layer_id=1)
                view.set_kv_buffer(layer, KVWriteLoc(loc, physical=True), k, v)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    view.set_kv_buffer(layer, KVWriteLoc(loc, physical=True), k, v)
                k.add_(3)
                v.add_(5)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(view.k_buffer[1][loc], k)
                torch.testing.assert_close(view.v_buffer[1][loc], v)
                changed = torch.zeros_like(arena.raw, dtype=torch.bool)
                for part in draft_rows(spec.draft_part, spec.draft_offset_in_entry()):
                    for row in (8, 13):
                        lo = row * spec.entry_bytes() + part.layer_offset_bytes(1)
                        changed[lo : lo + part.row_bytes()] = True
                self.assertTrue(torch.equal(arena.raw[~changed], before[~changed]))

    def test_replicated_draft_graph_refreshes_after_owner_compaction(self):
        from sglang.srt.mem_cache.kv.alloc.id_space import ReplicatedTokenIds

        for factor in (2, 4):
            with (
                self.subTest(dcp=factor),
                get_parallel().override(attn_dcp_size=factor),
            ):
                region = MHAGeometry(
                    head_num=1, head_dim=3, v_head_dim=5, kv_cache_dtype=torch.float16
                )
                bundle = _bundle(
                    total_bytes=1 << 20,
                    post_capture_active=False,
                    chain="state",
                    fused_draft=FusedDraftPlacement.from_counts(
                        counts={"full": [1]},
                        geometries={"full": region},
                        token_replicas={"full": factor},
                    ),
                )
                alloc = bundle.token_to_kv_pool_allocator
                first = alloc.alloc(_PAGE_SIZE * factor)
                live = alloc.alloc(_PAGE_SIZE * factor)
                coords = ReplicatedTokenIds(alloc.full_attn_allocator.ids, factor)
                space = coords.space("full")
                view = DraftMHAView(
                    arena=bundle.arena,
                    host_spec=bundle.storage.plan.owner().spec,
                    layer_lanes={0: 0},
                    page_size=_PAGE_SIZE,
                )
                k = torch.arange(
                    live.numel() * 3, device="cuda", dtype=torch.float16
                ).reshape(-1, 1, 3)
                v = torch.arange(
                    live.numel() * 5, device="cuda", dtype=torch.float16
                ).reshape(-1, 1, 5)
                layer = SimpleNamespace(layer_id=0)
                # Compile both kernels before capture.
                coords.refresh()
                view.set_kv_buffer(
                    layer, KVWriteLoc(coords.write(live), physical=True), k, v
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    coords.refresh()
                    loc = coords.write(live)
                    view.set_kv_buffer(layer, KVWriteLoc(loc, physical=True), k, v)
                pointer = space.read_v2p.data_ptr()
                before = coords.write(live).clone()
                alloc.free(first)
                alloc.full_attn_allocator.flush_for_allocation()
                k.add_(7)
                v.add_(11)
                graph.replay()
                torch.cuda.synchronize()
                after = coords.write(live)
                self.assertFalse(torch.equal(before, after))
                torch.testing.assert_close(view.k_buffer[0][after.long()], k)
                torch.testing.assert_close(view.v_buffer[0][after.long()], v)
                virtual_pages = live[::_PAGE_SIZE] // _PAGE_SIZE
                torch.testing.assert_close(
                    space.read_v2p[virtual_pages.long()],
                    after[::_PAGE_SIZE] // _PAGE_SIZE,
                )
                self.assertEqual(space.read_v2p.data_ptr(), pointer)
                alloc.free(live)
                self.assertEqual(alloc.verify_byte_accounting(), [])

    def test_dcp_host_pages_preserve_owner_and_draft_window_bytes(self):
        from sglang.srt.mem_cache.kv.layout.base import HostPoolOptions

        for factor in (1, 2, 4):
            with (
                self.subTest(dcp=factor),
                get_parallel().override(attn_dcp_size=factor),
            ):
                region = MHAGeometry(
                    head_num=1, head_dim=3, v_head_dim=5, kv_cache_dtype=torch.float16
                )
                placement = FusedDraftPlacement.from_counts(
                    counts={"full": [1], "swa": [1]},
                    geometries={"full": region, "swa": region},
                    lifetimes={"swa": WindowLifetime(window=32)},
                    token_replicas={"full": factor, "swa": factor},
                )
                bundle = _bundle(
                    total_bytes=1 << 20,
                    post_capture_active=False,
                    chain="state",
                    fused_draft=placement,
                )
                alloc = bundle.token_to_kv_pool_allocator
                storage = alloc.storage
                ids = alloc.alloc(8 * factor)
                for name in ("full", "swa"):
                    layout = storage.host_layout(name)
                    host = layout.build(
                        HostPoolOptions(
                            ratio=1,
                            size=0,
                            page_size=alloc.page_size,
                            layout="layer_first",
                            allocator_type="default",
                            pool_label=name,
                        )
                    )
                    host_ids = host.alloc(ids.numel())
                    translate = storage.host_ids(name)
                    device_ids = (
                        translate(ids)
                        if translate is not None
                        else storage.window_ids(name, ids)
                    )
                    pages = device_ids[:: alloc.page_size] // alloc.page_size
                    buffer = layout.get_page_envelope_buffer()
                    buffer[pages] = 29
                    expected = buffer[pages].clone()
                    host.backup_from_device_all_layer(
                        layout, host_ids, device_ids, "kernel"
                    )
                    torch.cuda.synchronize()
                    buffer[pages] = 0
                    host.load_to_device_per_layer(
                        layout, host_ids, device_ids, 0, "kernel"
                    )
                    torch.cuda.synchronize()
                    torch.testing.assert_close(buffer[pages], expected)
                    host.free(host_ids)
                    host.destroy()
                alloc.free(ids)
                self.assertEqual(alloc.verify_byte_accounting(), [])

    def test_two_window_chain_resizes_after_capture(self):
        region = MHAGeometry(
            head_num=1, head_dim=3, v_head_dim=5, kv_cache_dtype=torch.float16
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"draft_swa": [1]},
            geometries={"draft_swa": region},
            lifetimes={"draft_swa": WindowLifetime(window=32)},
        )
        captured = _bundle(
            total_bytes=_RESERVED_BYTES,
            post_capture_active=True,
            chain="tri",
            fused_draft=placement,
        )
        alloc = captured.token_to_kv_pool_allocator
        graph = torch.cuda.CUDAGraph()
        pointer = captured.arena.raw.data_ptr()
        with torch.cuda.graph(graph):
            captured.arena.raw[:1].fill_(7)
        config = _final_config(captured)
        captured.token_to_kv_pool.finalize_backing(config)
        alloc.resize(config)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(captured.arena.raw.data_ptr(), pointer)
        self.assertEqual(captured.arena.raw[0].item(), 7)
        eager = _bundle(
            total_bytes=_FINAL_BYTES,
            post_capture_active=False,
            chain="tri",
            fused_draft=placement,
        )
        self.assertEqual(
            alloc.available_size(), eager.token_to_kv_pool_allocator.available_size()
        )
        ids = alloc.alloc(8)
        self.assertIsNotNone(ids)
        alloc.free(ids)
        self.assertEqual(alloc.verify_byte_accounting(), [])

    def test_sizing_contract_is_enforced(self):
        bundle = self._post_capture_bundle()
        kvcache = bundle.token_to_kv_pool
        allocator = bundle.token_to_kv_pool_allocator
        with self.subTest("resize before finalize_backing"):
            with self.assertRaisesRegex(
                RuntimeError, "must be backed before allocator.resize"
            ):
                allocator.resize(_final_config(bundle))
        with self.subTest("budget without a byte count"):
            with self.assertRaises(ValueError):
                kvcache.finalize_backing(
                    SimpleNamespace(unified_memory_pool_bytes=None)
                )
        with self.subTest("budget above the reservation"):
            with self.assertRaises(ValueError):
                kvcache.finalize_backing(
                    SimpleNamespace(unified_memory_pool_bytes=2 * _RESERVED_BYTES)
                )
        with self.subTest("budget below the bs=1 floor"):
            with self.assertRaisesRegex(RuntimeError, "bs=1 floor"):
                kvcache.finalize_backing(
                    SimpleNamespace(unified_memory_pool_bytes=4096)
                )
        with self.subTest("resize with live allocations"):
            kvcache.finalize_backing(_final_config(bundle))
            # Move the grow-down allocator's frontier into the backed range
            # before allocating; it still reflects the larger reservation.
            allocator.resize(_final_config(bundle))
            handed = allocator.alloc(_PAGE_SIZE)
            self.assertIsNotNone(handed)
            with self.assertRaisesRegex(RuntimeError, "non-empty"):
                allocator.resize(_final_config(bundle))
            allocator.free(handed)

        eager = _bundle(total_bytes=_FINAL_BYTES, post_capture_active=False)
        with self.subTest("eager pool cannot be resized"):
            self.assertFalse(eager.token_to_kv_pool.post_capture_active)
            with self.assertRaises(RuntimeError):
                eager.token_to_kv_pool.finalize_backing(
                    SimpleNamespace(unified_memory_pool_bytes=_FINAL_BYTES)
                )
            with self.assertRaises(RuntimeError):
                eager.token_to_kv_pool_allocator.resize(
                    SimpleNamespace(unified_memory_pool_bytes=_FINAL_BYTES)
                )

    def test_backed_prefix_view_and_finalize_narrow_views(self):
        """Whole-buffer reads (e.g. .to(bf16)) stay within backed VMM pages
        before and after finalize_backing for target and fused draft views."""
        from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool

        bundle = _mla_draft_bundle(
            1, total_bytes=_RESERVED_BYTES, post_capture_active=True
        )
        kvcache = bundle.token_to_kv_pool
        draft_pool = routed_draft_pool(
            arena=bundle.arena,
            plan=bundle.storage.plan,
            owner="full",
            page_size=64,
            lanes_by_host={"full": {0: 0}},
        )
        target_ptr_before = kvcache.get_key_buffer(0).data_ptr()
        target_stride_before = kvcache.get_key_buffer(0).stride()
        draft_ptr_before = draft_pool.get_key_buffer(0).data_ptr()
        draft_stride_before = draft_pool.get_key_buffer(0).stride()
        self.assertTrue(draft_pool.post_capture_active)

        with kvcache.backed_prefix_view(64), draft_pool.backed_prefix_view(64):
            t_buf = kvcache.get_key_buffer(0)
            d_buf = draft_pool.get_key_buffer(0)
            self.assertEqual(t_buf.shape[0], bundle.arena.backed_entries("full"))
            self.assertEqual(d_buf.shape[0], bundle.arena.backed_entries("full"))
            # Whole-buffer cast must not fault on the unmapped tail.
            _ = t_buf.to(torch.bfloat16)
            _ = d_buf.to(torch.bfloat16)
            torch.cuda.synchronize()

        config = _final_config(bundle)
        kvcache.finalize_backing(config)
        bundle.token_to_kv_pool_allocator.resize(config)
        draft_pool.refresh_after_backing_finalize()

        t_final = kvcache.get_key_buffer(0)
        d_final = draft_pool.get_key_buffer(0)
        expected_rows = bundle.arena.num_entries("full")
        self.assertEqual(t_final.shape[0], expected_rows)
        self.assertEqual(d_final.shape[0], expected_rows)
        self.assertEqual(t_final.data_ptr(), target_ptr_before)
        self.assertEqual(t_final.stride(), target_stride_before)
        self.assertEqual(d_final.data_ptr(), draft_ptr_before)
        self.assertEqual(d_final.stride(), draft_stride_before)
        _ = t_final.to(torch.bfloat16)
        _ = d_final.to(torch.bfloat16)
        torch.cuda.synchronize()

    def test_probe_capacity_ctx_backs_all_bands_before_finalize(self):
        """probe_capacity_ctx lets grow-up, float (request), and grow-down bands
        allocate and zero inside a small prefix before finalize_backing."""
        for chain in ("swa", "state", "tri"):
            with self.subTest(chain=chain):
                bundle = _bundle(
                    total_bytes=_RESERVED_BYTES,
                    post_capture_active=True,
                    chain=chain,
                    max_num_reqs=4,
                )
                alloc = bundle.token_to_kv_pool_allocator
                kvcache = bundle.token_to_kv_pool
                probe_bytes = alloc.probe_bytes_for(
                    num_reqs=2, prompt_len=_PAGE_SIZE, decode_ahead_tokens=_PAGE_SIZE
                )
                self.assertLess(probe_bytes, _FINAL_BYTES)
                with alloc.probe_capacity_ctx(probe_bytes):
                    with kvcache.backed_prefix_view(_PAGE_SIZE):
                        taken = alloc.alloc(2 * _PAGE_SIZE)
                        self.assertIsNotNone(taken)
                        rows = bundle.storage.take_rows(2)
                        self.assertIsNotNone(rows)
                        if alloc.state_slots is not None:
                            state_slots = alloc.state_slots.alloc(2)
                            self.assertIsNotNone(state_slots)
                            alloc.state_slots.free(state_slots)
                        _ = kvcache.get_key_buffer(0).to(torch.bfloat16)
                        torch.cuda.synchronize()
                        bundle.storage.release_rows(rows)
                        alloc.free(taken)
                config = _final_config(bundle)
                kvcache.finalize_backing(config)
                alloc.resize(config)
                eager = _bundle(
                    total_bytes=_FINAL_BYTES,
                    post_capture_active=False,
                    chain=chain,
                )
                self.assertEqual(
                    alloc.available_size(),
                    eager.token_to_kv_pool_allocator.available_size(),
                )
                self.assertEqual(alloc.verify_byte_accounting(), [])


if __name__ == "__main__":
    unittest.main()
