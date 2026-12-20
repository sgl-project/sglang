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
"""CPU unit tests for PoolView across legacy/unified pools and MegakernelBinding."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede imports that may pull in sgl_kernel

from sglang.srt.kernel_plugins.nvidia import binding as mb
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    STATE_PART,
    FullLayerParts,
    IndexKeyGeometry,
    MLAGeometry,
    MLARowFormat,
    StateGeometry,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.pool_view import build_pool_view
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MambaPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _unified_dsa_storage(*, page_size=4, full=(0, 2, 4), index=(0, 2, 4), state=(1, 3)):
    setup_allocator_context()
    decls = kv_layer_decls(
        full_layer_ids=full,
        full_geometry=MLAGeometry(
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            kv_cache_dtype=torch.float8_e4m3fn,
            row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=32, scale_ue8m0=True),
            layer_major=True,
        ),
        full_layer_parts=(
            FullLayerParts(
                layer_ids=index,
                geometry=IndexKeyGeometry(index_head_dim=128),
            ),
        ),
        state_layer_ids=state,
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        ),
    )
    plan = plan_kv_storage(decls, page_size=page_size)
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=64,
            state_slots=4,
            max_running_requests=2,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=5,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            state_cache_params=SimpleNamespace(layers=state),
        ),
    )
    storage.allocator.state.bind_routes(storage.allocator.get_kvcache().layer_router)
    return storage


class TestLegacyPoolView(CustomTestCase):
    def test_plain_mha_with_nonzero_start_layer_and_req_table(self):
        setup_allocator_context()
        pool = MHATokenToKVPool(
            size=32,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
            start_layer=4,
            end_layer=7,
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        pv = build_pool_view(pool, req_pool)

        self.assertFalse(pv.requires_physical_ids)
        self.assertIs(pv.req_to_token, req_pool.req_to_token)
        full = pv.full_kv()
        self.assertEqual(full.kind, "mha")
        self.assertEqual(dict(full.layer_mapping), {4: 0, 5: 1, 6: 2})
        self.assertIs(full.k_buffers[6], pool.k_buffer[2])
        self.assertIs(full.v_buffers[4], pool.v_buffer[0])

    def test_plain_mla_with_dsa_and_swa_sub_pools(self):
        setup_allocator_context()
        mla_pool = MLATokenToKVPool(
            size=32,
            page_size=4,
            dtype=torch.bfloat16,
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            start_layer=2,
            end_layer=4,
            use_dsa=True,
        )
        idx_bufs = [torch.zeros(9, 64, dtype=torch.uint8) for _ in range(2)]
        mla_pool.index_page_size = 4
        mla_pool.index_key_cache = SimpleNamespace(
            buffer=idx_bufs, _kernel_view=lambda t: t
        )
        pv = build_pool_view(mla_pool)
        self.assertEqual(pv.full_kv().kind, "mla")
        self.assertEqual(pv.full_kv().kv_cache_dim, 24)
        self.assertIs(pv.full_kv().kv_buffers[3], mla_pool.kv_buffer[1])
        self.assertIs(pv.indexer.buffers[2], idx_bufs[0])

        swa_pool = SWAKVPool(
            size=32,
            size_swa=16,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            swa_attention_layer_ids=[0, 2],
            full_attention_layer_ids=[1, 3],
            device="cpu",
        )
        swa_pv = build_pool_view(swa_pool)
        self.assertEqual(dict(swa_pv.full_kv().layer_mapping), {1: 0, 3: 1})
        self.assertEqual(dict(swa_pv.sub_pool("swa").layer_mapping), {0: 0, 2: 1})
        self.assertIs(
            swa_pv.sub_pool("swa").v_buffers[0], swa_pool.swa_kv_pool.v_buffer[0]
        )

    def test_hybrid_linear_speculative_state_and_replayssm_buffers(self):
        setup_allocator_context()
        mamba = MambaPool.__new__(MambaPool)
        mamba.size = 6
        mamba.mamba_cache = MambaPool.SpeculativeState(
            conv=[torch.zeros(2, 7, 3, 4, dtype=torch.bfloat16)],
            temporal=torch.zeros(2, 7, 2, 4, 4),
            intermediate_conv_window=[torch.zeros(2, 7, 4, 3, 4, dtype=torch.bfloat16)],
            intermediate_ssm=torch.zeros(2, 7, 4, 2, 4, 4),
            replayssm_d=torch.zeros(2, 7, 2),
        )
        req = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
        req.state = StateStorage.empty(req.state_sub_pool)
        req.req_to_token = torch.zeros(4, 32, dtype=torch.int32)
        req.mamba_pool = mamba
        req.mamba_map = {0: 0, 2: 1}

        pool = HybridLinearKVPool(
            size=32,
            dtype=torch.bfloat16,
            page_size=4,
            head_num=2,
            head_dim=8,
            full_attention_layer_ids=[1, 3],
            device="cpu",
            mamba_pool=mamba,
        )
        pool.layer_router.bind_part(
            sub_pool=req.state_sub_pool,
            part=STATE_PART,
            view=mamba,
            indices=req.mamba_map,
        )
        pv = build_pool_view(pool, req)
        self.assertEqual(pv.state.capacity, 6)
        self.assertEqual(
            list(pv.state.layers[0].replayssm_buffers),
            ["replayssm_d"],
        )
        self.assertEqual(
            pv.state.layers[0].replayssm_buffers["replayssm_d"].data_ptr(),
            mamba.mamba_cache.replayssm_d[0].data_ptr(),
        )
        self.assertTrue(
            any(
                t is pv.state.layers[0].replayssm_buffers["replayssm_d"]
                for t in pv.all_tensors()
            )
        )
        self.assertIsNotNone(pv.state.layers[0].intermediate_ssm)
        self.assertEqual(
            pv.state.layers[0].conv[0].data_ptr(),
            mamba.mamba_cache.conv[0][0].data_ptr(),
        )


class TestUnifiedPoolView(CustomTestCase):
    def test_unified_mha_mamba_and_swa_preserve_strided_views(self):
        setup_allocator_context()
        mamba_bundle = build_unified_bundle(
            UnifiedGeometry(
                chain="mamba",
                full_layer_ids=(0, 2),
                state_layer_ids=(1, 3),
                page_size=16,
                full_tokens=64 * 16,
                swa_tokens=64 * 16,
            )
        )
        mamba_bundle.token_to_kv_pool_allocator.state.bind_routes(
            mamba_bundle.token_to_kv_pool.layer_router
        )
        pv = build_pool_view(
            mamba_bundle.token_to_kv_pool, mamba_bundle.req_to_token_pool
        )
        self.assertTrue(pv.requires_physical_ids)
        self.assertIs(pv.req_to_token, mamba_bundle.req_to_token_pool.req_to_token)
        raw = mamba_bundle.storage.view("full")
        self.assertIs(pv.full_kv().k_buffers[0], raw.k_buffer[0])
        self.assertEqual(pv.full_kv().k_buffers[0].stride(), raw.k_buffer[0].stride())
        self.assertEqual(dict(pv.state.layer_mapping), {1: 0, 3: 1})

        swa_bundle = build_unified_bundle(
            UnifiedGeometry(
                chain="swa",
                full_layer_ids=(0, 1),
                swa_layer_ids=(2, 3),
                page_size=16,
                full_tokens=64 * 16,
                swa_tokens=64 * 16,
            )
        )
        swa_pv = build_pool_view(
            swa_bundle.token_to_kv_pool, swa_bundle.req_to_token_pool
        )
        window_sp = [sp for sp in swa_pv.sub_pools if sp.name != "full"][0]
        self.assertIsNotNone(window_sp.window)
        self.assertEqual(dict(window_sp.layer_mapping), {2: 0, 3: 1})

    def test_unified_layer_major_mla_dsa_and_capacity_shrink(self):
        storage = _unified_dsa_storage(page_size=4)
        pool = storage.allocator.get_kvcache()
        pv = build_pool_view(pool, storage.requests)

        mla = pv.full_kv()
        self.assertEqual(
            (mla.kind, mla.dtype, mla.store_dtype),
            ("mla", torch.float8_e4m3fn, torch.uint8),
        )
        self.assertEqual(mla.kv_buffers[0].shape[1:], (4, 1, 32))
        self.assertEqual(dict(pv.indexer.layer_mapping), {0: 0, 2: 1, 4: 2})
        self.assertEqual(dict(pv.state.layer_mapping), {1: 0, 3: 1})

        # Simulate post-capture backing shrink: reserved stays, serving drops.
        arena = storage.view("full")._arena
        arena.backed_after_capture = True
        arena._num_entries["full"] = arena._extent["full"] // 2
        shrunk = build_pool_view(pool, storage.requests)
        self.assertTrue(shrunk.post_capture_active)
        self.assertEqual(shrunk.full_kv().reserved_capacity, mla.reserved_capacity)
        self.assertLess(shrunk.full_kv().serving_capacity, mla.reserved_capacity)


class TestNvidiaBindingPoolView(CustomTestCase):
    def test_unified_layer_major_mla_dsa_and_assert_live(self):
        storage = _unified_dsa_storage(page_size=4)
        pool = storage.allocator.get_kvcache()
        binding = mb.MegakernelBinding(model=torch.nn.Module())

        prep = binding.pool_view(pool, storage.requests)
        self.assertIsNotNone(prep.hybrid)
        raw_l0 = storage.view("full").kv_buffer[0]
        self.assertEqual(prep.hybrid.mla.cache(0).shape, (raw_l0.shape[0], 4, 32))
        self.assertEqual(prep.hybrid.mla.cache(0).data_ptr(), raw_l0.data_ptr())
        self.assertEqual(set(prep.hybrid.indexer.caches), {0, 2, 4})
        self.assertEqual(prep.hybrid.kda.layer_mapping, {1: 0, 3: 1})

        binding.assert_live()
        storage.view("full").kv_buffer[0] = raw_l0.clone()
        with self.assertRaisesRegex(RuntimeError, "hybrid buffers changed"):
            binding.assert_live()

    def test_strided_token_major_unified_mla_declines_cleanly(self):
        setup_allocator_context()
        bundle = build_unified_bundle(
            UnifiedGeometry(
                chain="mamba",
                mla=True,
                full_layer_ids=(0, 1),
                state_layer_ids=(2, 3),
                page_size=16,
                full_tokens=64 * 16,
                swa_tokens=64 * 16,
            )
        )
        bundle.token_to_kv_pool_allocator.state.bind_routes(
            bundle.token_to_kv_pool.layer_router
        )
        prep = mb.MegakernelBinding(model=torch.nn.Module()).pool_view(
            bundle.token_to_kv_pool, bundle.req_to_token_pool
        )
        self.assertIsNone(prep.hybrid)

    def test_replayssm_rejected_without_dsa_and_allowed_with_dsa(self):
        setup_allocator_context()
        mamba = MambaPool.__new__(MambaPool)
        mamba.size = 4
        mamba.mamba_cache = MambaPool.State(
            conv=[torch.zeros(1, 5, 3, 4, dtype=torch.bfloat16)],
            temporal=torch.zeros(1, 5, 2, 4, 4),
            replayssm_d=torch.zeros(1, 5, 2),
        )
        req = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
        req.state = StateStorage.empty(req.state_sub_pool)
        req.mamba_pool, req.mamba_map = mamba, {0: 0}

        full_kv = SimpleNamespace(
            size=16,
            kv_cache_dim=8,
            post_capture_active=False,
            dtype=torch.bfloat16,
            store_dtype=torch.bfloat16,
            kv_buffer=[torch.zeros(20, 1, 8, dtype=torch.bfloat16)],
        )
        pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
        pool.use_mla, pool.use_dsa, pool.page_size = True, False, 4
        pool.full_kv_pool = full_kv
        pool.layer_transfer_counter = None
        pool.layer_router = KVLayerRouter.from_layer_maps(
            pool, [("full", full_kv, {1: 0})]
        )
        pool.layer_router.bind_part(
            sub_pool=req.state_sub_pool,
            part=STATE_PART,
            view=mamba,
            indices=req.mamba_map,
        )

        binding = mb.MegakernelBinding(model=torch.nn.Module())
        with self.assertRaisesRegex(ValueError, "ReplaySSM"):
            binding.pool_view(pool, req)

        pool.use_dsa = True
        full_kv.index_page_size = 4
        full_kv.index_key_cache = SimpleNamespace(
            buffer=[torch.zeros(5, 16, dtype=torch.uint8)], _kernel_view=lambda t: t
        )
        prep = binding.pool_view(pool, req)
        self.assertIsNotNone(prep.hybrid.indexer)


if __name__ == "__main__":
    unittest.main()
