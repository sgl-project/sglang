"""Native row-pool graph lifecycle without a server or model weights."""

import unittest

import torch

from sglang.srt.mem_cache.deepseek_v4_mxfp4_pool import (
    DSV41MXFP4PoolConfig,
    DSV41MXFP4RowPool,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.deepseek_v4.mxfp4_kv_reference import quantize_mxfp4_reference
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is not None, "ROCm required"
)
class TestDSV41MXFP4PoolGraph(CustomTestCase):
    def setUp(self):
        if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
            self.skipTest("gfx950 required")

    def test_composite_paged_target_draft_and_native_model_store_doors(self):
        """The serving pool must preserve ownership and both model write paths."""
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(
            page_size=256,
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=6,
            speculative_dspark_block_size=5,
            enable_encoder_swa_bounded_replay=False,
            enable_decoder_swa_bounded_replay=True,
        )
        override.install()
        self.addCleanup(override.restore)

        def make_pool(ratios, sources, *, draft=False):
            return DeepSeekV4TokenToKVPool(
                max_num_reqs=2,
                num_req_slots=3,
                swa_size=512,
                c4_size=0,
                c128_size=0,
                c4_state_pool_size=0,
                c128_state_pool_size=0,
                page_size=256,
                swa_page_size=256,
                dtype=torch.uint8,
                c4_state_dtype=torch.float32,
                c128_state_dtype=torch.float32,
                qk_nope_head_dim=448,
                qk_rope_head_dim=64,
                indexer_head_dim=128,
                layer_num=len(ratios),
                device="cuda",
                enable_memory_saver=False,
                compression_ratios=ratios,
                kv_source_layers=sources,
                full_size=512,
                is_draft_worker=draft,
                kv_layout=KVLayout.V4,
                compressed_kv_layout="fp8",
                native_mxfp4=True,
            )

        pool = make_pool([0, 0] + [2] * 18 + [1] * 20, [2, 8, 14, 20])
        draft = make_pool([0, 0, 0], [], draft=True)
        for item, count in ((pool, 40), (draft, 3)):
            self.assertTrue(item.is_native_mxfp4)
            self.assertIsNone(item.request_window)
            self.assertTrue(item.needs_paged_swa_allocator)
            self.assertEqual(len(item.swa_kv_pool.kv_buffer), count)
            self.assertEqual(item.get_swa_mxfp4_views(0).raw.shape, (768, 368))
            self.assertIsNone(item.swa_kv_pool.kv_layout)
        self.assertEqual(len(pool.kv_pools[2].kv_buffer), 3)
        self.assertEqual(len(pool.kv_pools[1].kv_buffer), 1)
        self.assertIs(pool.get_extra_mxfp4_views(7), pool.get_extra_mxfp4_views(2))
        self.assertIs(pool.get_extra_mxfp4_views(39), pool.get_extra_mxfp4_views(20))
        self.assertTrue(
            all(pool.index_pools[ratio].uses_aiter_fp4_layout for ratio in (1, 2))
        )
        self.assertEqual(
            [
                layer
                for layer, state in enumerate(pool.compress_state_pools)
                if state is not None
            ],
            [2, 8, 14],
        )
        self.assertTrue(
            all(state is None for state in pool.indexer_compress_state_pools)
        )
        mapping = torch.arange(768, device="cuda", dtype=torch.int64)
        pool.register_mapping(mapping)
        draft.register_mapping(mapping)
        self.assertEqual(
            pool.full_to_swa_index_mapping.data_ptr(),
            draft.full_to_swa_index_mapping.data_ptr(),
        )
        self.assertTrue(
            torch.equal(pool.translate_loc_from_full_to_swa(mapping[:4]), mapping[:4])
        )

        kv = torch.ones((4, 512), device="cuda", dtype=torch.bfloat16)
        weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
        freq = torch.full((1, 32), 1j, device="cuda", dtype=torch.complex64)
        pos = torch.zeros(4, device="cuda", dtype=torch.int32)
        locations = torch.tensor([1, 0, -1, 4], device="cuda", dtype=torch.int32)
        q = torch.full((4, 2, 512), -1.5, device="cuda", dtype=torch.bfloat16)
        swa = pool.get_swa_mxfp4_views(2).raw
        extra = pool.get_extra_mxfp4_views(2).raw

        def write():
            pool.set_swa_key_buffer_radix_fused_norm_rope(
                2, locations, kv, weight, 1e-6, freq, pos, q=q
            )
            pool.set_extra_key_buffer_fused(2, locations, kv)

        write()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            write()
        oracle = quantize_mxfp4_reference(torch.ones(1, 448, dtype=torch.bfloat16))
        for count, slots in ((4, [1, 0, -1, 4]), (4, [3, 0, 2, -1])):
            swa.fill_(0xAC)
            extra.fill_(0xAC)
            q.fill_(-1.5)
            locations.copy_(torch.tensor(slots, device="cuda", dtype=torch.int32))
            graph.replay()
            expected_swa, expected_extra = (
                torch.full_like(swa.cpu(), 0xAC),
                torch.full_like(extra.cpu(), 0xAC),
            )
            expected_q = torch.full((4, 2, 512), -1.5, dtype=torch.bfloat16)
            for row, slot in enumerate(slots):
                if row < count:
                    expected_q[row, :, 448::2] = 1.5
                    if slot > 0:
                        for expected in (expected_swa, expected_extra):
                            expected[slot, :224] = oracle.payload[0]
                            expected[slot, 224:238] = oracle.scales[0]
                        rope = torch.tensor(
                            [-1.0, 1.0] * 32, dtype=torch.bfloat16
                        ).view(torch.uint8)
                        expected_swa[slot, 240:368] = rope
                        expected_extra[slot, 240:368] = torch.ones(
                            64, dtype=torch.bfloat16
                        ).view(torch.uint8)
            self.assertTrue(torch.equal(swa.cpu(), expected_swa))
            self.assertTrue(torch.equal(extra.cpu(), expected_extra))
            self.assertTrue(torch.equal(q.cpu(), expected_q))

    def test_paged_padding_and_live_count_refresh_without_rebinding(self):
        pool = DSV41MXFP4RowPool(
            DSV41MXFP4PoolConfig(8, 4, 8), owner_layers=[2], device="cuda"
        )
        values = torch.full((4, 512), -1.5, device="cuda", dtype=torch.float32)
        locations = torch.tensor([1, 0, -1, 15], device="cuda", dtype=torch.int32)
        active = torch.tensor([4], device="cuda", dtype=torch.int32)
        raw = pool.views(2).raw
        pool.store_paged_rows(2, values, locations, active_rows=active)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pool.store_paged_rows(2, values, locations, active_rows=active)
        addresses = tuple(t.data_ptr() for t in (raw, values, locations, active))
        for count, slots in (
            (0, [2, 0, -1, 14]),
            (2, [0, 3, 16, -1]),
            (4, [15, -2, 0, 4]),
        ):
            raw.fill_(0xAC)
            values.add_(0.5)
            locations.copy_(torch.tensor(slots, device="cuda", dtype=torch.int32))
            active.fill_(count)
            graph.replay()
            expected = torch.full_like(raw.cpu(), 0xAC)
            oracle = quantize_mxfp4_reference(values[:, :448].cpu().contiguous())
            rope = (
                values[:, 448:].to(torch.bfloat16).cpu().contiguous().view(torch.uint8)
            )
            for row, slot in enumerate(slots):
                if row < count and 0 < slot < 16:
                    expected[slot, :224] = oracle.payload[row]
                    expected[slot, 224:238] = oracle.scales[row]
                    expected[slot, 240:368] = rope[row]
            self.assertTrue(torch.equal(raw.cpu(), expected))
            self.assertEqual(
                addresses, tuple(t.data_ptr() for t in (raw, values, locations, active))
            )

    def test_real_hip_attention_uses_tail_metadata_and_replayed_holes(self):
        """A trimmed query batch uses selected metadata, not the full FB's first rows.

        TP2/EP1 has no num_token_non_padded scalar. Ragged verify may also have
        internal raw-location-zero holes, so a prefix count is insufficient.
        All sparse indices and positions remain valid while those holes move.
        """
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
        from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
            DeepseekV4HipRadixBackend,
            DSV4AttnMetadata,
            DSV4Metadata,
        )
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(
            page_size=256,
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=6,
            speculative_dspark_block_size=5,
            enable_encoder_swa_bounded_replay=False,
            enable_decoder_swa_bounded_replay=True,
        )
        override.install()
        self.addCleanup(override.restore)
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=2,
            num_req_slots=3,
            swa_size=512,
            c4_size=0,
            c128_size=0,
            c4_state_pool_size=0,
            c128_state_pool_size=0,
            page_size=256,
            swa_page_size=256,
            dtype=torch.uint8,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=4,
            device="cuda",
            enable_memory_saver=False,
            compression_ratios=[0, 0, 2, 2],
            kv_source_layers=[2],
            full_size=512,
            kv_layout=KVLayout.V4,
            compressed_kv_layout="fp8",
            native_mxfp4=True,
        )
        slots = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        pool.set_swa_key_buffer_radix_fused(
            3, slots, torch.ones((2, 512), dtype=torch.bfloat16, device="cuda")
        )
        pool.set_extra_key_buffer_fused(
            2, slots, torch.full((2, 512), 2, dtype=torch.bfloat16, device="cuda")
        )
        full_locations = torch.tensor(
            [0, 99, 0, 0, 0, 101, 0, 103], dtype=torch.int64, device="cuda"
        )
        selected = torch.tensor([1, 3, 5, 7], dtype=torch.int64, device="cuda")
        full_positions = torch.arange(8, dtype=torch.int64, device="cuda")
        positions = full_positions[selected]
        raw_locations = full_locations[selected].clone()
        indices = torch.full((4, 64), -1, dtype=torch.int32, device="cuda")
        indices[:, :2] = slots
        lengths = torch.full((4,), 2, dtype=torch.int32, device="cuda")
        core = DSV4AttnMetadata(
            page_size=256,
            page_table=torch.empty((4, 1), dtype=torch.int32, device="cuda"),
            raw_out_loc=raw_locations,
            cuda_int32_kwargs={"device": "cuda", "dtype": torch.int32},
            seq_lens_casual=(positions + 1).int(),
            positions_casual=positions.int(),
            swa_page_indices=indices,
            swa_topk_lengths=lengths,
            index_topk=512,
            low_ratios=(2,),
        )
        core.c2_sparse_page_indices = indices.clone()
        core.c2_sparse_topk_lengths = lengths.clone()
        metadata = DSV4Metadata(core_attn_metadata=core, indexer_metadata=None)
        metadata.late_layer_tail = LateLayerTail(
            token_indices=selected,
            positions=positions,
            extend_seq_lens=torch.tensor([2, 2], dtype=torch.int32, device="cuda"),
            extend_seq_lens_cpu=[2, 2],
            swa_out_cache_loc=raw_locations.int(),
        )
        backend = object.__new__(DeepseekV4HipRadixBackend)
        backend.mtp_enabled = False
        backend.token_to_kv_pool = pool
        backend.forward_metadata = metadata
        backend.softmax_scale = 512**-0.5
        layer = RadixAttention(2, 512, backend.softmax_scale, 1, 3)
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=torch.zeros(8, dtype=torch.int64, device="cuda"),
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64, device="cuda"),
            seq_lens=torch.tensor([4, 4], dtype=torch.int32, device="cuda"),
            out_cache_loc=full_locations,
            seq_lens_sum=8,
            positions=full_positions,
        )
        self.assertIsNone(fb.num_token_non_padded)
        q = torch.zeros((4, 2, 512), dtype=torch.bfloat16, device="cuda")
        kv = torch.zeros((4, 512), dtype=torch.bfloat16, device="cuda")
        sink = torch.full((2,), 0.6931471805599453, device="cuda")
        freqs = torch.tensor(
            [[1, 0], [1, 0], [1, 0], [0, 1], [1, 0], [-1, 0], [1, 0], [0, -1]],
            dtype=torch.float32,
            device="cuda",
        ).repeat(1, 32)

        def attend():
            return backend._forward_attention(
                q,
                kv,
                kv,
                layer,
                fb,
                compress_ratio=2,
                save_kv_cache=False,
                attn_sink=sink,
                inv_rope=(freqs, positions),
            )

        expected_live = torch.ones_like(q)
        expected_live[1, :, 449::2] = -1
        expected_live[2, :, 448:] = -1
        expected_live[3, :, 448::2] = -1
        # Separate public phases share the same metadata/lifetime contract.
        for mode in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY):
            fb.forward_mode = mode
            attend()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = attend()
            for current in (
                [99, 0, 101, 103],
                [0, 100, 0, 102],
                [99, 100, 101, 103],
                [0, 0, 0, 0],
            ):
                raw_locations.copy_(
                    torch.tensor(current, dtype=torch.int64, device="cuda")
                )
                graph.replay()
                expected = expected_live.clone()
                expected[raw_locations == 0] = 0
                torch.testing.assert_close(output, expected, rtol=0, atol=0)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is not None, "ROCm required"
)
class TestDSV41HipLegacyDelegation(CustomTestCase):
    def test_non_native_compressor_uses_real_base_implementation(self):
        """A legacy C1 write and grouped finish reach both borrowed base methods."""
        from types import SimpleNamespace

        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
            c1_decode_norm_rope_store,
        )
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
            DeepseekV4HipRadixBackend,
        )
        from sglang.srt.runtime_context import get_context

        self.assertNotIn(DeepseekV4AttnBackend, DeepseekV4HipRadixBackend.__mro__)
        override = get_context().override_server_args(page_size=64)
        override.install()
        self.addCleanup(override.restore)
        cache = torch.full(
            (8, KVLayout.V4.page_bytes(64)),
            0xA5,
            dtype=torch.uint8,
            device="cuda",
        )
        grouped = []

        class LegacyPool:
            is_native_mxfp4 = False
            uniform_fp8 = False
            layout = KVLayout.V4

            @staticmethod
            def get_extra_key_buffer(_layer_id):
                return cache

            @staticmethod
            def get_extra_key_page_size(_layer_id):
                return 64

            def get_extra_key_layout(self, _layer_id):
                return self.layout

            @staticmethod
            def set_extra_key_buffer_fused(layer_id, loc, cache_k, freqs_cis=None):
                grouped.append((layer_id, loc, cache_k.clone(), freqs_cis))

        torch.manual_seed(41)
        angles = torch.randn(256, 32, device="cuda")
        freqs_cis = torch.polar(torch.ones_like(angles), angles)
        weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
        compressor = SimpleNamespace(
            wkv=lambda values: values,
            norm=SimpleNamespace(weight=weight, eps=1e-6),
            finish=lambda values: values * 2,
        )
        layer = SimpleNamespace(
            layer_id=0,
            compress_ratio=1,
            compressor=compressor,
            indexer=None,
            freqs_cis=freqs_cis,
            rope_head_dim=64,
        )
        raw_out_loc = torch.tensor([64], dtype=torch.int64, device="cuda")
        backend = object.__new__(DeepseekV4HipRadixBackend)
        backend.token_to_kv_pool = LegacyPool()
        backend.forward_metadata = SimpleNamespace(
            core_metadata=SimpleNamespace(
                raw_out_loc=raw_out_loc, c1_out_loc=raw_out_loc
            ),
        )
        values = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
        positions = torch.zeros(1, dtype=torch.int64, device="cuda")
        req = torch.zeros(1, dtype=torch.int64, device="cuda")
        legacy_cache = cache.clone()
        c1_decode_norm_rope_store(
            values,
            weight,
            positions,
            raw_out_loc,
            1e-6,
            torch.view_as_real(freqs_cis).flatten(-2),
            legacy_cache,
            page_size=64,
            layout=KVLayout.V4,
        )
        page_sentinel = torch.full_like(cache[0], 0xA5)
        self.assertIsNone(
            backend._low_ratio_compress_fused(layer, values, req, positions)
        )
        self.assertTrue(torch.equal(cache, legacy_cache))
        self.assertTrue(torch.equal(cache[0], page_sentinel))
        self.assertFalse(torch.equal(cache[1], page_sentinel))

        slots = torch.tensor([128], dtype=torch.int64, device="cuda")
        pooled = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
        backend.token_to_kv_pool.layout = KVLayout.V41_FP4
        self.assertIsNone(
            backend._low_ratio_write_group(layer, pooled, slots, positions)
        )
        self.assertEqual(len(grouped), 1)
        layer_id, loc, finished, stored_freqs = grouped[0]
        self.assertEqual(layer_id, 0)
        self.assertTrue(torch.equal(loc, slots))
        self.assertTrue(torch.isfinite(finished).all())
        self.assertTrue((finished != 0).any())
        self.assertTrue(torch.equal(finished, pooled * 2))
        self.assertTrue(torch.equal(stored_freqs, freqs_cis[positions]))


if __name__ == "__main__":
    unittest.main()
