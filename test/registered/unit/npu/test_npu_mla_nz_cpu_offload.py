import unittest
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestNPUMLANZCPUOffload(unittest.TestCase):
    def test_retraction_restores_the_selected_physical_rows(self):
        for dtype in (torch.bfloat16, torch.int8):
            for layout, owner in (
                ("nz", "local"),
                ("nz", "dcp"),
                ("nz", "draft"),
                ("nd", "local"),
            ):
                with self.subTest(dtype=dtype, layout=layout, owner=owner):
                    self._check_round_trip(dtype, layout, owner)

    def test_dcp_nz_indices_are_reused_across_layers(self):
        self._check_round_trip(torch.bfloat16, "nz", "dcp", layers=3)

    def _check_round_trip(self, dtype, layout, owner, *, layers=1):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool.page_size = 4
        pool.index_kpool = 1
        pool.start_layer = 5
        pool.layer_num = layers
        pool.cpu_offloading_chunk_size = 2
        pool.kv_lora_rank = 64
        pool.qk_rope_head_dim = 32
        pool.use_fia_nz = layout == "nz"
        pool.dsa_kv_cache_store_c8 = False
        pool.use_combined_kv_buffer = False
        pool.is_draft_worker = owner == "draft"
        pool.dcp_size, pool.dcp_rank = (1, 0) if owner == "local" else (2, 1)

        def make_buffer(width, layer):
            values = (torch.arange(8 * pool.page_size * width) + 7 * layer).remainder(
                97
            )
            return values.to(dtype).view(8, pool.page_size, 1, width)

        pool.k_buffer = [
            make_buffer(pool.kv_lora_rank, layer) for layer in range(layers)
        ]
        pool.v_buffer = [
            make_buffer(pool.qk_rope_head_dim, layer) for layer in range(layers)
        ]
        source = torch.tensor([1, 3, 4, 5, 7, 8])
        destination = source + 8
        # Rank 1 owns global pages 1 and 3. Their local pages are 0 and 1.
        local_source, local_destination = (
            ([0, 1, 3], [4, 5, 7])
            if owner == "dcp"
            else (source.tolist(), destination.tolist())
        )

        buffers = pool.k_buffer + pool.v_buffer
        expected = [buffer.clone() for buffer in buffers]
        for buffer, want in zip(buffers, expected, strict=True):
            pages, slots, _, width = buffer.shape
            if pool.use_fia_nz:
                tile = 32 // buffer.element_size()
                shape = (pages, width // tile, slots, tile)
                buffer = buffer.view(shape).transpose(1, 2)
                want = want.view(shape).transpose(1, 2)
            for src, dst in zip(local_source, local_destination, strict=True):
                src_page, src_slot = divmod(src, slots)
                dst_page, dst_slot = divmod(dst, slots)
                want[dst_page, dst_slot].copy_(buffer[src_page, src_slot])

        with patch.object(
            pool, "_copy_indices_for_buffer", wraps=pool._copy_indices_for_buffer
        ) as localize:
            saved = pool._get_kv_cache_cpu_copy(source)
            pool._load_kv_cache_cpu_copy(saved, destination)
        self.assertEqual(localize.call_count, 6)  # Three chunks in each direction.

        for buffer, want in zip(buffers, expected, strict=True):
            torch.testing.assert_close(buffer, want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
