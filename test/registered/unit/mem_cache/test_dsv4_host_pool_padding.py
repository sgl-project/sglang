import os
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

# DeepSeek-V4.1-Flash's C2 indexer pool: 3 layers of 8,704-byte page rows, so a
# page is 26,112 B, 6.375 blocks of 4 KiB.
LAYERS, ITEM_BYTES, PAGES, SLOT_PAGE_SIZE = 3, 8704, 8, 4


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestDeepSeekV4HostPoolPadding(CustomTestCase):
    def _pool(self, direct_io: str, allocator_type: str = "nixl", pages=PAGES):
        device_buffers = [
            torch.randint(0, 256, (pages, ITEM_BYTES), device="cuda", dtype=torch.uint8)
            for _ in range(LAYERS)
        ]
        with (
            mock.patch.dict(
                os.environ, {"SGLANG_HICACHE_NIXL_USE_DIRECT_IO": direct_io}
            ),
            get_context().override_server_args(),
        ):
            host = DeepSeekV4PagedHostPool(
                pool_name=PoolName.DEEPSEEK_V4_C2_INDEXER,
                device_buffers=device_buffers,
                item_bytes=ITEM_BYTES,
                num_host_pages=pages,
                slot_page_size=SLOT_PAGE_SIZE,
                layout="page_first_direct",
                pin_memory=True,
                allocator_type=allocator_type,
            )
        self.addCleanup(host.destroy)
        return host, device_buffers

    @staticmethod
    def _tokens(pages, device):
        return torch.cat(
            [torch.arange(p * SLOT_PAGE_SIZE, (p + 1) * SLOT_PAGE_SIZE) for p in pages]
        ).to(device)

    def test_odirect_pads_pages_to_whole_blocks(self):
        host, _ = self._pool(direct_io="1")
        self.assertEqual(host.page_bytes, LAYERS * ITEM_BYTES)
        self.assertEqual(host.page_stride_bytes, 7 * 4096)
        self.assertEqual(host.kv_buffer.stride(0), 7 * 4096)
        self.assertTrue(host.is_stride_page_aligned(4096))
        ptrs, sizes = host.get_page_buffer_meta(self._tokens([2, 5], "cpu"))
        base = host.kv_buffer.data_ptr()
        self.assertEqual(ptrs, [base + 2 * 7 * 4096, base + 5 * 7 * 4096])
        self.assertEqual(sizes, [LAYERS * ITEM_BYTES] * 2)

    def test_pages_stay_packed_without_odirect(self):
        for direct_io, allocator_type in (("0", "nixl"), ("1", "default")):
            with self.subTest(direct_io=direct_io, allocator_type=allocator_type):
                host, _ = self._pool(direct_io, allocator_type)
                self.assertEqual(host.page_stride_bytes, LAYERS * ITEM_BYTES)
                self.assertEqual(host.kv_buffer.stride(0), LAYERS * ITEM_BYTES)
                self.assertFalse(host.is_stride_page_aligned(4096))

    def test_direct_kernels_follow_padded_host_pages(self):
        """GPU -> padded host -> GPU keeps every page and never writes the padding."""
        host, device_buffers = self._pool(direct_io="1")
        expected = [buffer.clone() for buffer in device_buffers]
        src, dst = [1, 2, 3], [4, 5, 6]
        host_tokens = self._tokens([0, 2, 7], "cpu")
        with torch.cuda.stream(torch.cuda.Stream()):
            host.backup_from_device_all_layer(
                None, host_tokens, self._tokens(src, "cuda"), "direct"
            )
            for layer_id in range(LAYERS):
                host.load_to_device_per_layer(
                    None, host_tokens, self._tokens(dst, "cuda"), layer_id, "direct"
                )
        torch.cuda.synchronize()

        for actual, want in zip(device_buffers, expected):
            for s, d in zip(src, dst):
                self.assertTrue(torch.equal(actual[d], want[s]))
        raw = torch.as_strided(
            host.kv_buffer, (PAGES, host.page_stride_bytes), (host.page_stride_bytes, 1)
        )
        self.assertEqual(raw[:, host.page_bytes :].count_nonzero().item(), 0)

    def test_mooncake_registers_every_padded_page(self):
        """A pool padded for NIXL keeps its layout when Mooncake is attached
        later, so Mooncake registers up to the end of the last page."""
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeBaseStore,
        )

        for direct_io, last_page_end in (
            ("1", (PAGES - 1) * 7 * 4096 + LAYERS * ITEM_BYTES),
            ("0", PAGES * LAYERS * ITEM_BYTES),
        ):
            with self.subTest(direct_io=direct_io):
                host, _ = self._pool(direct_io)
                store = mock.Mock()
                store.register_buffer.return_value = 0
                MooncakeBaseStore.register_buffer(
                    mock.Mock(store=store), host.kv_buffer
                )
                store.register_buffer.assert_called_once_with(
                    host.kv_buffer.data_ptr(), last_page_end
                )

    def test_nixl_odirect_round_trip_is_zero_copy(self):
        """HiCacheNixl moves the padded pages in place under O_DIRECT, more than
        a bounce buffer's 128 at a time, and each file is the page's whole blocks."""
        from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

        test_dir = tempfile.mkdtemp(prefix="test_nixl_direct_io_")
        self.addCleanup(shutil.rmtree, test_dir, ignore_errors=True)
        try:
            os.close(os.open(os.path.join(test_dir, "probe"), os.O_CREAT | os.O_DIRECT))
        except OSError as e:
            self.skipTest(f"{test_dir} rejects O_DIRECT opens: {e}")
        os.unlink(os.path.join(test_dir, "probe"))

        pages, moved = 400, 200
        host, _ = self._pool(direct_io="1", pages=pages)
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_HICACHE_NIXL_USE_DIRECT_IO": "1",
                "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR": test_dir,
            },
        ):
            storage_config = HiCacheStorageConfig(
                tp_rank=0,
                tp_size=1,
                pp_rank=0,
                pp_size=1,
                attn_cp_rank=0,
                attn_cp_size=1,
                is_mla_model=True,
                is_page_first_layout=True,
                model_name="test_model",
                enable_storage_metrics=False,
                extra_config={
                    "plugin": {"posix": {"active": True}},
                    "l3_cleaner_enabled": False,
                },
            )
            try:
                cache = HiCacheNixl(storage_config=storage_config, file_path=test_dir)
            except ImportError:
                self.skipTest("NIXL not available")
        self.assertTrue(cache.needs_page_alignment)
        name = PoolName.DEEPSEEK_V4_C2_INDEXER
        cache.register_mem_host_pool_v2(host, name)
        self.assertTrue(cache._hybrid_pool_ctx[name].is_zero_copy)

        written = torch.randint(
            0, 256, (moved, LAYERS, 1, ITEM_BYTES), dtype=torch.uint8
        )
        host.kv_buffer[:moved].copy_(written)
        keys = [f"page-{i}" for i in range(moved)]
        sent = PoolTransfer(
            name=name, keys=keys, host_indices=self._tokens(range(moved), "cpu")
        )
        self.assertEqual(cache.batch_set_v2([sent]), {name: [True] * moved})
        files = [os.path.join(root, f) for root, _, fs in os.walk(test_dir) for f in fs]
        self.assertEqual(len(files), moved)
        self.assertEqual({os.path.getsize(f) for f in files}, {host.page_stride_bytes})

        back = PoolTransfer(
            name=name,
            keys=keys,
            host_indices=self._tokens(range(moved, 2 * moved), "cpu"),
        )
        self.assertEqual(cache.batch_get_v2([back]), {name: [True] * moved})
        self.assertTrue(torch.equal(host.kv_buffer[moved : 2 * moved], written))


if __name__ == "__main__":
    unittest.main()
