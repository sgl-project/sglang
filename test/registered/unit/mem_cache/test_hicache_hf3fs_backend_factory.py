"""HF3FS factory tests for host layouts, rank ownership and KV replication."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig, PoolName
from sglang.srt.mem_cache.storage import StorageBackendFactory
from sglang.srt.mem_cache.storage.hf3fs import mini_3fs_metadata_server
from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import HiCacheHF3FS
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _host_pool(layout):
    return SimpleNamespace(
        layout=layout,
        page_size=4,
        dtype=torch.bfloat16,
        get_ksize_per_token=lambda: 3,
        get_size_per_token=lambda: 6,
    )


class TestHf3fsBackendLayouts(CustomTestCase):
    def test_unsupported_host_layout_raises_a_value_error(self):
        """A host layout hf3fs cannot size a page for must fail with an error that
        names the supported layouts, not an UnboundLocalError."""
        with patch.object(
            HiCacheHF3FS, "from_env_config", return_value=MagicMock()
        ) as from_env_config:
            for layout in ("page_first", "page_first_direct", "layer_first"):
                with self.subTest(layout=layout):
                    StorageBackendFactory.create_backend(
                        "hf3fs", None, _host_pool(layout)
                    )
            self.assertEqual(from_env_config.call_count, 3)

            for layout in ("page_first_kv_split", "page_head", "page_unified"):
                with (
                    self.subTest(layout=layout),
                    self.assertRaisesRegex(ValueError, "supported layouts"),
                ):
                    StorageBackendFactory.create_backend(
                        "hf3fs", None, _host_pool(layout)
                    )
            self.assertEqual(from_env_config.call_count, 3)


class TestHf3fsRankReplication(CustomTestCase):
    def setUp(self):
        super().setUp()
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(tmp) / "hf3fs.json"
        self.config = {
            "file_path_prefix": str(Path(tmp) / "cache"),
            "file_size": 4096,
            "numjobs": 1,
            "entries": 2,
            "metadata_server_url": "http://unused",
        }
        self.enterContext(
            patch.dict(os.environ, {HiCacheHF3FS.default_env_var: str(self.path)})
        )
        self.enterContext(patch("signal.signal"))
        # Both TP ranks see the same rank-indexed metadata, as on a real server.
        self.enterContext(
            patch.object(
                mini_3fs_metadata_server,
                "Hf3fsGlobalMetadataClient",
                return_value=mini_3fs_metadata_server.Hf3fsLocalMetadataClient(),
            )
        )

    def _make_storage(self, rank, *, mla=True, replicated=None, writer=None):
        self.path.write_text(json.dumps(self.config))
        cfg = HiCacheStorageConfig(
            tp_rank=rank,
            tp_size=2,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=mla,
            rank_replicated=replicated,
            storage_writer_override=writer,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="test",
            extra_config={"use_mock_hf3fs_client": True},
        )
        pool = _host_pool("page_first")
        storage = StorageBackendFactory.create_backend("hf3fs", cfg, pool)
        self.addCleanup(storage.close)
        storage.register_mem_pool_host(pool)
        return storage

    def test_mla_with_fused_mha_draft_keeps_rank_local_pages(self):
        stores = [self._make_storage(rank, replicated=False) for rank in range(2)]
        indices = torch.arange(4)
        for rank, store in enumerate(stores):
            store.mem_pool_host.get_data_page = MagicMock(
                return_value=torch.full((6,), rank + 1, dtype=torch.bfloat16)
            )
            self.assertEqual(store.batch_exists(["key"]), 0)
            self.assertEqual(store.batch_set_v1(["key"], indices), [True])

        for rank, store in enumerate(stores):
            page = store.mem_pool_host.get_data_page.return_value
            page.zero_()
            self.assertEqual(store.batch_get_v1(["key"], indices), [True])
            self.assertTrue(torch.all(page == rank + 1))

    def test_replicated_mla_shares_kv_but_not_mamba_keys(self):
        writer, reader = (self._make_storage(rank) for rank in range(2))
        self.assertEqual(writer.file_path, reader.file_path)
        self.assertNotEqual(
            writer._pool_component_key("key", PoolName.MAMBA),
            reader._pool_component_key("key", PoolName.MAMBA),
        )
        page = torch.ones(6, dtype=torch.bfloat16)
        self.assertTrue(reader.skip_backup)
        reader._batch_set(["key"], [page])
        self.assertFalse(writer.exists("key"))
        self.assertEqual(writer._batch_set(["key"], [page]), [True])
        self.assertTrue(reader.exists("key"))

    def test_mha_keeps_separate_ranks_and_split_keys(self):
        store = self._make_storage(1, mla=False)
        self.assertEqual(store.rank, 1)
        self.assertFalse(store.skip_backup)
        self.assertTrue(store.mha_zero_copy)

    def test_mla_requires_global_metadata_even_for_rank_local_pages(self):
        del self.config["metadata_server_url"]
        for replicated in (True, False):
            with self.subTest(replicated=replicated):
                with self.assertRaisesRegex(ValueError, "global metadata server"):
                    self._make_storage(1, replicated=replicated)
                with patch.dict(os.environ, {HiCacheHF3FS.default_env_var: ""}):
                    with self.assertRaisesRegex(ValueError, "global metadata server"):
                        self._make_storage(1, replicated=replicated)

    def test_writer_override_is_independent_of_storage_rank(self):
        store = self._make_storage(1, replicated=False, writer=False)
        self.assertEqual(store.rank, 1)
        self.assertTrue(store.skip_backup)


if __name__ == "__main__":
    unittest.main()
