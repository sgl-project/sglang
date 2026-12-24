"""StorageBackendFactory builds the hf3fs backend only for host layouts it can size a page for,
and gives data-parallel replicas separate files unless they share a metadata server."""

import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage import StorageBackendFactory
from sglang.srt.mem_cache.storage.hf3fs.mini_3fs_metadata_server import (
    Hf3fsLocalMetadataClient,
)
from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import HiCacheHF3FS
from sglang.srt.runtime_context import get_parallel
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


class _StatePool:
    """One-page side pool."""

    page_size = 1

    def __init__(self, value):
        self.buffer = torch.full((1, 12), value, dtype=torch.uint8)

    def get_ksize_per_token(self):
        return 12

    def get_dummy_flat_data_page(self):
        return torch.zeros(12, dtype=torch.uint8)

    def get_data_page(self, index, flat=True):
        return self.buffer[index].clone()

    def set_from_flat_data_page(self, index, data_page):
        self.buffer[index].copy_(data_page)


class TestHf3fsDataParallelReplicas(CustomTestCase):
    """Replicas have the same TP rank. With the in-memory metadata map each one also
    hands out the same page numbers, so in one file a replica read back, as a normal
    hit, the page that another replica had stored for a different prompt."""

    def _replica(self, dp_rank, *, prefix, metadata_server=None):
        config = {
            "file_path_prefix": prefix,
            "file_size": 1 << 12,
            "numjobs": 1,
            "entries": 8,
        }
        if metadata_server is not None:
            config["metadata_server_url"] = "http://metadata-server"
        config_path = f"{prefix}.json"
        with open(config_path, "w") as f:
            json.dump(config, f)
        with (
            patch.dict(os.environ, {HiCacheHF3FS.default_env_var: config_path}),
            patch(
                "sglang.srt.mem_cache.storage.hf3fs.mini_3fs_metadata_server."
                "Hf3fsGlobalMetadataClient",
                return_value=metadata_server,
            ),
        ):
            backend = self._create(dp_rank, _host_pool("page_first"))
        self.addCleanup(backend.close)
        return backend

    def _create(self, dp_rank, host_pool):
        # As the controller builds it for a --dp-size replica: dp_rank stays 0.
        storage_config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="model",
            extra_config={"use_mock_hf3fs_client": True},
        )
        with get_parallel().override(dp_rank=dp_rank):
            return StorageBackendFactory.create_backend(
                "hf3fs", storage_config, host_pool
            )

    def test_replica_reads_back_its_own_pages(self):
        """Only replicas with a private map are kept apart: with a metadata server
        they still share pages, and replica 0 keeps the file name it always had."""
        tmp_dir = tempfile.mkdtemp(prefix="hf3fs_dp_unit_")
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        for name, server in (("local", None), ("server", Hf3fsLocalMetadataClient())):
            with self.subTest(metadata=name):
                prefix = os.path.join(tmp_dir, name)
                replicas = [
                    self._replica(r, prefix=prefix, metadata_server=server)
                    for r in range(2)
                ]
                self.assertEqual(replicas[0].file_path, f"{prefix}.0.bin")
                pools = [_StatePool(20 + r) for r in range(2)]
                transfers = [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        keys=[f"prompt-{r}"],
                        host_indices=torch.tensor([0]),
                    )
                    for r in range(2)
                ]
                for r, replica in enumerate(replicas):
                    key = f"prompt-{r}"
                    page = torch.full((12,), 10 + r, dtype=torch.uint8)
                    self.assertEqual(replica._batch_set([key], [page]), [True])
                    replica.register_mem_host_pool_v2(pools[r], PoolName.MAMBA)
                    replica.batch_set_v2([transfers[r]])
                for r, replica in enumerate(replicas):
                    key = f"prompt-{r}"
                    out = torch.zeros(12, dtype=torch.uint8)
                    self.assertEqual(replica._batch_get([key], [out]), [True])
                    self.assertEqual(out.unique().tolist(), [10 + r])
                    pools[r].buffer.zero_()
                    hit = replica.batch_get_v2([transfers[r]])
                    self.assertEqual(hit[PoolName.MAMBA], [True])
                    self.assertEqual(pools[r].buffer.unique().tolist(), [20 + r])
                self.assertEqual(replicas[1].exists("prompt-0"), server is not None)

    def test_replicas_without_config_file_open_separate_files(self):
        host_pool = _host_pool("page_first")
        host_pool.get_ksize_per_token = lambda: 1 << 28
        paths = []
        with (
            patch.dict(os.environ),
            patch(
                "sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs.create_hf3fs_client",
                return_value=MagicMock(),
            ),
        ):
            os.environ.pop(HiCacheHF3FS.default_env_var, None)
            for dp_rank in (None, 0, 1):
                backend = self._create(dp_rank, host_pool)
                self.addCleanup(backend.close)
                paths.append(backend.file_path)
        self.assertEqual(paths[:2], ["/data/hicache.0.bin"] * 2)
        self.assertNotIn(paths[2], paths[:2])


if __name__ == "__main__":
    unittest.main()
