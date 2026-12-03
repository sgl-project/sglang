"""
HiCache storage tests for the Mooncake backend.
Usage:
    python3 -m pytest test/registered/hicache/test_hicache_storage_mooncake_backend.py -v
"""

import os
import subprocess
import time
import unittest
import uuid
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import requests
import torch
from test_hicache_storage_file_backend import HiCacheStorageBaseMixin

from sglang.srt.managers.cache_controller import (
    HiCacheController,
    storage_model_name,
)
from sglang.srt.mem_cache.hicache_key_scheme import normalize_dtype, plan_unified_kv
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.page_interleave import (
    PageInterleavePlacement,
    PageShardSpec,
)
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.page_interleave import (
    PageInterleaveHostPool,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mooncake_utils import MooncakeTestServices
from sglang.test.test_utils import (
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    CustomTestCase,
    find_available_port,
    get_gpu_count,
)

register_cuda_ci(est_time=430, stage="extra-a", runner_config="2-gpu-large")


class HiCacheStorageMooncakeBackendBaseMixin(HiCacheStorageBaseMixin):
    """Base mixin class with common setup and utilities"""

    # Default port ranges for Mooncake services - can be overridden in subclasses
    mooncake_master_port_base = 50051
    mooncake_metadata_port_base = 8080

    @classmethod
    def setUpClass(cls):
        """Set up test environment and launch Mooncake services before server setup"""
        # Find available ports for Mooncake services to avoid conflicts
        cls.mooncake_master_port = find_available_port(
            HiCacheStorageMooncakeBackendBaseMixin.mooncake_master_port_base
        )
        cls.mooncake_metadata_port = find_available_port(
            HiCacheStorageMooncakeBackendBaseMixin.mooncake_metadata_port_base
        )

        # Start Mooncake services first
        cls._start_mooncake_services()

        # Call parent setup
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        """Clean up Mooncake services after server teardown"""
        # Call parent teardown first
        super().tearDownClass()

        # Stop Mooncake services
        cls._stop_mooncake_services()

    @classmethod
    def _start_mooncake_services(cls):
        """Start Mooncake metadata and master services with configurable ports and readiness detection"""
        print("Starting Mooncake services...")
        print(
            f"Using master port: {cls.mooncake_master_port}, metadata port: {cls.mooncake_metadata_port}"
        )

        # Start metadata service with configurable port
        try:
            # Start metadata server with port configuration
            cls.metadata_service_process = subprocess.Popen(
                [
                    "python3",
                    "-m",
                    "mooncake.http_metadata_server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(cls.mooncake_metadata_port),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,  # Create new process group
            )
            print(
                f"Mooncake metadata service started on port {cls.mooncake_metadata_port}"
            )
        except (FileNotFoundError, subprocess.SubprocessError) as e:
            print(f"Warning: Could not start Mooncake metadata service: {e}")
            cls.metadata_service_process = None

        # Start master service with configurable port
        try:
            # Start master server with port configuration
            cls.master_service_process = subprocess.Popen(
                ["mooncake_master", "--port", str(cls.mooncake_master_port)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,  # Create new process group
            )
            print(f"Mooncake master service started on port {cls.mooncake_master_port}")
        except (FileNotFoundError, subprocess.SubprocessError) as e:
            print(f"Warning: Could not start Mooncake master service: {e}")
            cls.master_service_process = None

        # Wait for services to be ready instead of fixed sleep
        cls._wait_for_mooncake_services_ready()

    @classmethod
    def _wait_for_mooncake_services_ready(cls, timeout: int = 30) -> bool:
        """Wait for Mooncake services to be ready by checking their endpoints"""
        print("Waiting for Mooncake services to be ready...")

        start_time = time.time()
        services_ready = False

        while time.time() - start_time < timeout:
            try:
                # Check metadata service
                metadata_ready = False
                if (
                    cls.metadata_service_process
                    and cls.metadata_service_process.poll() is None
                ):
                    try:
                        # Try to connect to the metadata service
                        metadata_url = (
                            f"http://127.0.0.1:{cls.mooncake_metadata_port}/metadata"
                        )
                        response = requests.get(metadata_url, timeout=2)
                        if response.status_code == 200:
                            metadata_ready = True
                            print("Mooncake metadata service is ready")
                    except (requests.RequestException, ConnectionError):
                        # Service might not be fully started yet
                        pass

                # Check master service (if it has a health endpoint)
                master_ready = False
                if (
                    cls.master_service_process
                    and cls.master_service_process.poll() is None
                ):
                    # For now, we'll assume master service is ready if process is running
                    # and it's been a few seconds since startup
                    if (
                        time.time() - start_time > 5
                    ):  # Give master service time to initialize
                        master_ready = True
                        print("Mooncake master service is ready")

                # Both services should be ready
                if metadata_ready and master_ready:
                    services_ready = True
                    print("All Mooncake services are ready")
                    break

            except Exception as e:
                print(f"Error checking service readiness: {e}")

            time.sleep(2)

        if not services_ready:
            print(
                "Warning: Mooncake services may not be fully ready, continuing anyway..."
            )

        return services_ready

    @classmethod
    def _stop_mooncake_services(cls):
        """Stop Mooncake services"""
        print("Stopping Mooncake services...")

        # Stop metadata service
        if hasattr(cls, "metadata_service_process") and cls.metadata_service_process:
            try:
                os.killpg(os.getpgid(cls.metadata_service_process.pid), 9)
                cls.metadata_service_process.wait(timeout=5)
                print("Mooncake metadata service stopped")
            except (ProcessLookupError, subprocess.TimeoutExpired, OSError) as e:
                print(f"Warning: Could not stop Mooncake metadata service: {e}")

        # Stop master service
        if hasattr(cls, "master_service_process") and cls.master_service_process:
            try:
                os.killpg(os.getpgid(cls.master_service_process.pid), 9)
                cls.master_service_process.wait(timeout=5)
                print("Mooncake master service stopped")
            except (ProcessLookupError, subprocess.TimeoutExpired, OSError) as e:
                print(f"Warning: Could not stop Mooncake master service: {e}")

    @classmethod
    def _get_additional_server_args_and_env(cls):
        """Get additional server arguments specific to configuration - override in subclasses"""

        server_args = {
            "--tp-size": 2,
            "--hicache-ratio": 2,
            "--hicache-storage-backend": "mooncake",
        }

        # Set the environment variables for Mooncake using dynamic ports
        env_vars = {
            "MOONCAKE_MASTER": f"127.0.0.1:{cls.mooncake_master_port}",
            "MOONCAKE_PROTOCOL": "tcp",
            "MC_MS_AUTO_DISC": "0",
            "MOONCAKE_DEVICE": "",
            "MOONCAKE_TE_META_DATA_SERVER": f"http://127.0.0.1:{cls.mooncake_metadata_port}/metadata",
            "MOONCAKE_GLOBAL_SEGMENT_SIZE": "4294967296",  # 4 GiB
        }

        return server_args, env_vars


class TestMooncakeBackendMLAModel(
    HiCacheStorageMooncakeBackendBaseMixin, CustomTestCase
):
    """MLA Model tests for HiCache-Mooncake backend"""

    @classmethod
    def _get_model_name(cls):
        """Use MLA model for testing"""
        return DEFAULT_MLA_MODEL_NAME_FOR_TEST

    @classmethod
    def _get_additional_server_args_and_env(cls):
        """Get additional server arguments specific to configuration - override in subclasses"""
        server_args, env_vars = super()._get_additional_server_args_and_env()
        server_args["--hicache-mem-layout"] = "page_first"
        server_args["--tp-size"] = 2
        return server_args, env_vars


@unittest.skipUnless(get_gpu_count() >= 2, "Requires at least 2 CUDA GPUs for TP2+CP2")
class TestMooncakeBackendQwen330BCP2(
    HiCacheStorageMooncakeBackendBaseMixin, CustomTestCase
):
    """Qwen3-30B with Mooncake HiCache storage, CP2, and TP2."""

    @classmethod
    def _get_model_name(cls):
        return "Qwen/Qwen3-30B-A3B-FP8"

    @classmethod
    def _get_additional_server_args_and_env(cls):
        server_args, env_vars = super()._get_additional_server_args_and_env()
        server_args.update(
            {
                "--tp-size": 2,
                "--moe-dp-size": 2,
                "--attn-cp-size": 2,
                "--enable-prefill-cp": True,
                "--cp-strategy": "zigzag",
                "--trust-remote-code": True,
                "--cuda-graph-max-bs-decode": 32,
                "--max-running-requests": 32,
                "--max-total-tokens": 8192,
                "--model-loader-extra-config": (
                    '{"enable_multithread_load": true, "num_threads": 64}'
                ),
                "--hicache-mem-layout": "page_first_direct",
                "--hicache-io-backend": "direct",
            }
        )
        return server_args, env_vars


class TestMooncakeBackendAccuracy(
    HiCacheStorageMooncakeBackendBaseMixin, CustomTestCase
):
    """Accuracy tests for HiCache-Mooncake backend"""

    @classmethod
    def _get_additional_server_args_and_env(cls):
        """Get additional server arguments specific to configuration - override in subclasses"""
        server_args, env_vars = super()._get_additional_server_args_and_env()
        server_args["--hicache-ratio"] = 1.5
        server_args["--tp-size"] = 2
        server_args["--hicache-mem-layout"] = "page_first_direct"
        server_args["--hicache-io-backend"] = "direct"
        return server_args, env_vars

    def test_eval_accuracy(self):
        """Test eval accuracy with cache persistence across cache flushes"""
        from test_hicache_storage_file_backend import run_eval_accuracy_test

        run_eval_accuracy_test(self)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA host-memory support")
class TestKVShardMooncakeIO(CustomTestCase):
    """Round-trip owned pages over Mooncake with two logical ranks on one GPU."""

    shard_count = 2
    page_size = 16
    pages_per_rank = 16
    layers = 3

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        services = MooncakeTestServices(
            protocol="tcp", store_segment_size=128 * 1024**2
        )
        cls.addClassCleanup(services.stop)
        services.start()
        cls.enterClassContext(patch.dict(os.environ, services.server_env()))

    def _host_pool(self, rank, is_mla):
        common = dict(
            size=self.pages_per_rank * self.page_size,
            page_size=self.page_size,
            dtype=torch.bfloat16,
            layer_num=self.layers,
            device="cuda",
            enable_memory_saver=False,
        )
        if is_mla:
            device_pool = MLATokenToKVPool(
                **common, kv_lora_rank=128, qk_rope_head_dim=64
            )
            host_cls = MLATokenToKVPoolHost
            host_kwargs = {"target_layer_num": self.layers}
        else:
            device_pool = MHATokenToKVPool(
                **common, head_num=2, head_dim=64, kv_cache_layout="nhd"
            )
            host_cls = MHATokenToKVPoolHost
            host_kwargs = {"head_group_num": device_pool.head_num}
        placement = PageInterleavePlacement(
            PageShardSpec(
                shard_rank=rank,
                shard_size=self.shard_count,
                page_size=self.page_size,
                max_prefix_tokens=self.shard_count * self.page_size,
                chunk_tokens=self.page_size,
            )
        )
        native = host_cls(
            device_pool.get_device_pool_infos()[0].buffer_info,
            2.0,
            0,
            self.page_size,
            "page_unified",
            pin_memory=True,
            device="cpu",
            device_capacity_tokens=device_pool.size,
            start_layer=device_pool.start_layer,
            end_layer=device_pool.end_layer,
            **host_kwargs,
        )
        host = PageInterleaveHostPool(native, placement)
        # Keep the captured device tensors alive until their host mirror dies.
        self.addCleanup(lambda: device_pool)
        self.addCleanup(host.destroy)
        return host

    def _store(self, host, rank, is_mla, namespace):
        # GQA tests one head shard replicated across CP. MLA tests distinct
        # page owners across plain TP.
        attn_tp_rank = rank if is_mla else 1
        attn_tp_size = self.shard_count if is_mla else 2
        cp_rank = 0 if is_mla else rank
        cp_size = 1 if is_mla else self.shard_count
        model_name = storage_model_name("kv-shard-io", host, host.dtype)
        plan = plan_unified_kv(
            model_id=model_name,
            dtype=normalize_dtype(host.dtype),
            page_size=host.page_size,
            rank_replicated=is_mla,
            local_kv_heads=0 if is_mla else host.head_num,
            attn_tp_rank=attn_tp_rank,
            attn_tp_size=attn_tp_size,
            attn_cp_size=cp_size,
            start_layer=host.start_layer,
            end_layer=host.end_layer,
            is_final_stage=True,
            head_group=1,
            layer_partition=1,
        )
        config = HiCacheStorageConfig(
            tp_rank=cp_rank * attn_tp_size + attn_tp_rank,
            tp_size=cp_size * attn_tp_size,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=cp_rank,
            attn_cp_size=cp_size,
            is_mla_model=is_mla,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=model_name,
            unified_suffixes=plan.suffixes,
            unified_chunk_spans=plan.chunk_spans(host.page_unified_layout),
            kv_sharded_store=True,
            storage_writer_override=True,
            extra_config={
                "master_server_address": os.environ["MOONCAKE_MASTER"],
                "metadata_server": os.environ["MOONCAKE_TE_META_DATA_SERVER"],
                "local_hostname": os.environ["MOONCAKE_LOCAL_HOSTNAME"],
                "protocol": "tcp",
                "device_name": os.environ["MOONCAKE_DEVICE"],
                "global_segment_size": 0,
                "check_server": False,
                "extra_backend_tag": namespace,
            },
        )
        self.assertTrue(config.is_storage_writer)
        backend = MooncakeStore(config, host)
        # The underlying client's close releases registrations before host.destroy.
        self.addCleanup(backend.store.close)
        backend.register_mem_pool_host(host)
        controller = object.__new__(HiCacheController)
        controller.storage_backend = backend
        controller.storage_host_pool = host
        return (
            backend,
            partial(controller._kv_sharded_page_get, zero_copy=True),
            partial(controller._kv_sharded_page_set, zero_copy=True),
        )

    def _round_trip(self, is_mla):
        hosts = [self._host_pool(rank, is_mla) for rank in range(self.shard_count)]
        namespace = f"kv-shard-io-{uuid.uuid4().hex}"
        stores = [
            self._store(host, rank, is_mla, namespace)
            for rank, host in enumerate(hosts)
        ]
        page_count = 7
        keys = [f"page-{page}" for page in range(page_count)]
        source = hosts[0].alloc(page_count * self.page_size, start_owner=0)
        for host in hosts[1:]:
            self.assertTrue(
                torch.equal(
                    host.alloc(page_count * self.page_size, start_owner=0), source
                )
            )
        expected = []
        for page in range(page_count):
            logical = source[page * self.page_size]
            owner = int(logical) // self.page_size % self.shard_count
            host = hosts[owner]
            local = int(host.placement.local_index(logical))
            shape = host.get_data_page(local).shape
            data = (
                (torch.arange(shape.numel(), dtype=torch.int32) + 17 * page) % 239
            ).to(host.dtype)
            host.set_from_flat_data_page(local, data)
            expected.append(data)
        for _, _, put in stores:
            self.assertTrue(put(keys, source))
        for backend, _, _ in stores:
            self.assertEqual(backend.batch_exists(keys), page_count)

        # Reuse the same storage objects under the opposite owner rotation.
        for host in hosts:
            host.free(source)
            host.kv_buffer.zero_()
        destination = hosts[0].alloc(page_count * self.page_size, start_owner=1)
        for host in hosts[1:]:
            self.assertTrue(
                torch.equal(
                    host.alloc(page_count * self.page_size, start_owner=1), destination
                )
            )
        placement = hosts[0].placement
        self.assertTrue(
            torch.all(placement.owner_of(source) != placement.owner_of(destination))
        )
        operation = SimpleNamespace(request_id="shifted-owner")
        prefixes = [get(operation, keys, destination) for _, get, _ in stores]
        self.assertEqual(min(prefixes), page_count)
        self._assert_pages(hosts, destination, expected)

        # A real missing storage object on one owner must clamp the group's
        # prefix in logical-page units, while peers report a longer prefix.
        hole = 3
        partial_keys = list(keys)
        partial_keys[hole] = "missing-" + uuid.uuid4().hex
        for host in hosts:
            host.kv_buffer.zero_()
        prefixes = [get(operation, partial_keys, destination) for _, get, _ in stores]
        self.assertEqual(min(prefixes), hole)
        self.assertIn(page_count, prefixes)
        self._assert_pages(hosts, destination, expected[:hole])

        # One rank owns no page in this smaller logical batch.
        prefixes = [
            get(operation, keys[:1], destination[: self.page_size])
            for _, get, _ in stores
        ]
        self.assertEqual(prefixes, [1] * self.shard_count)

    def _assert_pages(self, hosts, indices, expected):
        for page, data in enumerate(expected):
            logical = indices[page * self.page_size]
            owner = int(logical) // self.page_size % self.shard_count
            host = hosts[owner]
            local = int(host.placement.local_index(logical))
            torch.testing.assert_close(host.get_data_page(local), data, rtol=0, atol=0)

    def test_gqa_cp_shifted_owner_and_partial_hit(self):
        self._round_trip(is_mla=False)

    def test_mla_tp_shifted_owner_and_partial_hit(self):
        self._round_trip(is_mla=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
