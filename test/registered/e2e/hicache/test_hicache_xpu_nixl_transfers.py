"""MHA KV-transfer kernel matrix on Intel XPU with NIXL-POSIX storage attached.

Drives every MHA load/backup kernel through offload and reload, asserts the
reloaded continuation agrees and Tier-3 files were written, then restores the
prefix from Tier-3 alone after flush_cache. layer_first and page_head move
through NIXL in copy mode, page_first zero-copy, so each layout exercises its
own L3 read path.

Kernel selection (see pool_host/mha.py load_to_device_per_layer /
backup_from_device_all_layer):

    io_backend  mem_layout    load kernel                         backup kernel
    ----------  ------------  ----------------------------------  ----------------------------------
    kernel      layer_first   transfer_kv_per_layer               transfer_kv_all_layer
    kernel      page_first    transfer_kv_per_layer_pf_lf         transfer_kv_all_layer_lf_pf
    kernel      page_head     transfer_kv_per_layer_ph_lf         transfer_kv_all_layer_lf_ph
    direct      layer_first   transfer_kv_direct                  transfer_kv_direct
    direct      page_first*   transfer_kv_per_layer_direct_pf_lf  transfer_kv_all_layer_direct_lf_pf

    (*) direct + page_first auto-resolves to page_first_direct in server_args.

The table holds on XPU because MHATokenToKVPoolHost gates can_use_jit on
(_is_cuda or _is_hip) in mha.py, so the jit_transfer_hicache_* branch preceding
each transfer_kv_* call never fires here. It is documentation, not an assertion: the server runs in
another process, so the test cannot observe which symbol dispatched.
"""

import os
import shutil
import tempfile
import unittest

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.hicache_xpu_common import (
    COMPARE_TOKENS,
    DETERMINISTIC_DECODE_ARGS,
    EVICT_DEVICE_POOL_TOKENS,
    EVICT_HICACHE_RATIO,
    XPU_AVAILABLE,
    complete,
    flush_cache,
    launch_server,
    load_back_tokens,
    nixl_posix_config,
    nixl_posix_unavailable_reason,
    prefetched_tokens,
    prime_cache,
    resolve_base_url,
    shared_prefix_len,
    wait_load_back_tokens,
    wait_storage_settled,
)
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
    CustomTestCase,
    terminate_and_kill_process_tree,
)

register_xpu_ci(est_time=700, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)


class _NixlTransferServer(CustomTestCase):
    """One HiCache server over NIXL-POSIX, plus the scenario it runs."""

    model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN
    io_backend = None
    mem_layout = None
    process = None
    tmp_dir = None

    @classmethod
    def setUpClass(cls):
        if cls is _NixlTransferServer:
            raise unittest.SkipTest(
                "abstract base; concrete subclasses set io_backend and mem_layout"
            )
        reason = nixl_posix_unavailable_reason()
        if reason is not None:
            raise unittest.SkipTest(reason)
        cls.base_url = resolve_base_url()
        cls.tmp_dir = tempfile.mkdtemp(
            prefix=f"hc_xpu_nixl_{cls.io_backend}_{cls.mem_layout}_"
        )
        cls.storage_dir = os.path.join(cls.tmp_dir, "storage")
        os.makedirs(cls.storage_dir, exist_ok=True)
        cls.process = launch_server(
            cls.model,
            cls.base_url,
            [
                "--tp",
                1,
                "--enable-hierarchical-cache",
                "--mem-fraction-static",
                0.5,
                "--max-total-tokens",
                EVICT_DEVICE_POOL_TOKENS,
                "--hicache-ratio",
                EVICT_HICACHE_RATIO,
                "--page-size",
                16,
                "--hicache-io-backend",
                cls.io_backend,
                "--hicache-mem-layout",
                cls.mem_layout,
                "--hicache-storage-backend",
                "nixl",
                "--hicache-storage-backend-extra-config",
                nixl_posix_config(),
                # A storage restore must not be served before the L3 fetch lands.
                "--hicache-storage-prefetch-policy",
                "wait_complete",
                "--enable-cache-report",
                "--enable-metrics",
                *DETERMINISTIC_DECODE_ARGS,
            ],
            env_extra={"SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR": cls.storage_dir},
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
        if cls.tmp_dir is not None:
            shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_offload_reload_round_trip(self):
        """Evict a long prefix to host/storage, reload it, restore it from
        storage alone, and compare each greedily against the first answer.

        One method rather than several: the storage-file and cached-token
        assertions are only meaningful after the eviction has run, and unittest
        orders methods alphabetically, not causally.
        """
        # 444-token shared prefix, then 8 x 128 tokens of filler: 1468 tokens
        # against a 1024-token device pool, so the prefix is evicted to
        # host/storage and the reload has to run the load kernel.
        prefix = "The history of computing is a long and fascinating story. " * 40
        prime_cache(
            self.base_url,
            self.model,
            prefix + " In summary,",
            max_tokens=COMPARE_TOKENS,
        )
        out1, out1_cached = complete(
            self.base_url,
            self.model,
            prefix + " In summary,",
            max_tokens=COMPARE_TOKENS,
            want_cached=True,
        )
        for i in range(8):
            complete(
                self.base_url,
                self.model,
                f"Unrelated filler request {i}: " + "lorem ipsum " * 60,
                max_tokens=16,
            )
        loaded_before = load_back_tokens(self.base_url)
        out2, cached = complete(
            self.base_url,
            self.model,
            prefix + " In summary,",
            max_tokens=COMPARE_TOKENS,
            want_cached=True,
        )

        tag = f"[{self.io_backend}/{self.mem_layout}]"
        loaded_after = wait_load_back_tokens(self.base_url, loaded_before)
        self.assertGreater(
            loaded_after,
            loaded_before,
            f"{tag} no tokens loaded back from the host tier -> the reload was "
            f"served without running the load kernel, so the assertions below "
            f"cannot distinguish it from a device-tier hit",
        )
        self.assertGreater(len(out1.strip()), 0, f"{tag} empty output")
        self.assertGreater(
            cached, 0, f"{tag} reload reported 0 cached tokens -> KV was recomputed"
        )
        self.assertEqual(
            cached,
            out1_cached,
            f"{tag} reload reused {cached} tokens vs the baseline's "
            f"{out1_cached} -> the tiers disagree on the prefix boundary",
        )
        spl = shared_prefix_len(out2, out1)
        self.assertEqual(
            out2,
            out1,
            f"{tag} reloaded continuation diverged after {spl} chars "
            f"(first={out1!r} reloaded={out2!r}) -> host/storage round trip "
            f"corrupted the KV",
        )
        self.assertGreater(
            wait_storage_settled(self.storage_dir),
            0,
            f"{tag} no NIXL storage files written -> host<->storage tier idle",
        )

        # Drops the device and host tiers; only NIXL storage still holds the prefix.
        flush_cache(self.base_url)
        prefetched_before = prefetched_tokens(self.base_url)
        out3, restored_cached = complete(
            self.base_url,
            self.model,
            prefix + " In summary,",
            max_tokens=COMPARE_TOKENS,
            want_cached=True,
        )
        self.assertGreater(
            prefetched_tokens(self.base_url),
            prefetched_before,
            f"{tag} no tokens prefetched from storage after the flush -> the "
            f"restore did not come from NIXL",
        )
        self.assertEqual(
            restored_cached,
            out1_cached,
            f"{tag} storage restore reused {restored_cached} tokens vs the "
            f"baseline's {out1_cached} -> the tiers disagree on the prefix boundary",
        )
        spl = shared_prefix_len(out3, out1)
        self.assertEqual(
            out3,
            out1,
            f"{tag} storage restore diverged after {spl} chars "
            f"(first={out1!r} restored={out3!r}) -> KV corrupted on the "
            f"host<->storage path",
        )


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlDirectLayerFirst(_NixlTransferServer):
    """direct/layer_first: transfer_kv_direct both ways."""

    io_backend = "direct"
    mem_layout = "layer_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlDirectPageFirstDirect(_NixlTransferServer):
    """direct/page_first (auto-resolved to page_first_direct)."""

    io_backend = "direct"
    mem_layout = "page_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlKernelLayerFirst(_NixlTransferServer):
    """kernel/layer_first: transfer_kv_per_layer / transfer_kv_all_layer."""

    io_backend = "kernel"
    mem_layout = "layer_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlKernelPageFirst(_NixlTransferServer):
    """kernel/page_first: transfer_kv_per_layer_pf_lf / transfer_kv_all_layer_lf_pf."""

    io_backend = "kernel"
    mem_layout = "page_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlKernelPageHead(_NixlTransferServer):
    """kernel/page_head: transfer_kv_per_layer_ph_lf / transfer_kv_all_layer_lf_ph."""

    io_backend = "kernel"
    mem_layout = "page_head"


if __name__ == "__main__":
    unittest.main(verbosity=2)
