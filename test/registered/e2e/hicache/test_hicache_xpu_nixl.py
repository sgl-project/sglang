"""Nightly HiCache with NIXL-POSIX storage (L3) on Intel XPU.

A host (L2) reload after the device pool overflows, four unrelated prefixes
round-tripped together, and the offload/reload/L3-restore round trip on every
io-backend/layout not in test_hicache_xpu_storage_nixl.py, which runs per PR and
reuses the server and scenario mixins defined here. Each restored continuation must match the
golden greedy one over COMPARE_TOKENS, with load_back_tokens_total or
prefetched_tokens_total rising so the pass cannot come from a higher tier.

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
each transfer_kv_* call never fires here. It is documentation, not an assertion:
the server runs in another process, so the test cannot observe which symbol
dispatched.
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
    FreshPromptPerAttempt,
    complete,
    count_storage_files,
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

register_xpu_ci(est_time=600, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)


class NixlServerMixin(FreshPromptPerAttempt):
    """One HiCache server over NIXL-POSIX per test class.

    Every scenario starts from flush_cache, so scenarios sharing a class's server
    are order-independent. flush_cache leaves storage intact, so each scenario
    needs prompts no other scenario uses.
    """

    model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN
    io_backend = None
    mem_layout = None
    process = None
    tmp_dir = None

    @classmethod
    def setUpClass(cls):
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


class NixlStorageRestoreMixin:
    def test_storage_restore_agrees(self):
        """A prefix held only in NIXL storage is fetched back intact."""
        # Picked for its top-1 margin: the golden never comes within 0.25
        # logprob of a tie over COMPARE_TOKENS, so page-order rounding cannot
        # flip it. A near-tie prompt diverges at token 11 on a bit-exact restore.
        prompt = (
            self.attempt_prefix()
            + (
                "The lighthouse keeper climbed the spiral stairs each evening to "
                "trim the wick and polish the great lens. "
            )
            * 25
            + " The keeper's most important duty was"
        )

        flush_cache(self.base_url)
        files_before = count_storage_files(self.storage_dir)
        prime_cache(self.base_url, self.model, prompt)
        golden, golden_cached = complete(
            self.base_url,
            self.model,
            prompt,
            max_tokens=COMPARE_TOKENS,
            want_cached=True,
        )
        self.assertGreater(len(golden.strip()), 0, "golden output empty")
        self.assertGreater(
            golden_cached,
            0,
            "golden reported 0 cached tokens -> device tier did not retain the "
            "primed prefix, so it is not a tier-1 baseline",
        )
        self.assertGreater(
            wait_storage_settled(self.storage_dir, files_before),
            files_before,
            "prefix was never backed up to NIXL storage, so a flush would lose it",
        )

        # Drops the device and host tiers; only NIXL storage still holds the prefix.
        flush_cache(self.base_url)
        prefetched_before = prefetched_tokens(self.base_url)
        restored, restored_cached = complete(
            self.base_url,
            self.model,
            prompt,
            max_tokens=COMPARE_TOKENS,
            want_cached=True,
        )
        self.assertEqual(
            restored_cached,
            golden_cached,
            f"storage restore reused {restored_cached} tokens vs the golden's "
            f"{golden_cached} -> the tiers disagree on the prefix boundary",
        )
        self.assertGreater(
            prefetched_tokens(self.base_url),
            prefetched_before,
            "no tokens prefetched from storage after the flush -> the restore "
            "did not come from NIXL",
        )
        spl = shared_prefix_len(restored, golden)
        self.assertEqual(
            restored,
            golden,
            f"storage restore diverged after {spl} chars "
            f"(golden={golden!r} restored={restored!r}) -> KV corrupted on the "
            f"host<->storage path",
        )


class NixlRoundTripMixin:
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
        prefix = (
            self.attempt_prefix()
            + "The history of computing is a long and fascinating story. " * 40
        )
        flush_cache(self.base_url)
        files_before = count_storage_files(self.storage_dir)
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
            wait_storage_settled(self.storage_dir, files_before),
            files_before,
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


class NixlHostReloadMixin:
    def test_evict_restore_agrees(self):
        """One long prefix evicted to host/storage then restored."""
        prefix = (
            self.attempt_prefix()
            + (
                "In a distant galaxy, a lone cartographer charted forgotten star "
                "systems and recorded their histories. "
            )
            * 30
        )
        prompt = prefix + " The most important discovery was"

        flush_cache(self.base_url)
        files_before = count_storage_files(self.storage_dir)
        prime_cache(self.base_url, self.model, prompt)
        golden, golden_cached = complete(
            self.base_url,
            self.model,
            prompt,
            max_tokens=COMPARE_TOKENS,
            want_cached=True,
        )
        self.assertGreater(len(golden.strip()), 0, "golden output empty")
        self.assertGreater(
            golden_cached,
            0,
            "golden reported 0 cached tokens -> device tier did not retain the "
            "primed prefix, so it is not a tier-1 baseline",
        )

        # 12 x 421 tokens of filler against a 1024-token device pool
        # pushes the 576-token golden out of the device pool into host + storage.
        for i in range(12):
            filler = (
                f"Unrelated chronicle number {i}: the archivist catalogued "
                f"maps and ledgers across the ages. "
            ) * 20
            complete(self.base_url, self.model, filler, max_tokens=8)

        loaded_before = load_back_tokens(self.base_url)
        restored, restored_cached = complete(
            self.base_url,
            self.model,
            prompt,
            max_tokens=COMPARE_TOKENS,
            want_cached=True,
        )

        loaded_after = wait_load_back_tokens(self.base_url, loaded_before)
        self.assertGreater(
            loaded_after,
            loaded_before,
            "no tokens loaded back from the host tier -> the restore was served "
            "without running the load kernel, so the comparison below cannot "
            "distinguish it from a device-tier hit",
        )
        self.assertGreater(
            restored_cached,
            0,
            "restore reported 0 cached tokens -> KV was recomputed, not restored",
        )
        self.assertEqual(
            restored_cached,
            golden_cached,
            f"restore reused {restored_cached} tokens vs the golden's "
            f"{golden_cached} -> the tiers disagree on the prefix boundary, so "
            f"the comparison below would not be like for like",
        )
        spl = shared_prefix_len(restored, golden)
        self.assertEqual(
            restored,
            golden,
            f"restored continuation diverged after {spl} chars "
            f"(golden={golden!r} restored={restored!r}) -> XPU<->host KV "
            f"transfer corrupted the cache",
        )
        # Backups land on the cache controller's thread after the requests return.
        self.assertGreater(
            wait_storage_settled(self.storage_dir, files_before),
            files_before,
            "no NIXL storage files written -> host<->storage tier idle",
        )

    def test_multi_prompt_restore(self):
        """Four unrelated prefixes round-tripped, guarding against aliasing."""
        bodies = [
            "The marine biologist documented bioluminescent plankton drifting "
            "through the midnight zone of the trench. ",
            "The locomotive engineer inspected the mountain railway's brakes "
            "before the long descent through the alpine tunnels. ",
            "The pastry chef folded laminated dough for the morning croissants "
            "while the ovens warmed the empty kitchen. ",
            "The radio astronomer aligned the dish toward the pulsar and "
            "logged the timing of each sweeping pulse. ",
        ]
        tails = [
            " The decisive observation was",
            " The critical adjustment turned out to be",
            " The essential technique was",
            " The surprising measurement showed",
        ]
        prompts = [(bodies[k] * 30) + tails[k] for k in range(len(bodies))]

        flush_cache(self.base_url)
        goldens = []
        for k, p in enumerate(prompts):
            prime_cache(self.base_url, self.model, p)
            g, cached = complete(
                self.base_url,
                self.model,
                p,
                max_tokens=COMPARE_TOKENS,
                want_cached=True,
            )
            self.assertGreater(len(g.strip()), 0)
            self.assertGreater(
                cached,
                0,
                f"golden {k} reported 0 cached tokens -> device tier did not "
                f"retain the primed prefix",
            )
            goldens.append((g, cached))

        for i in range(12):
            complete(
                self.base_url, self.model, (f"Filler passage {i}. " * 40), max_tokens=8
            )

        loaded_before = load_back_tokens(self.base_url)
        any_cached = 0
        for p, (g, g_cached) in zip(prompts, goldens):
            r, c = complete(
                self.base_url,
                self.model,
                p,
                max_tokens=COMPARE_TOKENS,
                want_cached=True,
            )
            any_cached = max(any_cached, c)
            spl = shared_prefix_len(r, g)
            self.assertEqual(
                c,
                g_cached,
                f"restore reused {c} tokens vs the golden's {g_cached} -> the "
                f"tiers disagree on the prefix boundary",
            )
            self.assertEqual(
                r,
                g,
                f"multi-prompt restore diverged after {spl} chars "
                f"(golden={g!r} restored={r!r}) -> KV aliasing/corruption",
            )
        self.assertGreater(
            any_cached,
            0,
            "no prompt hit the cache on restore; evict/restore not exercised",
        )
        loaded_after = wait_load_back_tokens(self.base_url, loaded_before)
        self.assertGreater(
            loaded_after,
            loaded_before,
            "no tokens loaded back from the host tier across four restores -> "
            "every prompt was still resident on the device",
        )


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlDirectPageFirst(
    NixlHostReloadMixin, NixlRoundTripMixin, NixlServerMixin, CustomTestCase
):
    """direct/page_first (auto-resolved to page_first_direct): host reload,
    multi-prompt restore and round trip; its L3 restore runs per PR."""

    io_backend = "direct"
    mem_layout = "page_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlKernelPageFirst(
    NixlHostReloadMixin,
    NixlStorageRestoreMixin,
    NixlRoundTripMixin,
    NixlServerMixin,
    CustomTestCase,
):
    """kernel/page_first: transfer_kv_per_layer_pf_lf / transfer_kv_all_layer_lf_pf."""

    io_backend = "kernel"
    mem_layout = "page_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlDirectLayerFirst(NixlRoundTripMixin, NixlServerMixin, CustomTestCase):
    """direct/layer_first: transfer_kv_direct both ways."""

    io_backend = "direct"
    mem_layout = "layer_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlKernelPageHead(NixlRoundTripMixin, NixlServerMixin, CustomTestCase):
    """kernel/page_head: transfer_kv_per_layer_ph_lf / transfer_kv_all_layer_lf_ph."""

    io_backend = "kernel"
    mem_layout = "page_head"


if __name__ == "__main__":
    unittest.main(verbosity=2)
