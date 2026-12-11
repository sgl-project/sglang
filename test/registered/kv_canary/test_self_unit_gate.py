from __future__ import annotations

import unittest
from types import SimpleNamespace

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.srt.kv_canary.gate import (
    CanaryGateConfig,
    refuse_unsupported_at_install,
    refuse_unsupported_at_serving,
)
from sglang.srt.kv_canary.storage.api import CanaryCarriage
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
    NVFP4KVCacheMethod,
    UnquantizedKVCacheMethod,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _mha_pool(layout: str = "nhd") -> MHATokenToKVPool:
    pool = MHATokenToKVPool.__new__(MHATokenToKVPool)
    pool.kv_cache_layout = layout
    pool.quant_method = UnquantizedKVCacheMethod()
    pool.k_scale_buffer = pool.native_k_scale_buffer = None
    return pool


def _scaled_mha_pool(*, linear: bool, native: bool) -> MHATokenToKVPool:
    """An MHA pool whose FP4 quantization method keeps per-slot block scales:
    token-linear, or in the native layout some backends read."""
    pool = _mha_pool()
    pool.quant_method = (
        FP4MXBlock16KVCacheMethod()
        if linear
        else NVFP4KVCacheMethod(num_layers=1, device="cpu")
    )
    pool.k_scale_buffer = [object()] if linear else None
    pool.native_k_scale_buffer = [object()] if native else None
    return pool


def _fp4_pool() -> MHATokenToKVPoolFP4:
    pool = MHATokenToKVPoolFP4.__new__(MHATokenToKVPoolFP4)
    pool.kv_cache_layout = "nhd"
    pool.quant_method = UnquantizedKVCacheMethod()
    pool.k_scale_buffer = [object()]
    return pool


def _window_pool(*, full: object, window: object) -> SWAKVPool:
    pool = SWAKVPool.__new__(SWAKVPool)
    pool.full_kv_pool = full
    pool.swa_kv_pool = window
    return pool


def _deepseek_v4_pool(
    *, swa_kv_pool: object = SimpleNamespace(size=128), ring_size=None
) -> DeepSeekV4TokenToKVPool:
    pool = DeepSeekV4TokenToKVPool.__new__(DeepSeekV4TokenToKVPool)
    pool.swa_kv_pool = swa_kv_pool
    pool.swa_req_ring_size = ring_size
    return pool


class TestInstallGate(CustomTestCase):
    def _refusal(self, *, pool: object, **config) -> str:
        with self.assertRaises(ValueError) as ctx:
            refuse_unsupported_at_install(pool=pool, config=CanaryGateConfig(**config))
        return str(ctx.exception)

    def test_supported_configurations_pass(self):
        for pool, config in (
            (_mha_pool(), CanaryGateConfig()),
            (
                _window_pool(full=_mha_pool(), window=_mha_pool()),
                CanaryGateConfig(
                    speculative_algorithm="EAGLE", speculative_eagle_topk=1
                ),
            ),
            (
                _mha_pool(),
                CanaryGateConfig(
                    disaggregation_mode="decode", decode_retraction_backup="cpu_tensor"
                ),
            ),
        ):
            with self.subTest(pool=type(pool).__name__, config=config):
                refuse_unsupported_at_install(pool=pool, config=config)

    def test_each_unsupported_feature_is_refused_by_name(self):
        """Each feature that would give false alarms is named at startup; a
        refusal dropped from the gate turns into silent false violations."""
        cases = (
            (dict(enable_unified_memory=True), "--enable-unified-memory"),
            (dict(enable_hierarchical_cache=True), "--enable-hierarchical-cache"),
            (dict(dcp_size=2), "--dcp-size"),
            (dict(enable_kv_cache_sharding=True), "--enable-kv-cache-sharding"),
            (dict(enable_nvidia_megakernel=True), "--enable-nvidia-megakernel"),
            (dict(speculative_algorithm="DFLASH"), "--speculative-algorithm DFLASH"),
            (dict(speculative_algorithm="NGRAM"), "--speculative-algorithm NGRAM"),
            (
                dict(speculative_algorithm="EAGLE", enable_multi_layer_eagle=True),
                "--enable-multi-layer-eagle",
            ),
            (
                dict(speculative_algorithm="EAGLE", speculative_eagle_topk=4),
                "--speculative-eagle-topk",
            ),
            (
                dict(speculative_algorithm="EAGLE", disaggregation_mode="decode"),
                "speculative decoding with PD disaggregation",
            ),
            (
                dict(disaggregation_mode="prefill", disagg_staging_buffer=True),
                "SGLANG_DISAGG_STAGING_BUFFER",
            ),
            (
                dict(disaggregation_mode="decode", decode_host_receive_threshold=0.5),
                "--disaggregation-decode-host-receive-threshold",
            ),
            (
                dict(
                    disaggregation_mode="decode", decode_retraction_backup="host_pool"
                ),
                "--disaggregation-decode-retraction-backup host_pool",
            ),
        )
        for config, name in cases:
            with self.subTest(name=name):
                self.assertIn(name, self._refusal(pool=_mha_pool(), **config))

    def test_unsupported_pools_are_refused_by_name(self):
        ring = _window_pool(full=_mha_pool(), window=_mha_pool())
        ring.swa_req_ring_size = 128
        cases = (
            (object(), {}, "the object KV pool"),
            (_mha_pool("hnd"), {}, "the hnd KV cache layout"),
            (_mha_pool("vectorized_5d"), {}, "the vectorized_5d KV cache layout"),
            (
                _window_pool(
                    full=MLATokenToKVPool.__new__(MLATokenToKVPool),
                    window=MLATokenToKVPool.__new__(MLATokenToKVPool),
                ),
                {},
                "sliding-window attention over the MLATokenToKVPool pool",
            ),
            (ring, {}, "a per-request sliding-window ring"),
            (
                _deepseek_v4_pool(),
                dict(disaggregation_mode="prefill"),
                "DeepSeek-V4 with PD disaggregation",
            ),
        )
        for pool, config, name in cases:
            with self.subTest(name=name):
                self.assertIn(name, self._refusal(pool=pool, **config))

    def test_an_mla_pool_passes(self):
        refuse_unsupported_at_install(
            pool=MLATokenToKVPool.__new__(MLATokenToKVPool),
            config=CanaryGateConfig(),
        )

    def test_deepseek_v4_without_pd_passes(self):
        refuse_unsupported_at_install(
            pool=_deepseek_v4_pool(), config=CanaryGateConfig()
        )

    def test_deepseek_v4_is_refused_where_its_window_labels_do_not_reach(self):
        """Only DeepSeek-V4's paged window sub-pool is labelled, by identity
        alone: a pool without one, byte hashing, pipeline stages, drafts and
        PD are each refused by name."""
        cases = (
            (_deepseek_v4_pool(swa_kv_pool=None), {}, "without a paged window pool"),
            (_deepseek_v4_pool(ring_size=256), {}, "without a paged window pool"),
            (
                _deepseek_v4_pool(),
                dict(real_kv_hash_mode=RealKvHashMode.PARTIAL),
                "--kv-canary-real-data partial with DeepSeek-V4",
            ),
            (
                _deepseek_v4_pool(),
                dict(real_kv_hash_mode=RealKvHashMode.ALL),
                "--kv-canary-real-data all with DeepSeek-V4",
            ),
            (_deepseek_v4_pool(), dict(pp_size=2), "DeepSeek-V4 with --pp-size > 1"),
            (
                _deepseek_v4_pool(),
                dict(speculative_algorithm="EAGLE", speculative_eagle_topk=1),
                "DeepSeek-V4 with speculative decoding",
            ),
            (
                _deepseek_v4_pool(),
                dict(disaggregation_mode="decode"),
                "DeepSeek-V4 with PD disaggregation",
            ),
        )
        for pool, config, name in cases:
            with self.subTest(name=name):
                self.assertIn(name, self._refusal(pool=pool, **config))

    def test_a_pd_decode_refuses_a_pool_whose_backup_drops_labels(self):
        """A PD decode backs a retracted request's KV up through the pool's CPU
        copy; a pool whose labels that copy does not carry is refused on a
        decode, with that one reason standing for PD, and kept on a prefill."""
        decode = self._refusal(pool=_mha_pool("hnd"), disaggregation_mode="decode")
        self.assertIn("its retraction backup does not carry its labels", decode)
        prefill = self._refusal(pool=_mha_pool("hnd"), disaggregation_mode="prefill")
        self.assertNotIn("retraction backup", prefill)
        # Its labels travel by no transfer: one PD reason, not a second one.
        v4 = self._refusal(pool=_deepseek_v4_pool(), disaggregation_mode="decode")
        self.assertEqual(v4.count("PD"), 1)
        self.assertNotIn("retraction backup", v4)

    def test_a_pd_decode_refuses_a_pool_whose_backup_drops_its_scales(self):
        """Scales an FP4 KV cache keeps in the native layout are left behind
        by its CPU copy: refused on a PD decode by name, taken on a PD
        prefill. The copy carries per-token scales, so a pool keeping only
        those is taken on both."""
        native = _scaled_mha_pool(linear=False, native=True)
        self.assertIn(
            "the nvfp4 KV cache on a PD decode: its retraction backup does not "
            "carry its labels",
            self._refusal(pool=native, disaggregation_mode="decode"),
        )
        for pool, name, modes in (
            (native, "nvfp4", ("prefill",)),
            (
                _scaled_mha_pool(linear=True, native=False),
                "fp4_mx_block16",
                ("prefill", "decode"),
            ),
            (_fp4_pool(), "MHATokenToKVPoolFP4", ("prefill", "decode")),
        ):
            for mode in modes:
                with self.subTest(pool=name, mode=mode):
                    refuse_unsupported_at_install(
                        pool=pool, config=CanaryGateConfig(disaggregation_mode=mode)
                    )


class TestRetractionCarriage(CustomTestCase):
    def test_carriage_per_family(self):
        """The retraction backup carries labels only through a CPU copy the
        label wrapper handles; claiming it for another family would let a PD
        decode restore KV without its labels."""
        cases = (
            (_mha_pool(), True),
            (_mha_pool("hnd"), False),
            (_mha_pool("vectorized_5d"), False),
            # The MHA copy carries per-token scales, as FP4 keeps them, and
            # leaves those of the native layout behind.
            (_fp4_pool(), True),
            (_scaled_mha_pool(linear=True, native=False), True),
            (_scaled_mha_pool(linear=False, native=True), False),
            (_scaled_mha_pool(linear=True, native=True), False),
            (_window_pool(full=_mha_pool(), window=_mha_pool()), True),
            (_window_pool(full=_mha_pool(), window=_fp4_pool()), True),
            (
                _window_pool(
                    full=_mha_pool(), window=_scaled_mha_pool(linear=False, native=True)
                ),
                False,
            ),
            (MLATokenToKVPool.__new__(MLATokenToKVPool), True),
        )
        for pool, retraction in cases:
            with self.subTest(pool=type(pool).__name__, retraction=retraction):
                self.assertEqual(
                    StaticCanaryStorage.carriage_of(pool),
                    CanaryCarriage(pd=True, retraction=retraction),
                )
        self.assertEqual(
            StaticCanaryStorage.carriage_of(_deepseek_v4_pool()),
            CanaryCarriage(pd=False, retraction=False),
        )


class TestServingGate(CustomTestCase):
    def test_sweep_needs_the_unified_radix_cache(self):
        other_cache = object()
        with self.assertRaisesRegex(ValueError, "--kv-canary-sweep-interval"):
            refuse_unsupported_at_serving(tree_cache=other_cache, sweep_interval=4)
        refuse_unsupported_at_serving(tree_cache=other_cache, sweep_interval=0)
        refuse_unsupported_at_serving(
            tree_cache=UnifiedRadixCache.__new__(UnifiedRadixCache), sweep_interval=4
        )


if __name__ == "__main__":
    unittest.main()
