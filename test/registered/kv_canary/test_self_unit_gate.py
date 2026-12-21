from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.srt.kv_canary.gate import (
    CanaryGateConfig,
    refuse_unsupported_at_install,
    refuse_unsupported_at_serving,
)
from sglang.srt.kv_canary.storage import static
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
    NVFP4KVCacheMethod,
    UnquantizedKVCacheMethod,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MHATokenToKVPoolMXFP8,
    MLATokenToKVPool,
    MLATokenToKVPoolFP4,
)
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Byte hashing over every row the labels cover.
_ALL = {"real_kv_hash_mode": RealKvHashMode.ALL}
# Realistic CUDA backend pairs used across whole-policy tests.
_MHA_PAIR = ("flashinfer", "flashinfer")
_FP4_PAIR = ("trtllm_mha", "trtllm_mha")
_MLA_PAIR = ("flashinfer", "flashmla")
_DSA_PAIR = ("dsa", "dsa")


def _stub_router(sub_pools: dict[str, object]) -> object:
    entries = tuple(
        SimpleNamespace(name=name, layer_ids=(idx,))
        for idx, name in enumerate(sub_pools)
    )
    return SimpleNamespace(sub_pools=lambda: entries, view=sub_pools.__getitem__)


def _mha_pool(layout: str = "nhd", pool_class: type = MHATokenToKVPool) -> object:
    pool = _bare(pool_class)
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
    pool = _bare(MHATokenToKVPoolFP4)
    pool.kv_cache_layout = "nhd"
    pool.quant_method = UnquantizedKVCacheMethod()
    pool.k_scale_buffer = [object()]
    return pool


def _bare(pool_class: type) -> object:
    # Only pool metadata is consulted. Use a CPU test double for each pool
    # class, keeping its name for diagnostics and its layout properties.
    return _POOL_METADATA[pool_class]()


def _dsa_pool(index_kpool: int = 1) -> DSATokenToKVPool:
    pool = _bare(DSATokenToKVPool)
    pool.index_kpool = index_kpool
    return pool


def _window_pool(*, full: object, window: object) -> SWAKVPool:
    pool = _bare(SWAKVPool)
    pool.full_kv_pool = full
    pool.swa_kv_pool = window
    pool.swa_req_ring_size = None
    pool.request_window = None
    pool.layer_router = _stub_router({"full": full, "sliding_window": window})
    return pool


def _deepseek_v4_pool(
    *, swa_kv_pool: object = SimpleNamespace(size=128), ring_size=None
) -> DeepSeekV4TokenToKVPool:
    pool = _bare(DeepSeekV4TokenToKVPool)
    pool.swa_kv_pool = swa_kv_pool
    pool.swa_req_ring_size = ring_size
    return pool


def _hybrid_linear_pool(full: object, pool_class: type = HybridLinearKVPool) -> object:
    pool = _bare(pool_class)
    pool.full_kv_pool = full
    pool.layer_router = _stub_router({"full": full})
    return pool


def _mla_window_pool() -> SWAKVPool:
    return _window_pool(full=_bare(MLATokenToKVPool), window=_bare(MLATokenToKVPool))


_POOL_METADATA = {
    cls: type(cls.__name__, (SimpleNamespace, cls), {})
    for cls in (
        MHATokenToKVPool,
        MHATokenToKVPoolMXFP8,
        MHATokenToKVPoolFP4,
        SWAKVPool,
        MLATokenToKVPool,
        MLATokenToKVPoolFP4,
        DSATokenToKVPool,
        HybridLinearKVPool,
        DeepSeekV4TokenToKVPool,
        HiSparseDSATokenToKVPool,
        QSATokenToKVPool,
    )
}


class _ServedPoolsPatchMixin:
    def setUp(self):
        super().setUp()
        served_leaves = tuple(
            stub
            for cls, stub in _POOL_METADATA.items()
            if cls in static._SERVED_LEAF_POOLS
        )
        served = tuple(
            stub for cls, stub in _POOL_METADATA.items() if cls in static._SERVED_POOLS
        )
        self.enterContext(
            mock.patch.object(static, "_SERVED_LEAF_POOLS", served_leaves)
        )
        self.enterContext(mock.patch.object(static, "_SERVED_POOLS", served))


class TestInstallGate(_ServedPoolsPatchMixin, CustomTestCase):
    def _refusal(self, *, pool: object, **config) -> str:
        with self.assertRaises(ValueError) as ctx:
            refuse_unsupported_at_install(pool=pool, config=CanaryGateConfig(**config))
        return str(ctx.exception)

    def test_check_concrete_children_before_capture(self):
        from sglang.srt.kv_canary.gate import check_canary_backends
        from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )
        from sglang.srt.layers.attention.tbo_backend import TboAttnBackend

        class Bound(AttentionBackend):
            def physical_rows(self, batch, *, sub_pool="full"):
                raise AssertionError("A startup check must not run attention")

        runner = SimpleNamespace(
            kv_cache_dtype=None,
            token_to_kv_pool=None,
            req_to_token_pool=None,
            runner_ids=None,
            canary_manager=object(),
            is_draft_worker=False,
        )
        with mock.patch(
            "sglang.srt.layers.attention.hybrid_attn_backend.get_spec",
            return_value=SimpleNamespace(speculative_attention_mode="decode"),
        ):
            pair = HybridAttnBackend(runner, Bound(), AttentionBackend())
        runner.attn_backend = HybridLinearAttnBackend(pair, AttentionBackend(), [0])
        with self.assertRaisesRegex(ValueError, "child 0 child 1"):
            check_canary_backends(runner)
        pair.decode_backend = Bound()
        check_canary_backends(runner)
        for flag in ("local_attn_builder", "is_prefill_aware_swa", "fa_skip_kv_cache"):
            with self.subTest(flag=flag):
                setattr(pair.decode_backend, flag, True)
                with self.assertRaisesRegex(ValueError, "no supported row view"):
                    check_canary_backends(runner)
                delattr(pair.decode_backend, flag)
        runner.is_draft_worker = True
        runner.draft_attn_backend = SimpleNamespace(
            attn_backends=[pair, AttentionBackend()]
        )
        with self.assertRaisesRegex(ValueError, "draft step 1"):
            check_canary_backends(runner)
        runner.draft_attn_backend = None
        runner.attn_backend = object()
        with self.assertRaisesRegex(ValueError, "does not expose physical rows"):
            check_canary_backends(runner)
        runner.attn_backend = TboAttnBackend(primary=pair, children=[])
        with self.assertRaisesRegex(ValueError, "TboAttnBackend"):
            check_canary_backends(runner)
        runner.canary_manager = None
        check_canary_backends(runner)

    @mock.patch("sglang.srt.kv_canary.gate.is_hip", return_value=True)
    def test_rocm_refuses_enabled_canary_even_on_cuda_device(self, _hip):
        from sglang.srt.kv_canary.api import install_canary
        from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
        from sglang.srt.kv_canary.gate import role_switch_refusal

        pool = _mha_pool()
        runner = SimpleNamespace(token_to_kv_pool=pool)
        with (
            mock.patch.object(CanaryConfig, "from_env") as load,
            mock.patch.object(CanaryGateConfig, "from_runtime") as resolve,
        ):
            load.return_value = SimpleNamespace(mode=CanaryMode.NONE)
            self.assertIsNone(install_canary(model_runner=runner))
            resolve.assert_not_called()
            for backend in ("aiter", "triton"):
                resolve.return_value = CanaryGateConfig(
                    device="cuda", backends=(backend, backend)
                )
                for mode in (CanaryMode.LOG, CanaryMode.RAISE):
                    with self.subTest(backend=backend, mode=mode):
                        load.return_value = SimpleNamespace(mode=mode)
                        with self.assertRaisesRegex(ValueError, "ROCm is unsupported"):
                            install_canary(model_runner=runner)
            with mock.patch(
                "sglang.srt.kv_canary.gate._runner_physical_row_refusals",
                return_value=[],
            ):
                refusal = role_switch_refusal(
                    pool=pool,
                    canary=load.return_value,
                    new_role="decode",
                    runner=runner,
                )
            self.assertIn("ROCm is unsupported", refusal)

    def test_non_cuda_devices_fail_closed_at_install(self):
        """Non-CUDA devices are rejected directly by the install gate even with
        no graph-specific check in api.py or with backends=None."""
        from sglang.srt.kv_canary.api import install_canary
        from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode

        pool = _mha_pool()
        for device in ("cpu", "xpu", "npu"):
            for backends in (_MHA_PAIR, None):
                with self.subTest(device=device, backends=backends):
                    self.assertIn(
                        f"{device} has no supported canary kernel",
                        self._refusal(pool=pool, device=device, backends=backends),
                    )
        runner = SimpleNamespace(token_to_kv_pool=pool, device="cpu")
        with (
            mock.patch.object(
                CanaryConfig,
                "from_env",
                return_value=SimpleNamespace(mode=CanaryMode.RAISE),
            ),
            mock.patch.object(
                CanaryGateConfig,
                "from_runtime",
                return_value=CanaryGateConfig(device="cpu", backends=_MHA_PAIR),
            ),
            mock.patch.object(StaticCanaryStorage, "attach") as attach,
        ):
            with self.assertRaisesRegex(
                ValueError, "cpu has no supported canary kernel"
            ):
                install_canary(model_runner=runner)
            attach.assert_not_called()

    def test_unsupported_execution_modes(self):
        for flag, reason in (
            ("is_encoder_decoder", "cross-attention"),
            ("enable_mis", "multi-item"),
            ("dllm", "diffusion"),
            ("prefill_cp", "prefill context"),
            ("piecewise_prefill", "piecewise"),
            ("compact_verify", "compact ragged"),
        ):
            with self.subTest(flag=flag):
                self.assertIn(
                    reason,
                    self._refusal(pool=_mha_pool(), backends=_MHA_PAIR, **{flag: True}),
                )
        self.assertIn(
            "scratch indices",
            self._refusal(pool=_fp4_pool(), backends=("flashinfer", "trtllm_mha")),
        )
        refuse_unsupported_at_install(
            pool=_fp4_pool(),
            config=CanaryGateConfig(backends=_FP4_PAIR),
        )

    def test_shared_address_admission_checks_both_phases(self):
        pool = _mha_pool()
        for pair in (("triton", "flashinfer"), ("fa4", "trtllm_mha")):
            refuse_unsupported_at_install(
                pool=pool, config=CanaryGateConfig(backends=pair)
            )
        for pair, phase in (
            (("torch_native", "triton"), "prefill"),
            (("triton", "unknown"), "decode"),
        ):
            self.assertIn(phase, self._refusal(pool=pool, backends=pair))
        self.assertIn(
            "clipped draft",
            self._refusal(pool=pool, backends=("fa4", "fa4"), draft_window=64),
        )
        # First diagnosis wins: an unsupported backend is not overwritten by draft_window.
        first_reason = self._refusal(
            pool=pool, backends=("fa4", "torch_native"), draft_window=64
        )
        self.assertIn("no qualified shared physical rows", first_reason)
        self.assertNotIn("clipped draft", first_reason)
        self.assertIn(
            "oldest",
            self._refusal(
                pool=_window_pool(full=pool, window=pool), backends=("fa4", "triton")
            ),
        )
        self.assertIn(
            "no supported canary",
            self._refusal(pool=pool, backends=("fa4", "fa4"), device="cpu"),
        )
        self.assertIn(
            "before sparse selection",
            self._refusal(pool=_dsa_pool(1), backends=("flashinfer", "dsa")),
        )
        # Pooled DSA index keys are refused uniformly across all hash modes.
        for mode in (RealKvHashMode.NONE, RealKvHashMode.PARTIAL, RealKvHashMode.ALL):
            for backends in (_DSA_PAIR, None):
                with self.subTest(mode=mode, backends=backends):
                    self.assertIn(
                        "index_kpool != 1",
                        self._refusal(
                            pool=_dsa_pool(2),
                            backends=backends,
                            real_kv_hash_mode=mode,
                        ),
                    )
        refuse_unsupported_at_install(
            pool=pool,
            config=CanaryGateConfig(backends=("fa4", "triton"), draft_window=64),
        )

    def test_supported_configurations_pass(self):
        for pool, config in (
            (_mha_pool(), CanaryGateConfig(backends=_MHA_PAIR)),
            # Pool-only policy call (backends=None) still passes for served pools.
            (_mha_pool(), CanaryGateConfig(backends=None)),
            (
                _mha_pool(),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="STANDALONE",
                    disable_radix_cache=True,
                ),
            ),
            (
                _window_pool(full=_mha_pool(), window=_mha_pool()),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                ),
            ),
            (
                _mha_pool(),
                CanaryGateConfig(
                    backends=("fa4", "trtllm_mha"),
                    disaggregation_mode="decode",
                    decode_retraction_backup="cpu_tensor",
                ),
            ),
            (
                _mha_pool(pool_class=MHATokenToKVPoolMXFP8),
                CanaryGateConfig(backends=_MHA_PAIR),
            ),
            (_bare(MLATokenToKVPool), CanaryGateConfig(backends=_MLA_PAIR)),
            (
                _hybrid_linear_pool(_mha_pool()),
                CanaryGateConfig(backends=_MHA_PAIR, disaggregation_mode="decode"),
            ),
            (
                _hybrid_linear_pool(_bare(MLATokenToKVPool)),
                CanaryGateConfig(backends=_MLA_PAIR),
            ),
            # Multi-layer EAGLE over a window pool (MiMo-V2), and an MLA pool
            # with its NextN draft (DeepSeek-V3).
            (
                _window_pool(full=_mha_pool(), window=_mha_pool()),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    enable_multi_layer_eagle=True,
                ),
            ),
            (
                _bare(MLATokenToKVPool),
                CanaryGateConfig(
                    backends=_MLA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                ),
            ),
            # The token check on multi-layer EAGLE, with whole prompts.
            (
                _window_pool(full=_mha_pool(), window=_mha_pool()),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    enable_multi_layer_eagle=True,
                    verify_token_check=True,
                    chunked_prefill_size=-1,
                ),
            ),
            (
                _mha_pool("hnd"),
                CanaryGateConfig(
                    backends=_MHA_PAIR, fold_v_into_fingerprint=True, **_ALL
                ),
            ),
            (
                _hybrid_linear_pool(_mha_pool("hnd")),
                CanaryGateConfig(backends=_MHA_PAIR, **_ALL),
            ),
            (
                _mha_pool("vectorized_5d"),
                CanaryGateConfig(backends=_MHA_PAIR, **_ALL),
            ),
            # No byte hashing: nothing of V is read.
            (
                _mha_pool("vectorized_5d"),
                CanaryGateConfig(backends=_MHA_PAIR, fold_v_into_fingerprint=True),
            ),
            (_dsa_pool(), CanaryGateConfig(backends=_DSA_PAIR, **_ALL)),
            (
                _hybrid_linear_pool(_dsa_pool()),
                CanaryGateConfig(backends=_DSA_PAIR, **_ALL),
            ),
        ):
            with self.subTest(pool=type(pool).__name__, config=config):
                refuse_unsupported_at_install(pool=pool, config=config)

    def test_eagle_pd_decode_retraction_backends(self):
        for backup in (None, "cpu_tensor", "none", "host_pool"):
            with self.subTest(backup=backup):
                config = CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    disaggregation_mode="decode",
                    decode_retraction_backup=backup,
                )
                if backup == "host_pool":
                    with self.assertRaisesRegex(ValueError, "host_pool"):
                        refuse_unsupported_at_install(pool=_mha_pool(), config=config)
                else:
                    refuse_unsupported_at_install(pool=_mha_pool(), config=config)

    def test_each_unsupported_feature_is_refused_by_name(self):
        """Each feature that would give false alarms is named at startup; a
        refusal dropped from the gate turns into silent false violations."""
        cases = (
            (dict(enable_unified_memory=True), "--enable-unified-memory"),
            (dict(enable_hierarchical_cache=True), "--enable-hierarchical-cache"),
            (dict(dcp_size=2), "--dcp-size"),
            (dict(enable_kv_cache_sharding=True), "--enable-kv-cache-sharding"),
            (dict(enable_nvidia_megakernel=True), "--enable-nvidia-megakernel"),
            (dict(speculative_algorithm="STANDALONE"), "--disable-radix-cache"),
            (dict(speculative_algorithm="DFLASH"), "--speculative-algorithm DFLASH"),
            (dict(speculative_algorithm="NGRAM"), "--speculative-algorithm NGRAM"),
            (
                dict(speculative_algorithm="EAGLE", speculative_eagle_topk=4),
                "--speculative-eagle-topk",
            ),
            (
                dict(
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    speculative_adaptive=True,
                ),
                "--speculative-adaptive",
            ),
            (
                dict(
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    enable_multi_layer_eagle=True,
                    verify_token_check=True,
                    chunked_prefill_size=1024,
                ),
                "with multi-layer EAGLE and chunked prefill",
            ),
            (
                dict(speculative_algorithm="STANDALONE", disaggregation_mode="decode"),
                "--speculative-algorithm STANDALONE with PD disaggregation",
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
                self.assertIn(
                    name, self._refusal(pool=_mha_pool(), backends=_MHA_PAIR, **config)
                )

    def test_unsupported_pools_are_refused_by_name(self):
        """A sub-pool whose rows the labels do not cover yet is named even
        inside a served window or hybrid pool."""
        ring = _window_pool(full=_mha_pool(), window=_mha_pool())
        ring.swa_req_ring_size = 128
        cases = (
            (object(), dict(backends=_MHA_PAIR), "the object KV pool"),
            (
                _mha_pool("page_major"),
                dict(backends=_MHA_PAIR),
                "the page_major KV cache layout",
            ),
            (
                _hybrid_linear_pool(_mha_pool("page_major")),
                dict(backends=_MHA_PAIR),
                "the page_major KV cache layout",
            ),
            (
                _hybrid_linear_pool(_bare(MLATokenToKVPoolFP4)),
                dict(backends=_MLA_PAIR),
                "hybrid linear attention over the MLATokenToKVPoolFP4 pool",
            ),
            (
                _window_pool(
                    full=_bare(HiSparseDSATokenToKVPool),
                    window=_bare(MLATokenToKVPool),
                ),
                dict(backends=_MLA_PAIR),
                "sliding-window attention over the HiSparseDSATokenToKVPool pool",
            ),
            (ring, dict(backends=_MHA_PAIR), "a per-request sliding-window ring"),
            (
                _hybrid_linear_pool(_mha_pool(), pool_class=QSATokenToKVPool),
                dict(backends=_MHA_PAIR),
                "the QSATokenToKVPool KV pool",
            ),
            (
                _deepseek_v4_pool(),
                dict(backends=_DSA_PAIR, disaggregation_mode="prefill"),
                "DeepSeek-V4 has no complete window source",
            ),
        )
        for pool, config, name in cases:
            with self.subTest(name=name):
                self.assertIn(name, self._refusal(pool=pool, **config))

    def test_a_hash_mode_a_format_cannot_cover_is_refused_by_name(self):
        """A vectorized_5d token's V elements are spread over 16-byte chunks of
        several tokens, and a pooled DSA index key covers several tokens."""
        cases = (
            (
                _mha_pool("vectorized_5d"),
                dict(backends=_MHA_PAIR, fold_v_into_fingerprint=True, **_ALL),
                "SGLANG_KV_CANARY_ENABLE_MHA_V with the vectorized_5d KV cache layout",
            ),
            (
                _hybrid_linear_pool(_dsa_pool(index_kpool=4)),
                dict(backends=_DSA_PAIR, real_kv_hash_mode=RealKvHashMode.PARTIAL),
                "DSA index keys pooled over several tokens",
            ),
        )
        for pool, config, name in cases:
            with self.subTest(name=name):
                self.assertIn(name, self._refusal(pool=pool, **config))

    def test_families_without_an_end_to_end_test_refuse_their_features(self):
        """Window over MLA and vectorized_5d have unit coverage only; hybrid
        linear pools are not run with pipeline stages or a draft (a stage may
        hold no KV layer); HND and DSA ran plain only, and multi-layer EAGLE on
        one server only."""
        hybrid = _hybrid_linear_pool(_mha_pool())
        eagle = dict(speculative_algorithm="EAGLE", speculative_eagle_topk=1)
        multi_layer = dict(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            enable_multi_layer_eagle=True,
        )
        cases = (
            (
                _mha_pool(),
                dict(backends=_MHA_PAIR, **multi_layer, disaggregation_mode="decode"),
                "multi-layer EAGLE with PD disaggregation",
            ),
            (
                _mha_pool(),
                dict(backends=_MHA_PAIR, **multi_layer, pp_size=2),
                "multi-layer EAGLE with --pp-size > 1",
            ),
            (
                _mha_pool("hnd"),
                dict(backends=_MHA_PAIR, disaggregation_mode="prefill"),
                "the hnd KV cache layout with PD disaggregation",
            ),
            (
                _mha_pool("hnd"),
                dict(backends=_MHA_PAIR, pp_size=2),
                "the hnd KV cache layout with --pp-size",
            ),
            (
                _mha_pool("hnd"),
                dict(backends=_MHA_PAIR, **eagle),
                "the hnd KV cache layout with speculative",
            ),
            (
                _mha_pool("vectorized_5d"),
                dict(backends=_MHA_PAIR, disaggregation_mode="prefill"),
                "the vectorized_5d KV cache layout with PD disaggregation",
            ),
            (
                _mha_pool("vectorized_5d"),
                dict(backends=_MHA_PAIR, pp_size=2),
                "the vectorized_5d KV cache layout with --pp-size",
            ),
            (
                _mha_pool("vectorized_5d"),
                dict(backends=_MHA_PAIR, **eagle),
                "the vectorized_5d KV cache layout with speculative",
            ),
            (
                _dsa_pool(),
                dict(backends=_DSA_PAIR, disaggregation_mode="prefill"),
                "DSA with PD disaggregation",
            ),
            (
                _hybrid_linear_pool(_dsa_pool()),
                dict(backends=_DSA_PAIR, disaggregation_mode="prefill"),
                "DSA with PD disaggregation",
            ),
            (
                _dsa_pool(),
                dict(backends=_DSA_PAIR, pp_size=2),
                "DSA with --pp-size > 1",
            ),
            (
                _dsa_pool(),
                dict(backends=_DSA_PAIR, **eagle),
                "DSA with speculative decoding",
            ),
            (
                _mla_window_pool(),
                dict(backends=_MLA_PAIR),
                "sliding-window attention over MLA",
            ),
            (
                _window_pool(full=_dsa_pool(), window=_bare(MLATokenToKVPool)),
                dict(backends=_DSA_PAIR),
                "sliding-window attention over MLA",
            ),
            (
                hybrid,
                dict(backends=_MHA_PAIR, pp_size=2),
                "hybrid linear attention with --pp-size > 1",
            ),
            (
                hybrid,
                dict(backends=_MHA_PAIR, **eagle),
                "hybrid linear attention with speculative decoding",
            ),
        )
        for pool, config, name in cases:
            with self.subTest(name=name):
                self.assertIn(name, self._refusal(pool=pool, **config))

    def test_deepseek_v4_is_always_refused(self):
        self.assertIn(
            "DeepSeek-V4", self._refusal(pool=_deepseek_v4_pool(), backends=_DSA_PAIR)
        )

    def test_a_pd_decode_refuses_a_pool_whose_backup_drops_labels(self):
        """A PD decode backs a retracted request's KV up through the pool's CPU
        copy; a pool whose labels that copy does not carry is refused on a
        decode with that one reason standing for PD. HND is refused on prefill
        too because static PD transport rejects HND."""
        decode = self._refusal(
            pool=_mha_pool("hnd"), backends=_MHA_PAIR, disaggregation_mode="decode"
        )
        self.assertIn("its retraction backup does not carry its labels", decode)
        self.assertNotIn("with PD disaggregation", decode)
        prefill = self._refusal(
            pool=_mha_pool("hnd"), backends=_MHA_PAIR, disaggregation_mode="prefill"
        )
        self.assertIn("the hnd KV cache layout with PD disaggregation", prefill)

        decode = self._refusal(
            pool=_dsa_pool(), backends=_DSA_PAIR, disaggregation_mode="decode"
        )
        self.assertIn(
            "the DSATokenToKVPool KV pool on a PD decode: its retraction backup",
            decode,
        )
        self.assertNotIn("DSA with PD disaggregation", decode)
        prefill = self._refusal(
            pool=_dsa_pool(), backends=_DSA_PAIR, disaggregation_mode="prefill"
        )
        self.assertIn("DSA with PD disaggregation", prefill)

    def test_a_pd_decode_refuses_a_pool_whose_backup_drops_its_scales(self):
        """Scales an FP4 KV cache keeps in the native layout are left behind
        by its CPU copy: refused on a PD decode by name, taken on a PD
        prefill. The copy carries per-token scales, so a pool keeping only
        those is taken on both."""
        native = _scaled_mha_pool(linear=False, native=True)
        self.assertIn(
            "the nvfp4 KV cache on a PD decode: its retraction backup does not "
            "carry its labels",
            self._refusal(
                pool=native, backends=_FP4_PAIR, disaggregation_mode="decode"
            ),
        )
        for pool, name, backends, modes in (
            (native, "nvfp4", _FP4_PAIR, ("prefill",)),
            (
                _scaled_mha_pool(linear=True, native=False),
                "fp4_mx_block16",
                _MHA_PAIR,
                ("prefill", "decode"),
            ),
            (_fp4_pool(), "MHATokenToKVPoolFP4", _FP4_PAIR, ("prefill", "decode")),
        ):
            for mode in modes:
                with self.subTest(pool=name, mode=mode):
                    refuse_unsupported_at_install(
                        pool=pool,
                        config=CanaryGateConfig(
                            backends=backends, disaggregation_mode=mode
                        ),
                    )


class TestRetractionCarriage(_ServedPoolsPatchMixin, CustomTestCase):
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
            (_bare(MLATokenToKVPool), True),
            # An MXFP8 chunk carries its scales beside K and V, a list too.
            (_mha_pool(pool_class=MHATokenToKVPoolMXFP8), True),
            (_mla_window_pool(), False),
            (_hybrid_linear_pool(_mha_pool()), True),
            (_hybrid_linear_pool(_bare(MLATokenToKVPool)), True),
            (_hybrid_linear_pool(_mha_pool("hnd")), False),
            (_hybrid_linear_pool(_fp4_pool()), True),
            (
                _hybrid_linear_pool(_scaled_mha_pool(linear=False, native=True)),
                False,
            ),
            # A DSA pool's copy is a dict.
            (_bare(DSATokenToKVPool), False),
            (
                _window_pool(
                    full=_bare(DSATokenToKVPool), window=_bare(DSATokenToKVPool)
                ),
                False,
            ),
            (_hybrid_linear_pool(_bare(DSATokenToKVPool)), False),
        )
        for pool, retraction in cases:
            with self.subTest(pool=type(pool).__name__, retraction=retraction):
                self.assertEqual(
                    StaticCanaryStorage.retraction_carried(pool), retraction
                )


class TestServingGate(CustomTestCase):
    def test_sweep_needs_the_unified_radix_cache(self):
        other_cache = object()
        with self.assertRaisesRegex(ValueError, "--kv-canary-sweep-interval"):
            refuse_unsupported_at_serving(
                tree_cache_type=type(other_cache), sweep_interval=4
            )
        refuse_unsupported_at_serving(
            tree_cache_type=type(other_cache), sweep_interval=0
        )
        refuse_unsupported_at_serving(
            tree_cache_type=UnifiedRadixCache, sweep_interval=4
        )


if __name__ == "__main__":
    unittest.main()
