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
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
    NVFP4KVCacheMethod,
    UnquantizedKVCacheMethod,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.memory.views import LabelViewSpec, MHAKVView
from sglang.srt.mem_cache.kv.router import KVLayerRouter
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
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Byte hashing over every row the labels cover.
_ALL = {"real_kv_hash_mode": RealKvHashMode.ALL}
# Realistic CUDA backend pairs used across whole-policy tests.
_MHA_PAIR = ("flashinfer", "flashinfer")
_FP4_PAIR = ("trtllm_mha", "trtllm_mha")
_MLA_PAIR = ("flashinfer", "flashmla")
_DSA_PAIR = ("dsa", "dsa")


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
    pool.layer_router = KVLayerRouter.from_layer_maps(
        pool,
        [
            (IdSpaceKind.FULL, full, {0: 0}),
            (IdSpaceKind.SLIDING_WINDOW, window, {1: 0}),
        ],
    )
    return pool


def _hybrid_linear_pool(full: object, pool_class: type = HybridLinearKVPool) -> object:
    pool = _bare(pool_class)
    pool.full_kv_pool = full
    pool.layer_router = KVLayerRouter.from_layer_maps(
        pool, [(IdSpaceKind.FULL, full, {0: 0})]
    )
    return pool


def _mla_window_pool() -> SWAKVPool:
    return _window_pool(full=_bare(MLATokenToKVPool), window=_bare(MLATokenToKVPool))


_POOL_METADATA = {
    cls: type(
        cls.__name__,
        (SimpleNamespace, cls),
        {
            key: vars(cls)[key]
            for key in ("kv_label_view", "kv_label_routing")
            if key in vars(cls)
        },
    )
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


class TestInstallGate(CustomTestCase):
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
            canary_manager=SimpleNamespace(
                _bands=(SimpleNamespace(sub_pool=IdSpaceKind.FULL),)
            ),
            is_draft_worker=False,
        )
        self.enterContext(
            get_context().override_server_args(speculative_attention_mode="decode")
        )
        pair = HybridAttnBackend(runner, Bound(), AttentionBackend())
        runner.attn_backend = HybridLinearAttnBackend(pair, AttentionBackend(), [0])
        with self.assertRaisesRegex(ValueError, "child 0 child 1"):
            check_canary_backends(runner)
        pair.decode_backend = Bound()
        check_canary_backends(runner)
        with (
            mock.patch.object(pair.decode_backend, "resolve", return_value=None),
            self.assertRaisesRegex(ValueError, "attention .*DECODE.*NoneType"),
        ):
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

        pool = _mha_pool()
        runner = SimpleNamespace(owns_kv_pool=True, token_to_kv_pool=pool)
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

    def test_runtime_refusals_before_attaching_labels(self):
        from sglang.srt.kv_canary.api import install_canary

        runner = SimpleNamespace(
            owns_kv_pool=True,
            token_to_kv_pool=_mha_pool(),
            device="cuda",
            model_config=SimpleNamespace(is_encoder_decoder=False),
            is_draft_worker=False,
            draft_attention_backend=None,
        )
        for settings, reason in (
            (
                dict(disaggregation_mode="prefill", enable_pd_role_switch=True),
                "--enable-pd-role-switch",
            ),
            (dict(elastic_ep_backend="mooncake"), "--elastic-ep-backend"),
            (dict(elastic_ep_backend="nixl"), "--elastic-ep-backend"),
            (dict(enable_lmcache=True, kv_canary_sweep_interval=0), "--enable-lmcache"),
            (dict(enable_lmcache=True, kv_canary_sweep_interval=4), "--enable-lmcache"),
        ):
            for mode in ("log", "raise", "none"):
                with (
                    self.subTest(settings=settings, mode=mode),
                    get_context().override_server_args(
                        kv_canary=mode, attention_backend="triton", **settings
                    ),
                    mock.patch.object(StaticCanaryStorage, "attach") as attach,
                ):
                    if mode == "none":
                        self.assertIsNone(install_canary(model_runner=runner))
                    else:
                        with self.assertRaisesRegex(ValueError, reason):
                            install_canary(model_runner=runner)
                    attach.assert_not_called()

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
        runner = SimpleNamespace(owns_kv_pool=True, token_to_kv_pool=pool, device="cpu")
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
            # Plain EAGLE can reuse prefixes. Multi-layer EAGLE needs radix off.
            (
                _mha_pool(),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                ),
            ),
            (
                _mha_pool(),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    enable_multi_layer_eagle=True,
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
            # Multi-layer EAGLE over a window pool (MiMo-V2, radix disabled), and
            # an MLA pool with its NextN draft (DeepSeek-V3).
            (
                _window_pool(full=_mha_pool(), window=_mha_pool()),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    enable_multi_layer_eagle=True,
                    disable_radix_cache=True,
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
            # The token check on multi-layer EAGLE, with whole prompts and radix disabled.
            (
                _window_pool(full=_mha_pool(), window=_mha_pool()),
                CanaryGateConfig(
                    backends=_MHA_PAIR,
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    enable_multi_layer_eagle=True,
                    disable_radix_cache=True,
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
            (dict(enable_flexkv=True), "--enable-flexkv"),
            (dict(radix_cache_backend="flexkv"), "--radix-cache-backend=flexkv"),
            (
                dict(enable_unified_cache_external_linker=True),
                "--enable-unified-cache-external-linker",
            ),
            (dict(dcp_size=2), "--dcp-size"),
            (dict(enable_kv_cache_sharding=True), "--enable-kv-cache-sharding"),
            (dict(enable_megakernel=True), "--enable-megakernel"),
            (dict(speculative_algorithm="STANDALONE"), "--disable-radix-cache"),
            (
                dict(
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    enable_multi_layer_eagle=True,
                    disable_radix_cache=False,
                ),
                "--enable-multi-layer-eagle needs --disable-radix-cache",
            ),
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

    def test_compatible_view_needs_no_quantization_metadata(self):
        class Separate(MHAKVView):
            kv_label_view = LabelViewSpec("separate_kv")
            kv_cache_layout = "nhd"

        class Unqualified(Separate):
            pass

        refuse_unsupported_at_install(
            pool=Separate(), config=CanaryGateConfig(backends=_MHA_PAIR)
        )
        self.assertIn(
            "the Separate KV pool on a PD decode",
            self._refusal(
                pool=Separate(), backends=_MHA_PAIR, disaggregation_mode="decode"
            ),
        )
        self.assertIn("the Unqualified KV pool", self._refusal(pool=Unqualified()))
        self.assertIn(
            "the DSATokenToKVPool KV pool", self._refusal(pool=_bare(DSATokenToKVPool))
        )
        self.assertIn(
            "the MHATokenToKVPool KV pool", self._refusal(pool=_bare(MHATokenToKVPool))
        )

    def test_window_gate_checks_the_full_route_even_when_inactive(self):
        class Window:
            kv_label_routing = "full_and_window"

        pool = Window()
        full = (IdSpaceKind.FULL, _mha_pool(), {})
        swa = (IdSpaceKind.SLIDING_WINDOW, _mha_pool(), {0: 0})
        for routes in (
            [],
            [swa],
            [full, full],
            [full, swa, ("extra", _mha_pool(), {})],
        ):
            pool.layer_router = KVLayerRouter.from_layer_maps(pool, routes)
            self.assertIn("the Window KV pool", self._refusal(pool=pool))
        pool.layer_router = KVLayerRouter.from_layer_maps(pool, [full, swa])
        refuse_unsupported_at_install(
            pool=pool, config=CanaryGateConfig(backends=_MHA_PAIR)
        )
        self.assertTrue(StaticCanaryStorage.retraction_carried(pool))
        pool.request_window = 0
        self.assertIn("a per-request sliding-window ring", self._refusal(pool=pool))
        del pool.request_window
        pool.layer_router = KVLayerRouter.from_layer_maps(
            pool, [(IdSpaceKind.FULL, _fp4_pool(), {}), swa]
        )
        self.assertIn(
            "FlashInfer dequant workspace", self._refusal(pool=pool, backends=_MHA_PAIR)
        )
        pool.layer_router = KVLayerRouter.from_layer_maps(
            pool, [(IdSpaceKind.FULL, _bare(MLATokenToKVPoolFP4), {}), swa]
        )
        self.assertIn(
            "sliding-window attention over the MLATokenToKVPoolFP4 pool",
            self._refusal(pool=pool),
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
                _bare(DeepSeekV4TokenToKVPool),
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
            "DeepSeek-V4",
            self._refusal(pool=_bare(DeepSeekV4TokenToKVPool), backends=_DSA_PAIR),
        )

    def test_a_pd_decode_refuses_a_pool_whose_backup_drops_labels(self):
        """PD decode reports missing retraction labels as the sole PD refusal."""
        decode = self._refusal(
            pool=_mha_pool("hnd"), backends=_MHA_PAIR, disaggregation_mode="decode"
        )
        self.assertIn("its retraction backup does not carry its labels", decode)
        self.assertNotIn("with PD disaggregation", decode)

        decode = self._refusal(
            pool=_dsa_pool(), backends=_DSA_PAIR, disaggregation_mode="decode"
        )
        self.assertIn(
            "the DSATokenToKVPool KV pool on a PD decode: its retraction backup",
            decode,
        )
        self.assertNotIn("DSA with PD disaggregation", decode)

    def test_a_pd_decode_refuses_a_pool_whose_backup_drops_its_scales(self):
        """Scales an FP4 KV cache keeps in the native layout are left behind
        by its CPU copy: refused on a PD decode by name, taken on a PD
        prefill. The copy carries per-token scales, so a pool keeping only
        those is taken on both."""
        native = _scaled_mha_pool(linear=False, native=True)
        self.assertIn("scratch indices", self._refusal(pool=native, backends=_MHA_PAIR))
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
                _FP4_PAIR,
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
            (_dsa_pool(), False),
            (
                _window_pool(full=_dsa_pool(), window=_dsa_pool()),
                False,
            ),
            (_hybrid_linear_pool(_dsa_pool()), False),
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
            refuse_unsupported_at_serving(tree_cache=other_cache, sweep_interval=4)
        refuse_unsupported_at_serving(tree_cache=other_cache, sweep_interval=0)

    def test_external_restores_refused_at_serving_for_zero_and_positive_intervals(self):
        class FlexKVRadixCache:
            pass

        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.tree_slots import tree_slots_of

        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
                tree_core_backend="python",
            )
        )
        for interval in (0, 4):
            with self.subTest(interval=interval):
                with self.assertRaisesRegex(ValueError, "FlexKV"):
                    refuse_unsupported_at_serving(
                        tree_cache=FlexKVRadixCache(), sweep_interval=interval
                    )
                cache.lmcache_connector = object()
                with self.assertRaisesRegex(ValueError, "--enable-lmcache"):
                    refuse_unsupported_at_serving(
                        tree_cache=cache, sweep_interval=interval
                    )
                cache.lmcache_connector = None
                cache.linker_attachment = object()
                with self.assertRaisesRegex(
                    ValueError, "--enable-unified-cache-external-linker"
                ):
                    refuse_unsupported_at_serving(
                        tree_cache=cache, sweep_interval=interval
                    )
                cache.linker_attachment = None
                refuse_unsupported_at_serving(tree_cache=cache, sweep_interval=interval)

    def test_mlx_refused_for_log_and_raise_but_allows_none(self):
        from sglang.srt.kv_canary.gate import refuse_mlx_if_canary_enabled
        from sglang.srt.managers.scheduler import Scheduler

        sched = SimpleNamespace(
            nccl_port=12345,
            _sampling_barrier=None,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
        )
        for mode in ("log", "raise"):
            with (
                self.subTest(mode=mode),
                get_context().override_server_args(kv_canary=mode) as args,
                mock.patch(
                    "sglang.srt.managers.scheduler_components.target_worker.use_mlx",
                    return_value=True,
                ),
                self.assertRaisesRegex(ValueError, "MLX"),
            ):
                sched.server_args = args
                Scheduler.init_tp_model_worker(sched)

        with get_context().override_server_args(kv_canary="none"):
            refuse_mlx_if_canary_enabled()


class TestEffectiveDraftPrefillRouteValidation(CustomTestCase):
    """Validate the routes selected by the target and draft backend factories."""

    def test_paged_mla_rejects_an_unchecked_prefill_route(self):
        maybe_stub_sgl_kernel()
        from sglang.srt.layers.attention import flashattention_backend as fa
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = SimpleNamespace(use_mla=True, page_size=64, fa_impl_ver=3)

        def refusal(mode):
            return fa.FlashAttentionBackend.canary_physical_rows_refusal(backend, mode)

        with get_context().override_server_args(disable_chunked_prefix_cache=False):
            backend.mla_page_log = None
            self.assertIn("checked token gather", refusal(ForwardMode.EXTEND))
            backend.mla_page_log = object()
            self.assertIsNone(refusal(ForwardMode.EXTEND))
            self.assertIsNone(refusal(ForwardMode.DECODE))
        with (
            get_context().override_server_args(disable_chunked_prefix_cache=True),
            mock.patch.object(fa, "get_platform") as platform,
        ):
            self.assertIsNone(refusal(ForwardMode.EXTEND))
            backend.fa_impl_ver = 4
            platform.return_value.is_sm100_or_sm110 = False
            self.assertIn("SM100/SM110", refusal(ForwardMode.EXTEND))
            platform.return_value.is_sm100_or_sm110 = True
            self.assertIsNone(refusal(ForwardMode.EXTEND))

    def test_blackwell_split_mla_draft_extend_route_refused_unless_overridden(self):
        from sglang.srt.kv_canary.gate import check_canary_backends
        from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
        from sglang.srt.layers.attention.flashinfer_mla_backend import (
            FlashInferMLAAttnBackend,
        )
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.draft_utils import DraftBackendFactory

        class FlashInferRoute(AttentionBackend):
            physical_rows = FlashInferMLAAttnBackend.physical_rows
            canary_physical_rows_refusal = (
                FlashInferMLAAttnBackend.canary_physical_rows_refusal
            )

        class TRTLLMRoute(AttentionBackend):
            physical_rows = TRTLLMMLABackend.physical_rows
            canary_physical_rows_refusal = TRTLLMMLABackend.canary_physical_rows_refusal

        fi_mla = FlashInferRoute()
        trt_mla_decode, trt_mla_extend = TRTLLMRoute(), TRTLLMRoute()

        def set_routes(mode):
            self.enterContext(
                get_context().override_server_args(
                    prefill_attention_backend="flashinfer",
                    decode_attention_backend="trtllm_mla",
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=1,
                    speculative_num_steps=1,
                    speculative_attention_mode=mode,
                    disable_prefill_cuda_graph=True,
                )
            )

        manager = SimpleNamespace(_bands=(SimpleNamespace(sub_pool=IdSpaceKind.FULL),))

        def draft_extend(mode, override=None):
            set_routes(mode)
            runner = SimpleNamespace(
                is_draft_worker=True,
                draft_attention_backend=override,
                canary_manager=manager,
                model_config=SimpleNamespace(hf_config=None, hf_text_config=None),
                model=None,
            )
            factory = DraftBackendFactory(runner, topk=1, speculative_num_steps=1)
            runner.draft_attn_backend = factory.create_decode_backend()
            with (
                mock.patch.object(
                    factory,
                    "_create_trtllm_mla_prefill_backend",
                    return_value=("trtllm_mla", trt_mla_extend),
                ),
                mock.patch.object(
                    factory,
                    "_create_flashinfer_prefill_backend",
                    return_value=("flashinfer", fi_mla),
                ),
            ):
                runner.attn_backend = factory.create_draft_extend_backend()
            return runner

        # On the target, uncached extend uses FlashInfer.
        set_routes("decode")
        target_runner = SimpleNamespace(
            is_draft_worker=False,
            canary_manager=manager,
            model=None,
            kv_cache_dtype=None,
            token_to_kv_pool=None,
            req_to_token_pool=None,
            runner_ids=None,
        )
        hybrid = HybridAttnBackend(target_runner, fi_mla, trt_mla_decode)
        target_runner.attn_backend = hybrid
        self.assertIs(hybrid.resolve(ForwardMode.EXTEND), fi_mla)
        self.assertIs(hybrid.resolve(ForwardMode.DECODE), trt_mla_decode)
        self.assertIs(hybrid.resolve(ForwardMode.TARGET_VERIFY), trt_mla_decode)
        check_canary_backends(target_runner)

        # The draft defaults to the decode backend even for uncached extend.
        draft_runner = draft_extend("decode")
        self.assertIs(draft_runner.attn_backend, trt_mla_extend)
        with self.assertRaisesRegex(
            ValueError,
            "TRTLLMRoute.*EXTEND.*--speculative-draft-attention-backend flashinfer",
        ):
            check_canary_backends(draft_runner)

        draft_runner.canary_manager = None
        check_canary_backends(draft_runner)

        for mode, override in (("decode", "flashinfer"), ("prefill", None)):
            with self.subTest(mode=mode, override=override):
                draft_runner = draft_extend(mode, override)
                self.assertIs(draft_runner.attn_backend, fi_mla)
                with mock.patch.object(
                    fi_mla,
                    "canary_physical_rows_refusal",
                    wraps=fi_mla.canary_physical_rows_refusal,
                ) as check:
                    check_canary_backends(draft_runner)
                self.assertCountEqual(
                    [call.args[0] for call in check.call_args_list],
                    [ForwardMode.EXTEND, ForwardMode.DRAFT_EXTEND_V2],
                )

        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            self.assertIsNone(
                trt_mla_decode.canary_physical_rows_refusal(
                    mode, sub_pool=IdSpaceKind.FULL
                )
            )
        self.assertIsNotNone(
            trt_mla_decode.canary_physical_rows_refusal(
                ForwardMode.DECODE, sub_pool=IdSpaceKind.SLIDING_WINDOW
            )
        )
        # Verify uncached eager EXTEND actually returns None from physical_rows,
        # while cached FlashInfer fallback delegates to super().physical_rows.
        uncached_batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        prefill = mock.create_autospec(TRTLLMMLABackend, instance=True)
        prefill.forward_prefill_metadata = SimpleNamespace(
            fallback_to_flashinfer_impl=False
        )
        self.assertIsNone(TRTLLMMLABackend.physical_rows(prefill, uncached_batch))
        prefill.forward_prefill_metadata.fallback_to_flashinfer_impl = True
        sentinel = object()
        with mock.patch.object(
            FlashInferMLAAttnBackend, "physical_rows", return_value=sentinel
        ):
            self.assertIs(
                TRTLLMMLABackend.physical_rows(prefill, uncached_batch), sentinel
            )


if __name__ == "__main__":
    unittest.main()
