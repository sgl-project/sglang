import functools
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.kernels.ops.kvcache import hicache
from sglang.kernels.ops.kvcache.hicache import HiCacheJitKernel
from sglang.srt.layers.attention.dsa import dsa_topk_backend
from sglang.srt.mem_cache.pool_host import jit_kernels
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_INPUTS = SimpleNamespace(model_config=SimpleNamespace(hf_config=None))
_TMA = HiCacheJitKernel("tma", block_quota=hicache.TMA_BLOCK_QUOTA)
_STAGED = HiCacheJitKernel("staged", 576, 2, 2)


def _memory(enabled=True, *, io_backend="kernel", enable_hisparse=False):
    return mock.patch(
        "sglang.srt.runtime_context.get_memory",
        return_value=SimpleNamespace(
            enable_hierarchical_cache=enabled,
            hicache_io_backend=io_backend,
            enable_hisparse=enable_hisparse,
        ),
    )


class TestHicacheJitPrewarmProvider(unittest.TestCase):
    def test_off_without_hicache(self):
        with _memory(False), mock.patch.object(jit_kernels, "_hicache_pool_keys") as k:
            self.assertEqual(jit_kernels.hicache_jit_prewarm_builders(_INPUTS), [])
        k.assert_not_called()

    def test_builds_pool_keys(self):
        with (
            _memory(),
            mock.patch.object(
                jit_kernels, "_hicache_pool_keys", return_value=(_TMA, _STAGED)
            ),
        ):
            builders = jit_kernels.hicache_jit_prewarm_builders(_INPUTS)
        self.assertEqual(
            [(b.func, b.args) for b in builders],
            [(hicache.build_hicache_jit_kernel, (k,)) for k in (_TMA, _STAGED)],
        )

    def test_direct_io_only_prewarms_with_hisparse(self):
        with mock.patch.object(
            jit_kernels, "_hicache_pool_keys", return_value=(_TMA,)
        ) as keys:
            with _memory(io_backend="direct"):
                self.assertEqual(jit_kernels.hicache_jit_prewarm_builders(_INPUTS), [])
            keys.assert_not_called()
            with _memory(io_backend="direct", enable_hisparse=True):
                (builder,) = jit_kernels.hicache_jit_prewarm_builders(_INPUTS)
            self.assertEqual(builder.args, (_TMA,))
            keys.assert_called_once_with(_INPUTS.model_config)

    def test_unknown_pool_keys_build_tma_only_on_sm90_plus(self):
        with (
            _memory(),
            mock.patch.object(jit_kernels, "_hicache_pool_keys", return_value=None),
            mock.patch.object(hicache, "_is_hip", False),
            mock.patch.object(hicache, "current_arch") as arch,
        ):
            arch.return_value.is_sm_at_least.return_value = False
            self.assertEqual(jit_kernels.hicache_jit_prewarm_builders(_INPUTS), [])
            arch.return_value.is_sm_at_least.return_value = True
            (builder,) = jit_kernels.hicache_jit_prewarm_builders(_INPUTS)
        self.assertIsInstance(builder, functools.partial)
        self.assertEqual(builder.args, (_TMA,))


class TestDsaTopkJitPrewarmProvider(unittest.TestCase):
    def test_runtime_skips_topk_v2_env_for_non_sgl_backends(self):
        for backend in (
            dsa_topk_backend.DSATopKBackend.TORCH,
            dsa_topk_backend.DSATopKBackend.FLASHINFER,
        ):
            with (
                self.subTest(backend=backend),
                mock.patch.object(
                    dsa_topk_backend.envs.SGLANG_OPT_USE_TOPK_V2, "get"
                ) as get_topk_v2,
                mock.patch.object(
                    backend, "is_sgl_kernel", wraps=backend.is_sgl_kernel
                ) as is_sgl_kernel,
            ):
                self.assertFalse(backend.should_use_topk_v2())
                is_sgl_kernel.assert_called_once_with()
                get_topk_v2.assert_not_called()

    def test_runtime_checks_sgl_backend_once(self):
        backend = dsa_topk_backend.DSATopKBackend.SGL_KERNEL
        backend_value = backend.value
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                mock.patch.object(
                    backend, "is_sgl_kernel", wraps=backend.is_sgl_kernel
                ) as is_sgl_kernel,
                mock.patch.object(
                    type(backend),
                    "value",
                    new_callable=mock.PropertyMock,
                    return_value=backend_value,
                    create=True,
                ) as get_backend_value,
                mock.patch.object(
                    dsa_topk_backend.envs.SGLANG_OPT_USE_TOPK_V2,
                    "get",
                    return_value=enabled,
                ) as get_topk_v2,
            ):
                self.assertIs(backend.should_use_topk_v2(), enabled)
                is_sgl_kernel.assert_called_once_with()
                get_backend_value.assert_not_called()
                get_topk_v2.assert_called_once_with()

    def test_provider_matches_runtime_topk_v2_selection(self):
        for target in dsa_topk_backend.DSATopKBackend:
            for draft in (None, *dsa_topk_backend.DSATopKBackend):
                for enabled in (False, True):
                    with (
                        self.subTest(target=target, draft=draft, enabled=enabled),
                        mock.patch.object(
                            dsa_topk_backend.envs.SGLANG_OPT_USE_TOPK_V2,
                            "get",
                            return_value=enabled,
                        ),
                    ):
                        runtime = target.should_use_topk_v2() or (
                            draft is not None and draft.should_use_topk_v2()
                        )
                        self.assertEqual(
                            bool(
                                self._builders(
                                    target=target.value,
                                    spec=draft.value if draft else None,
                                    topk_v2=enabled,
                                )
                            ),
                            runtime,
                        )

    def _builders(self, *, dsa=True, target="sgl-kernel", spec=None, topk_v2=True):
        with (
            mock.patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=dsa
            ),
            mock.patch.object(
                dsa_topk_backend,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(dsa_topk_backend=target)
                ),
            ),
            mock.patch.object(
                dsa_topk_backend,
                "get_spec",
                return_value=SimpleNamespace(
                    speculative_algorithm=spec and "EAGLE",
                    speculative_dsa_topk_backend=spec or "sgl-kernel",
                ),
            ),
            mock.patch.object(
                dsa_topk_backend.envs.SGLANG_OPT_USE_TOPK_V2,
                "get",
                return_value=topk_v2,
            ),
        ):
            return dsa_topk_backend.dsa_topk_jit_prewarm_builders(_INPUTS)

    def test_builds_default_topk_v2_for_sgl_kernel_dsa(self):
        from sglang.kernels.ops.attention.dsv4.topk import _jit_topk_v2_module

        self.assertEqual(self._builders(), [_jit_topk_v2_module])
        self.assertEqual(
            self._builders(target="torch", spec="sgl-kernel"), [_jit_topk_v2_module]
        )

    def test_skips_other_models_backends_and_topk_v1(self):
        self.assertEqual(self._builders(dsa=False), [])
        self.assertEqual(self._builders(target="torch"), [])
        self.assertEqual(self._builders(target="torch", spec="flashinfer"), [])
        self.assertEqual(self._builders(topk_v2=False), [])


if __name__ == "__main__":
    unittest.main()
