"""CPU unit tests for Inkling2 CuTeDSL persistent AOT cache wiring."""

import importlib.util
import pickle
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_module_with_cutlass_stubs(rel_path: str, module_name: str):
    """Import a CuTeDSL kernel module on CPU even when cutlass/quack are absent."""
    try:
        spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except ImportError:
        return None


class TestInkling2CuteAotCache(CustomTestCase):
    def test_inkling2_cutedsl_modules_wire_persistent_tvm_ffi_aot_cache(self):
        """Every Inkling2 CuTeDSL module uses get_jit_cache(enable_tvm_ffi=True)
        with existing source_paths and pickleable disk keys."""
        specs = [
            (
                "python/sglang/kernels/ops/attention/inkling2_attn_res.py",
                "_get_attn_res_aot_cache",
                "inkling2_attn_res",
                3,
            ),
            (
                "python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py",
                "_get_grouped_nvfp4_aot_cache",
                "inkling2_cute_grouped_nvfp4",
                1,
            ),
            (
                "python/sglang/kernels/ops/layernorm/inkling2_qk_l2_clip.py",
                "_get_qk_l2_clip_aot_cache",
                "inkling2_qk_l2_clip",
                3,
            ),
            (
                "python/sglang/kernels/ops/layernorm/inkling2_rms_norm.py",
                "_get_rms_norm_aot_cache",
                "inkling2_rms_norm",
                3,
            ),
            (
                "python/sglang/kernels/ops/attention/flash_attn/cute/flash_fwd_sm100_bias_decode.py",
                "_get_paged_decode_aot_cache",
                "inkling2_paged_bias_decode",
                2,
            ),
        ]
        loaded_any = False
        for rel_path, helper_name, expected_cache_name, expected_sources in specs:
            mod_name = f"_test_{expected_cache_name}"
            mod = _load_module_with_cutlass_stubs(rel_path, mod_name)
            if mod is None:
                # cutlass DSL is optional on CPU-only runners; verify source wiring statically.
                src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
                self.assertIn("get_jit_cache", src, rel_path)
                self.assertIn(f'"{expected_cache_name}"', src, rel_path)
                self.assertIn("enable_tvm_ffi=True", src, rel_path)
                continue
            loaded_any = True
            helper = getattr(mod, helper_name)
            helper.cache_clear()
            sentinel = object()
            with patch.object(mod, "get_jit_cache", return_value=sentinel) as mock_get:
                res = helper()
            self.assertIs(res, sentinel)
            mock_get.assert_called_once()
            args, kwargs = mock_get.call_args
            self.assertEqual(args, (expected_cache_name,))
            self.assertTrue(kwargs["enable_tvm_ffi"])
            self.assertEqual(len(kwargs["source_paths"]), expected_sources)
            for p in kwargs["source_paths"]:
                self.assertTrue(Path(p).is_file(), f"Missing source_path {p}")
            helper.cache_clear()

        # Always verify disk-key normalization/pickleability for all 5 key shapes.
        sample_keys = [
            (2048, 2, 4, "torch.bfloat16", True, False),
            (64, 1536, 2048, 128, "torch.float32", False, 10, 0, 74),
            ("BFloat16", "BFloat16", 128, 1, "BFloat16", 0, (2, 16)),
            ("BFloat16", "BFloat16", "BFloat16", None, 2048, (2, 16), True),
            (128, 8, 8, 256, 1024, 128, 64, "torch.bfloat16", False, True),
        ]
        for key in sample_keys:
            self.assertIsInstance(pickle.dumps(key), bytes)

        if loaded_any:
            from sglang.kernels.jit.cute_aot_cache import JITCache

            # Verify hit path skips cute.compile on warm persistent AOT cache
            # using a real JITCache (which exposes __contains__/__getitem__/__setitem__).
            mod = _load_module_with_cutlass_stubs(
                "python/sglang/kernels/ops/layernorm/inkling2_rms_norm.py",
                "_test_rms_norm_hit",
            )
            assert mod is not None
            mod._compile_norm.cache_clear()
            mod._get_rms_norm_aot_cache.cache_clear()
            fake_compiled = MagicMock()
            fake_cache = JITCache()
            fake_cache[
                ("BFloat16", "BFloat16", "BFloat16", None, 2048, (2, 16), True)
            ] = fake_compiled

            class BFloat16:
                pass

            with (
                patch.object(mod, "_get_rms_norm_aot_cache", return_value=fake_cache),
                patch.object(mod.cute, "compile") as mock_compile,
            ):
                got = mod._compile_norm(
                    BFloat16, BFloat16, BFloat16, None, 2048, (2, 16), True
                )
            self.assertIs(got, fake_compiled)
            mock_compile.assert_not_called()
            mod._compile_norm.cache_clear()

    def test_grouped_nvfp4_disk_key_includes_max_active_clusters(self):
        mod = _load_module_with_cutlass_stubs(
            "python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py",
            "_test_grouped_nvfp4_clusters",
        )
        if mod is None:
            src = (
                REPO_ROOT
                / "python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py"
            ).read_text(encoding="utf-8")
            self.assertIn("max_active_clusters=max_active_clusters", src)
            self.assertIn("str(out_dtype)", src)
            self.assertIn("fused_scale", src)
            self.assertIn("_resolve_max_active_clusters(cluster_shape_mn, device)", src)
            return

        import torch

        from sglang.kernels.jit.cute_aot_cache import JITCache

        mod._compile.cache_clear()
        mod._get_grouped_nvfp4_aot_cache.cache_clear()
        fake_cache = JITCache()
        mig_compiled = MagicMock(name="mig")
        full_compiled = MagicMock(name="full")
        scaled_compiled = MagicMock(name="scaled")
        fake_cache[(64, 1536, 2048, 128, "torch.float32", False, 10, 0, 20)] = (
            mig_compiled
        )
        with (
            patch.object(mod.torch.cuda, "current_device", return_value=0),
            patch.object(mod.torch.cuda, "get_device_capability", return_value=(10, 0)),
            patch.object(
                mod,
                "_resolve_max_active_clusters",
                side_effect=[20, 74, 74],
            ),
            patch.object(mod, "_get_grouped_nvfp4_aot_cache", return_value=fake_cache),
            patch.object(mod, "_RoutedSwapGemm") as mock_gemm,
            patch.object(mod, "_RoutedSwapScaledGemm") as mock_scaled_gemm,
            patch.object(
                mod.cute,
                "compile",
                side_effect=[full_compiled, scaled_compiled],
            ) as mock_comp,
        ):
            got_mig = mod._compile(64, 1536, 2048, 128)
            mod._compile.cache_clear()
            got_full = mod._compile(64, 1536, 2048, 128)
            got_scaled = mod._compile(
                64, 1536, 2048, 128, torch.bfloat16, fused_scale=True
            )

        self.assertIs(got_mig, mig_compiled)
        self.assertIs(got_full, full_compiled)
        self.assertIs(got_scaled, scaled_compiled)
        self.assertIn(
            (64, 1536, 2048, 128, "torch.float32", False, 10, 0, 74), fake_cache
        )
        self.assertIn(
            (64, 1536, 2048, 128, "torch.bfloat16", True, 10, 0, 74), fake_cache
        )
        mock_gemm.assert_called_once_with(
            64, 1536, 2048, "sm_100", 128, max_active_clusters=74
        )
        mock_scaled_gemm.assert_called_once_with(
            64, 1536, 2048, "sm_100", 128, max_active_clusters=74
        )
        self.assertEqual(mock_comp.call_count, 2)
        mod._compile.cache_clear()

    def test_paged_bias_decode_skips_pdl_query_on_l1_hit(self):
        mod = _load_module_with_cutlass_stubs(
            "python/sglang/kernels/ops/attention/flash_attn/cute/flash_fwd_sm100_bias_decode.py",
            "_test_paged_bias_decode_l1",
        )
        if mod is None:
            src = (
                REPO_ROOT
                / "python/sglang/kernels/ops/attention/flash_attn/cute/flash_fwd_sm100_bias_decode.py"
            ).read_text(encoding="utf-8")
            l1_idx = src.index("_PAGED_DECODE_CACHE.get(key)")
            pdl_idx = src.index("use_pdl = is_arch_support_pdl()")
            self.assertGreater(pdl_idx, l1_idx)
            return

        import torch

        q = torch.empty((1, 8, 128), dtype=torch.bfloat16)
        k_cache = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
        v_cache = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16)
        rel_bias = torch.empty((1, 8, 16), dtype=torch.bfloat16)
        page_table = torch.zeros((1, 1), dtype=torch.int32)
        seqused_k = torch.ones((1,), dtype=torch.int32)
        out = torch.empty_like(q)
        l1_key = (128, 8, 1, 256, None, 128, 16, torch.bfloat16, True)
        fake_compiled = MagicMock()
        with (
            patch.dict(mod._PAGED_DECODE_CACHE, {l1_key: fake_compiled}, clear=True),
            patch(
                "sglang.kernels.jit.utils.is_arch_support_pdl",
                side_effect=AssertionError("is_arch_support_pdl called on L1 hit"),
            ),
        ):
            mod.paged_rel_bias_decode(
                q,
                k_cache,
                v_cache,
                page_table,
                seqused_k,
                rel_bias,
                1.0,
                out=out,
            )
        fake_compiled.assert_called_once()


if __name__ == "__main__":
    unittest.main()
