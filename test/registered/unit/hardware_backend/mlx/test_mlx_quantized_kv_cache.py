"""Unit and integration tests for MLX group-quantized KV cache (mlx_q8 / mlx_q4)."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups import kv_cache_hook
from sglang.srt.arg_groups.choices import (
    BUILT_IN_KV_CACHE_DTYPES,
    KV_CACHE_DTYPE_CHOICES,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=6, suite="extra-unit-test-mlx")

_IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
_HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)
_SKIP_REASON = "Apple-Silicon-only test (requires Darwin/arm64 + mlx + mlx_lm)"

if _HAS_MLX:
    import gc

    import mlx.core as mx
    import torch
    from mlx import nn
    from mlx_lm.models import llama
    from mlx_lm.models.base import scaled_dot_product_attention as mlx_lm_sdpa

    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.mlx.aot import (
        MlxAOTKernelContext,
        MlxAOTKernelSet,
        MlxAOTPagedDecodeKernel,
        MlxAOTRoPEKernel,
    )
    from sglang.srt.hardware_backend.mlx.kv_cache import (
        BatchedDecodeContext,
        ContiguousAttentionKVCache,
        MlxAttentionKVPool,
        MLXAttentionWrapper,
        MlxModelCacheLayout,
        PoolBackedAttentionKVCache,
        WindowedAttentionKVCache,
        clear_context,
        find_attention_layers,
        get_layer_window_sizes,
        patch_model_attention,
        set_context,
    )
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
    from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


def _resolve_local_qwen3_4bit() -> str | None:
    env_dir = os.environ.get("SGLANG_MLX_TEST_MODEL_DIR")
    if env_dir and os.path.isfile(os.path.join(env_dir, "config.json")):
        return env_dir
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

        return snapshot_download("mlx-community/Qwen3-0.6B-4bit", local_files_only=True)
    except (
        ImportError,
        OSError,
        HFValidationError,
        LocalEntryNotFoundError,
        ValueError,
    ):
        return None


def _make_tiny_llama_model(
    *,
    head_dim: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_layers: int = 2,
    dtype=None,
    with_sinks: bool = False,
):
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=num_heads * head_dim,
            num_hidden_layers=num_layers,
            intermediate_size=num_heads * head_dim * 2,
            num_attention_heads=num_heads,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=head_dim,
            num_key_value_heads=num_kv_heads,
        )
    )
    if dtype is not None:
        model.set_dtype(dtype)
    if with_sinks:
        for layer in model.model.layers:
            layer.self_attn.sinks = mx.zeros((num_heads,), dtype=mx.float32)
    return model


class TestMlxQuantizedKVCacheCapabilityContract(CustomTestCase):
    """Seam 1: CLI choices, startup capability contract, and runner validation."""

    def _write_hf_config(self, config_dict: dict) -> str:
        model_dir = tempfile.mkdtemp(prefix="mlx_qkv_cfg_")
        self.addCleanup(shutil.rmtree, model_dir, ignore_errors=True)
        with open(os.path.join(model_dir, "config.json"), "w") as handle:
            json.dump(config_dict, handle)
        return model_dir

    def test_kv_cache_dtype_choices_include_mlx_presets(self):
        for dtype in ("mlx_q8", "mlx_q4"):
            self.assertIn(dtype, BUILT_IN_KV_CACHE_DTYPES)
            self.assertIn(dtype, KV_CACHE_DTYPE_CHOICES)
            args = ServerArgs(model_path="dummy", kv_cache_dtype=dtype)
            self.assertEqual(args.kv_cache_dtype, dtype)

    def test_capability_contract_rejects_non_mlx_backends(self):
        handle = kv_cache_hook.handle_mlx_quantized_kv_cache_compatibility
        model_cfg = SimpleNamespace(
            head_dim=64,
            has_attention_sinks=False,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            hf_text_config=SimpleNamespace(),
        )

        for dtype in ("mlx_q8", "mlx_q4"):
            with self.subTest(dtype=dtype, case="non_mps"):
                args = ServerArgs(model_path="dummy", kv_cache_dtype=dtype)
                with (
                    mock.patch("sglang.srt.utils.device.is_mps", return_value=False),
                    mock.patch(
                        "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                        return_value=True,
                    ),
                    mock.patch.object(
                        kv_cache_hook, "model_config_of", return_value=model_cfg
                    ),
                    self.assertRaisesRegex(ValueError, "MLX"),
                ):
                    handle(args)

            with self.subTest(dtype=dtype, case="mps_without_mlx"):
                args = ServerArgs(model_path="dummy", kv_cache_dtype=dtype)
                with (
                    mock.patch("sglang.srt.utils.device.is_mps", return_value=True),
                    mock.patch(
                        "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                        return_value=False,
                    ),
                    mock.patch.object(
                        kv_cache_hook, "model_config_of", return_value=model_cfg
                    ),
                    self.assertRaisesRegex(ValueError, "MLX"),
                ):
                    handle(args)

            with self.subTest(dtype=dtype, case="explicit_cuda_device"):
                args = ServerArgs(
                    model_path="dummy", device="cuda", kv_cache_dtype=dtype
                )
                with (
                    mock.patch("sglang.srt.utils.device.is_mps", return_value=True),
                    mock.patch(
                        "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                        return_value=True,
                    ),
                    mock.patch.object(
                        kv_cache_hook, "model_config_of", return_value=model_cfg
                    ),
                    self.assertRaisesRegex(ValueError, "MLX"),
                ):
                    handle(args)

    def test_capability_contract_rejects_unaligned_head_dim_and_sinks(self):
        handle = kv_cache_hook.handle_mlx_quantized_kv_cache_compatibility

        for bad_head_dim in (32, 96, 0, None):
            args = ServerArgs(model_path="dummy", device="mps", kv_cache_dtype="mlx_q8")
            bad_cfg = SimpleNamespace(
                head_dim=bad_head_dim,
                has_attention_sinks=False,
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
                hf_text_config=SimpleNamespace(),
            )
            with (
                mock.patch("sglang.srt.utils.device.is_mps", return_value=True),
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                    return_value=True,
                ),
                mock.patch.object(
                    kv_cache_hook, "model_config_of", return_value=bad_cfg
                ),
                self.assertRaisesRegex(ValueError, "head_dim"),
            ):
                handle(args)

        sink_configs = [
            SimpleNamespace(
                head_dim=64,
                has_attention_sinks=True,
                hf_config=SimpleNamespace(architectures=["GptOssForCausalLM"]),
                hf_text_config=SimpleNamespace(),
            ),
            SimpleNamespace(
                head_dim=64,
                has_attention_sinks=False,
                hf_config=SimpleNamespace(
                    architectures=["LlamaForCausalLM"], num_sinks=1
                ),
                hf_text_config=SimpleNamespace(),
            ),
            SimpleNamespace(
                head_dim=64,
                has_attention_sinks=False,
                hf_config=SimpleNamespace(
                    architectures=["LlamaForCausalLM"], attention_sinks=True
                ),
                hf_text_config=SimpleNamespace(),
            ),
        ]
        for bad_cfg in sink_configs:
            args = ServerArgs(model_path="dummy", device="mps", kv_cache_dtype="mlx_q4")
            with (
                mock.patch("sglang.srt.utils.device.is_mps", return_value=True),
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                    return_value=True,
                ),
                mock.patch.object(
                    kv_cache_hook, "model_config_of", return_value=bad_cfg
                ),
                self.assertRaisesRegex(ValueError, "sink"),
            ):
                handle(args)

    def test_pipeline_runs_mlx_quantized_kv_compatibility_hook(self):
        valid_dir = self._write_hf_config(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "head_dim": 64,
                "vocab_size": 128,
                "max_position_embeddings": 2048,
            }
        )
        unaligned_dir = self._write_hf_config(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 192,
                "intermediate_size": 384,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "head_dim": 96,
                "vocab_size": 128,
                "max_position_embeddings": 2048,
            }
        )
        with (
            mock.patch("sglang.srt.utils.device.is_mps", return_value=True),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.runtime.use_mlx", return_value=True
            ),
            mock.patch(
                "sglang.srt.arg_groups.platform_hook.use_mlx", return_value=True
            ),
            mock.patch("sglang.srt.server_args.use_mlx", return_value=True),
        ):
            ServerArgs(
                model_path=valid_dir, device="mps", kv_cache_dtype="mlx_q8"
            ).resolve_once()
            with self.assertRaisesRegex(ValueError, "head_dim"):
                ServerArgs(
                    model_path=unaligned_dir, device="mps", kv_cache_dtype="mlx_q4"
                ).resolve_once()

    @unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
    def test_tp_worker_forwards_kv_cache_dtype_to_mlx_runner(self):
        worker = object.__new__(MlxTpModelWorker)
        worker.model_config = SimpleNamespace()
        worker.gpu_id = 0
        worker.nccl_port = 0
        worker.server_args = ServerArgs(
            model_path="dummy", device="mps", kv_cache_dtype="mlx_q8"
        )
        worker.is_draft_worker = False
        worker.req_to_token_pool = None
        worker.token_to_kv_pool_allocator = None
        worker.memory_pool_config = None

        captured = {}

        def fake_runner(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(pool_size=512)

        with (
            get_context().override_server_args(
                model_path="dummy",
                device="mps",
                kv_cache_dtype="mlx_q8",
                max_total_tokens=None,
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner.MlxModelRunner",
                side_effect=fake_runner,
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner_stub.MlxModelRunnerStub",
                return_value=SimpleNamespace(),
            ),
        ):
            worker._init_model_runner()

        self.assertEqual(captured.get("kv_cache_dtype"), "mlx_q8")

    @unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
    def test_mlx_model_runner_validates_kv_cache_dtype_and_model_caps(self):
        model_dir = self._write_hf_config({"architectures": ["LlamaForCausalLM"]})
        with (
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner.resolve_model_directory",
                return_value=model_dir,
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner.ensure_remote_code_allowed"
            ),
        ):
            with self.assertRaisesRegex(ValueError, "kv_cache_dtype"):
                MlxModelRunner(
                    model_path=model_dir, kv_cache_dtype="fp8_e4m3", pool_size=64
                )

            unaligned_model = _make_tiny_llama_model(head_dim=32, dtype=mx.float16)
            with (
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.model_runner.mlx_lm_load",
                    return_value=(unaligned_model, None, {}),
                ),
                self.assertRaisesRegex(ValueError, "64"),
            ):
                MlxModelRunner(
                    model_path=model_dir, kv_cache_dtype="mlx_q8", pool_size=64
                )

            sinks_model = _make_tiny_llama_model(
                head_dim=64, dtype=mx.float16, with_sinks=True
            )
            with (
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.model_runner.mlx_lm_load",
                    return_value=(sinks_model, None, {}),
                ),
                self.assertRaisesRegex(ValueError, "sink"),
            ):
                MlxModelRunner(
                    model_path=model_dir, kv_cache_dtype="mlx_q4", pool_size=64
                )

            for dtype_name, expected_bits in (("mlx_q8", 8), ("mlx_q4", 4)):
                valid_model = _make_tiny_llama_model(head_dim=64, dtype=mx.float16)
                with mock.patch(
                    "sglang.srt.hardware_backend.mlx.model_runner.mlx_lm_load",
                    return_value=(valid_model, None, {}),
                ):
                    runner = MlxModelRunner(
                        model_path=model_dir, kv_cache_dtype=dtype_name, pool_size=64
                    )
                self.assertEqual(runner._kv_quant_bits, expected_bits)
                self.assertEqual(runner._kv_quant_group_size, 64)


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxQuantizedKVPoolAndAutoSizing(CustomTestCase):
    """Seam 2: MlxAttentionKVPool quantized layout, zero-requant round-trip, and budget sizing."""

    def test_unquantized_pool_preserves_legacy_contract(self):
        pool = MlxAttentionKVPool(
            pool_size=8, num_layers=2, n_kv_heads=2, head_dim=64, dtype=mx.float16
        )
        self.assertFalse(pool.is_quantized)
        self.assertEqual(len(pool.all_buffers()), 4)
        self.assertEqual(
            MlxAttentionKVPool.bytes_per_layer_slot(2, 64, mx.float16),
            2 * 2 * 64 * 2,
        )

    def test_quantized_pool_rejects_invalid_bits_or_unaligned_head_dim(self):
        with self.assertRaises(ValueError):
            MlxAttentionKVPool(
                pool_size=8, num_layers=1, n_kv_heads=2, head_dim=64, quant_bits=2
            )
        with self.assertRaises(ValueError):
            MlxAttentionKVPool(
                pool_size=8,
                num_layers=1,
                n_kv_heads=2,
                head_dim=96,
                quant_bits=8,
                quant_group_size=64,
            )

    def test_quantized_pool_layout_and_exact_roundtrip_without_requantization(self):
        mx.random.seed(0)
        for bits, expected_packed_dim in ((8, 32), (4, 16)):
            with self.subTest(bits=bits):
                pool = MlxAttentionKVPool(
                    pool_size=10,
                    num_layers=2,
                    n_kv_heads=4,
                    head_dim=128,
                    dtype=mx.bfloat16,
                    quant_bits=bits,
                    quant_group_size=64,
                )
                self.assertTrue(pool.is_quantized)
                self.assertEqual(len(pool.all_buffers()), 2 * 6)
                for l_idx in range(2):
                    self.assertEqual(pool.k_buffer[l_idx].dtype, mx.uint32)
                    self.assertEqual(
                        pool.k_buffer[l_idx].shape, (10, 4, expected_packed_dim)
                    )
                    self.assertEqual(pool.v_buffer[l_idx].dtype, mx.uint32)
                    self.assertEqual(
                        pool.v_buffer[l_idx].shape, (10, 4, expected_packed_dim)
                    )
                    for meta_buf in (
                        pool.k_scales[l_idx],
                        pool.k_biases[l_idx],
                        pool.v_scales[l_idx],
                        pool.v_biases[l_idx],
                    ):
                        self.assertEqual(meta_buf.dtype, mx.bfloat16)
                        self.assertEqual(meta_buf.shape, (10, 4, 2))

                k_raw = mx.random.normal((2, 3, 4, 128)).astype(mx.bfloat16)
                v_raw = mx.random.normal((2, 3, 4, 128)).astype(mx.bfloat16)
                k_q_all = mx.quantize(k_raw, group_size=64, bits=bits)
                v_q_all = mx.quantize(v_raw, group_size=64, bits=bits)
                slots = mx.array([2, 5, 7], dtype=mx.int32)
                pool.set_kv_all_layers(slots, k_q_all, v_q_all)
                mx.eval(*pool.all_buffers())

                for l_idx in range(2):
                    got_k, got_v = pool.get_kv(l_idx, slots)
                    for idx in range(3):
                        self.assertTrue(mx.array_equal(got_k[idx], k_q_all[idx][l_idx]))
                        self.assertTrue(mx.array_equal(got_v[idx], v_q_all[idx][l_idx]))

                pool.clear()
                mx.eval(*pool.all_buffers())
                for buf in pool.all_buffers():
                    self.assertEqual(mx.sum(mx.abs(buf.astype(mx.float32))).item(), 0.0)

    def test_bytes_per_layer_slot_and_runner_pool_auto_sizing(self):
        b_fp16 = MlxAttentionKVPool.bytes_per_layer_slot(
            8, 128, mx.float16, quant_bits=None
        )
        b_q8 = MlxAttentionKVPool.bytes_per_layer_slot(
            8, 128, mx.float16, quant_bits=8, quant_group_size=64
        )
        b_q4 = MlxAttentionKVPool.bytes_per_layer_slot(
            8, 128, mx.float16, quant_bits=4, quant_group_size=64
        )
        self.assertEqual(b_fp16, 4096)
        self.assertEqual(b_q8, 2176)
        self.assertEqual(b_q4, 1152)
        self.assertAlmostEqual(b_fp16 / b_q8, 4096 / 2176, places=4)
        self.assertAlmostEqual(b_fp16 / b_q4, 4096 / 1152, places=4)

        model = _make_tiny_llama_model(
            head_dim=128, num_heads=16, num_kv_heads=8, num_layers=2, dtype=mx.float16
        )
        layers, attrs = find_attention_layers(model)

        def sized_for(quant_bits):
            runner = MlxModelRunner.__new__(MlxModelRunner)
            runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
                layers, attrs
            )
            runner._mem_fraction_static = 0.8
            runner._kv_quant_bits = quant_bits
            runner._kv_quant_group_size = 64
            runner.disable_radix_cache = False
            runner.model = model
            return runner

        vm = SimpleNamespace(available=16 * 1024**3)
        dev_info = {"max_recommended_working_set_size": 16 * 1024**3}
        with (
            mock.patch("psutil.virtual_memory", return_value=vm),
            mock.patch("mlx.core.device_info", return_value=dev_info),
            mock.patch("mlx.core.get_active_memory", return_value=1 * 1024**3),
        ):
            fp_size = sized_for(None)._compute_pool_size(None)
            q8_size = sized_for(8)._compute_pool_size(None)
            q4_size = sized_for(4)._compute_pool_size(None)

        self.assertGreater(q8_size / fp_size, 1.85)
        self.assertLess(q8_size / fp_size, 1.91)
        self.assertGreater(q4_size / fp_size, 3.52)
        self.assertLess(q4_size / fp_size, 3.60)

        r_q4 = sized_for(4)
        r_q4._pool_size = 64
        r_q4.init_cache_pools(None)
        self.assertIsNotNone(r_q4._attention_kv_pool)
        self.assertTrue(r_q4._attention_kv_pool.is_quantized)
        self.assertEqual(r_q4._attention_kv_pool.quant_bits, 4)
        self.assertEqual(r_q4._attention_kv_pool.pool_size, 65)
        self.assertEqual(r_q4._attention_kv_pool.k_buffer[0].shape, (65, 8, 16))
        self.assertEqual(r_q4._attention_kv_pool.k_scales[0].shape, (65, 8, 2))


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxQuantizedPerRequestCachesAndPoolSync(CustomTestCase):
    """Seam 3: Quantized per-request caches, .bits guard, reclamation, and zero-requant pool sync."""

    def test_unquantized_caches_never_expose_bits_attribute(self):
        unquant_pool = MlxAttentionKVPool(
            pool_size=4, num_layers=1, n_kv_heads=2, head_dim=64, dtype=mx.float16
        )
        c_cont = ContiguousAttentionKVCache(max_seq_len=16)
        c_win = WindowedAttentionKVCache(window=4)
        c_pool = PoolBackedAttentionKVCache(
            unquant_pool, 0, mx.array([1, 2], dtype=mx.int32), 2
        )
        for cache in (c_cont, c_win, c_pool):
            self.assertFalse(hasattr(cache, "bits"))
            self.assertFalse(hasattr(cache, "group_size"))

        quant_pool = MlxAttentionKVPool(
            pool_size=4,
            num_layers=1,
            n_kv_heads=2,
            head_dim=64,
            dtype=mx.float16,
            quant_bits=4,
            quant_group_size=64,
        )
        q_cont = ContiguousAttentionKVCache(
            max_seq_len=16, quant_bits=4, quant_group_size=64
        )
        q_win = WindowedAttentionKVCache(window=4, quant_bits=4, quant_group_size=64)
        q_pool = PoolBackedAttentionKVCache(
            quant_pool, 0, mx.array([1, 2], dtype=mx.int32), 2
        )
        for cache in (q_cont, q_win, q_pool):
            self.assertTrue(hasattr(cache, "bits"))
            self.assertEqual(cache.bits, 4)
            self.assertEqual(cache.group_size, 64)

    def test_contiguous_quantized_cache_growth_and_oversized_buffer_reclamation(self):
        mx.random.seed(1)
        for bits in (8, 4):
            with self.subTest(bits=bits):
                cache = ContiguousAttentionKVCache(
                    max_seq_len=4, quant_bits=bits, quant_group_size=64
                )
                k1 = mx.random.normal((1, 2, 3, 64)).astype(mx.float16)
                v1 = mx.random.normal((1, 2, 3, 64)).astype(mx.float16)
                out_k1, out_v1 = cache.update_and_fetch(k1, v1)
                self.assertIsInstance(out_k1, tuple)
                self.assertEqual(len(out_k1), 3)
                self.assertEqual(len(cache.state), 2)
                self.assertEqual(len(MlxModelRunner._cache_arrays(cache)), 6)

                ref_k1 = mx.quantize(k1, group_size=64, bits=bits)
                ref_v1 = mx.quantize(v1, group_size=64, bits=bits)
                mx.eval(*out_k1, *out_v1, *ref_k1, *ref_v1)
                for idx in range(3):
                    self.assertTrue(mx.array_equal(out_k1[idx], ref_k1[idx]))
                    self.assertTrue(mx.array_equal(out_v1[idx], ref_v1[idx]))

                # Normal reset without growth retains buffers
                cache.reset()
                self.assertEqual(cache.offset, 0)
                self.assertIsNotNone(cache.keys)
                self.assertEqual(cache.max_seq_len, 4)

                # Growth past initial max_seq_len=4
                k_big = mx.random.normal((1, 2, 6, 64)).astype(mx.float16)
                v_big = mx.random.normal((1, 2, 6, 64)).astype(mx.float16)
                cache.update_and_fetch(k_big, v_big)
                k_tok = mx.random.normal((1, 2, 1, 64)).astype(mx.float16)
                v_tok = mx.random.normal((1, 2, 1, 64)).astype(mx.float16)
                cache.write_token(k_tok, v_tok)
                self.assertEqual(cache.offset, 7)
                self.assertEqual(cache.max_seq_len, 8)
                got_k, got_v = cache.get_kv(window=3)
                ref_full_k = mx.quantize(
                    mx.concatenate([k_big, k_tok], axis=2)[:, :, -3:, :],
                    group_size=64,
                    bits=bits,
                )
                mx.eval(*got_k, *got_v, *ref_full_k)
                for idx in range(3):
                    self.assertTrue(mx.array_equal(got_k[idx], ref_full_k[idx]))

                # Reset after growth must drop swollen buffers
                cache.reset()
                self.assertEqual(cache.offset, 0)
                self.assertIsNone(cache.keys)
                self.assertIsNone(cache.values)
                self.assertEqual(cache.max_seq_len, 4)

        # Unquantized cache also reclaims oversized buffers on reset()
        unquant_cache = ContiguousAttentionKVCache(max_seq_len=4)
        unquant_cache.update_and_fetch(
            mx.zeros((1, 2, 6, 64), dtype=mx.float16),
            mx.zeros((1, 2, 6, 64), dtype=mx.float16),
        )
        self.assertEqual(unquant_cache.max_seq_len, 8)
        unquant_cache.reset()
        self.assertIsNone(unquant_cache.keys)
        self.assertIsNone(unquant_cache.values)
        self.assertEqual(unquant_cache.max_seq_len, 4)

    def test_windowed_quantized_cache_matches_contiguous_trailing_slice(self):
        mx.random.seed(2)
        window = 4
        for bits in (8, 4):
            with self.subTest(bits=bits):
                full = ContiguousAttentionKVCache(
                    max_seq_len=64, quant_bits=bits, quant_group_size=64
                )
                win = WindowedAttentionKVCache(
                    window=window, quant_bits=bits, quant_group_size=64
                )
                for chunk_len in (3, 4, 2):
                    k = mx.random.normal((1, 2, chunk_len, 64)).astype(mx.float16)
                    v = mx.random.normal((1, 2, chunk_len, 64)).astype(mx.float16)
                    fk, fv = full.update_and_fetch(k, v)
                    wk, wv = win.update_and_fetch(k, v)
                    mx.eval(*fk, *fv, *wk, *wv)
                    width = wk[0].shape[2]
                    for idx in range(3):
                        self.assertTrue(
                            mx.array_equal(wk[idx], fk[idx][:, :, -width:, :])
                        )
                        self.assertTrue(
                            mx.array_equal(wv[idx], fv[idx][:, :, -width:, :])
                        )
                for _ in range(5):
                    k1 = mx.random.normal((1, 2, 1, 64)).astype(mx.float16)
                    v1 = mx.random.normal((1, 2, 1, 64)).astype(mx.float16)
                    full.write_token(k1, v1)
                    win.write_token(k1, v1)
                    fk, fv = full.get_kv(window=window)
                    wk, wv = win.get_kv(window=window)
                    mx.eval(*fk, *fv, *wk, *wv)
                    for idx in range(3):
                        self.assertTrue(mx.array_equal(wk[idx], fk[idx]))
                        self.assertTrue(mx.array_equal(wv[idx], fv[idx]))
                    self.assertLessEqual(win.keys[0].shape[2], 2 * window)

    def test_pool_backed_and_runner_sync_preserve_quantized_tuples_without_requant(
        self,
    ):
        mx.random.seed(3)
        for bits in (8, 4):
            with self.subTest(bits=bits):
                pool = MlxAttentionKVPool(
                    pool_size=16,
                    num_layers=2,
                    n_kv_heads=2,
                    head_dim=64,
                    dtype=mx.float16,
                    quant_bits=bits,
                    quant_group_size=64,
                )
                model = _make_tiny_llama_model(
                    head_dim=64,
                    num_heads=4,
                    num_kv_heads=2,
                    num_layers=2,
                    dtype=mx.float16,
                )
                patch_model_attention(model)
                layers, attrs = find_attention_layers(model)

                runner = MlxModelRunner.__new__(MlxModelRunner)
                runner.model = model
                runner.disable_radix_cache = False
                runner._kv_cache_dtype = f"mlx_q{bits}"
                runner._kv_quant_bits = bits
                runner._kv_quant_group_size = 64
                runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
                    layers, attrs, layer_window_sizes=get_layer_window_sizes(model)
                )
                runner._max_seq_len = 32
                runner._cache_pool = []
                runner._req_caches = {}
                runner._req_token_ids = {}
                runner._req_sampling = {}
                runner._req_pool_idx = {}
                runner._req_synced_offset = {}
                runner._req_kv_info = {}
                runner._req_owned_len = {}
                runner._attention_kv_pool = pool
                runner._req_to_token_pool = ReqToTokenPool(
                    size=4, row_width=32, device="cpu", enable_memory_saver=False
                )
                runner._aot_kernels = runner._build_aot_kernels()

                # Prefill + sync to pool
                k_prefix = mx.random.normal((2, 3, 2, 64)).astype(mx.float16)
                v_prefix = mx.random.normal((2, 3, 2, 64)).astype(mx.float16)
                cont_caches = runner._acquire_cache()
                for l_idx in range(2):
                    cont_caches[l_idx].update_and_fetch(
                        k_prefix[l_idx : l_idx + 1].transpose(0, 2, 1, 3),
                        v_prefix[l_idx : l_idx + 1].transpose(0, 2, 1, 3),
                    )
                slots = [1, 2, 3]
                runner._sync_new_kv_to_pool(cont_caches, 0, slots)
                mx.eval(*pool.all_buffers())

                # PoolBackedAttentionKVCache gather + materialize without mx.quantize on prefix
                pbc_list = runner._cache_with_pool_backed_attention(slots, 3)
                k_suffix = mx.random.normal((1, 2, 2, 64)).astype(mx.float16)
                v_suffix = mx.random.normal((1, 2, 2, 64)).astype(mx.float16)
                for l_idx in range(2):
                    out_k, out_v = pbc_list[l_idx].update_and_fetch(k_suffix, v_suffix)
                    self.assertEqual(len(out_k), 3)
                    pool_k, pool_v = pool.get_kv(l_idx, mx.array(slots, dtype=mx.int32))
                    mx.eval(*out_k, *out_v, *pool_k, *pool_v)
                    for idx in range(3):
                        self.assertTrue(
                            mx.array_equal(
                                out_k[idx][0, :, :3, :], pool_k[idx].transpose(1, 0, 2)
                            )
                        )
                        self.assertTrue(
                            mx.array_equal(
                                out_v[idx][0, :, :3, :], pool_v[idx].transpose(1, 0, 2)
                            )
                        )

                mat_list = runner._materialize_pool_backed_attention(pbc_list)
                for l_idx in range(2):
                    mat_k, mat_v = mat_list[l_idx].get_kv()
                    orig_k, orig_v = (
                        pbc_list[l_idx]._full_keys,
                        pbc_list[l_idx]._full_values,
                    )
                    mx.eval(*mat_k, *mat_v)
                    for idx in range(3):
                        self.assertTrue(mx.array_equal(mat_k[idx], orig_k[idx]))
                        self.assertTrue(mx.array_equal(mat_v[idx], orig_v[idx]))

                # Also verify _sync_pool_backed_new_kv_to_pool handles quantized 3-tuples
                new_slots = [4, 5]
                runner._sync_pool_backed_new_kv_to_pool(pbc_list, new_slots)
                mx.eval(*pool.all_buffers())
                q_suf_k = mx.quantize(k_suffix, group_size=64, bits=bits)
                pool_suf_k, _ = pool.get_kv(0, mx.array(new_slots, dtype=mx.int32))
                mx.eval(*q_suf_k, *pool_suf_k)
                for idx in range(3):
                    self.assertTrue(
                        mx.array_equal(
                            pool_suf_k[idx], q_suf_k[idx][0].transpose(1, 0, 2)
                        )
                    )

    def test_quantized_pool_bound_contiguous_cache_and_pool_direct_gate(self):
        mx.random.seed(5)
        for bits in (8, 4):
            with self.subTest(bits=bits):
                pool = MlxAttentionKVPool(
                    pool_size=12,
                    num_layers=1,
                    n_kv_heads=2,
                    head_dim=64,
                    dtype=mx.float16,
                    quant_bits=bits,
                    quant_group_size=64,
                )
                raw_k = mx.random.normal((3, 2, 64)).astype(mx.float16)
                raw_v = mx.random.normal((3, 2, 64)).astype(mx.float16)
                qk = tuple(mx.quantize(raw_k, group_size=64, bits=bits))
                qv = tuple(mx.quantize(raw_v, group_size=64, bits=bits))
                slots_mx = mx.array([2, 4, 6], dtype=mx.int32)
                pool.set_kv(0, slots_mx, qk, qv)
                mx.eval(*pool.all_buffers())

                # Mismatched unquantized cache cannot bind to quantized pool
                unquant = ContiguousAttentionKVCache(max_seq_len=4)
                with self.assertRaises(ValueError):
                    unquant.bind_pooled_slots(pool, 0, [2, 4], 2, 64, mx.float16)
                self.assertFalse(hasattr(unquant, "bits"))

                # Empty bind returns empty quantized 3-tuples on get_kv()
                empty_bound = ContiguousAttentionKVCache(
                    max_seq_len=4, quant_bits=bits, quant_group_size=64
                )
                empty_bound.bind_pooled_slots(pool, 0, [], 2, 64, mx.float16)
                ek, ev = empty_bound.get_kv()
                self.assertIsInstance(ek, tuple)
                self.assertEqual(len(ek), 3)
                self.assertEqual(ek[0].shape, (1, 2, 0, 64 // (32 // bits)))
                self.assertEqual(ev[1].shape, (1, 2, 0, 1))

                # Non-empty bind exposes all 6 pool layer buffers to _cache_arrays
                bound = ContiguousAttentionKVCache(
                    max_seq_len=2, quant_bits=bits, quant_group_size=64
                )
                bound.bind_pooled_slots(pool, 0, [2, 4], 2, 64, mx.float16)
                bound.record_pooled_token(pool, 0, 6, 2, 64, mx.float16)
                arr_ids = {id(a) for a in MlxModelRunner._cache_arrays(bound)}
                for buf in pool.all_buffers():
                    self.assertIn(id(buf), arr_ids)

                # Lazy hydration + write_token + growth + reset preserves .bits
                k_tok = mx.random.normal((1, 2, 1, 64)).astype(mx.float16)
                v_tok = mx.random.normal((1, 2, 1, 64)).astype(mx.float16)
                bound.write_token(k_tok, v_tok)
                got_k, got_v = bound.get_kv()
                mx.eval(*got_k, *got_v)
                self.assertEqual(bound.offset, 4)
                self.assertGreater(bound.max_seq_len, 2)
                for idx in range(3):
                    self.assertTrue(
                        mx.array_equal(
                            got_k[idx][:, :, :3, :], qk[idx].transpose(1, 0, 2)[None]
                        )
                    )
                    self.assertTrue(
                        mx.array_equal(
                            got_v[idx][:, :, :3, :], qv[idx].transpose(1, 0, 2)[None]
                        )
                    )
                bound.reset()
                self.assertIsNone(bound.keys)
                self.assertTrue(hasattr(bound, "bits"))
                self.assertEqual(bound.bits, bits)

                # Quantized pool keeps _can_use_paged_decode_pool_direct() == False
                # when only float kernels are present, and enables it once
                # quantized Metal paged decode kernels are available.
                runner = MlxModelRunner.__new__(MlxModelRunner)
                runner.disable_radix_cache = False
                runner._attention_kv_pool = pool
                runner._cache_layout = SimpleNamespace(
                    has_sliding_window_layers=False,
                    num_full_attention_layers=1,
                )
                runner._aot_kernels = MlxAOTKernelSet(
                    paged_decode_attn=MlxAOTPagedDecodeKernel(
                        head_dim=64,
                        num_qo_heads=4,
                        num_kv_heads=2,
                        paged_decode_attn=lambda *a, **kw: None,
                        paged_decode_attn_write_kv=lambda *a, **kw: None,
                    )
                )
                self.assertFalse(runner._can_use_paged_decode_pool_direct())
                runner._aot_kernels = MlxAOTKernelSet(
                    paged_decode_attn=MlxAOTPagedDecodeKernel(
                        head_dim=64,
                        num_qo_heads=4,
                        num_kv_heads=2,
                        paged_decode_attn=lambda *a, **kw: None,
                        paged_decode_attn_write_kv=lambda *a, **kw: None,
                        paged_decode_attn_quant=lambda *a, **kw: None,
                        paged_decode_attn_quant_write_kv=lambda *a, **kw: None,
                    )
                )
                self.assertTrue(runner._can_use_paged_decode_pool_direct())


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxQuantizedBatchedDecodeAndE2E(CustomTestCase):
    """Seam 4: Pure-MLX quantized batched decode, AOT float-pool gate, and E2E flow."""

    @staticmethod
    def _build_synthetic_runner(
        model,
        *,
        kv_cache_dtype: str = "mlx_q8",
        pool_size: int = 128,
        max_seq_len: int = 64,
    ) -> MlxModelRunner:
        patch_model_attention(model)
        layers, attrs = find_attention_layers(model)
        runner = MlxModelRunner.__new__(MlxModelRunner)
        runner.model = model
        runner.disable_radix_cache = False
        runner._kv_cache_dtype = kv_cache_dtype
        runner._kv_quant_bits = (
            8
            if kv_cache_dtype == "mlx_q8"
            else 4
            if kv_cache_dtype == "mlx_q4"
            else None
        )
        runner._kv_quant_group_size = 64
        runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
            layers, attrs, layer_window_sizes=get_layer_window_sizes(model)
        )
        runner._max_seq_len = max_seq_len
        runner._cache_pool = []
        runner._req_caches = {}
        runner._req_token_ids = {}
        runner._req_sampling = {}
        runner._req_pool_idx = {}
        runner._req_synced_offset = {}
        runner._req_kv_info = {}
        runner._req_owned_len = {}
        runner._attention_kv_pool = None
        runner._req_to_token_pool = None
        runner._decode_step_ct = 0
        runner._clear_steps = 0
        runner._enable_sampling = False
        runner._sanitize_nan = False
        runner._pool_size = pool_size
        runner._aot_kernels = runner._build_aot_kernels()
        req_to_token_pool = ReqToTokenPool(
            size=8, row_width=max_seq_len, device="cpu", enable_memory_saver=False
        )
        runner.init_cache_pools(req_to_token_pool)
        return runner

    def test_aot_float_kernels_are_gated_off_for_quantized_kv(self):
        model = _make_tiny_llama_model(
            head_dim=64, num_heads=4, num_kv_heads=2, num_layers=1, dtype=mx.float16
        )
        patch_model_attention(model)
        layers, attrs = find_attention_layers(model)

        runner = MlxModelRunner.__new__(MlxModelRunner)
        runner.model = model
        runner._kv_cache_dtype = "mlx_q8"
        runner._kv_quant_bits = 8
        runner._kv_quant_group_size = 64
        runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
            layers, attrs
        )

        fake_rope_kernel = mock.MagicMock(
            side_effect=AssertionError("float rope called")
        )
        fake_paged_fn = mock.MagicMock(side_effect=AssertionError("float paged called"))
        fake_paged_write_fn = mock.MagicMock(
            side_effect=AssertionError("float paged write called")
        )
        with (
            envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(True),
            envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.aot._load_metal_rope_pool_fused",
                return_value=fake_rope_kernel,
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.aot._load_metal_paged_decode_attn",
                return_value=(fake_paged_fn, fake_paged_write_fn),
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.aot._load_metal_paged_decode_attn_quant",
                return_value=(None, None),
            ),
        ):
            kernel_set_old = runner._build_aot_kernels()
        self.assertFalse(kernel_set_old.rope.enabled)
        self.assertFalse(kernel_set_old.paged_decode_attn.enabled)

        fake_quant_fn = mock.MagicMock()
        fake_quant_write_fn = mock.MagicMock()
        with (
            envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(True),
            envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.aot._load_metal_rope_pool_fused",
                return_value=fake_rope_kernel,
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.aot._load_metal_paged_decode_attn",
                return_value=(fake_paged_fn, fake_paged_write_fn),
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.aot._load_metal_paged_decode_attn_quant",
                return_value=(fake_quant_fn, fake_quant_write_fn),
            ),
        ):
            kernel_set_q = runner._build_aot_kernels()
        self.assertFalse(kernel_set_q.rope.enabled)
        self.assertTrue(kernel_set_q.paged_decode_attn.enabled)
        self.assertTrue(kernel_set_q.paged_decode_attn.supports_quantized)

        quant_pool = MlxAttentionKVPool(
            pool_size=16,
            num_layers=1,
            n_kv_heads=2,
            head_dim=64,
            dtype=mx.float16,
            quant_bits=8,
            quant_group_size=64,
        )
        r2t = ReqToTokenPool(
            size=4, row_width=16, device="cpu", enable_memory_saver=False
        )
        r2t.req_to_token[0, :3] = torch.tensor([1, 2, 3], dtype=torch.int32)
        c0 = ContiguousAttentionKVCache(
            max_seq_len=16, quant_bits=8, quant_group_size=64
        )
        c0.offset = 2
        forced_kernels = MlxAOTKernelSet(
            rope=MlxAOTRoPEKernel(
                base=10000.0,
                config={
                    "head_dim": 64,
                    "rope_dim": 64,
                    "num_qo_heads": 4,
                    "num_kv_heads": 2,
                },
                rope_pool_fused=fake_rope_kernel,
            ),
            paged_decode_attn=MlxAOTPagedDecodeKernel(
                head_dim=64,
                num_qo_heads=4,
                num_kv_heads=2,
                paged_decode_attn=fake_paged_fn,
                paged_decode_attn_write_kv=fake_paged_write_fn,
            ),
        )
        aot_ctx = MlxAOTKernelContext.from_decode(
            aot_kernels=forced_kernels,
            kv_pool=quant_pool,
            req_ids=["r0"],
            req_pool_idx={"r0": 0},
            req_to_token_pool=r2t,
            layer_caches=[[c0]],
            req_owned_lens={"r0": 3},
        )
        self.assertIsNone(aot_ctx.rope)
        self.assertIsNone(aot_ctx.paged_decode)

        # Wrapper itself also guards against quantized caches if AOT context was injected.
        wrapper = model.model.layers[0].self_attn
        x_step = mx.random.normal((1, 1, 4 * 64)).astype(mx.float16)
        c_wrapper = ContiguousAttentionKVCache(
            max_seq_len=16, quant_bits=8, quant_group_size=64
        )
        c_wrapper.update_and_fetch(
            mx.random.normal((1, 2, 2, 64)).astype(mx.float16),
            mx.random.normal((1, 2, 2, 64)).astype(mx.float16),
        )
        ctx = BatchedDecodeContext(
            batch_size=1,
            seq_lens=[2],
            attention_layer_caches=[[c_wrapper]],
            full_kv_pool_index_by_layer={0: 0},
        )
        ctx.aot.rope = SimpleNamespace(
            kernel=forced_kernels.rope,
            kv_pool=quant_pool,
            new_token_slots=mx.array([3], dtype=mx.int32),
        )
        ctx.aot.paged_decode = SimpleNamespace(
            kernel=forced_kernels.paged_decode_attn,
            kv_pool=quant_pool,
            page_table=mx.array([[1, 2, 3]], dtype=mx.int32),
            new_token_slots=mx.array([3], dtype=mx.int32),
            new_token_slots_list=[3],
        )
        set_context(ctx)
        try:
            out = wrapper(x_step)
            mx.eval(out)
        finally:
            clear_context()
        fake_rope_kernel.assert_not_called()
        fake_paged_fn.assert_not_called()
        fake_paged_write_fn.assert_not_called()

    def test_quantized_batched_decode_matches_single_request_gqa_and_windowed_and_gated(
        self,
    ):
        mx.random.seed(7)

        class _GatedQuantAttention(nn.Module):
            def __init__(
                self, hidden: int = 256, n_heads: int = 4, n_kv_heads: int = 2
            ):
                super().__init__()
                self.n_heads = n_heads
                self.n_kv_heads = n_kv_heads
                self.head_dim = hidden // n_heads
                self.scale = self.head_dim**-0.5
                self.q_proj = nn.Linear(hidden, 2 * hidden, bias=False)
                self.k_proj = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
                self.v_proj = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
                self.o_proj = nn.Linear(hidden, hidden, bias=False)
                self.rope = nn.RoPE(self.head_dim, traditional=False, base=10000.0)

            def __call__(self, x, mask=None, cache=None):
                B, L, _ = x.shape
                q_and_gate = self.q_proj(x).reshape(
                    B, L, self.n_heads, 2 * self.head_dim
                )
                q, gate = mx.split(q_and_gate, 2, axis=-1)
                gate = gate.reshape(B, L, -1)
                k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
                v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
                q = q.transpose(0, 2, 1, 3)
                k = k.transpose(0, 2, 1, 3)
                v = v.transpose(0, 2, 1, 3)
                offset = cache.offset if cache is not None else 0
                q = self.rope(q, offset=offset)
                k = self.rope(k, offset=offset)
                if cache is not None:
                    k, v = cache.update_and_fetch(k, v)
                out = mlx_lm_sdpa(q, k, v, cache=cache, scale=self.scale, mask=mask)
                out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
                out = out * mx.sigmoid(gate)
                return self.o_proj(out)

        model = _make_tiny_llama_model(
            head_dim=64, num_heads=4, num_kv_heads=2, num_layers=1, dtype=mx.float16
        )
        attn = model.model.layers[0].self_attn
        mx.eval(attn.parameters())

        for bits in (8, 4):
            with self.subTest(bits=bits, kind="gqa_unequal_lengths"):
                wrapper = MLXAttentionWrapper(attn, layer_idx=0)
                p0 = mx.random.normal((1, 3, 256)).astype(mx.float16)
                p1 = mx.random.normal((1, 7, 256)).astype(mx.float16)
                s0 = mx.random.normal((1, 1, 256)).astype(mx.float16)
                s1 = mx.random.normal((1, 1, 256)).astype(mx.float16)

                c_ref0 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)
                c_ref1 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)
                c_bat0 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)
                c_bat1 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)

                attn(p0, mask="causal", cache=c_ref0)
                attn(p1, mask="causal", cache=c_ref1)
                attn(p0, mask="causal", cache=c_bat0)
                attn(p1, mask="causal", cache=c_bat1)

                ref_out0 = attn(s0, mask=None, cache=c_ref0)
                ref_out1 = attn(s1, mask=None, cache=c_ref1)

                ctx = BatchedDecodeContext(
                    batch_size=2,
                    seq_lens=[3, 7],
                    attention_layer_caches=[[c_bat0, c_bat1]],
                )
                set_context(ctx)
                try:
                    bat_out = wrapper(mx.concatenate([s0, s1], axis=0))
                finally:
                    clear_context()

                mx.eval(ref_out0, ref_out1, bat_out)
                ref_cat = mx.concatenate([ref_out0, ref_out1], axis=0)
                max_diff = mx.max(
                    mx.abs(bat_out.astype(mx.float32) - ref_cat.astype(mx.float32))
                ).item()
                self.assertLess(max_diff, 1e-2)

            with self.subTest(bits=bits, kind="windowed_swa"):
                window = 4
                wrapper_w = MLXAttentionWrapper(attn, layer_idx=0, window_size=window)
                p0 = mx.random.normal((1, 3, 256)).astype(mx.float16)
                p1 = mx.random.normal((1, 7, 256)).astype(mx.float16)
                s0 = mx.random.normal((1, 1, 256)).astype(mx.float16)
                s1 = mx.random.normal((1, 1, 256)).astype(mx.float16)

                w_ref0 = WindowedAttentionKVCache(window=window, quant_bits=bits)
                w_ref1 = WindowedAttentionKVCache(window=window, quant_bits=bits)
                w_bat0 = WindowedAttentionKVCache(window=window, quant_bits=bits)
                w_bat1 = WindowedAttentionKVCache(window=window, quant_bits=bits)

                attn(p0, mask=w_ref0.make_mask(3, window_size=window), cache=w_ref0)
                attn(p1, mask=w_ref1.make_mask(7, window_size=window), cache=w_ref1)
                attn(p0, mask=w_bat0.make_mask(3, window_size=window), cache=w_bat0)
                attn(p1, mask=w_bat1.make_mask(7, window_size=window), cache=w_bat1)

                ref_out0 = attn(
                    s0, mask=w_ref0.make_mask(1, window_size=window), cache=w_ref0
                )
                ref_out1 = attn(
                    s1, mask=w_ref1.make_mask(1, window_size=window), cache=w_ref1
                )
                ctx = BatchedDecodeContext(
                    batch_size=2,
                    seq_lens=[3, 7],
                    attention_layer_caches=[[w_bat0, w_bat1]],
                )
                set_context(ctx)
                try:
                    bat_out = wrapper_w(mx.concatenate([s0, s1], axis=0))
                finally:
                    clear_context()

                mx.eval(ref_out0, ref_out1, bat_out)
                ref_cat = mx.concatenate([ref_out0, ref_out1], axis=0)
                max_diff = mx.max(
                    mx.abs(bat_out.astype(mx.float32) - ref_cat.astype(mx.float32))
                ).item()
                self.assertLess(max_diff, 1e-2)

            with self.subTest(bits=bits, kind="gated_attention"):
                gated_attn = _GatedQuantAttention()
                gated_attn.set_dtype(mx.float16)
                mx.eval(gated_attn.parameters())
                wrapper_g = MLXAttentionWrapper(gated_attn, layer_idx=0)

                p0 = mx.random.normal((1, 4, 256)).astype(mx.float16)
                p1 = mx.random.normal((1, 2, 256)).astype(mx.float16)
                s0 = mx.random.normal((1, 1, 256)).astype(mx.float16)
                s1 = mx.random.normal((1, 1, 256)).astype(mx.float16)

                g_ref0 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)
                g_ref1 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)
                g_bat0 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)
                g_bat1 = ContiguousAttentionKVCache(max_seq_len=32, quant_bits=bits)

                gated_attn(p0, mask="causal", cache=g_ref0)
                gated_attn(p1, mask="causal", cache=g_ref1)
                gated_attn(p0, mask="causal", cache=g_bat0)
                gated_attn(p1, mask="causal", cache=g_bat1)

                ref_out0 = gated_attn(s0, mask=None, cache=g_ref0)
                ref_out1 = gated_attn(s1, mask=None, cache=g_ref1)

                ctx = BatchedDecodeContext(
                    batch_size=2,
                    seq_lens=[4, 2],
                    attention_layer_caches=[[g_bat0, g_bat1]],
                )
                set_context(ctx)
                try:
                    bat_out = wrapper_g(mx.concatenate([s0, s1], axis=0))
                finally:
                    clear_context()

                mx.eval(ref_out0, ref_out1, bat_out)
                ref_cat = mx.concatenate([ref_out0, ref_out1], axis=0)
                max_diff = mx.max(
                    mx.abs(bat_out.astype(mx.float32) - ref_cat.astype(mx.float32))
                ).item()
                self.assertLess(max_diff, 1e-2)

    def test_synthetic_runner_full_lifecycle_prefill_extend_decode_and_radix_hit(self):
        mx.random.seed(11)
        for kv_dtype in ("mlx_q8", "mlx_q4"):
            with self.subTest(kv_dtype=kv_dtype):
                model = _make_tiny_llama_model(
                    head_dim=64,
                    num_heads=4,
                    num_kv_heads=2,
                    num_layers=2,
                    dtype=mx.float16,
                )
                mx.eval(model.parameters())
                runner = self._build_synthetic_runner(model, kv_cache_dtype=kv_dtype)

                prompt_a = [10, 20, 30, 40, 50, 60]
                slots_a = [1, 2, 3, 4, 5, 6]
                runner._req_to_token_pool.req_to_token[0, :6] = torch.tensor(
                    slots_a, dtype=torch.int32
                )

                # Chunked prefill + extend for r0
                runner.prefill(
                    req_id="r0",
                    new_token_ids=prompt_a[:4],
                    full_token_ids=prompt_a[:4],
                    prefix_slot_ids=[],
                    new_slot_ids=slots_a[:4],
                    req_pool_idx=0,
                    needs_logits=False,
                )
                tok_a0 = runner.extend(
                    req_id="r0",
                    new_token_ids=prompt_a[4:],
                    new_slot_ids=slots_a[4:],
                    needs_logits=True,
                )

                # Second concurrent request r1 of different length
                prompt_b = [7, 8, 9]
                slots_b = [10, 11, 12]
                runner._req_to_token_pool.req_to_token[1, :3] = torch.tensor(
                    slots_b, dtype=torch.int32
                )
                runner.prefill(
                    req_id="r1",
                    new_token_ids=prompt_b,
                    full_token_ids=prompt_b,
                    prefix_slot_ids=[],
                    new_slot_ids=slots_b,
                    req_pool_idx=1,
                    needs_logits=True,
                )

                # Multi-step batched decode (both unchained and chained)
                runner._req_to_token_pool.req_to_token[0, 6] = 20
                runner._req_to_token_pool.req_to_token[1, 3] = 30
                runner.decode_batch(["r0", "r1"])

                runner._req_to_token_pool.req_to_token[0, 7] = 21
                runner._req_to_token_pool.req_to_token[1, 4] = 31
                runner._req_to_token_pool.req_to_token[0, 8] = 22
                runner._req_to_token_pool.req_to_token[1, 5] = 32
                p1 = runner.decode_batch_start(["r0", "r1"])
                p2 = runner.decode_batch_start_chained(p1)
                runner.eval_pending(p1)
                runner.decode_batch_finalize(p1)
                runner.eval_pending(p2)
                runner.decode_batch_finalize(p2)

                seq_r0_before_release = list(runner._req_token_ids["r0"])
                runner.release_request_row("r0", len(prompt_a) + 3)
                runner.remove_request("r0")
                runner.remove_request("r1")

                # RadixCache prefix hit on prompt_a[:6] + suffix [70, 80]
                full_hit_prompt = prompt_a + [70, 80]
                runner._req_to_token_pool.req_to_token[2, :8] = torch.tensor(
                    slots_a + [40, 41], dtype=torch.int32
                )
                tok_hit = runner.prefill(
                    req_id="r_hit",
                    new_token_ids=[70, 80],
                    full_token_ids=full_hit_prompt,
                    prefix_slot_ids=slots_a,
                    new_slot_ids=[40, 41],
                    req_pool_idx=2,
                    needs_logits=True,
                )
                # Fresh no-hit prefill of identical prompt must match token-for-token!
                runner._req_to_token_pool.req_to_token[3, :8] = torch.tensor(
                    [50, 51, 52, 53, 54, 55, 56, 57], dtype=torch.int32
                )
                tok_fresh = runner.prefill(
                    req_id="r_fresh",
                    new_token_ids=full_hit_prompt,
                    full_token_ids=full_hit_prompt,
                    prefix_slot_ids=[],
                    new_slot_ids=[50, 51, 52, 53, 54, 55, 56, 57],
                    req_pool_idx=3,
                    needs_logits=True,
                )
                self.assertEqual(tok_hit, tok_fresh)
                self.assertEqual(
                    seq_r0_before_release[: len(prompt_a) + 1], prompt_a + [tok_a0]
                )

                # Batched decode after prefix hit vs fresh prefill matches!
                dec_hit, dec_fresh = runner.decode_batch(["r_hit", "r_fresh"])
                self.assertEqual(dec_hit, dec_fresh)

    def test_qwen3_4bit_e2e_prefill_extend_decode_and_radix_prefix_hit(self):
        model_path = _resolve_local_qwen3_4bit()
        if model_path is None:
            self.skipTest("Qwen3-0.6B-4bit not present in local cache")

        from mlx_lm import load as mlx_load
        from mlx_lm.models.cache import QuantizedKVCache
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        prompt = "The capital of France is Paris, and the capital of Japan is"
        prompt_ids = tok.encode(prompt)
        suffix_ids = tok.encode(" Tokyo. The capital of Germany is")
        full_ids = prompt_ids + suffix_ids

        # Reference tokens from mlx_lm's built-in QuantizedKVCache
        ref_model, _ = mlx_load(model_path)
        ref_tokens_by_bits = {}
        try:
            for bits in (8, 4):
                ref_cache = [
                    QuantizedKVCache(group_size=64, bits=bits)
                    for _ in range(len(ref_model.layers))
                ]
                x = mx.array([prompt_ids], dtype=mx.int32)
                seq = []
                for _ in range(5):
                    logits = ref_model(x, cache=ref_cache)
                    nxt = int(mx.argmax(logits[:, -1, :], axis=-1).item())
                    seq.append(nxt)
                    x = mx.array([[nxt]], dtype=mx.int32)
                ref_tokens_by_bits[bits] = seq
        finally:
            del ref_model
            gc.collect()
            mx.clear_cache()

        for kv_dtype, bits in (("mlx_q8", 8), ("mlx_q4", 4)):
            with self.subTest(kv_dtype=kv_dtype):
                gc.collect()
                mx.clear_cache()
                runner = MlxModelRunner(model_path=model_path, kv_cache_dtype=kv_dtype)
                try:
                    req_to_token_pool = ReqToTokenPool(
                        size=8,
                        row_width=256,
                        device="cpu",
                        enable_memory_saver=False,
                    )
                    runner.init_cache_pools(req_to_token_pool)

                    # 1. Chunked prefill + extend
                    split = len(prompt_ids) // 2
                    slots_1 = list(range(1, len(prompt_ids) + 1))
                    req_to_token_pool.req_to_token[0, : len(prompt_ids)] = torch.tensor(
                        slots_1, dtype=torch.int32
                    )
                    runner.prefill(
                        req_id="req1",
                        new_token_ids=prompt_ids[:split],
                        full_token_ids=prompt_ids[:split],
                        prefix_slot_ids=[],
                        new_slot_ids=slots_1[:split],
                        req_pool_idx=0,
                        needs_logits=False,
                    )
                    runner.extend(
                        req_id="req1",
                        new_token_ids=prompt_ids[split:],
                        new_slot_ids=slots_1[split:],
                        needs_logits=True,
                    )
                    # Decode 4 steps (total 5 generated tokens)
                    next_slot = len(prompt_ids) + 1
                    for step in range(4):
                        req_to_token_pool.req_to_token[0, len(prompt_ids) + step] = (
                            next_slot
                        )
                        next_slot += 1
                        runner.decode_batch(["req1"])

                    gen_ids = runner._req_token_ids["req1"][len(prompt_ids) :]
                    self.assertEqual(gen_ids, ref_tokens_by_bits[bits])
                    if bits == 8:
                        self.assertIn("Tokyo", tok.decode(gen_ids))

                    # Sync & release req1 prefix into RadixCache pool
                    runner.release_request_row("req1", len(prompt_ids) + 4)
                    runner.remove_request("req1")

                    # 2. Radix prefix hit on prompt_ids + suffix_ids vs fresh full prefill
                    slots_hit_new = list(range(next_slot, next_slot + len(suffix_ids)))
                    next_slot += len(suffix_ids)
                    req_to_token_pool.req_to_token[1, : len(full_ids)] = torch.tensor(
                        slots_1 + slots_hit_new, dtype=torch.int32
                    )
                    t_hit = runner.prefill(
                        req_id="req_hit",
                        new_token_ids=suffix_ids,
                        full_token_ids=full_ids,
                        prefix_slot_ids=slots_1,
                        new_slot_ids=slots_hit_new,
                        req_pool_idx=1,
                        needs_logits=True,
                    )

                    slots_fresh = list(range(next_slot, next_slot + len(full_ids)))
                    req_to_token_pool.req_to_token[2, : len(full_ids)] = torch.tensor(
                        slots_fresh, dtype=torch.int32
                    )
                    t_fresh = runner.prefill(
                        req_id="req_fresh",
                        new_token_ids=full_ids,
                        full_token_ids=full_ids,
                        prefix_slot_ids=[],
                        new_slot_ids=slots_fresh,
                        req_pool_idx=2,
                        needs_logits=True,
                    )
                    self.assertEqual(t_hit, t_fresh)
                    dec_hit, dec_fresh = runner.decode_batch(["req_hit", "req_fresh"])
                    self.assertEqual(dec_hit, dec_fresh)
                finally:
                    del runner
                    gc.collect()
                    mx.clear_cache()

    def test_quantized_single_copy_lifecycle_prefill_extend_chained_decode_and_radix_hit(
        self,
    ):
        from sgl_kernel import metal as sgl_metal

        if getattr(sgl_metal, "_metal", None) is None or not hasattr(
            sgl_metal._metal, "paged_decode_attn_quant_write_kv"
        ):
            self.skipTest("Requires compiled quantized Metal paged decode kernels")

        for kv_dtype in ("mlx_q8", "mlx_q4"):
            with self.subTest(kv_dtype=kv_dtype):
                mx.random.seed(31)
                model_ref = _make_tiny_llama_model(
                    head_dim=64,
                    num_heads=4,
                    num_kv_heads=2,
                    num_layers=3,
                    dtype=mx.float16,
                )
                mx.eval(model_ref.parameters())
                with (
                    envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(False),
                    envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(False),
                ):
                    runner_ref = self._build_synthetic_runner(
                        model_ref, kv_cache_dtype=kv_dtype
                    )

                mx.random.seed(31)
                model_pd = _make_tiny_llama_model(
                    head_dim=64,
                    num_heads=4,
                    num_kv_heads=2,
                    num_layers=3,
                    dtype=mx.float16,
                )
                mx.eval(model_pd.parameters())
                with (
                    envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
                    envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(True),
                ):
                    runner_pd = self._build_synthetic_runner(
                        model_pd, kv_cache_dtype=kv_dtype
                    )

                self.assertFalse(runner_pd._aot_kernels.rope.enabled)
                self.assertTrue(
                    runner_pd._aot_kernels.paged_decode_attn.supports_quantized
                )
                self.assertTrue(runner_pd._can_use_paged_decode_pool_direct())

                c1, c2 = [1, 2, 3, 4], [5, 6, 7]
                s1, s2 = [1, 2, 3, 4], [5, 6, 7]
                decode_slots = [8, 9, 10, 11]
                all_slots = s1 + s2 + decode_slots
                runner_ref._req_to_token_pool.req_to_token[0, : len(all_slots)] = (
                    torch.tensor(all_slots, dtype=torch.int32)
                )
                runner_pd._req_to_token_pool.req_to_token[0, : len(all_slots)] = (
                    torch.tensor(all_slots, dtype=torch.int32)
                )
                kv_ref = SimpleNamespace(
                    kv_allocated_len=len(s1) + len(s2),
                    kv_committed_len=len(s1) + len(s2),
                    mamba_last_track_seqlen=None,
                )
                kv_pd = SimpleNamespace(
                    kv_allocated_len=len(s1) + len(s2),
                    kv_committed_len=len(s1) + len(s2),
                    mamba_last_track_seqlen=None,
                )

                runner_ref.prefill(
                    req_id="r0",
                    new_token_ids=c1,
                    full_token_ids=c1,
                    prefix_slot_ids=[],
                    new_slot_ids=s1,
                    req_pool_idx=0,
                    req=SimpleNamespace(kv=kv_ref),
                    needs_logits=False,
                )
                runner_pd.prefill(
                    req_id="r0",
                    new_token_ids=c1,
                    full_token_ids=c1,
                    prefix_slot_ids=[],
                    new_slot_ids=s1,
                    req_pool_idx=0,
                    req=SimpleNamespace(kv=kv_pd),
                    needs_logits=False,
                )
                tok0_ref = runner_ref.extend(
                    req_id="r0", new_token_ids=c2, new_slot_ids=s2, needs_logits=True
                )
                tok0_pd = runner_pd.extend(
                    req_id="r0", new_token_ids=c2, new_slot_ids=s2, needs_logits=True
                )
                self.assertEqual(tok0_pd, tok0_ref)
                for c in runner_pd._req_caches["r0"]:
                    self.assertIsNone(c.keys)
                    self.assertIsNone(c.values)
                    self.assertEqual(c._materialized_offset, 0)

                out_ref, out_pd = [tok0_ref], [tok0_pd]
                for _ in range(3):
                    kv_ref.kv_allocated_len += 1
                    kv_pd.kv_allocated_len += 1
                p_r0 = runner_ref.decode_batch_start(["r0"])
                p_p0 = runner_pd.decode_batch_start(["r0"])
                p_r1 = runner_ref.decode_batch_start_chained(p_r0)
                p_p1 = runner_pd.decode_batch_start_chained(p_p0)
                p_r2 = runner_ref.decode_batch_start_chained(p_r1)
                p_p2 = runner_pd.decode_batch_start_chained(p_p1)
                for pr, pp in ((p_r0, p_p0), (p_r1, p_p1), (p_r2, p_p2)):
                    runner_ref.eval_pending(pr)
                    runner_pd.eval_pending(pp)
                    out_ref.append(runner_ref.decode_batch_finalize(pr)[0])
                    out_pd.append(runner_pd.decode_batch_finalize(pp)[0])
                self.assertEqual(out_pd, out_ref)

                for c in runner_pd._req_caches["r0"]:
                    self.assertIsNone(c.keys)
                    self.assertIsNone(c.values)
                    self.assertEqual(c._materialized_offset, 0)
                    self.assertEqual(c.offset, len(c1) + len(c2) + 3)

                # Unowned 4th decode step triggers lazy hydration fallback safely
                tok4_ref = runner_ref.decode_batch(["r0"])[0]
                tok4_pd = runner_pd.decode_batch(["r0"])[0]
                self.assertEqual(tok4_pd, tok4_ref)
                for c in runner_pd._req_caches["r0"]:
                    self.assertIsNotNone(c.keys)
                    self.assertEqual(c._materialized_offset, len(c1) + len(c2) + 4)

                runner_ref.release_request_row("r0", kv_ref.kv_allocated_len)
                runner_ref.remove_request("r0")
                runner_pd.release_request_row("r0", kv_pd.kv_allocated_len)
                runner_pd.remove_request("r0")

                # RadixCache prefix hit reading quantized slots written by paged decode
                hit_slots = all_slots[:10]
                hit_new_slots = [20, 21]
                hit_decode_slot = [22]
                runner_ref._req_to_token_pool.req_to_token[1, :13] = torch.tensor(
                    hit_slots + hit_new_slots + hit_decode_slot, dtype=torch.int32
                )
                runner_pd._req_to_token_pool.req_to_token[1, :13] = torch.tensor(
                    hit_slots + hit_new_slots + hit_decode_slot, dtype=torch.int32
                )
                kv_r1 = SimpleNamespace(
                    kv_allocated_len=12,
                    kv_committed_len=12,
                    mamba_last_track_seqlen=None,
                )
                kv_p1 = SimpleNamespace(
                    kv_allocated_len=12,
                    kv_committed_len=12,
                    mamba_last_track_seqlen=None,
                )
                prefix_tokens = c1 + c2 + out_pd[:3]
                new_tokens = [14, 15]
                t_hit_ref = runner_ref.prefill(
                    req_id="r1",
                    new_token_ids=new_tokens,
                    full_token_ids=prefix_tokens + new_tokens,
                    prefix_slot_ids=hit_slots,
                    new_slot_ids=hit_new_slots,
                    req_pool_idx=1,
                    req=SimpleNamespace(kv=kv_r1),
                )
                t_hit_pd = runner_pd.prefill(
                    req_id="r1",
                    new_token_ids=new_tokens,
                    full_token_ids=prefix_tokens + new_tokens,
                    prefix_slot_ids=hit_slots,
                    new_slot_ids=hit_new_slots,
                    req_pool_idx=1,
                    req=SimpleNamespace(kv=kv_p1),
                )
                self.assertEqual(t_hit_pd, t_hit_ref)
                kv_r1.kv_allocated_len += 1
                kv_p1.kv_allocated_len += 1
                d_hit_ref = runner_ref.decode_batch(["r1"])[0]
                d_hit_pd = runner_pd.decode_batch(["r1"])[0]
                self.assertEqual(d_hit_pd, d_hit_ref)
                for c in runner_pd._req_caches["r1"]:
                    self.assertIsNone(c.keys)
                    self.assertIsNone(c.values)
                    self.assertEqual(c.offset, 13)

    def test_qwen3_4bit_quantized_paged_decode_single_copy_equivalence_and_memory_drop(
        self,
    ):
        from sgl_kernel import metal as sgl_metal

        if getattr(sgl_metal, "_metal", None) is None or not hasattr(
            sgl_metal._metal, "paged_decode_attn_quant_write_kv"
        ):
            self.skipTest("Requires compiled quantized Metal paged decode kernels")

        model_path = _resolve_local_qwen3_4bit()
        if model_path is None:
            self.skipTest("Qwen3-0.6B-4bit not present in local cache")

        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        prompt = "def fibonacci(n):\n    if n <= 1:\n        return n\n    return"
        prompt_ids = list(tok.encode(prompt))
        split = len(prompt_ids) // 2
        pool_size = 1024

        def run_qwen3_lifecycle(
            kv_dtype: str, use_paged: bool, q1_prefix_override: list[int] | None = None
        ):
            gc.collect()
            mx.clear_cache()
            r2t = ReqToTokenPool(
                size=4, row_width=pool_size, device="cpu", enable_memory_saver=False
            )
            with (
                envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(use_paged),
                envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(use_paged),
            ):
                runner = MlxModelRunner(
                    model_path=model_path,
                    kv_cache_dtype=kv_dtype,
                    pool_size=pool_size,
                )
            try:
                runner._max_seq_len = pool_size
                runner.init_cache_pools(r2t)
                if use_paged:
                    self.assertTrue(runner._can_use_paged_decode_pool_direct())
                    self.assertFalse(runner._aot_kernels.rope.enabled)
                else:
                    self.assertFalse(runner._can_use_paged_decode_pool_direct())

                mx.eval(*runner._attention_kv_pool.all_buffers())
                gc.collect()
                mx.clear_cache()
                mem_before = mx.get_active_memory()
                pool_bytes = sum(
                    b.nbytes for b in runner._attention_kv_pool.all_buffers()
                )

                s1 = list(range(1, split + 1))
                s2 = list(range(split + 1, len(prompt_ids) + 1))
                dec_slots = list(range(len(prompt_ids) + 1, len(prompt_ids) + 7))
                r2t.req_to_token[0, : len(prompt_ids) + 6] = torch.tensor(
                    s1 + s2 + dec_slots, dtype=torch.int32
                )
                kv0 = SimpleNamespace(
                    kv_allocated_len=len(prompt_ids),
                    kv_committed_len=len(prompt_ids),
                    mamba_last_track_seqlen=None,
                )

                runner.prefill(
                    req_id="q0",
                    new_token_ids=prompt_ids[:split],
                    full_token_ids=prompt_ids[:split],
                    prefix_slot_ids=[],
                    new_slot_ids=s1,
                    req_pool_idx=0,
                    req=SimpleNamespace(kv=kv0),
                    needs_logits=False,
                )
                t0 = runner.extend(
                    req_id="q0",
                    new_token_ids=prompt_ids[split:],
                    new_slot_ids=s2,
                    needs_logits=True,
                )
                out0 = [t0]
                for _ in range(4):
                    kv0.kv_allocated_len += 1

                captured_step0_logits: list[mx.array] = []
                orig_select = runner._select_tokens_with_logprobs

                def _capture_first_logits(last_logits, *args, **kwargs):
                    if not captured_step0_logits:
                        captured_step0_logits.append(last_logits[0].astype(mx.float32))
                    return orig_select(last_logits, *args, **kwargs)

                runner._select_tokens_with_logprobs = _capture_first_logits
                try:
                    p0 = runner.decode_batch_start(["q0"])
                finally:
                    runner._select_tokens_with_logprobs = orig_select
                p1 = runner.decode_batch_start_chained(p0)
                p2 = runner.decode_batch_start_chained(p1)
                p3 = runner.decode_batch_start_chained(p2)
                for pend in (p0, p1, p2, p3):
                    runner.eval_pending(pend)
                    out0.append(runner.decode_batch_finalize(pend)[0])
                mx.eval(captured_step0_logits[0])
                step0_logits = captured_step0_logits[0]

                if use_paged:
                    for c in runner._req_caches["q0"]:
                        self.assertIsNone(c.keys)
                        self.assertIsNone(c.values)
                        self.assertEqual(c._materialized_offset, 0)

                gc.collect()
                mx.clear_cache()
                kv_delta = mx.get_active_memory() - mem_before

                # RadixCache prefix hit over prompt + paged-decode tokens
                runner.release_request_row("q0", kv0.kv_allocated_len)
                runner.remove_request("q0")

                hit_slots = s1 + s2 + dec_slots[:4]
                new_tokens = prompt_ids[-2:]
                new_slots = [100, 101]
                r1_dec_slots = [102, 103]
                r2t.req_to_token[1, : len(hit_slots) + len(new_slots) + 2] = (
                    torch.tensor(
                        hit_slots + new_slots + r1_dec_slots, dtype=torch.int32
                    )
                )
                kv1 = SimpleNamespace(
                    kv_allocated_len=len(hit_slots) + len(new_slots),
                    kv_committed_len=len(hit_slots) + len(new_slots),
                    mamba_last_track_seqlen=None,
                )
                t1 = runner.prefill(
                    req_id="q1",
                    new_token_ids=new_tokens,
                    full_token_ids=prompt_ids + out0[:4] + new_tokens,
                    prefix_slot_ids=hit_slots,
                    new_slot_ids=new_slots,
                    req_pool_idx=1,
                    req=SimpleNamespace(kv=kv1),
                )
                out1 = [t1]
                for _ in range(2):
                    kv1.kv_allocated_len += 1
                    out1.append(runner.decode_batch(["q1"])[0])
                if use_paged:
                    for c in runner._req_caches["q1"]:
                        self.assertIsNone(c.keys)
                        self.assertIsNone(c.values)

                same_prefix_tok1 = None
                if q1_prefix_override is not None:
                    full_override = prompt_ids + q1_prefix_override + new_tokens
                    override_slots = list(range(200, 200 + len(full_override)))
                    r2t.req_to_token[2, : len(full_override)] = torch.tensor(
                        override_slots, dtype=torch.int32
                    )
                    kv2 = SimpleNamespace(
                        kv_allocated_len=len(full_override),
                        kv_committed_len=len(full_override),
                        mamba_last_track_seqlen=None,
                    )
                    same_prefix_tok1 = runner.prefill(
                        req_id="q2",
                        new_token_ids=full_override,
                        full_token_ids=full_override,
                        prefix_slot_ids=[],
                        new_slot_ids=override_slots,
                        req_pool_idx=2,
                        req=SimpleNamespace(kv=kv2),
                    )
                return out0, out1, step0_logits, same_prefix_tok1, pool_bytes, kv_delta
            finally:
                runner.clear()
                del runner
                gc.collect()
                mx.clear_cache()

        for kv_dtype in ("mlx_q8", "mlx_q4"):
            with self.subTest(kv_dtype=kv_dtype):
                out0_pd, out1_pd, logits0_pd, _, pool_bytes, delta_pd = (
                    run_qwen3_lifecycle(kv_dtype, use_paged=True)
                )
                out0_ref, out1_ref, logits0_ref, same_prefix_tok1, _, delta_ref = (
                    run_qwen3_lifecycle(
                        kv_dtype,
                        use_paged=False,
                        q1_prefix_override=(
                            out0_pd[:4] if kv_dtype == "mlx_q4" else None
                        ),
                    )
                )
                cos0 = float(
                    (
                        mx.sum(logits0_pd * logits0_ref)
                        / (mx.linalg.norm(logits0_pd) * mx.linalg.norm(logits0_ref))
                    ).item()
                )
                self.assertTrue(bool(mx.all(mx.isfinite(logits0_pd)).item()))
                self.assertGreater(cos0, 0.97)
                if kv_dtype == "mlx_q8":
                    self.assertEqual(out0_pd, out0_ref)
                    self.assertEqual(out1_pd, out1_ref)
                else:
                    # On bfloat16 Qwen3-0.6B-4bit (key range [-253, +222]), pure-MLX
                    # quantized_scaled_dot_product_attention computes QK^T in bfloat16
                    # (~0.53 output delta vs fp32) while Metal accumulates in fp32, and
                    # Metal scatter uses min-max bias=T(g_min) vs mx.quantize's zero-snapped
                    # grid. Verify step-0 logit cosine > 0.97, matching initial tokens,
                    # RadixCache prefill token parity on shared prefix, and valid vocab IDs.
                    # Exact float16 token-for-token mlx_q4 parity is verified in
                    # test_quantized_single_copy_lifecycle_prefill_extend_chained_decode_and_radix_hit.
                    self.assertEqual(out0_pd[:2], out0_ref[:2])
                    self.assertEqual(out1_pd[0], same_prefix_tok1)
                    self.assertEqual(len(out0_pd), len(out0_ref))
                    self.assertEqual(len(out1_pd), len(out1_ref))
                    for tid in out0_pd + out1_pd:
                        self.assertGreaterEqual(tid, 0)
                        self.assertLess(tid, tok.vocab_size)

                total_ref = pool_bytes + delta_ref
                total_pd = pool_bytes + delta_pd
                reduction = 1.0 - (total_pd / max(total_ref, 1))
                self.assertGreater(
                    reduction,
                    0.40,
                    f"Expected ~50% active KV drop for {kv_dtype}, got {reduction * 100:.1f}% "
                    f"(ref={total_ref / 1024**2:.2f} MB, pd={total_pd / 1024**2:.2f} MB)",
                )


if __name__ == "__main__":
    unittest.main()
