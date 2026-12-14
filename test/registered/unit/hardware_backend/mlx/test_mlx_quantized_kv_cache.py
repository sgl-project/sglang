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


def _has_quant_metal_paged_decode() -> bool:
    if not (_IS_APPLE_SILICON and _HAS_MLX):
        return False
    try:
        from sgl_kernel import metal as sgl_metal
    except ImportError:
        return False
    return getattr(sgl_metal, "_metal", None) is not None and hasattr(
        sgl_metal._metal, "paged_decode_attn_quant_write_kv"
    )


def _kv_req(alloc_len: int):
    return SimpleNamespace(
        kv=SimpleNamespace(
            kv_allocated_len=alloc_len,
            kv_committed_len=alloc_len,
            mamba_last_track_seqlen=None,
        )
    )


def _chain_decode(runner, req_ids, kv_reqs, steps):
    for req in kv_reqs:
        req.kv.kv_allocated_len += steps
    p = [runner.decode_batch_start(req_ids)]
    for _ in range(steps - 1):
        p.append(runner.decode_batch_start_chained(p[-1]))
    out = []
    for pend in p:
        runner.eval_pending(pend)
        out.append(runner.decode_batch_finalize(pend)[0])
    return out


def _make_tiny_llama_model(
    *,
    head_dim=64,
    num_heads=4,
    num_kv_heads=2,
    num_layers=2,
    dtype=None,
    with_sinks=False,
):
    m = llama.Model(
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
        m.set_dtype(dtype)
    if with_sinks:
        for layer in m.model.layers:
            layer.self_attn.sinks = mx.zeros((num_heads,), dtype=mx.float32)
    return m


def _init_runner_stub(
    model,
    *,
    kv_cache_dtype="mlx_q8",
    pool_size=128,
    max_seq_len=64,
    pool=None,
    aot=None,
):
    patch_model_attention(model)
    layers, attrs = find_attention_layers(model)
    r = MlxModelRunner.__new__(MlxModelRunner)
    r.model, r.disable_radix_cache, r._kv_cache_dtype = model, False, kv_cache_dtype
    r._kv_quant_bits = (
        8 if kv_cache_dtype == "mlx_q8" else 4 if kv_cache_dtype == "mlx_q4" else None
    )
    r._kv_quant_group_size, r._max_seq_len, r._pool_size, r._cache_pool = (
        64,
        max_seq_len,
        pool_size,
        [],
    )
    r._cache_layout = MlxModelCacheLayout.from_attention_discovery(
        layers, attrs, layer_window_sizes=get_layer_window_sizes(model)
    )
    for attr in (
        "_req_caches",
        "_req_token_ids",
        "_req_sampling",
        "_req_pool_idx",
        "_req_synced_offset",
        "_req_kv_info",
        "_req_owned_len",
    ):
        setattr(r, attr, {})
    r._attention_kv_pool, r._req_to_token_pool = pool, None
    r._decode_step_ct = r._clear_steps = 0
    r._enable_sampling = r._sanitize_nan = False
    r._aot_kernels = aot if aot is not None else r._build_aot_kernels()
    if pool is None:
        r.init_cache_pools(
            ReqToTokenPool(8, max_seq_len, device="cpu", enable_memory_saver=False)
        )
    return r


class TestMlxQuantizedKVCacheCapabilityContract(CustomTestCase):
    """CLI choices, startup capability contract, and runner validation."""

    def _write_hf_config(self, config_dict: dict) -> str:
        d = tempfile.mkdtemp(prefix="mlx_qkv_cfg_")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(config_dict, f)
        return d

    def test_kv_cache_dtype_choices_and_capability_contract(self):
        def _cfg(hd=64, sinks=False, **hf_extra):
            return SimpleNamespace(
                head_dim=hd,
                has_attention_sinks=sinks,
                hf_config=SimpleNamespace(
                    architectures=["LlamaForCausalLM"], **hf_extra
                ),
                hf_text_config=SimpleNamespace(),
            )

        for dtype in ("mlx_q8", "mlx_q4"):
            self.assertIn(dtype, BUILT_IN_KV_CACHE_DTYPES)
            self.assertIn(dtype, KV_CACHE_DTYPE_CHOICES)
            self.assertEqual(
                ServerArgs(model_path="d", kv_cache_dtype=dtype).kv_cache_dtype, dtype
            )

        cases = [
            ("auto", "mlx_q8", False, True, _cfg(), "MLX"),
            ("auto", "mlx_q4", True, False, _cfg(), "MLX"),
            ("cuda", "mlx_q8", True, True, _cfg(), "MLX"),
            *[
                ("mps", "mlx_q8", True, True, _cfg(hd=hd), "head_dim")
                for hd in (32, 96, 0, None)
            ],
            ("mps", "mlx_q4", True, True, _cfg(sinks=True), "sink"),
            ("mps", "mlx_q4", True, True, _cfg(num_sinks=1), "sink"),
            ("mps", "mlx_q4", True, True, _cfg(attention_sinks=True), "sink"),
        ]
        for dev, kv_dt, is_mps, is_mlx, mcfg, ere in cases:
            with (
                mock.patch("sglang.srt.utils.device.is_mps", return_value=is_mps),
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                    return_value=is_mlx,
                ),
                mock.patch.object(kv_cache_hook, "model_config_of", return_value=mcfg),
                self.assertRaisesRegex(ValueError, ere),
            ):
                kv_cache_hook.handle_mlx_quantized_kv_cache_compatibility(
                    ServerArgs(model_path="d", device=dev, kv_cache_dtype=kv_dt)
                )

        base_d = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "vocab_size": 128,
            "max_position_embeddings": 2048,
        }
        ok_d = self._write_hf_config(
            {
                **base_d,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_attention_heads": 4,
                "head_dim": 64,
            }
        )
        bad_d = self._write_hf_config(
            {
                **base_d,
                "hidden_size": 192,
                "intermediate_size": 384,
                "num_attention_heads": 2,
                "head_dim": 96,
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
                model_path=ok_d, device="mps", kv_cache_dtype="mlx_q8"
            ).resolve_once()
            with self.assertRaisesRegex(ValueError, "head_dim"):
                ServerArgs(
                    model_path=bad_d, device="mps", kv_cache_dtype="mlx_q4"
                ).resolve_once()

    @unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
    def test_tp_worker_and_model_runner_validate_kv_cache_dtype(self):
        w = object.__new__(MlxTpModelWorker)
        w.model_config, w.gpu_id, w.nccl_port, w.is_draft_worker = (
            SimpleNamespace(),
            0,
            0,
            False,
        )
        w.server_args = ServerArgs(
            model_path="d", device="mps", kv_cache_dtype="mlx_q8"
        )
        w.req_to_token_pool = w.token_to_kv_pool_allocator = w.memory_pool_config = None
        captured = {}
        with (
            get_context().override_server_args(
                model_path="d",
                device="mps",
                kv_cache_dtype="mlx_q8",
                max_total_tokens=None,
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner.MlxModelRunner",
                side_effect=lambda **kw: (
                    captured.update(kw),
                    SimpleNamespace(pool_size=512),
                )[1],
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner_stub.MlxModelRunnerStub",
                return_value=SimpleNamespace(),
            ),
        ):
            w._init_model_runner()
        self.assertEqual(captured.get("kv_cache_dtype"), "mlx_q8")

        mdir = self._write_hf_config({"architectures": ["LlamaForCausalLM"]})
        with (
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner.resolve_model_directory",
                return_value=mdir,
            ),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.model_runner.ensure_remote_code_allowed"
            ),
        ):
            with self.assertRaisesRegex(ValueError, "kv_cache_dtype"):
                MlxModelRunner(model_path=mdir, kv_cache_dtype="fp8_e4m3", pool_size=64)
            for bm, ere in (
                (_make_tiny_llama_model(head_dim=32, dtype=mx.float16), "64"),
                (_make_tiny_llama_model(dtype=mx.float16, with_sinks=True), "sink"),
            ):
                with (
                    mock.patch(
                        "sglang.srt.hardware_backend.mlx.model_runner.mlx_lm_load",
                        return_value=(bm, None, {}),
                    ),
                    self.assertRaisesRegex(ValueError, ere),
                ):
                    MlxModelRunner(
                        model_path=mdir, kv_cache_dtype="mlx_q8", pool_size=64
                    )
            for dn, bits in (("mlx_q8", 8), ("mlx_q4", 4)):
                with mock.patch(
                    "sglang.srt.hardware_backend.mlx.model_runner.mlx_lm_load",
                    return_value=(_make_tiny_llama_model(dtype=mx.float16), None, {}),
                ):
                    r = MlxModelRunner(model_path=mdir, kv_cache_dtype=dn, pool_size=64)
                self.assertEqual((r._kv_quant_bits, r._kv_quant_group_size), (bits, 64))


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxQuantizedKVPoolAndAutoSizing(CustomTestCase):
    """MlxAttentionKVPool quantized layout, zero-requant round-trip, and budget sizing."""

    def test_pool_contract_validation_layout_roundtrip_and_auto_sizing(self):
        self.assertFalse(MlxAttentionKVPool(8, 2, 2, 64, mx.float16).is_quantized)
        for bad_kw in (
            {"head_dim": 64, "quant_bits": 2},
            {"head_dim": 96, "quant_bits": 8, "quant_group_size": 64},
        ):
            with self.assertRaises(ValueError):
                MlxAttentionKVPool(8, 1, 2, **bad_kw)

        mx.random.seed(0)
        for bits, pdim in ((8, 32), (4, 16)):
            pool = MlxAttentionKVPool(
                10, 2, 4, 128, mx.bfloat16, quant_bits=bits, quant_group_size=64
            )
            self.assertTrue(pool.is_quantized and len(pool.all_buffers()) == 12)
            self.assertEqual(
                (
                    pool.k_buffer[0].dtype,
                    pool.k_buffer[0].shape,
                    pool.k_scales[0].shape,
                ),
                (mx.uint32, (10, 4, pdim), (10, 4, 2)),
            )
            kq = mx.quantize(
                mx.random.normal((2, 3, 4, 128)).astype(mx.bfloat16),
                group_size=64,
                bits=bits,
            )
            vq = mx.quantize(
                mx.random.normal((2, 3, 4, 128)).astype(mx.bfloat16),
                group_size=64,
                bits=bits,
            )
            slots = mx.array([2, 5, 7], dtype=mx.int32)
            pool.set_kv_all_layers(slots, kq, vq)
            mx.eval(*pool.all_buffers())
            for li in range(2):
                gk, gv = pool.get_kv(li, slots)
                for idx in range(3):
                    self.assertTrue(
                        mx.array_equal(gk[idx], kq[idx][li])
                        and mx.array_equal(gv[idx], vq[idx][li])
                    )
            pool.clear()
            mx.eval(*pool.all_buffers())
            for b in pool.all_buffers():
                self.assertEqual(mx.sum(mx.abs(b.astype(mx.float32))).item(), 0.0)

        self.assertEqual(
            MlxAttentionKVPool.bytes_per_layer_slot(8, 128, mx.float16), 4096
        )
        self.assertEqual(
            MlxAttentionKVPool.bytes_per_layer_slot(8, 128, mx.float16, quant_bits=8),
            2176,
        )
        self.assertEqual(
            MlxAttentionKVPool.bytes_per_layer_slot(8, 128, mx.float16, quant_bits=4),
            1152,
        )

        model = _make_tiny_llama_model(
            head_dim=128, num_heads=16, num_kv_heads=8, dtype=mx.float16
        )
        layers, attrs = find_attention_layers(model)

        def sized_for(qb):
            r = MlxModelRunner.__new__(MlxModelRunner)
            r._cache_layout = MlxModelCacheLayout.from_attention_discovery(
                layers, attrs
            )
            r._mem_fraction_static, r._kv_quant_bits, r._kv_quant_group_size = (
                0.8,
                qb,
                64,
            )
            r.disable_radix_cache, r.model = False, model
            return r

        with (
            mock.patch(
                "psutil.virtual_memory",
                return_value=SimpleNamespace(available=16 * 1024**3),
            ),
            mock.patch(
                "mlx.core.device_info",
                return_value={"max_recommended_working_set_size": 16 * 1024**3},
            ),
            mock.patch("mlx.core.get_active_memory", return_value=1 * 1024**3),
        ):
            fp_sz, q8_sz, q4_sz = (
                sized_for(None)._compute_pool_size(None),
                sized_for(8)._compute_pool_size(None),
                sized_for(4)._compute_pool_size(None),
            )
        self.assertTrue(1.85 < q8_sz / fp_sz < 1.91 and 3.52 < q4_sz / fp_sz < 3.60)


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxQuantizedPerRequestCachesAndPoolSync(CustomTestCase):
    """Quantized per-request caches, .bits guard, reclamation, and zero-requant sync."""

    def test_cache_bits_guard_growth_reclamation_and_windowed_parity(self):
        upool = MlxAttentionKVPool(4, 1, 2, 64, mx.float16)
        for cache in (
            ContiguousAttentionKVCache(16),
            WindowedAttentionKVCache(4),
            PoolBackedAttentionKVCache(upool, 0, mx.array([1, 2], dtype=mx.int32), 2),
        ):
            self.assertFalse(hasattr(cache, "bits") or hasattr(cache, "group_size"))

        mx.random.seed(1)
        for bits in (8, 4):
            c = ContiguousAttentionKVCache(
                max_seq_len=4, quant_bits=bits, quant_group_size=64
            )
            ok1, _ = c.update_and_fetch(
                mx.random.normal((1, 2, 3, 64)).astype(mx.float16),
                mx.random.normal((1, 2, 3, 64)).astype(mx.float16),
            )
            self.assertEqual((len(ok1), len(MlxModelRunner._cache_arrays(c))), (3, 6))
            c.reset()
            self.assertIsNotNone(c.keys)

            kb = mx.random.normal((1, 2, 6, 64)).astype(mx.float16)
            c.update_and_fetch(kb, mx.random.normal((1, 2, 6, 64)).astype(mx.float16))
            kt = mx.random.normal((1, 2, 1, 64)).astype(mx.float16)
            c.write_token(kt, mx.random.normal((1, 2, 1, 64)).astype(mx.float16))
            self.assertEqual((c.offset, c.max_seq_len), (7, 8))
            gk, _ = c.get_kv(window=3)
            rk = mx.quantize(
                mx.concatenate([kb, kt], axis=2)[:, :, -3:, :], group_size=64, bits=bits
            )
            mx.eval(*gk, *rk)
            for idx in range(3):
                self.assertTrue(mx.array_equal(gk[idx], rk[idx]))
            c.reset()
            self.assertIsNone(c.keys)
            self.assertEqual((c.max_seq_len, c.bits), (4, bits))

            full, win = (
                ContiguousAttentionKVCache(64, quant_bits=bits),
                WindowedAttentionKVCache(4, quant_bits=bits),
            )
            for ln in (3, 4, 2, 1, 1):
                kc, vc = (
                    mx.random.normal((1, 2, ln, 64)).astype(mx.float16),
                    mx.random.normal((1, 2, ln, 64)).astype(mx.float16),
                )
                (full.write_token if ln == 1 else full.update_and_fetch)(kc, vc)
                (win.write_token if ln == 1 else win.update_and_fetch)(kc, vc)
            fk, _ = full.get_kv(window=4)
            wk, _ = win.get_kv(window=4)
            mx.eval(*fk, *wk)
            for idx in range(3):
                self.assertTrue(mx.array_equal(wk[idx], fk[idx]))
            self.assertLessEqual(win.keys[0].shape[2], 8)

    def test_pool_sync_and_pool_bound_quantized_cache_and_gates(self):
        mx.random.seed(3)
        noop = lambda *a, **kw: None
        for bits in (8, 4):
            pool = MlxAttentionKVPool(
                16, 2, 2, 64, mx.float16, quant_bits=bits, quant_group_size=64
            )
            r = _init_runner_stub(
                _make_tiny_llama_model(dtype=mx.float16),
                kv_cache_dtype=f"mlx_q{bits}",
                pool=pool,
                aot=MlxAOTKernelSet(
                    paged_decode_attn=MlxAOTPagedDecodeKernel(64, 4, 2, noop, noop)
                ),
            )
            self.assertFalse(r._can_use_paged_decode_pool_direct())
            r._aot_kernels = MlxAOTKernelSet(
                paged_decode_attn=MlxAOTPagedDecodeKernel(
                    64, 4, 2, noop, noop, noop, noop
                )
            )
            self.assertTrue(r._can_use_paged_decode_pool_direct())

            kp, vp = (
                mx.random.normal((2, 3, 2, 64)).astype(mx.float16),
                mx.random.normal((2, 3, 2, 64)).astype(mx.float16),
            )
            cont = r._acquire_cache()
            for li in range(2):
                cont[li].update_and_fetch(
                    kp[li : li + 1].transpose(0, 2, 1, 3),
                    vp[li : li + 1].transpose(0, 2, 1, 3),
                )
            r._sync_new_kv_to_pool(cont, 0, [1, 2, 3])
            mx.eval(*pool.all_buffers())

            pbc = r._cache_with_pool_backed_attention([1, 2, 3], 3)
            for li in range(2):
                ok, _ = pbc[li].update_and_fetch(
                    mx.random.normal((1, 2, 2, 64)).astype(mx.float16),
                    mx.random.normal((1, 2, 2, 64)).astype(mx.float16),
                )
                pk, _ = pool.get_kv(li, mx.array([1, 2, 3], dtype=mx.int32))
                mx.eval(*ok, *pk)
                for idx in range(3):
                    self.assertTrue(
                        mx.array_equal(ok[idx][0, :, :3, :], pk[idx].transpose(1, 0, 2))
                    )
            mat = r._materialize_pool_backed_attention(pbc)
            for idx in range(3):
                self.assertTrue(
                    mx.array_equal(mat[0].get_kv()[0][idx], pbc[0]._full_keys[idx])
                )
            r._sync_pool_backed_new_kv_to_pool(pbc, [4, 5])
            mx.eval(*pool.all_buffers())

            with self.assertRaises(ValueError):
                ContiguousAttentionKVCache(max_seq_len=4).bind_pooled_slots(
                    pool, 0, [1, 2], 2, 64, mx.float16
                )
            eb = ContiguousAttentionKVCache(
                max_seq_len=4, quant_bits=bits, quant_group_size=64
            )
            eb.bind_pooled_slots(pool, 0, [], 2, 64, mx.float16)
            self.assertEqual(eb.get_kv()[0][0].shape, (1, 2, 0, 64 // (32 // bits)))
            b = ContiguousAttentionKVCache(
                max_seq_len=2, quant_bits=bits, quant_group_size=64
            )
            b.bind_pooled_slots(pool, 0, [1, 2], 2, 64, mx.float16)
            b.record_pooled_token(pool, 0, 3, 2, 64, mx.float16)
            b.write_token(
                mx.random.normal((1, 2, 1, 64)).astype(mx.float16),
                mx.random.normal((1, 2, 1, 64)).astype(mx.float16),
            )
            b.reset()
            self.assertTrue(b.keys is None and b.bits == bits)


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, _SKIP_REASON)
class TestMlxQuantizedBatchedDecodeAndE2E(CustomTestCase):
    """Quantized batched decode, AOT gating, single-copy paged decode, and Qwen3 E2E."""

    def test_aot_float_kernels_are_gated_off_for_quantized_kv(self):
        model = _make_tiny_llama_model(num_layers=1, dtype=mx.float16)
        qpool = MlxAttentionKVPool(
            16, 1, 2, 64, mx.float16, quant_bits=8, quant_group_size=64
        )
        runner = _init_runner_stub(
            model, kv_cache_dtype="mlx_q8", pool=qpool, aot=MlxAOTKernelSet()
        )
        fake_fn = mock.MagicMock(side_effect=AssertionError("float AOT kernel called"))
        for q_ret, exp_pd in (
            ((None, None), False),
            ((mock.MagicMock(), mock.MagicMock()), True),
        ):
            with (
                envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(True),
                envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.aot._load_metal_rope_pool_fused",
                    return_value=fake_fn,
                ),
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.aot._load_metal_paged_decode_attn",
                    return_value=(fake_fn, fake_fn),
                ),
                mock.patch(
                    "sglang.srt.hardware_backend.mlx.aot._load_metal_paged_decode_attn_quant",
                    return_value=q_ret,
                ),
            ):
                ks = runner._build_aot_kernels()
            self.assertFalse(ks.rope.enabled)
            self.assertEqual(
                (ks.paged_decode_attn.enabled, ks.paged_decode_attn.supports_quantized),
                (exp_pd, exp_pd),
            )

        c0 = ContiguousAttentionKVCache(
            max_seq_len=16, quant_bits=8, quant_group_size=64
        )
        c0.update_and_fetch(
            mx.random.normal((1, 2, 2, 64)).astype(mx.float16),
            mx.random.normal((1, 2, 2, 64)).astype(mx.float16),
        )
        ctx = BatchedDecodeContext(1, [2], [[c0]], full_kv_pool_index_by_layer={0: 0})
        ctx.aot.rope = SimpleNamespace(
            kernel=MlxAOTRoPEKernel(
                10000.0,
                {"head_dim": 64, "rope_dim": 64, "num_qo_heads": 4, "num_kv_heads": 2},
                fake_fn,
            ),
            kv_pool=qpool,
            new_token_slots=mx.array([3], dtype=mx.int32),
        )
        ctx.aot.paged_decode = SimpleNamespace(
            kernel=MlxAOTPagedDecodeKernel(64, 4, 2, fake_fn, fake_fn),
            kv_pool=qpool,
            page_table=mx.array([[1, 2, 3]], dtype=mx.int32),
            new_token_slots=mx.array([3], dtype=mx.int32),
            new_token_slots_list=[3],
        )
        set_context(ctx)
        try:
            mx.eval(
                model.model.layers[0].self_attn(
                    mx.random.normal((1, 1, 256)).astype(mx.float16)
                )
            )
        finally:
            clear_context()
        fake_fn.assert_not_called()

    def test_quantized_batched_decode_matches_single_request_gqa_windowed_and_gated(
        self,
    ):
        class _GatedAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_heads, self.n_kv_heads, self.head_dim, self.scale = (
                    4,
                    2,
                    64,
                    64**-0.5,
                )
                self.q_proj, self.k_proj, self.v_proj, self.o_proj = (
                    nn.Linear(256, 512, bias=False),
                    nn.Linear(256, 128, bias=False),
                    nn.Linear(256, 128, bias=False),
                    nn.Linear(256, 256, bias=False),
                )
                self.rope = nn.RoPE(64, traditional=False, base=10000.0)

            def __call__(self, x, mask=None, cache=None):
                b, s, _ = x.shape
                q, gate = mx.split(self.q_proj(x).reshape(b, s, 4, 128), 2, axis=-1)
                off = cache.offset if cache else 0
                q = self.rope(q.transpose(0, 2, 1, 3), offset=off)
                k = self.rope(
                    self.k_proj(x).reshape(b, s, 2, 64).transpose(0, 2, 1, 3),
                    offset=off,
                )
                v = self.v_proj(x).reshape(b, s, 2, 64).transpose(0, 2, 1, 3)
                if cache is not None:
                    k, v = cache.update_and_fetch(k, v)
                out = mlx_lm_sdpa(q, k, v, cache=cache, scale=self.scale, mask=mask)
                return self.o_proj(
                    out.transpose(0, 2, 1, 3).reshape(b, s, -1)
                    * mx.sigmoid(gate.reshape(b, s, -1))
                )

        mx.random.seed(7)
        base_a = (
            _make_tiny_llama_model(num_layers=1, dtype=mx.float16)
            .model.layers[0]
            .self_attn
        )
        gated_a = _GatedAttn()
        gated_a.set_dtype(mx.float16)
        mx.eval(base_a.parameters(), gated_a.parameters())

        for bits in (8, 4):
            for mod, win in ((base_a, None), (base_a, 4), (gated_a, None)):
                wrap = MLXAttentionWrapper(mod, layer_idx=0, window_size=win)
                p0, p1 = (
                    mx.random.normal((1, 3, 256)).astype(mx.float16),
                    mx.random.normal((1, 7, 256)).astype(mx.float16),
                )
                s0, s1 = (
                    mx.random.normal((1, 1, 256)).astype(mx.float16),
                    mx.random.normal((1, 1, 256)).astype(mx.float16),
                )
                caches = [
                    WindowedAttentionKVCache(win, quant_bits=bits)
                    if win
                    else ContiguousAttentionKVCache(32, quant_bits=bits)
                    for _ in range(4)
                ]
                r0, r1, b0, b1 = caches
                for c, p in ((r0, p0), (r1, p1), (b0, p0), (b1, p1)):
                    mod(
                        p,
                        mask=c.make_mask(p.shape[1], window_size=win)
                        if win
                        else "causal",
                        cache=c,
                    )
                ref = mx.concatenate(
                    [
                        mod(
                            s0,
                            mask=r0.make_mask(1, window_size=win) if win else None,
                            cache=r0,
                        ),
                        mod(
                            s1,
                            mask=r1.make_mask(1, window_size=win) if win else None,
                            cache=r1,
                        ),
                    ],
                    axis=0,
                )
                set_context(BatchedDecodeContext(2, [3, 7], [[b0, b1]]))
                try:
                    bat = wrap(mx.concatenate([s0, s1], axis=0))
                finally:
                    clear_context()
                mx.eval(ref, bat)
                self.assertLess(
                    mx.max(
                        mx.abs(bat.astype(mx.float32) - ref.astype(mx.float32))
                    ).item(),
                    1e-2,
                )

    def test_synthetic_quantized_lifecycle_pure_mlx_and_metal_single_copy(self):
        modes = [False, True] if _has_quant_metal_paged_decode() else [False]
        c1, c2, s1, s2, dec_slots = (
            [1, 2, 3, 4],
            [5, 6, 7],
            [1, 2, 3, 4],
            [5, 6, 7],
            [8, 9, 10, 11],
        )

        for kv_dtype in ("mlx_q8", "mlx_q4"):
            results = {}
            for use_paged in modes:
                mx.random.seed(31)
                m = _make_tiny_llama_model(num_layers=3, dtype=mx.float16)
                mx.eval(m.parameters())
                with (
                    envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(use_paged),
                    envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(use_paged),
                ):
                    r = _init_runner_stub(m, kv_cache_dtype=kv_dtype)
                if use_paged:
                    self.assertTrue(
                        not r._aot_kernels.rope.enabled
                        and r._can_use_paged_decode_pool_direct()
                    )
                r._req_to_token_pool.req_to_token[0, :11] = torch.tensor(
                    s1 + s2 + dec_slots, dtype=torch.int32
                )
                r._req_to_token_pool.req_to_token[1, :5] = torch.tensor(
                    [30, 31, 32, 33, 34], dtype=torch.int32
                )
                kv0, kv_b = _kv_req(7), _kv_req(3)
                r.prefill("r0", c1, c1, [], s1, 0, req=kv0, needs_logits=False)
                out_r0 = [r.extend("r0", c2, s2, needs_logits=True)]
                r.prefill("rb", [7, 8, 9], [7, 8, 9], [], [30, 31, 32], 1, req=kv_b)
                if use_paged:
                    self.assertIsNone(r._req_caches["r0"][0].keys)
                out_r0.extend(_chain_decode(r, ["r0", "rb"], [kv0, kv_b], 2))
                if use_paged:
                    self.assertIsNone(r._req_caches["r0"][0].keys)
                r.remove_request("rb")
                out_r0.append(r.decode_batch(["r0"])[0])
                if use_paged:
                    self.assertIsNotNone(r._req_caches["r0"][0].keys)
                r.release_request_row("r0", kv0.kv.kv_allocated_len)
                r.remove_request("r0")

                hit_slots = (s1 + s2 + dec_slots)[:9]
                r._req_to_token_pool.req_to_token[2, :12] = torch.tensor(
                    hit_slots + [40, 41, 42], dtype=torch.int32
                )
                kv_h, full_p = _kv_req(11), c1 + c2 + out_r0[:2] + [14, 15]
                t_hit = r.prefill(
                    "r_hit", [14, 15], full_p, hit_slots, [40, 41], 2, req=kv_h
                )
                kv_h.kv.kv_allocated_len += 1
                d_hit = r.decode_batch(["r_hit"])[0]
                if use_paged:
                    self.assertIsNone(r._req_caches["r_hit"][0].keys)
                else:
                    r._req_to_token_pool.req_to_token[3, :11] = torch.tensor(
                        list(range(50, 61)), dtype=torch.int32
                    )
                    self.assertEqual(
                        t_hit,
                        r.prefill(
                            "r_fresh", full_p, full_p, [], list(range(50, 61)), 3
                        ),
                    )
                results[use_paged] = (out_r0, [t_hit, d_hit])
            if len(modes) == 2:
                self.assertEqual(results[True], results[False])

    @unittest.skipUnless(
        _has_quant_metal_paged_decode(), "Requires Metal quantized decode"
    )
    def test_qwen3_4bit_quantized_e2e_metal_single_copy_and_memory_drop(self):
        model_path = _resolve_local_qwen3_4bit()
        if not model_path:
            self.skipTest("Qwen3-0.6B-4bit not present in local cache")
        from mlx_lm import load as mlx_load
        from mlx_lm.models.cache import QuantizedKVCache
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        prompt_ids = list(
            tok.encode(
                "def fibonacci(n):\n    if n <= 1:\n        return n\n    return"
            )
        )
        suffix_ids = prompt_ids[-2:]
        split, pool_size = len(prompt_ids) // 2, 1024

        ref_model, _ = mlx_load(model_path)
        ref_tokens = {}
        try:
            for bits in (8, 4):
                rc = [
                    QuantizedKVCache(group_size=64, bits=bits) for _ in ref_model.layers
                ]
                x, seq = mx.array([prompt_ids], dtype=mx.int32), []
                for _ in range(5):
                    nxt = int(
                        mx.argmax(ref_model(x, cache=rc)[:, -1, :], axis=-1).item()
                    )
                    seq.append(nxt)
                    x = mx.array([[nxt]], dtype=mx.int32)
                ref_tokens[bits] = seq
        finally:
            del ref_model
            gc.collect()
            mx.clear_cache()

        def run_qwen3(kv_dtype: str, use_paged: bool, prefix_override=None):
            gc.collect()
            mx.clear_cache()
            r2t = ReqToTokenPool(4, pool_size, device="cpu", enable_memory_saver=False)
            with (
                envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(use_paged),
                envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(use_paged),
            ):
                runner = MlxModelRunner(
                    model_path=model_path, kv_cache_dtype=kv_dtype, pool_size=pool_size
                )
            try:
                runner._max_seq_len = pool_size
                runner.init_cache_pools(r2t)
                self.assertEqual(runner._can_use_paged_decode_pool_direct(), use_paged)
                mx.eval(*runner._attention_kv_pool.all_buffers())
                gc.collect()
                mx.clear_cache()
                mem0, pbytes = (
                    mx.get_active_memory(),
                    sum(b.nbytes for b in runner._attention_kv_pool.all_buffers()),
                )
                s1, s2 = (
                    list(range(1, split + 1)),
                    list(range(split + 1, len(prompt_ids) + 1)),
                )
                dec_slots = list(range(len(prompt_ids) + 1, len(prompt_ids) + 7))
                r2t.req_to_token[0, : len(prompt_ids) + 6] = torch.tensor(
                    s1 + s2 + dec_slots, dtype=torch.int32
                )
                kv0 = _kv_req(len(prompt_ids))
                runner.prefill(
                    "q0",
                    prompt_ids[:split],
                    prompt_ids[:split],
                    [],
                    s1,
                    0,
                    req=kv0,
                    needs_logits=False,
                )
                out0 = [runner.extend("q0", prompt_ids[split:], s2, needs_logits=True)]

                cap_log, orig_sel = [], runner._select_tokens_with_logprobs
                runner._select_tokens_with_logprobs = lambda ll, *a, **kw: (
                    cap_log.append(ll[0].astype(mx.float32)) if not cap_log else None,
                    orig_sel(ll, *a, **kw),
                )[-1]
                try:
                    out0.extend(_chain_decode(runner, ["q0"], [kv0], 4))
                finally:
                    runner._select_tokens_with_logprobs = orig_sel
                mx.eval(cap_log[0])
                if use_paged:
                    self.assertIsNone(runner._req_caches["q0"][0].keys)
                gc.collect()
                mx.clear_cache()
                kv_delta = mx.get_active_memory() - mem0

                runner.release_request_row("q0", kv0.kv.kv_allocated_len)
                runner.remove_request("q0")
                hit_slots = s1 + s2 + dec_slots[:4]
                r2t.req_to_token[1, : len(hit_slots) + len(suffix_ids) + 2] = (
                    torch.tensor(
                        hit_slots + list(range(100, 100 + len(suffix_ids) + 2)),
                        dtype=torch.int32,
                    )
                )
                kv1 = _kv_req(len(hit_slots) + len(suffix_ids))
                out1 = [
                    runner.prefill(
                        "q1",
                        suffix_ids,
                        prompt_ids + out0[:4] + suffix_ids,
                        hit_slots,
                        list(range(100, 100 + len(suffix_ids))),
                        1,
                        req=kv1,
                    )
                ]
                for _ in range(2):
                    kv1.kv.kv_allocated_len += 1
                    out1.append(runner.decode_batch(["q1"])[0])
                if use_paged:
                    self.assertIsNone(runner._req_caches["q1"][0].keys)
                fresh_tok = None
                if prefix_override is not None:
                    ov = prompt_ids + prefix_override + suffix_ids
                    ov_slots = list(range(200, 200 + len(ov)))
                    r2t.req_to_token[2, : len(ov)] = torch.tensor(
                        ov_slots, dtype=torch.int32
                    )
                    fresh_tok = runner.prefill(
                        "q2", ov, ov, [], ov_slots, 2, req=_kv_req(len(ov))
                    )
                return out0, out1, cap_log[0], fresh_tok, pbytes, kv_delta
            finally:
                runner.clear()
                del runner
                gc.collect()
                mx.clear_cache()

        for kv_dtype, bits in (("mlx_q8", 8), ("mlx_q4", 4)):
            out0_pd, out1_pd, log0_pd, _, pbytes, d_pd = run_qwen3(kv_dtype, True)
            out0_rf, out1_rf, log0_rf, fresh_tok, _, d_rf = run_qwen3(
                kv_dtype, False, out0_pd[:4] if bits == 4 else None
            )
            self.assertEqual(out0_rf, ref_tokens[bits])
            if bits == 8:
                self.assertEqual((out0_pd, out1_pd), (out0_rf, out1_rf))
            else:
                self.assertEqual((out0_pd[:2], out1_pd[0]), (out0_rf[:2], fresh_tok))
                self.assertTrue(all(0 <= t < tok.vocab_size for t in out0_pd + out1_pd))
            cos0 = float(
                (
                    mx.sum(log0_pd * log0_rf)
                    / (mx.linalg.norm(log0_pd) * mx.linalg.norm(log0_rf))
                ).item()
            )
            self.assertTrue(bool(mx.all(mx.isfinite(log0_pd)).item()) and cos0 > 0.97)
            self.assertGreater(1.0 - ((pbytes + d_pd) / max(pbytes + d_rf, 1)), 0.40)


if __name__ == "__main__":
    unittest.main()
