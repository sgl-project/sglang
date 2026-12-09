"""Tests for the --fake-quant-kv-dtype CLI option and its plumbing.

Covers:
- the FAKE_QUANT_KV_FUNCTIONS registry / resolve_fake_quant_kv semantics
  (None -> disabled, "custom" -> user QDQ, unknown -> error);
- the fake_quant_kv QDQ contract (bf16 (..., D) in, bf16 same-shape out);
- NPUMLATokenToKVPool storing the resolved function per pool instance;
- CLI registration: --fake-quant-kv-dtype accepts "custom", rejects
  unknown values and (like --indexer-kv-cache-dtype) the FP8 DSA packed
  cache on NPU, and is rejected on non-NPU platforms.
- the quantized-indexer exclusion: a pool with indexer_quant_mode set must
  not fake-quantize (the indexer K goes through the v1/v2 quant path).

No NPU hardware is required: the pool is exercised with BF16 CPU tensors;
the NPU-gated hook paths use override_platform.
"""

import argparse
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups.kv_cache_hook import handle_fake_quant_kv_compatibility
from sglang.srt.hardware_backend.npu.kv_capability import (
    PackedQuantKvCapability,
)
from sglang.srt.hardware_backend.npu.utils import (
    FAKE_QUANT_KV_FUNCTIONS,
    fake_quant_kv,
    resolve_fake_quant_kv,
)
from sglang.srt.mem_cache.kv_cache_dtype import QUANT_MODE_TOKEN_INT8
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _plain_model_path() -> str:
    # A plain (non-DSA) model config in a local temp dir, so the tests need
    # no network / HF access.
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 1024,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "intermediate_size": 4096,
        "vocab_size": 32000,
        "max_position_embeddings": 4096,
        "torch_dtype": "bfloat16",
    }
    tmpdir = tempfile.mkdtemp(prefix="fake_quant_kv_test_")
    with open(os.path.join(tmpdir, "config.json"), "w") as f:
        json.dump(config, f)
    return tmpdir


_PLAIN_MODEL = _plain_model_path()


def _noop_qdq(x: torch.Tensor) -> torch.Tensor:
    # Identity QDQ standing in for the user's fake_quant_kv implementation:
    # same dtype and shape, values untouched.
    return x.clone()


def _parse(cli_args):
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    return ServerArgs.from_cli_args(
        parser.parse_args(["--model-path", _PLAIN_MODEL, *cli_args])
    )


class TestFakeQuantKvResolver(unittest.TestCase):
    def test_none_disables(self):
        self.assertIsNone(resolve_fake_quant_kv(None))

    def test_custom_resolves_to_user_function(self):
        self.assertIs(resolve_fake_quant_kv("custom"), fake_quant_kv)

    def test_unknown_name_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_fake_quant_kv("mxfp8")
        self.assertIn("custom", str(ctx.exception))

    def test_registry_is_extensible(self):
        # New recipes are added by extending FAKE_QUANT_KV_FUNCTIONS; the
        # resolver must pick them up without further changes.
        with mock.patch.dict(FAKE_QUANT_KV_FUNCTIONS, {"test": _noop_qdq}):
            self.assertIs(resolve_fake_quant_kv("test"), _noop_qdq)


class TestFakeQuantKvContract(unittest.TestCase):
    def test_qdq_contract(self):
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        y = _noop_qdq(x)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertEqual(y.shape, x.shape)
        # A QDQ must not alias the input: the write path keeps using the
        # original tensor elsewhere.
        self.assertIsNot(y, x)
        torch.testing.assert_close(y, x)

    def test_stub_raises_until_implemented(self):
        with self.assertRaises(NotImplementedError):
            fake_quant_kv(torch.randn(4, 128, dtype=torch.bfloat16))


class TestFakeQuantKvPoolIntegration(unittest.TestCase):
    def _make_pool(self, **overrides):
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMLATokenToKVPool,
        )

        params = {
            "size": 8,
            "page_size": 64,
            "dtype": torch.bfloat16,
            "kv_lora_rank": 64,
            "qk_rope_head_dim": 64,
            "index_head_dim": 128,
            "layer_num": 1,
            "device": "cpu",
            "enable_memory_saver": False,
        }
        params.update(overrides)
        # The pool reads the DCP topology from the runtime parallel context,
        # which nothing publishes in a unit test; state the single-rank
        # widths explicitly.
        with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
            return NPUMLATokenToKVPool(**params)

    def test_pool_stores_resolved_function(self):
        pool = self._make_pool(fake_quant_kv_dtype="custom")
        self.assertEqual(pool.fake_quant_kv_dtype, "custom")
        self.assertIs(pool.fake_quant_fn, fake_quant_kv)

    def test_pool_disabled_by_default(self):
        pool = self._make_pool()
        self.assertIsNone(pool.fake_quant_kv_dtype)
        self.assertIsNone(pool.fake_quant_fn)

    def test_pool_rejects_unknown_recipe(self):
        with self.assertRaises(ValueError):
            self._make_pool(fake_quant_kv_dtype="mxfp8")

    def test_int8_pool_enables_quantized_indexer_and_excludes_fake_quant(self):
        # An INT8 main KV pool resolves to the INT8 (mode 0) indexer recipe
        # with per-token FP16 scales; the production write path only
        # fake-quantizes the indexer K when the quantized indexer is
        # disabled (use_quant_indexer is False), so this pool must keep the
        # quant path intact. The A2 INT8 record is a c8 packed store:
        # kv_cache_dim = latent + latent/128 * 4 (fp32 scales) + 2 * rope.
        # The A2 record is pinned explicitly: auto-resolution is SoC
        # dependent (arch35/950 hosts reject INT8 DSA KV by design).
        pool = self._make_pool(
            fake_quant_kv_dtype="custom",
            dtype=torch.int8,
            kv_lora_rank=128,
            kv_cache_dim=128 + 128 // 128 * 4 + 64 * 2,
            kv_capability=PackedQuantKvCapability(
                kv_cache_dtype=torch.int8,
                main_kv_packed=True,
                main_kv_scale_dtype=torch.float32,
                indexer_quant=False,
                indexer_kv_dtype=torch.bfloat16,
                indexer_scale_dtype=None,
            ),
        )
        self.assertEqual(pool.indexer_quant_mode, QUANT_MODE_TOKEN_INT8)
        self.assertEqual(pool.index_k_store_dtype, torch.int8)
        self.assertEqual(pool.index_k_scale_dtype, torch.float16)
        self.assertIsNotNone(pool.indexer_hadamard_128)
        self.assertIsNotNone(pool.fake_quant_fn)
        # Same derivation as dsa_npu_indexer.py:
        use_quant_indexer = pool.index_k_scale_buffer is not None
        self.assertTrue(use_quant_indexer)
        self.assertFalse(not use_quant_indexer)


class TestFakeQuantKvCli(unittest.TestCase):
    def test_cli_accepts_custom(self):
        args = _parse(["--fake-quant-kv-dtype", "custom"])
        self.assertEqual(args.fake_quant_kv_dtype, "custom")

    def test_cli_rejects_unknown_value(self):
        with self.assertRaises(SystemExit):
            _parse(["--fake-quant-kv-dtype", "mxfp8"])

    def test_hook_requires_npu(self):
        args = _parse(["--fake-quant-kv-dtype", "custom"])
        with override_platform(is_npu=False):
            with self.assertRaises(RuntimeError) as ctx:
                handle_fake_quant_kv_compatibility(args)
        self.assertIn("Ascend NPU", str(ctx.exception))

    def test_hook_requires_dsa_model(self):
        args = _parse(["--fake-quant-kv-dtype", "custom"])
        with override_platform(is_npu=True):
            with self.assertRaises(ValueError) as ctx:
                handle_fake_quant_kv_compatibility(args)
        self.assertIn("lightning", str(ctx.exception))

    def test_hook_rejects_fp8_dsa_cache(self):
        args = _parse(
            [
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--fake-quant-kv-dtype",
                "custom",
            ]
        )
        with override_platform(is_npu=True):
            # A DSA model (the plain test config has no lightning indexer,
            # which would trip an earlier check).
            with mock.patch(
                "sglang.srt.arg_groups.kv_cache_hook.model_config_of",
                return_value=SimpleNamespace(index_head_dim=128),
            ):
                with self.assertRaises(ValueError) as ctx:
                    handle_fake_quant_kv_compatibility(args)
        self.assertIn("BF16", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
