# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ``sglang.srt.layers.attention.minimax_sparse`` subpackage."""

import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.attention.minimax_sparse.base as base_mod
import sglang.srt.layers.attention.minimax_sparse.bf16_backend as bf16_mod
from sglang.srt.environ import envs
from sglang.srt.layers.attention.minimax_sparse import (
    MiniMaxBF16SparseAttnBackend,
    MiniMaxROCmSparseAttnBackend,
    MiniMaxSparseAttnBackend,
)
from sglang.srt.layers.attention.minimax_sparse_ops import indexer_cp as indexer_cp_mod
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _bare_sparse_pool(pool_cls=MiniMaxSparseKVPool, main_dtype=torch.bfloat16):
    """A MiniMaxSparseKVPool shell with only the attributes the backends read.

    The real constructor allocates GPU memory, so tests share this single
    constructor-bypass site instead of adding new ones.
    """
    pool = object.__new__(pool_cls)
    pool.page_size = 128
    pool.main_pool = SimpleNamespace(dtype=main_dtype, head_num=1)
    return pool


class TestMiniMaxSparseSubpackageDispatch(CustomTestCase):
    def _runner(self, quantization=None):
        return SimpleNamespace(
            model_config=SimpleNamespace(quantization=quantization),
        )

    def test_package_import_keeps_concrete_backends_lazy(self):
        """Importing ``minimax_sparse`` must not eagerly load ``msa_v1_backend`` /
        ``msa_plan`` (which mutates ``FMHA_SM100_ALLOW_JIT`` and scans package metadata)."""
        code = "\n".join(
            [
                "import os, sys",
                "os.environ.pop('FMHA_SM100_ALLOW_JIT', None)",
                "import sglang.srt.layers.attention.minimax_sparse",
                "assert 'FMHA_SM100_ALLOW_JIT' not in os.environ",
                "for mod in ('msa_v1_backend', 'bf16_backend', 'rocm_backend', 'npu_backend'):",
                "    assert f'sglang.srt.layers.attention.minimax_sparse.{mod}' not in sys.modules",
                "assert 'sglang.srt.layers.attention.minimax_sparse_ops.msa_plan' not in sys.modules",
            ]
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_indexer_cp_reads_subclass_fields_after_subclass_init(self):
        """``make_indexer_cp`` inspects ``use_dense_sparse_decode`` and ``kv_is_nvfp4``,
        which subclasses set after ``super().__init__()``."""
        hf_config = SimpleNamespace(
            text_config=None,
            sparse_attention_config={
                "sparse_index_dim": 128,
                "sparse_block_size": 128,
                "sparse_topk_blocks": 16,
                "sparse_num_index_heads": 4,
                "sparse_init_block": 0,
                "sparse_local_block": 1,
                "sparse_attention_freq": [1, 1, 1, 1],
                "sparse_disable_index_value": [1, 1, 1, 1],
                "sparse_score_type": "max",
            },
        )
        seen = []

        def record_make_indexer_cp(backend, runner, sparse_cfg):
            seen.append((backend.use_dense_sparse_decode, backend.kv_is_nvfp4))
            return "cp-sentinel"

        for pool_cls, backend_cls, expect_nvfp4 in (
            (MiniMaxSparseKVPool, MiniMaxBF16SparseAttnBackend, False),
            (MiniMaxM3Nvfp4KVPool, MiniMaxROCmSparseAttnBackend, True),
        ):
            pool = _bare_sparse_pool(pool_cls)
            runner = SimpleNamespace(
                token_to_kv_pool=pool,
                hisparse_coordinator=None,
                req_to_token_pool=SimpleNamespace(
                    row_width=1024, req_to_token=torch.zeros(1, 128)
                ),
                model_config=SimpleNamespace(
                    context_len=1024,
                    num_attention_heads=64,
                    hf_config=hf_config,
                    quantization=None,
                    get_total_num_kv_heads=lambda: 4,
                ),
                server_args=SimpleNamespace(
                    m3_fp8_attn_gemm=False, kv_cache_dtype="auto"
                ),
            )
            with (
                get_context().override_server_args(
                    speculative_algorithm=None,
                    speculative_eagle_topk=None,
                    speculative_num_draft_tokens=None,
                ),
                envs.SGLANG_DISABLE_MSA.override(True),
                envs.SGLANG_MINIMAX_M3_INDEXER_CP.override(True),
                patch.object(
                    indexer_cp_mod,
                    "make_indexer_cp",
                    side_effect=record_make_indexer_cp,
                ),
            ):
                backend = backend_cls(runner)
            self.assertEqual(backend.indexer_cp, "cp-sentinel")
            self.assertEqual(seen[-1], (False, expect_nvfp4))

    def test_linear_verify_funnel_preserves_batch_and_expands_queries(self):
        backend = MiniMaxSparseAttnBackend.__new__(MiniMaxSparseAttnBackend)
        backend._linear_verify = True
        backend.speculative_num_draft_tokens = 3
        backend._linear_verify_meta = None

        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([10, 20], dtype=torch.int32),
            req_pool_indices=torch.tensor([5, 2], dtype=torch.int64),
            out_cache_loc=torch.arange(6, dtype=torch.int64),
        )
        q = torch.zeros(6, 1, 128, dtype=torch.bfloat16)
        seen = []

        def fake_decode(q, k, v, layer, verify_batch, save_kv_cache, **kwargs):
            seen.append(verify_batch)
            return None, torch.stack(
                (verify_batch.req_pool_indices, verify_batch.seq_lens.to(torch.int64)),
                dim=-1,
            )

        backend.forward_decode = fake_decode
        backend._init_linear_verify_metadata(batch)
        idx_o, out = backend.forward_extend(
            q, q, q, None, batch, idx_q=q, idx_k=q, idx_v=None
        )
        self.assertIsNone(idx_o)
        self.assertEqual(
            out.tolist(),
            [[5, 11], [5, 12], [5, 13], [2, 21], [2, 22], [2, 23]],
        )
        self.assertIsNot(seen[0], batch)
        self.assertIs(seen[0].out_cache_loc, batch.out_cache_loc)
        self.assertEqual(batch.seq_lens.tolist(), [10, 20])


class TestMiniMaxSparseFp8KvMsaWarning(CustomTestCase):
    """An fp8_e4m3 main KV cache that cannot enter MSA (because the dense
    backend is not trtllm_mha, so fp8 attn-GEMM mode is off) silently drops
    to the Triton sparse path, which widens fp8 K/V to bf16 on every load —
    a several-fold decode regression with no log line. The backend must
    warn when fp8 is the *reason* MSA is off."""

    _HF_CONFIG = SimpleNamespace(
        text_config=None,
        sparse_attention_config={
            "sparse_index_dim": 128,
            "sparse_block_size": 128,
            "sparse_topk_blocks": 16,
            "sparse_num_index_heads": 4,
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_attention_freq": [1, 1, 1, 1],
            "sparse_disable_index_value": [1, 1, 1, 1],
            "sparse_score_type": "max",
        },
    )

    def _make_backend(self, main_dtype, *, msa_fp8_variant=False):
        pool = _bare_sparse_pool(MiniMaxSparseKVPool, main_dtype)
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            hisparse_coordinator=None,
            req_to_token_pool=SimpleNamespace(
                row_width=1024, req_to_token=torch.zeros(1, 128)
            ),
            model_config=SimpleNamespace(
                context_len=1024,
                num_attention_heads=64,
                hf_config=self._HF_CONFIG,
                quantization=None,
                get_total_num_kv_heads=lambda: 4,
            ),
            server_args=SimpleNamespace(
                # Non-trtllm_mha backend: fp8 attn-GEMM mode cannot engage.
                attention_backend="fa4",
                prefill_attention_backend=None,
                decode_attention_backend=None,
                speculative_draft_attention_backend=None,
                kv_cache_dtype="fp8_e4m3",
            ),
        )
        with (
            get_context().override_server_args(
                speculative_algorithm=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            ),
            envs.SGLANG_DISABLE_MSA.override(False),
            envs.SGLANG_MINIMAX_M3_INDEXER_CP.override(True),
            patch.object(bf16_mod, "msa_available", return_value=True),
            patch.object(
                base_mod, "m3_fp8_attn_gemm_enabled", return_value=msa_fp8_variant
            ),
        ):
            return MiniMaxBF16SparseAttnBackend(runner)

    def test_fp8_kv_without_msa_fp8_mode_warns(self):
        with self.assertLogs(
            "sglang.srt.layers.attention.minimax_sparse", level="WARNING"
        ) as logs:
            backend = self._make_backend(torch.float8_e4m3fn)
        self.assertFalse(backend.use_msa)
        self.assertTrue(
            any("fp8" in w and "MSA" in w for w in logs.output),
            msg=f"expected fp8/MSA warning, got {logs.output}",
        )

    def test_bf16_kv_enters_msa_silently(self):
        # bf16 K/V is MSA's native path - use_msa True, no warning.
        with self.assertNoLogs(
            "sglang.srt.layers.attention.minimax_sparse", level="WARNING"
        ):
            backend = self._make_backend(torch.bfloat16)
        self.assertTrue(backend.use_msa)

    def test_fp8_kv_with_msa_fp8_mode_no_warning(self):
        # fp8 K/V under fp8 attn-GEMM mode (trtllm_mha) legitimately stays
        # in MSA's fp8 variant - no degradation warning.
        with self.assertNoLogs(
            "sglang.srt.layers.attention.minimax_sparse", level="WARNING"
        ):
            backend = self._make_backend(torch.float8_e4m3fn, msa_fp8_variant=True)
        self.assertTrue(backend.use_msa)


if __name__ == "__main__":
    unittest.main()
