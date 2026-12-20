# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ``sglang.srt.layers.attention.minimax_sparse`` subpackage."""

import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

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


class TestMiniMaxSparseSubpackageDispatch(CustomTestCase):
    def _runner(self, quantization=None):
        return SimpleNamespace(
            model_config=SimpleNamespace(quantization=quantization),
        )

    def _make_backend(self, pool_cls, backend_cls):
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
        pool = object.__new__(pool_cls)
        pool.page_size = 128
        pool.main_pool = SimpleNamespace(dtype=torch.bfloat16, head_num=1)
        pool.index_k_pool = SimpleNamespace(dtype=torch.bfloat16)
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            hisparse_coordinator=None,
            req_to_token_pool=SimpleNamespace(
                row_width=1024, req_to_token=torch.zeros(1, 128)
            ),
            model_config=SimpleNamespace(
                context_len=1024,
                num_attention_heads=64,
                head_dim=128,
                dtype=torch.bfloat16,
                hf_config=hf_config,
                quantization=None,
                get_total_num_kv_heads=lambda: 4,
            ),
            server_args=SimpleNamespace(m3_fp8_attn_gemm=False, kv_cache_dtype="auto"),
        )
        with (
            get_context().override_server_args(
                speculative_algorithm=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            ),
            envs.SGLANG_DISABLE_MSA.override(True),
        ):
            return backend_cls(runner)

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

    def test_prefill_layers_share_one_plan_and_one_block_layout(self):
        """One prefill plans its SM90 batch once for all layers. A batch without a
        plan, or whose layers the plan does not admit (non-unit KV scales), builds
        the generic block layout once and passes it to every such layer."""
        ops = "sglang.kernels.ops.attention.minimax_sparse.common.utils"
        layers = "sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse"
        lens = torch.tensor([3, 5], dtype=torch.int32)
        layout = (torch.tensor([0, 3, 8]), 5, 8)
        for plan, admitted, layouts in (
            (object(), True, 0),
            (None, True, 1),
            (object(), False, 1),
        ):
            backend = self._make_backend(
                MiniMaxSparseKVPool, MiniMaxBF16SparseAttnBackend
            )
            workspace = MagicMock()
            workspace.plan.return_value = plan
            backend._sm90_prefill_workspace = workspace
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                extend_seq_lens=lens,
                extend_seq_lens_cpu=lens.tolist(),
                seq_lens=lens,
                seq_lens_cpu=lens,
                extend_prefix_lens=torch.zeros_like(lens),
                req_pool_indices=torch.arange(2),
            )
            backend.init_forward_metadata_out_graph(batch)
            q = torch.zeros(8, 8, 128)
            with (
                patch.object(
                    MiniMaxBF16SparseAttnBackend,
                    "_should_skip_extend_kv_store",
                    return_value=True,
                ),
                patch.object(
                    MiniMaxBF16SparseAttnBackend,
                    "_get_layer_caches",
                    return_value=(None,) * 4,
                ),
                patch(
                    f"{layers}.minimax_sparse_prefill", return_value=(None, q)
                ) as prefill,
                patch(f"{ops}.get_cu_seqblocks", return_value=layout * 2) as build,
                patch(f"{layers}.sm90_prefill_admits", return_value=admitted),
            ):
                for layer_id in range(3):
                    backend.forward_extend(
                        q,
                        None,
                        None,
                        MagicMock(layer_id=layer_id),
                        batch,
                        idx_q=q,
                        idx_k=None,
                        idx_v=None,
                    )
            workspace.plan.assert_called_once()
            self.assertEqual(workspace.plan.call_args.kwargs["num_tokens"], 8)
            self.assertEqual(build.call_count, layouts)
            fused = plan is not None and admitted
            for call in prefill.call_args_list:
                self.assertIs(call.kwargs["sm90_prefill_plan"], plan if fused else None)
                self.assertIs(call.kwargs["sm90_prefill_admitted"], fused)
                passed = call.kwargs["cu_seqblocks_q"]
                self.assertIs(passed, None if fused else layout[0])

    def test_prefill_skips_the_layer_check_the_backend_already_ran(self):
        """The backend passes ``sm90_prefill_admitted`` for a layer it checked;
        a direct caller with a plan still gets the per-layer check."""
        from sglang.srt.layers.attention.minimax_sparse_ops import minimax_sparse

        q = torch.zeros(8, 8, 128)
        args = (q, None, None, None, q, None, None, None, None, None)
        args += (None, None, None, 8, 8, 1, 128, 16, 0, 1)
        for admitted, checks in ((True, 0), (False, 1)):
            with (
                patch.object(
                    minimax_sparse, "sm90_prefill_admits", return_value=True
                ) as check,
                patch.object(
                    minimax_sparse,
                    "flash_prefill_union_tile_fp8_sm90",
                    return_value=(q, None),
                ) as fused,
            ):
                out = minimax_sparse.minimax_sparse_prefill(
                    *args,
                    sm90_prefill_plan=object(),
                    sm90_prefill_admitted=admitted,
                )
            self.assertEqual(check.call_count, checks)
            fused.assert_called_once()
            self.assertIs(out[1], q)

    def test_indexer_cp_reads_subclass_fields_after_subclass_init(self):
        """``make_indexer_cp`` inspects ``use_dense_sparse_decode`` and ``kv_is_nvfp4``,
        which subclasses set after ``super().__init__()``."""
        seen = []

        def record_make_indexer_cp(backend, runner, sparse_cfg):
            seen.append((backend.use_dense_sparse_decode, backend.kv_is_nvfp4))
            return "cp-sentinel"

        for pool_cls, backend_cls, expect_nvfp4 in (
            (MiniMaxSparseKVPool, MiniMaxBF16SparseAttnBackend, False),
            (MiniMaxM3Nvfp4KVPool, MiniMaxROCmSparseAttnBackend, True),
        ):
            with (
                envs.SGLANG_MINIMAX_M3_INDEXER_CP.override(True),
                patch.object(
                    indexer_cp_mod,
                    "make_indexer_cp",
                    side_effect=record_make_indexer_cp,
                ),
            ):
                backend = self._make_backend(pool_cls, backend_cls)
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


class TestRocmGroupedVerifyIndexerGate(CustomTestCase):
    """Verify rows go to the grouped indexer on the archs it was measured on,
    for max scoring under speculative decoding only."""

    def _grouped(self, *, gfx95, gfx942, algorithm="DSPARK", score_type="max"):
        from sglang.srt.layers.attention.minimax_sparse import rocm_backend

        backend = SimpleNamespace(kv_pool=None, score_type=score_type)
        spec = SimpleNamespace(speculative_algorithm=algorithm)
        with (
            patch.object(rocm_backend, "is_gfx95_supported", return_value=gfx95),
            patch.object(rocm_backend, "is_gfx942_supported", return_value=gfx942),
        ):
            rocm_backend.init_sparse_backend(backend, spec)
        return backend._use_grouped_verify_indexer

    def test_on_for_gfx950_and_gfx942(self):
        self.assertTrue(self._grouped(gfx95=True, gfx942=False))
        self.assertTrue(self._grouped(gfx95=False, gfx942=True))
        self.assertFalse(self._grouped(gfx95=False, gfx942=False))

    def test_needs_speculative_max_scoring(self):
        self.assertFalse(self._grouped(gfx95=False, gfx942=True, algorithm=None))
        self.assertFalse(self._grouped(gfx95=False, gfx942=True, score_type="lse"))


if __name__ == "__main__":
    unittest.main()
