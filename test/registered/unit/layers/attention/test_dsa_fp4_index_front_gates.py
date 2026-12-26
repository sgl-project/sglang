"""CPU unit tests for the gates of the gfx950 FP4 DSA indexer front and its fused MLA KV store."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestFuseFp4IndexFrontGate(CustomTestCase):
    @staticmethod
    def _pool(pool_type):
        from sglang.srt.mem_cache import memory_pool

        with published_topology():
            legacy = (
                memory_pool._is_hip
                and not memory_pool.aiter_can_use_preshuffle_paged_mqa()
            )
            return pool_type(
                size=64,
                page_size=1 if legacy else 64,
                kv_lora_rank=512,
                dtype=torch.float8_e4m3fn,
                qk_rope_head_dim=64,
                layer_num=1,
                device="cpu",
                index_head_dim=128,
                enable_memory_saver=False,
                kv_cache_dim=656,
                kv_scale_ue8m0=True,
            )

    def test_dcp_mla_store_uses_pool_ownership_and_layout(self):
        """MLA fusion preserves pool ownership, bounds checks and device fallback."""
        from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import (
            _fp8_ds_mla_layer_buffer,
        )
        from sglang.srt.mem_cache import memory_pool
        from sglang.srt.mem_cache.memory_pool import (
            DSATokenToKVPool,
            HybridLinearKVPool,
        )
        from sglang.srt.runtime_context import get_parallel

        inner = self._pool(DSATokenToKVPool)
        inner.size, inner.page_size = 7, 1
        pool = Mock(spec=HybridLinearKVPool, full_kv_pool=inner)
        route = SimpleNamespace(owner=True, view=inner)
        pool.layer_router = SimpleNamespace(layer=lambda layer_id: route)
        buffer = torch.zeros(8, 1, 656, dtype=torch.uint8)
        pool.get_key_buffer = lambda layer_id: buffer
        rows = Fp8DsMlaRows(
            k_nope=torch.empty(2, 512).bfloat16(), k_rope=torch.empty(2, 64).bfloat16()
        )
        loc = torch.tensor([3, 70])
        checks = []
        with (
            get_parallel().override(attn_dcp_size=8, attn_dcp_rank=3),
            patch.object(
                memory_pool,
                "maybe_detect_oob",
                lambda idx, low, high, msg: checks.append((idx, low, high)),
            ),
        ):

            def plan(where=loc):
                return _fp8_ds_mla_layer_buffer(pool, 0, rows, where)

            self.assertEqual(plan()[1:], (True, 8, 3))
            self.assertEqual(checks, [(loc, 0, 64)])
            self.assertIsNone(plan(loc.to("meta")))
            self.assertEqual(len(checks), 1)
            inner.dcp_replicated = True
            self.assertEqual(plan()[1:], (True, 1, 0))
            self.assertEqual(checks[-1][1:], (0, 8))
            inner.write_loc_is_dcp_resolved = True
            self.assertIsNone(plan())
            inner.write_loc_is_dcp_resolved = False
            route.owner = False
            self.assertIsNone(plan())
            route.owner = True
            buffer = torch.zeros(2, 5, 1, 656, dtype=torch.uint8)[:, :4]
            self.assertIsNone(plan())

        from sglang.srt.environ import envs

        buffer = torch.zeros(8, 1, 656, dtype=torch.uint8)
        with (
            get_parallel().override(attn_dcp_size=8, attn_dcp_rank=3),
            envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True),
        ):
            for replicated, upper_bound in ((False, 64), (True, 8)):
                inner.dcp_replicated = replicated
                with self.assertRaisesRegex(RuntimeError, f"index >= {upper_bound}"):
                    plan(torch.tensor([3, upper_bound]))

    def test_dcp_attention_stores_exactly_once(self):
        """ASM and the FP4 front may replace the backend write, never each other."""
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm as rocm,
        )

        class ReachedDcpAttention(Exception):
            pass

        class DcpLayer:
            is_cross_attention = False

            def __call__(self, *args, save_kv_cache, **kwargs):
                raise ReachedDcpAttention(save_kv_cache)

        layer = DcpLayer()
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        fp4_indexer = Mock(spec=Indexer, fp4_index_k=True)
        attn = SimpleNamespace(
            attn_mqa_for_dcp_decode=layer,
            indexer=fp4_indexer,
            kv_lora_rank=512,
            rotary_emb=None,
            save_kv_cache=True,
            current_attention_backend="dsa",
            is_dcp_mla_decode_phase=lambda batch: True,
            _skip_rope_for_dsa_tilelang_fused=lambda: False,
            _fuse_rope_for_trtllm_mla=lambda batch: False,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            out_cache_loc=torch.arange(2),
            encoder_out_cache_loc=torch.arange(2) + 8,
            out_cache_loc_is_physical=False,
        )
        latent = torch.zeros(2, 576).bfloat16()

        def offer(asm):
            return rocm._indexer_front_mla_rows(
                attn, batch, latent[:, :512], latent, pack_q8_for_asm=asm
            )

        with patch.object(rocm, "_use_aiter_gfx95", True):
            layer.is_cross_attention = True
            self.assertIsNone(offer(False))
            layer.is_cross_attention = False
            translated = rocm.KVWriteLoc.for_batch(
                batch, full_loc=batch.out_cache_loc + 8
            )
            with patch.object(rocm.KVWriteLoc, "for_layer", return_value=translated):
                self.assertIsNone(offer(False))
            for asm, stored, expect_backend_store in (
                (True, False, False),
                (False, True, False),
                (False, False, True),
            ):
                rows = offer(asm)
                if asm:
                    self.assertIsNone(rows)
                else:
                    self.assertFalse(rows.stored)
                    rows.stored = stored
                with self.assertRaises(ReachedDcpAttention) as caught:
                    rocm.DeepseekMLARocmForwardMixin.forward_absorb_rocm_core(
                        attn,
                        None,
                        None,
                        None,
                        None,
                        batch,
                        None,
                        None,
                        None,
                        None,
                        asm_q8=asm,
                        mla_rows=rows,
                    )
                self.assertEqual(caught.exception.args, (expect_backend_store,))

    def test_unfused_index_k_store_never_localizes_the_reserved_padding_slot(self):
        """Padding never writes row 0; a positive slot owned by rank 1 still does."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip

        pool = SimpleNamespace(get_index_k_fp4_buffers=lambda layer_id: ("p", "s"))
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([0, 0, 5, 8, 4, 1], dtype=torch.int64)
        )
        for dcp_size, dcp_rank, expected in (
            (1, 0, ([0, 0, 5, 8, 4, 1], True)),
            (4, 0, ([-1, -1, -1, 2, 1, -1], False)),
            (4, 1, ([-1, -1, 1, -1, -1, 0], False)),
        ):
            stored = []
            with (
                patch.object(
                    dsa_indexer_hip,
                    "_dcp_local_store_loc",
                    dsa_indexer_hip._PerForwardMemo(),
                ),
                patch.object(
                    fp4_index_hip,
                    "store_fp4_index_k",
                    lambda key, payload, scale, loc, skip_reserved: stored.append(
                        (loc.tolist(), skip_reserved)
                    ),
                ),
            ):
                dsa_indexer_hip.store_fp4_index_k(
                    batch, pool, 0, None, dcp_size, dcp_rank
                )
            self.assertEqual(stored, [expected], (dcp_size, dcp_rank))

    def test_excludes_layer_split_pool_direct_and_wrapped(self):
        """fuse_fp4_index_front rejects LayerSplitDSATokenToKVPool directly or inside
        HybridLinearKVPool, plain LayerNorm (requires Fp32LayerNormHip), and head
        counts outside the front's 16-head groups of at most 64."""
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.layernorm import LayerNorm
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.model_executor.forward_mode import ForwardMode

        kn = dsa_indexer_hip.Fp32LayerNormHip(128, dtype=torch.float32, eps=1e-6)
        indexer = SimpleNamespace(
            fp4_index_k=True,
            skip_rope=True,
            bf16_head_gate=True,
            head_dim=128,
            block_size=128,
            n_heads=32,
            k_norm=kn,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        direct_split = Mock(spec=LayerSplitDSATokenToKVPool, index_page_size=64)
        wrapped_split = Mock(
            spec=HybridLinearKVPool, full_kv_pool=direct_split, index_page_size=64
        )

        plain_pool = SimpleNamespace(index_page_size=64)

        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_indexer._index_k_dcp",
                return_value=(1, 0),
            ),
            patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=False),
        ):
            with patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=plain_pool,
            ):
                self.assertTrue(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
                indexer_plain_ln = SimpleNamespace(
                    **{
                        **indexer.__dict__,
                        "k_norm": LayerNorm(128, dtype=torch.float32),
                    }
                )
                self.assertFalse(
                    dsa_indexer_hip.fuse_fp4_index_front(indexer_plain_ln, fb)
                )
                for heads, taken in ((16, True), (64, True), (24, False), (80, False)):
                    other = SimpleNamespace(**{**indexer.__dict__, "n_heads": heads})
                    self.assertEqual(
                        dsa_indexer_hip.fuse_fp4_index_front(other, fb), taken, heads
                    )
            with patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=direct_split,
            ):
                self.assertFalse(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
            with patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=wrapped_split,
            ):
                self.assertFalse(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
            with (
                patch(
                    "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                    return_value=plain_pool,
                ),
                patch(
                    "sglang.kernels.ops.attention.fla.layernorm_gated.calc_rows_per_block",
                    side_effect=lambda m, _dev: 1 if m <= 512 else 2,
                ),
            ):
                self.assertTrue(
                    dsa_indexer_hip.fuse_fp4_index_front(
                        indexer, fb, num_rows=512, device=torch.device("cuda", 0)
                    )
                )
                self.assertFalse(
                    dsa_indexer_hip.fuse_fp4_index_front(
                        indexer, fb, num_rows=576, device=torch.device("cuda", 0)
                    )
                )

    def test_fused_mla_store_rejects_mismatched_rows_and_external_write_opt_out(self):
        """Mismatched NoPE/RoPE rows raise ValueError in the front args and HiSparse-like pools opt out of external write."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
        from sglang.srt.runtime_context import get_parallel

        kv_buf = torch.zeros(4, 656, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "indexer device"):
            fp4_index_hip._front_mla_args(
                torch.zeros(2, 128, dtype=torch.bfloat16),
                2,
                fp4_index_hip.Fp8DsMlaRows(
                    k_nope=torch.zeros(2, 512, dtype=torch.bfloat16),
                    k_rope=torch.zeros(2, 64, dtype=torch.bfloat16),
                ),
                torch.zeros(4, 656, dtype=torch.uint8, device="meta"),
            )
        with patch.object(
            fp4_index_hip, "set_mla_kv_buffer_fp8_ds_mla_covered", return_value=True
        ):
            with self.assertRaisesRegex(ValueError, "equal row counts"):
                fp4_index_hip._front_mla_args(
                    torch.zeros(2, 128, dtype=torch.bfloat16),
                    2,
                    fp4_index_hip.Fp8DsMlaRows(
                        k_nope=torch.zeros(2, 512, dtype=torch.bfloat16),
                        k_rope=torch.zeros(1, 64, dtype=torch.bfloat16),
                    ),
                    kv_buf,
                )

        class _NoExternalWritePool(DSATokenToKVPool):
            supports_external_mla_kv_write = False

        pool = self._pool(_NoExternalWritePool)
        pool.kv_scale_ue8m0 = False
        pool.get_key_buffer = lambda lid: kv_buf
        rows = fp4_index_hip.Fp8DsMlaRows(
            k_nope=torch.zeros(2, 512, dtype=torch.bfloat16),
            k_rope=torch.zeros(2, 64, dtype=torch.bfloat16),
        )
        with get_parallel().override(attn_dcp_size=1):
            self.assertIsNone(
                dsa_indexer_hip._fp8_ds_mla_layer_buffer(pool, 0, rows, torch.arange(2))
            )

        # When key rows < loc rows, MLA fusion must be declined so mla_rows.stored stays False.
        from unittest.mock import MagicMock

        short_mla = fp4_index_hip.Fp8DsMlaRows(
            k_nope=torch.zeros(2, 512, dtype=torch.bfloat16),
            k_rope=torch.zeros(2, 64, dtype=torch.bfloat16),
        )
        with (
            patch.object(fp4_index_hip, "front_operands_covered", lambda **k: True),
            patch.object(
                fp4_index_hip, "_fp4_k_norm_store_and_q_head_gate_kernel", MagicMock()
            ),
        ):
            fp4_index_hip.indexer_fp4_front_prenorm(
                key=torch.zeros(1, 128, dtype=torch.bfloat16),
                norm_weight=torch.ones(128, dtype=torch.float32),
                norm_bias=torch.zeros(128, dtype=torch.float32),
                norm_eps=1e-6,
                k_payload=torch.zeros(1, 4096, dtype=torch.uint8),
                k_scale=torch.zeros(1, 256, dtype=torch.uint8),
                loc=torch.tensor([0, 1], dtype=torch.int64),
                query=torch.zeros(1, 64, 128, dtype=torch.bfloat16),
                gate=torch.zeros(1, 64, dtype=torch.bfloat16),
                softmax_scale=0.1,
                mla_rows=short_mla,
                mla_kv_buffer=kv_buf,
            )
        self.assertFalse(short_mla.stored)
        # Mismatched payload/scale page counts must fail before launch.
        with self.assertRaisesRegex(ValueError, "pages"):
            fp4_index_hip.indexer_fp4_front_prenorm(
                key=torch.zeros(1, 128, dtype=torch.bfloat16),
                norm_weight=torch.ones(128, dtype=torch.float32),
                norm_bias=torch.zeros(128, dtype=torch.float32),
                norm_eps=1e-6,
                k_payload=torch.zeros(2, 4096, dtype=torch.uint8),
                k_scale=torch.zeros(1, 256, dtype=torch.uint8),
                loc=torch.tensor([0], dtype=torch.int64),
                query=torch.zeros(1, 64, 128, dtype=torch.bfloat16),
                gate=torch.zeros(1, 64, dtype=torch.bfloat16),
                softmax_scale=0.1,
            )


class TestIndexerFrontMlaRowsGate(CustomTestCase):
    def test_declines_rows_unless_indexer_is_fp4_index_k(self):
        """IndexerKPool.forward_cuda takes no mla_rows, so only the FP4 Indexer may be offered rows."""
        from types import SimpleNamespace

        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm as rocm,
        )

        forward_batch = SimpleNamespace(forward_mode=SimpleNamespace())
        args = (torch.zeros(1, 512), torch.zeros(1, 576), False)
        with patch.object(rocm, "_use_aiter_gfx95", True):
            kpool_attn = SimpleNamespace(indexer=object())
            self.assertIsNone(
                rocm._indexer_front_mla_rows(kpool_attn, forward_batch, *args)
            )
            plain_attn = SimpleNamespace(
                indexer=Mock(spec=Indexer, fp4_index_k=False), save_kv_cache=True
            )
            self.assertIsNone(
                rocm._indexer_front_mla_rows(plain_attn, forward_batch, *args)
            )


if __name__ == "__main__":
    unittest.main()
