"""CPU unit tests for ROCm --enable-dsa-fp4-indexer on DCP1 (gfx950)."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa import fp4_index_hip
from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_hip
from sglang.srt.layers.attention.dsa.indexer_prologue_hip import (
    RocmNoPEPrologue,
    make_rocm_nope_prologue,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.mem_cache.index_key_cache_hip import (
    Fp4IndexKeyCache,
    validate_fp4_index_cache_config,
)
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_parallel,
    get_spec,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")


class TestDsaFp4IndexerDcp1(CustomTestCase):
    def test_check_pool_dcp1_and_negative_gates(self):
        with (
            published_topology(),
            patch("sglang.srt.utils.is_gfx95_supported", return_value=True),
            patch(
                "sglang.srt.layers.attention.dsa.utils.aiter_can_use_preshuffle_paged_mqa",
                return_value=True,
            ),
            patch.object(fp4_index_hip, "aiter_has_fp4_mqa_logits", return_value=True),
            patch(
                "sglang.srt.layers.dcp.layout.dsa_shards_index_k",
                return_value=False,
            ),
            get_parallel().override(attn_dcp_size=1),
            get_memory().override(
                enable_unified_cache_external_linker=False,
                enable_hierarchical_cache=False,
                hicache_storage_backend=None,
                enable_flexkv=False,
                radix_cache_backend=None,
            ),
        ):
            fp4_index_hip.check_pool(dcp_replicated=False, index_kpool=1, page_size=64)
            with self.assertRaises(ValueError):
                fp4_index_hip.check_pool(
                    dcp_replicated=True, index_kpool=1, page_size=64
                )
            with self.assertRaises(ValueError):
                fp4_index_hip.check_pool(
                    dcp_replicated=False, index_kpool=1, page_size=16
                )
            with self.assertRaises(ValueError):
                fp4_index_hip.check_pool(
                    dcp_replicated=False, index_kpool=2, page_size=64
                )

            validate_fp4_index_cache_config()

            with get_memory().override(enable_unified_cache_external_linker=True):
                with self.assertRaisesRegex(ValueError, "external-linker"):
                    validate_fp4_index_cache_config()

            with get_memory().override(
                enable_hierarchical_cache=True,
                hicache_storage_backend="mooncake",
            ):
                with self.assertRaisesRegex(ValueError, "mooncake"):
                    validate_fp4_index_cache_config()

            with get_memory().override(
                enable_hierarchical_cache=True,
                hicache_storage_backend=None,
            ):
                with self.assertRaisesRegex(ValueError, "enable-hierarchical-cache"):
                    validate_fp4_index_cache_config()

            with get_memory().override(enable_flexkv=True):
                with self.assertRaisesRegex(ValueError, "FlexKV"):
                    validate_fp4_index_cache_config()

            with get_memory().override(radix_cache_backend="flexkv"):
                with self.assertRaisesRegex(ValueError, "FlexKV"):
                    validate_fp4_index_cache_config()

            # DCP>1 with dsa_shards_index_k preserves L2 DRAM HiCache (storage_backend=None).
            with (
                patch(
                    "sglang.srt.layers.dcp.layout.dsa_shards_index_k",
                    return_value=True,
                ),
                get_parallel().override(attn_dcp_size=8),
                get_memory().override(
                    enable_hierarchical_cache=True,
                    hicache_storage_backend=None,
                ),
            ):
                validate_fp4_index_cache_config()

            # The pool constructor runs the same validation before allocating anything.
            with (
                patch(
                    "sglang.srt.layers.dcp.layout.dsa_shards_index_k",
                    return_value=True,
                ),
                get_parallel().override(attn_dcp_size=8),
                get_memory().override(enable_flexkv=True),
            ):
                with self.assertRaisesRegex(ValueError, "FlexKV"):
                    Fp4IndexKeyCache(SimpleNamespace(), index_buf_size=64)

            with patch.object(
                fp4_index_hip, "aiter_has_fp4_mqa_logits", return_value=False
            ):
                with self.assertRaises(ValueError):
                    fp4_index_hip.check_pool(
                        dcp_replicated=False, index_kpool=1, page_size=64
                    )

            with get_disagg().override(disaggregation_mode="prefill"):
                with self.assertRaisesRegex(ValueError, "PD disaggregation"):
                    validate_fp4_index_cache_config()

            with get_exec().graph.override(
                cuda_graph_config=CudaGraphConfig.from_dict(
                    {"decode": {"backend": "breakable"}}
                )
            ):
                with self.assertRaisesRegex(ValueError, "breakable"):
                    validate_fp4_index_cache_config()

            with get_parallel().override(attn_dcp_size=8):
                with self.assertRaisesRegex(ValueError, "DCP-sharded"):
                    validate_fp4_index_cache_config()

    def test_check_pool_requires_every_aiter_fp4_logits_symbol(self):
        """A sharded pool is refused when AITER lacks either FP4 logits kernel or the planner."""
        prefill = "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill"
        rowgroup = "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup"
        symbols = {
            prefill: ("compute_prefill_schedule", "flydsl_pa_mqa_logits_fp4_prefill"),
            rowgroup: ("flydsl_pa_mqa_logits_fp4_rowgroup", "make_fp4_mqa_plan"),
        }

        def fake_aiter(missing):
            modules = {}
            for name, names in symbols.items():
                module = types.ModuleType(name)
                for symbol in names:
                    if symbol != missing:
                        setattr(module, symbol, object())
                modules[name] = module
            return modules

        all_symbols = [symbol for names in symbols.values() for symbol in names]
        try:
            with (
                published_topology(),
                patch("sglang.srt.utils.is_gfx95_supported", return_value=True),
                patch(
                    "sglang.srt.layers.attention.dsa.utils.aiter_can_use_preshuffle_paged_mqa",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.dcp.layout.dsa_shards_index_k",
                    return_value=True,
                ),
                get_parallel().override(attn_dcp_size=8),
            ):
                for missing in [None] + all_symbols:
                    with (
                        self.subTest(missing=missing),
                        patch.dict(sys.modules, fake_aiter(missing)),
                    ):
                        fp4_index_hip.aiter_has_fp4_mqa_logits.cache_clear()
                        if missing is None:
                            fp4_index_hip.check_pool(
                                dcp_replicated=False, index_kpool=1, page_size=64
                            )
                        else:
                            with self.assertRaises(ValueError):
                                fp4_index_hip.check_pool(
                                    dcp_replicated=False, index_kpool=1, page_size=64
                                )
        finally:
            fp4_index_hip.aiter_has_fp4_mqa_logits.cache_clear()

    def test_init_indexer_hip_gates_incompatible_models_and_disables_fp8_paths(self):
        rope_indexer = SimpleNamespace(
            skip_rope=False,
            bf16_head_gate=False,
            head_dim=128,
            block_size=128,
            rocm_nope_prologue=None,
        )
        kimi_indexer = SimpleNamespace(
            skip_rope=True,
            bf16_head_gate=True,
            apply_hadamard=False,
            head_dim=128,
            block_size=128,
            n_heads=32,
            rocm_nope_prologue=None,
        )
        bad_heads_indexer = SimpleNamespace(
            skip_rope=True,
            bf16_head_gate=True,
            apply_hadamard=False,
            head_dim=128,
            block_size=128,
            n_heads=24,
            rocm_nope_prologue=None,
        )
        hadamard_indexer = SimpleNamespace(
            skip_rope=True,
            bf16_head_gate=True,
            apply_hadamard=True,
            head_dim=128,
            block_size=128,
            n_heads=32,
            rocm_nope_prologue=None,
        )
        with (
            published_topology(),
            patch.object(dsa_indexer_hip, "_is_gfx95", True),
            patch.object(dsa_indexer_hip, "_prefill_mqa_logits_fn", return_value=None),
            patch.object(dsa_indexer_hip, "fp4_topk_lanes", return_value=None),
            get_exec().kernel.override(enable_dsa_fp4_indexer=True),
        ):
            with self.assertRaisesRegex(ValueError, "NoPE DSA indexer"):
                dsa_indexer_hip.init_indexer_hip(rope_indexer, config=SimpleNamespace())
            for n_heads in (24, 80):
                bad_heads_indexer.n_heads = n_heads
                with self.assertRaisesRegex(ValueError, "index_n_heads"):
                    dsa_indexer_hip.init_indexer_hip(
                        bad_heads_indexer, config=SimpleNamespace()
                    )
            with self.assertRaisesRegex(ValueError, "index_apply_hadamard"):
                dsa_indexer_hip.init_indexer_hip(
                    hadamard_indexer, config=SimpleNamespace()
                )

            with patch.object(
                dsa_indexer_hip,
                "hist_topk_workspace",
                side_effect=AssertionError("hist_topk_workspace must not run for FP4"),
            ):
                dsa_indexer_hip.init_indexer_hip(kimi_indexer, config=SimpleNamespace())
            self.assertIsInstance(kimi_indexer.rocm_nope_prologue, RocmNoPEPrologue)
            self.assertTrue(kimi_indexer.fp4_index_k)
            self.assertIsNone(kimi_indexer._hist_topk)

            self.assertTrue(kimi_indexer.rocm_nope_prologue.allow_draft_extend_v2)

            # DRAFT_EXTEND_V2 stays gated off for default FP8 and for DCP>1.
            fp8_kimi = SimpleNamespace(
                skip_rope=True,
                bf16_head_gate=True,
                head_dim=128,
                block_size=128,
                fp4_index_k=False,
            )
            dcp8_fp4_kimi = SimpleNamespace(
                skip_rope=True,
                bf16_head_gate=True,
                head_dim=128,
                block_size=128,
                fp4_index_k=True,
            )
            fb_de = SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2)
            x_dummy = torch.zeros(2, 8, dtype=torch.bfloat16)
            with patch(
                "sglang.srt.layers.attention.dsa.indexer_prologue_hip.is_cp_active",
                return_value=False,
            ):
                with get_parallel().override(attn_dcp_size=1):
                    p_fp8 = make_rocm_nope_prologue(fp8_kimi)
                    self.assertFalse(p_fp8.applies(x_dummy, fb_de, False, False))
                with get_parallel().override(attn_dcp_size=8):
                    p_dcp8 = make_rocm_nope_prologue(dcp8_fp4_kimi)
                    self.assertFalse(p_dcp8.applies(x_dummy, fb_de, False, False))

    def test_fuse_index_k_norm_disabled_when_fp4_index_k_enabled(self):
        """The FP8 index_k_norm_store fusion must stay off when the FP4 index-K is on."""
        indexer = SimpleNamespace(
            skip_rope=True,
            bf16_head_gate=True,
            fp4_index_k=True,
            use_dsa_indexer_fusion=False,
            use_aiter_fused_fp8_writer=False,
            head_dim=128,
            block_size=128,
            scale_fmt="ue8m0",
            k_norm=SimpleNamespace(
                use_bias=True,
                elementwise_affine=True,
                weight=torch.zeros(128, dtype=torch.float32),
                bias=torch.zeros(128, dtype=torch.float32),
            ),
        )
        fb = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode_or_idle=lambda: True,
                is_target_verify=lambda: False,
            )
        )
        pool = SimpleNamespace(index_page_size=64)
        attn_backend = SimpleNamespace(token_to_kv_pool=pool)
        with (
            published_topology(),
            forward_context(ForwardContext(attn_backend=attn_backend)),
            patch(
                "sglang.srt.layers.attention.dsa.dsa_indexer._index_k_dcp",
                return_value=(1, 0),
            ),
            patch(
                "sglang.srt.layers.cp.utils.is_cp_active",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.layernorm.LayerNorm",
                type(indexer.k_norm),
            ),
        ):
            self.assertFalse(dsa_indexer_hip.fuse_index_k_norm(indexer, fb))
            indexer.fp4_index_k = False
            self.assertTrue(dsa_indexer_hip.fuse_index_k_norm(indexer, fb))

    def _fp4_dcp1_indexer(self):
        indexer = object.__new__(dsa_indexer.Indexer)
        torch.nn.Module.__init__(indexer)
        indexer.skip_rope = True
        indexer.bf16_head_gate = True
        indexer.head_dim = 128
        indexer.block_size = 128
        indexer.n_heads = 32
        indexer.index_topk = 4
        indexer.softmax_scale = 128**-0.5
        indexer.scale_fmt = "ue8m0"
        indexer.fp4_index_k = True
        indexer._fp4_topk = None
        indexer.use_dsa_indexer_fusion = False
        indexer.use_aiter_fused_fp8_writer = False
        indexer.use_gfx950_fused_indexer = False
        indexer._wk_gate_weight = None
        indexer.dsa_enable_prefill_cp = False
        indexer.alt_stream = None
        indexer.num_init_tokens = 0
        indexer.num_local_tokens = 0
        indexer.wk = lambda x: (torch.ones(x.shape[0], 128, dtype=torch.bfloat16),)
        indexer.weights_proj = lambda x: (
            torch.ones(x.shape[0], 32, dtype=torch.bfloat16),
        )
        indexer.wq_b = lambda q_lora: (
            torch.ones(q_lora.shape[0], 32 * 128, dtype=torch.bfloat16),
        )
        indexer.k_norm = lambda k: k
        return indexer

    def _fp4_dcp1_forward(
        self, *, indexer, forward_batch, metadata, rows, make_prologue
    ):
        observed = {}

        def fake_store_fp4(key, pay, sc, loc, skip_reserved=False):
            observed["stored_key"] = key.clone()
            observed["stored_loc"] = loc.clone()
            observed["skip_reserved"] = skip_reserved

        def fake_q_fp4(q, gate, scale):
            observed["q_fp4_input_shape"] = tuple(q.shape)
            observed["gate"] = gate.clone()
            return (
                fp4_index_hip.Fp4IndexQuery(
                    payload=torch.zeros(q.shape[0], 32, 64, dtype=torch.uint8),
                    scale=torch.zeros(q.shape[0], 4, 64, dtype=torch.uint8),
                ),
                torch.ones(q.shape[0], 32, 1, dtype=torch.float32),
            )

        def fake_logits(q, w, pay, sc, tables, starts, row_ends, max_len):
            observed["logits_query_type"] = type(q).__name__
            observed["logits_row_ends"] = row_ends.tolist()
            return torch.arange(q.shape[0] * max_len, dtype=torch.float32).view(
                q.shape[0], max_len
            )

        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_fp4_buffers=lambda lid: (torch.zeros(1), torch.zeros(1)),
        )
        attn_backend = SimpleNamespace(
            token_to_kv_pool=pool,
            get_indexer_metadata=lambda lid, _fb: metadata,
        )
        with (
            published_topology(),
            forward_context(ForwardContext(attn_backend=attn_backend)),
            patch.object(dsa_indexer, "_is_hip", True),
            patch.object(dsa_indexer, "_is_cuda", False),
            patch.object(dsa_indexer, "_use_aiter", True),
            patch.object(dsa_indexer, "dsa_indexer_hip", dsa_indexer_hip, create=True),
            patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=False),
            patch(
                "sglang.srt.layers.attention.dsa.indexer_prologue_hip.is_cp_active",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.indexer_prologue_hip.indexer_q_fp4_head_gate",
                side_effect=fake_q_fp4,
            ),
            patch.object(
                fp4_index_hip, "store_fp4_index_k", side_effect=fake_store_fp4
            ),
            patch.object(
                fp4_index_hip, "fp4_paged_mqa_logits", side_effect=fake_logits
            ),
            get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0),
        ):
            if make_prologue:
                indexer.rocm_nope_prologue = make_rocm_nope_prologue(indexer)
                self.assertIsNotNone(indexer.rocm_nope_prologue)
            out = indexer.forward_cuda(
                x=torch.ones(rows, 16, dtype=torch.bfloat16),
                q_lora=torch.ones(rows, 8, dtype=torch.bfloat16),
                positions=torch.arange(rows, dtype=torch.int64),
                forward_batch=forward_batch,
                layer_id=2,
            )
        return out, observed

    def test_forward_cuda_draft_extend_v2_stores_and_scores_fp4_keys(self):
        """At DCP1 a draft-extend-v2 step must store FP4 keys and score each row to its own length."""
        indexer = self._fp4_dcp1_indexer()
        rows = 4
        out_cache_loc = torch.arange(64, 64 + rows, dtype=torch.int64)
        seqlens_req = torch.tensor([256], dtype=torch.int32)
        seqlens_exp = torch.tensor([253, 254, 255, 256], dtype=torch.int32)
        block_tables = torch.zeros(rows, 4, dtype=torch.int32)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            out_cache_loc=out_cache_loc,
            seq_lens=seqlens_req,
            seq_lens_cpu=seqlens_req,
            attn_cp_metadata=None,
        )
        meta = SimpleNamespace(
            get_page_table_64=lambda: block_tables,
            get_seqlens_expanded=lambda: seqlens_exp,
            get_seqlens_int32=lambda: seqlens_req,
            get_dsa_extend_len_cpu=lambda: [rows],
            topk_transform=lambda logits, topk: torch.full(
                (logits.shape[0], topk), 11, dtype=torch.int32
            ),
        )
        out, observed = self._fp4_dcp1_forward(
            indexer=indexer,
            forward_batch=fb,
            metadata=meta,
            rows=rows,
            make_prologue=True,
        )
        self.assertEqual(tuple(out.shape), (rows, 4))
        self.assertTrue(torch.all(out == 11))
        self.assertEqual(tuple(observed["stored_key"].shape), (rows, 128))
        self.assertTrue(torch.equal(observed["stored_loc"], out_cache_loc))
        self.assertTrue(observed["skip_reserved"])
        self.assertEqual(observed["q_fp4_input_shape"], (rows, 32, 128))
        self.assertEqual(observed["logits_query_type"], "Fp4IndexQuery")
        self.assertEqual(observed["logits_row_ends"], [253, 254, 255, 256])

    def test_fp4_prologue_keeps_lora_delta_of_wk_and_weights_proj(self):
        """A LoRA delta on wk or weights_proj must not be lost to the base-only merged GEMM."""
        indexer = self._fp4_dcp1_indexer()

        class _BaseLinear(torch.nn.Module):
            def __init__(self, width):
                super().__init__()
                self.width = width
                self.weight = torch.nn.Parameter(
                    torch.zeros(width, 16, dtype=torch.bfloat16)
                )
                self.quant_method = SimpleNamespace(
                    apply=lambda layer, inp: torch.full(
                        (inp.shape[0], 160), 7.0, dtype=torch.bfloat16
                    )
                )

            def forward(self, inp):
                return (torch.zeros(inp.shape[0], self.width, dtype=torch.bfloat16),)

        class _LoraLinear(BaseLayerWithLoRA):
            def __init__(self, *, width, delta):
                super().__init__(base_layer=_BaseLinear(width), lora_backend=None)
                self.delta = delta
                # LoRAManager.update_lora_info sets this on every wrapped module at init
                self.set_lora = True

            def forward(self, inp):
                base = self.base_layer(inp)[0]
                return ((base + self.delta).to(torch.bfloat16),)

        seqlens_req = torch.tensor([256], dtype=torch.int32)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=torch.tensor([64], dtype=torch.int64),
            seq_lens=seqlens_req,
            seq_lens_cpu=seqlens_req,
            attn_cp_metadata=None,
        )
        meta = SimpleNamespace(
            get_page_table_64=lambda: torch.zeros(1, 4, dtype=torch.int32),
            get_seqlens_expanded=lambda: seqlens_req,
            get_seqlens_int32=lambda: seqlens_req,
            get_dsa_extend_len_cpu=lambda: [1],
            topk_transform=lambda logits, topk: torch.full(
                (logits.shape[0], topk), 13, dtype=torch.int32
            ),
        )
        indexer.wk = _BaseLinear(128)
        indexer.weights_proj = _BaseLinear(32)
        with published_topology(), get_parallel().override(attn_dcp_size=1):
            indexer.rocm_nope_prologue = make_rocm_nope_prologue(indexer)
            indexer.prepare_merged_k_gate()
            self.assertIsNotNone(indexer.rocm_nope_prologue.k_gate_weight)
            with get_spec().override(speculative_algorithm="UNO"):
                indexer.rocm_nope_prologue = make_rocm_nope_prologue(indexer)
                indexer.prepare_merged_k_gate()
                self.assertIsNone(indexer.rocm_nope_prologue.k_gate_weight)
            with get_lora().override(enable_lora=True):
                indexer.rocm_nope_prologue = make_rocm_nope_prologue(indexer)
                indexer.rocm_nope_prologue.k_gate_weight = torch.zeros(
                    160, 16, dtype=torch.bfloat16
                )
                indexer.prepare_merged_k_gate()
                self.assertIsNone(indexer.rocm_nope_prologue.k_gate_weight)
        for lora_name in ("wk", "weights_proj"):
            indexer.wk = (
                _LoraLinear(width=128, delta=3.0)
                if lora_name == "wk"
                else _BaseLinear(128)
            )
            indexer.weights_proj = (
                _LoraLinear(width=32, delta=5.0)
                if lora_name == "weights_proj"
                else _BaseLinear(32)
            )
            out, observed = self._fp4_dcp1_forward(
                indexer=indexer,
                forward_batch=fb,
                metadata=meta,
                rows=1,
                make_prologue=False,
            )
            key_delta, gate_delta = (3.0, 0.0) if lora_name == "wk" else (0.0, 5.0)
            self.assertTrue(torch.all(observed["stored_key"] == key_delta), lora_name)
            self.assertTrue(torch.all(observed["gate"] == gate_delta), lora_name)
            self.assertTrue(torch.all(out == 13))
            wrapped = RocmNoPEPrologue(fp4_index_k=True)
            wrapped.merge_k_gate(indexer)
            self.assertIsNone(wrapped.k_gate_weight)

    def _run_fp4_topk_dcp1(
        self,
        *,
        total_rows: int,
        q_offset: int,
        num_reqs: int,
        mode_name: str,
        topk: int = 4,
        ext_lens=None,
        req_to_token_cols: int = 0,
    ):
        q = fp4_index_hip.Fp4IndexQuery(
            payload=torch.zeros(total_rows, 32, 64, dtype=torch.uint8),
            scale=torch.zeros(total_rows, 4, 64, dtype=torch.uint8),
        )
        weights = torch.ones(total_rows, 32, 1, dtype=torch.float32)
        # distinct nonzero page ids, so a dropped or misrouted request row shows up
        block_tables = torch.arange(
            1, max(q_offset, 1) * 4 + 1, dtype=torch.int32
        ).view(-1, 4)
        seqlens_exp = torch.full((max(q_offset, 1),), 128, dtype=torch.int32)
        seqlens_req = torch.full((num_reqs,), 128, dtype=torch.int32)
        observed = {}

        def fake_logits(q_in, w_in, pay, sc, tables, starts, row_ends, max_len):
            observed["q_rows"] = q_in.shape[0]
            observed["table_cols"] = tables.shape[1]
            observed["table_stride0"] = tables.stride(0)
            observed["tables"] = tables.clone()
            observed["starts"] = starts.tolist()
            observed["max_len"] = max_len
            # later columns score higher, so only the init-token mask can pick column 0
            return torch.arange(max_len, dtype=torch.float32).repeat(q_in.shape[0], 1)

        def mask(logits, lengths):
            observed.setdefault("masked_len", lengths.shape[0])
            return dsa_indexer.Indexer._mask_init_and_local_tokens(
                SimpleNamespace(num_init_tokens=1, num_local_tokens=0), logits, lengths
            )

        indexer = SimpleNamespace(
            index_topk=topk, _fp4_topk=None, _mask_init_and_local_tokens=mask
        )
        from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
            DSAIndexerMetadata,
        )
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.layers.attention.dsa_backend import DSAMetadata
        from sglang.srt.model_executor.forward_mode import ForwardMode

        mode_map = {
            "decode": ForwardMode.DECODE,
            "target_verify": ForwardMode.TARGET_VERIFY,
            "draft_extend_v2": ForwardMode.DRAFT_EXTEND_V2,
        }
        fb = SimpleNamespace(forward_mode=mode_map[mode_name])
        if ext_lens is None:
            ext_lens = (
                [q_offset // num_reqs] * num_reqs if (q_offset and num_reqs) else []
            )
        # Non-identity physical slot mapping so logical columns cannot masquerade as physical slots.
        n_rows = max(q_offset, 1)
        page_table_1 = (
            torch.arange(1000, 1000 + 256, dtype=torch.int32)
            .unsqueeze(0)
            .expand(n_rows, -1)
            .contiguous()
        )
        cu_q = torch.tensor(
            [0, *(sum(ext_lens[: i + 1]) for i in range(len(ext_lens)))],
            dtype=torch.int32,
        )
        dsa_meta = DSAMetadata(
            page_size=64,
            cache_seqlens_int32=seqlens_req,
            max_seq_len_q=1,
            max_seq_len_k=256,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=torch.zeros(1, dtype=torch.int32),
            page_table_1=page_table_1,
            real_page_table=block_tables,
            dsa_cache_seqlens_int32=seqlens_exp.clamp(max=topk),
            dsa_cu_seqlens_q=torch.arange(n_rows + 1, dtype=torch.int32),
            dsa_cu_seqlens_k=torch.zeros(n_rows + 1, dtype=torch.int32),
            dsa_extend_seq_lens_list=ext_lens,
            dsa_seqlens_expanded=seqlens_exp,
            topk_indices_offset=None,
        )
        meta = DSAIndexerMetadata(
            attn_metadata=dsa_meta,
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=DSATopKBackend.TORCH,
            force_unfused_topk=True,
        )
        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_fp4_buffers=lambda lid: (torch.zeros(1), torch.zeros(1)),
        )
        if req_to_token_cols:
            dsa = object.__new__(DeepseekSparseAttnBackend)
            dsa.token_to_kv_pool = pool
            dsa.req_to_token = torch.zeros(1, req_to_token_cols, dtype=torch.int32)
            dsa.req_to_token_pool = SimpleNamespace(req_to_token=dsa.req_to_token)
            dsa.runner_ids = None
            dsa.needs_cpu_seq_lens = False
            dsa.real_page_span = 64
            linear = SimpleNamespace(
                needs_cpu_seq_lens=False,
                supports_prefill_graph_extend=lambda: False,
                supports_retained_recurrent_state=False,
            )
            attn_backend = HybridLinearAttnBackend(dsa, linear, [0])
        else:
            attn_backend = SimpleNamespace(token_to_kv_pool=pool)
        with (
            published_topology(),
            forward_context(ForwardContext(attn_backend=attn_backend)),
            get_parallel().override(attn_dcp_size=1),
            patch.object(
                fp4_index_hip, "fp4_paged_mqa_logits", side_effect=fake_logits
            ),
        ):
            out = dsa_indexer_hip.fp4_topk_paged(indexer, fb, 3, q, weights, meta)
        return out, observed

    def test_fp4_topk_paged_dcp1_modes_and_padding(self):
        out, obs = self._run_fp4_topk_dcp1(
            total_rows=8, q_offset=8, num_reqs=1, mode_name="target_verify"
        )
        self.assertEqual(tuple(out.shape), (8, 4))
        self.assertEqual(obs["masked_len"], 8)
        # Unfused CPU DSAIndexerMetadata returns logical columns; init mask forces col 0 first.
        self.assertTrue(torch.all(out[:, 0] == 0))
        self.assertTrue(torch.all(out < 128))
        self.assertEqual(obs["max_len"], 256)

        out_d, obs_d = self._run_fp4_topk_dcp1(
            total_rows=4,
            q_offset=4,
            num_reqs=4,
            mode_name="decode",
            req_to_token_cols=1024,
        )
        self.assertEqual(tuple(out_d.shape), (4, 4))
        self.assertEqual(obs_d["masked_len"], 4)
        self.assertEqual(obs_d["table_cols"], 16)
        self.assertEqual(obs_d["table_stride0"], 16)
        self.assertEqual(obs_d["max_len"], 256)

        # Single-request multi-row slice at full width must still normalize stride(0)==cols.
        out_s, obs_s = self._run_fp4_topk_dcp1(
            total_rows=8,
            q_offset=8,
            num_reqs=1,
            mode_name="target_verify",
            req_to_token_cols=256,
        )
        self.assertEqual(tuple(out_s.shape), (8, 4))
        self.assertEqual(obs_s["table_cols"], 4)
        self.assertEqual(obs_s["table_stride0"], 4)

        # Two 3-row requests: each request's own page row, zero-padded to the graph width.
        out_m, obs_m = self._run_fp4_topk_dcp1(
            total_rows=6,
            q_offset=6,
            num_reqs=2,
            mode_name="target_verify",
            req_to_token_cols=512,
        )
        self.assertEqual(tuple(out_m.shape), (6, 4))
        self.assertEqual(obs_m["starts"], [0, 3, 6])
        expected_tables = torch.zeros(2, 8, dtype=torch.int32)
        expected_tables[0, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        expected_tables[1, :4] = torch.tensor([13, 14, 15, 16], dtype=torch.int32)
        self.assertTrue(torch.equal(obs_m["tables"], expected_tables))

        out_p, obs_p = self._run_fp4_topk_dcp1(
            total_rows=8, q_offset=6, num_reqs=1, mode_name="draft_extend_v2"
        )
        self.assertEqual(tuple(out_p.shape), (8, 4))
        self.assertEqual(obs_p["q_rows"], 6)
        self.assertTrue(torch.all(out_p[:6, 0] == 0))
        self.assertTrue(torch.all(out_p[6:] == -1))

        out_e, obs_e = self._run_fp4_topk_dcp1(
            total_rows=4, q_offset=0, num_reqs=0, mode_name="decode"
        )
        self.assertEqual(tuple(out_e.shape), (4, 4))
        self.assertTrue(torch.all(out_e == -1))
        self.assertEqual(obs_e, {})

        with self.assertRaises(AssertionError):
            self._run_fp4_topk_dcp1(
                total_rows=5,
                q_offset=5,
                num_reqs=2,
                mode_name="target_verify",
                ext_lens=[3, 2],
            )

    def test_fp4_dcp_gather_index_k_dcp1_nonempty_and_empty(self):
        pool = SimpleNamespace(
            get_index_k_fp4_buffers=lambda lid: (torch.zeros(1), torch.zeros(1)),
        )
        attn_backend = SimpleNamespace(token_to_kv_pool=pool)
        for seq_list, want_total, want_max in (([128, 64], 192, 128), ([], 0, 1)):
            seq_lens_cpu = torch.tensor(seq_list, dtype=torch.int32)
            seq_lens_dev = seq_lens_cpu.clone()
            block_tables = torch.zeros(len(seq_list), 4, dtype=torch.int32)
            meta = SimpleNamespace(get_indexer_seq_len=lambda d=seq_lens_dev: d)

            def fake_gather(pay, sc, tbl, lens, total, max_len):
                self.assertTrue(torch.equal(lens, seq_lens_dev))
                self.assertEqual(total, want_total)
                self.assertEqual(max_len, want_max)
                return torch.full(
                    (total, fp4_index_hip.ROW_BYTES), 7, dtype=torch.uint8
                )

            def fake_stage(rows):
                pages = max((rows.shape[0] + 63) // 64, 1)
                return fp4_index_hip.Fp4IndexKeys(
                    payload=torch.zeros(
                        pages, fp4_index_hip.PAYLOAD_PAGE_BYTES, dtype=torch.uint8
                    ),
                    scale=torch.zeros(
                        pages, fp4_index_hip.SCALE_PAGE_BYTES, dtype=torch.uint8
                    ),
                    num_keys=rows.shape[0],
                )

            with (
                published_topology(),
                forward_context(ForwardContext(attn_backend=attn_backend)),
                get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0),
                patch.object(
                    fp4_index_hip, "gather_fp4_index_k_rows", side_effect=fake_gather
                ),
                patch.object(
                    fp4_index_hip,
                    "stage_fp4_index_k_rows",
                    side_effect=(
                        fake_stage
                        if want_total
                        else fp4_index_hip.stage_fp4_index_k_rows
                    ),
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip.dcp_gather_request_rows",
                    side_effect=AssertionError("must not call dcp_gather_request_rows"),
                ),
            ):
                res = dsa_indexer_hip.fp4_dcp_gather_index_k(
                    3, meta, block_tables, seq_lens_cpu
                )
            self.assertIsInstance(res, fp4_index_hip.Fp4IndexKeys)
            self.assertEqual(res.num_keys, want_total)

    def test_fp4_index_key_cache_move_preserves_payload_and_scale_with_overlap(self):
        cache = object.__new__(Fp4IndexKeyCache)
        cache.pool = SimpleNamespace(
            page_size=64,
            index_kpool=1,
            index_page_size=64,
            kv_cache_layout="layer_major",
        )
        payload = torch.zeros((2, 4096), dtype=torch.uint8)
        scale = torch.zeros((2, 256), dtype=torch.uint8)
        cache.buffer = [payload]
        cache.scale_buffer = [scale]

        # Write unique payload/scale patterns into tokens 0, 1, 63, 64, and neighbor 2.
        def write_tok(tok: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
            page, slot = tok // 64, tok % 64
            p_vals = (
                torch.arange(seed, seed + 64, dtype=torch.int64)
                .remainder(251)
                .to(torch.uint8)
            )
            s_vals = torch.tensor(
                [(seed + c * 17) % 251 for c in range(4)], dtype=torch.uint8
            )
            for b in range(64):
                payload[page, (b // 16) * 1024 + slot * 16 + (b % 16)] = p_vals[b]
            for c in range(4):
                scale[page, c * 64 + (slot % 16) * 4 + (slot // 16)] = s_vals[c]
            return p_vals, s_vals

        def read_tok(tok: int) -> tuple[torch.Tensor, torch.Tensor]:
            page, slot = tok // 64, tok % 64
            p_out = torch.tensor(
                [
                    int(payload[page, (b // 16) * 1024 + slot * 16 + (b % 16)])
                    for b in range(64)
                ],
                dtype=torch.uint8,
            )
            s_out = torch.tensor(
                [
                    int(scale[page, c * 64 + (slot % 16) * 4 + (slot // 16)])
                    for c in range(4)
                ],
                dtype=torch.uint8,
            )
            return p_out, s_out

        orig = {
            0: write_tok(0, 10),
            1: write_tok(1, 40),
            2: write_tok(2, 70),
            63: write_tok(63, 100),
            64: write_tok(64, 130),
        }
        src_loc = torch.tensor([0, 1, 63, 64], dtype=torch.int64)
        tgt_loc = torch.tensor([1, 63, 64, 65], dtype=torch.int64)

        with published_topology():
            with get_parallel().override(attn_dcp_size=1):
                cache.move(tgt_loc, src_loc)
            with get_parallel().override(attn_dcp_size=8):
                with self.assertRaises(AssertionError):
                    cache.move(tgt_loc, src_loc)

        for src_t, tgt_t in zip(src_loc.tolist(), tgt_loc.tolist()):
            got_p, got_s = read_tok(tgt_t)
            self.assertTrue(torch.equal(got_p, orig[src_t][0]))
            self.assertTrue(torch.equal(got_s, orig[src_t][1]))
        # Untouched neighbor slot 2 must remain intact.
        got_p2, got_s2 = read_tok(2)
        self.assertTrue(torch.equal(got_p2, orig[2][0]))
        self.assertTrue(torch.equal(got_s2, orig[2][1]))

    def test_fp4_validator_rejects_unified_memory_and_l3_storage(self):
        """FP4 index cache rejects --enable-unified-memory (before pool selection) and all L3 storage backends."""
        from sglang.srt.arg_groups import serving_hook
        from sglang.srt.server_args import ServerArgs

        for backend in ("file", "mooncake"):
            with (
                self.subTest(storage_backend=backend),
                published_topology(),
                get_parallel().override(attn_dcp_size=8),
                get_memory().override(
                    enable_hierarchical_cache=True,
                    hicache_storage_backend=backend,
                ),
                patch(
                    "sglang.srt.layers.dcp.layout.dsa_shards_index_k",
                    return_value=True,
                ),
                self.assertRaisesRegex(ValueError, "hicache-storage-backend"),
            ):
                validate_fp4_index_cache_config()

        with (
            published_topology(),
            get_parallel().override(attn_dcp_size=1),
            get_memory().override(enable_unified_memory=True),
            self.assertRaisesRegex(ValueError, "enable-unified-memory"),
        ):
            validate_fp4_index_cache_config()

        args = ServerArgs(
            model_path="dummy",
            enable_dsa_fp4_indexer=True,
            enable_unified_memory=True,
        )
        with (
            patch.object(serving_hook, "is_gfx95_supported", return_value=True),
            patch.object(
                serving_hook, "handle_multimodal_feature_transport", lambda _: None
            ),
            self.assertRaisesRegex(ValueError, "enable-unified-memory"),
        ):
            serving_hook.handle_environment_variables(args)

        # Runtime L3 attachment on a DCP-sharded FP4 server must reject INDEXER_SCALE
        # and leave storage disabled.
        from sglang.srt.managers.cache_controller import HiCacheController
        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        anchor = object.__new__(MLATokenToKVPoolHost)
        anchor.kv_buffer = torch.empty(1, dtype=torch.uint8)
        anchor.dcp_size = 8
        anchor.size = 1024
        anchor.layout = "page_first_direct"
        idx_pool = object.__new__(DSAIndexerPoolHost)
        idx_pool.dcp_size = 8
        idx_pool.size = 1024
        scale_pool = object.__new__(DSAIndexerPoolHost)
        scale_pool.dcp_size = 8
        scale_pool.size = 1024
        ctrl = object.__new__(HiCacheController)
        ctrl.enable_storage = False
        ctrl.storage_backend = None
        ctrl.host_memory_mode = "full"
        ctrl.storage_host_pool = anchor
        ctrl.mem_pool_host = SimpleNamespace(
            entries=[
                SimpleNamespace(name=PoolName.KV, host_pool=anchor),
                SimpleNamespace(name=PoolName.INDEXER, host_pool=idx_pool),
                SimpleNamespace(name=PoolName.INDEXER_SCALE, host_pool=scale_pool),
            ]
        )
        with (
            published_topology(),
            get_parallel().override(attn_dcp_size=8),
            get_memory().override(hicache_storage_key_scheme="legacy"),
            patch("sglang.srt.layers.dcp.layout.dsa_shards_index_k", return_value=True),
            self.assertRaisesRegex(NotImplementedError, "indexer_scale"),
        ):
            ctrl.attach_storage_backend("file")
        self.assertFalse(ctrl.enable_storage)
        self.assertIsNone(ctrl.storage_backend)

    def test_fp4_fixed_table_cols_selects_active_hybrid_backend(self):
        """HybridAttnBackend must pick the prefill backend for DRAFT_EXTEND_V2 instead of decode_backend."""
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        prefill_dsa = object.__new__(DeepseekSparseAttnBackend)
        prefill_dsa.req_to_token = torch.zeros(1, 1024, dtype=torch.int32)
        prefill_dsa.req_to_token_pool = SimpleNamespace(
            req_to_token=prefill_dsa.req_to_token
        )
        prefill_dsa.real_page_span = 64
        decode_dsa = object.__new__(DeepseekSparseAttnBackend)
        decode_dsa.req_to_token = torch.zeros(1, 256, dtype=torch.int32)
        decode_dsa.req_to_token_pool = SimpleNamespace(
            req_to_token=decode_dsa.req_to_token
        )
        decode_dsa.real_page_span = 64
        hybrid = object.__new__(HybridAttnBackend)
        hybrid.prefill_backend = prefill_dsa
        hybrid.decode_backend = decode_dsa
        hybrid._select_backend = lambda mode: (
            prefill_dsa if mode == ForwardMode.DRAFT_EXTEND_V2 else decode_dsa
        )
        tables = torch.zeros(2, 2, dtype=torch.int32)
        with forward_context(ForwardContext(attn_backend=hybrid)):
            self.assertEqual(
                dsa_indexer_hip._fp4_fixed_table_cols(
                    tables, forward_mode=ForwardMode.DRAFT_EXTEND_V2
                ),
                16,
            )
            self.assertEqual(
                dsa_indexer_hip._fp4_fixed_table_cols(
                    tables, forward_mode=ForwardMode.DECODE
                ),
                4,
            )


if __name__ == "__main__":
    unittest.main()
