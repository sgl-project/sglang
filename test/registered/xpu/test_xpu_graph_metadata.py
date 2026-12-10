import gc
import os
import sys
import unittest
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.xpu.graph_runner.xpu_full_graph_backend import (
    FullXPUGraphBackend,
    _allocate_output_buffer,
    _copy_output_to_buffer,
)
from sglang.srt.hardware_backend.xpu.xpu_scratchpad_patch import (
    _ACTIVE_GRAPH_FINALIZERS,
    _GRAPH_SCRATCHPAD_STATE,
    patch_sgl_kernel_scratchpad_buffers,
    register_graph_scratchpad_owner,
    reset_sgl_kernel_graph_scratchpads,
    safe_get_gdn_workspace,
    safe_get_moe_ws,
    unregister_graph_scratchpad_owner,
)
from sglang.srt.layers.attention.xpu_backend import (
    XPUAttentionBackend,
    _decode_layer_shapes,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


class TestXPUGraphMetadata(CustomTestCase):
    def test_full_prefill_swa_page_table_with_multi_token_page_size_and_boundary_masking(
        self,
    ):
        """Verify that with page_size > 1 and variable request lengths:
        1. SWA page table indexes raw token slot IDs first before integer division.
        2. Boundary / inactive token slots (e.g. -1 or unallocated slots when
           seq_len < max_context_len) are safely masked before calling
           translate_loc_from_full_to_swa, preventing UB or out-of-bounds indexing.
        3. Inactive page table slots are cleanly zeroed out.
        """
        page_size = 16
        max_context_len = 64
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = None
        backend.use_sliding_window_kv_pool = True
        backend.page_size = page_size
        backend.max_kv_len = max_context_len
        backend.max_num_pages = -(-max_context_len // page_size)

        # Pool setup: 2 requests, stride indices at 0, 16, 32, 48.
        # Req 0 has length 32 (needs 2 pages: pos 0 and 16).
        # Req 1 has length 10 (needs 1 page: pos 0). Pos 16 has -1 (unallocated / dirty).
        req_to_token = torch.full((2, max_context_len), -1, dtype=torch.int32)
        req_to_token[0, 0] = 64  # Page 4
        req_to_token[0, 16] = 80  # Page 5
        req_to_token[1, 0] = 32  # Page 2
        # req_to_token[1, 16] remains -1 (dirty/unallocated)
        backend.req_to_token = req_to_token

        received_translation_inputs = []

        def mock_translate(token_slots):
            # Assert no -1 or negative slot IDs are passed to translation!
            self.assertTrue(
                torch.all(token_slots >= 0), f"Negative slot found: {token_slots}"
            )
            received_translation_inputs.append(token_slots.clone())
            return token_slots + 1000

        backend.token_to_kv_pool = SimpleNamespace(
            translate_loc_from_full_to_swa=mock_translate
        )

        forward_batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([32, 10], dtype=torch.int32),
            extend_seq_lens=torch.tensor([32, 10], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([32, 10], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            out_cache_loc=torch.arange(4, dtype=torch.int64),
            positions=torch.arange(4, dtype=torch.int64),
        )

        backend._init_full_cg_prefill_metadata(forward_batch, in_capture=True)

        # Check translation input: unallocated slot (req 1, page 1) was masked to 0
        token_slots_input = received_translation_inputs[0]
        expected_slots = torch.tensor([[64, 80], [32, 0]], dtype=torch.int32)
        self.assertTrue(torch.equal(token_slots_input, expected_slots))

        # Check full page_table: req 1 page 1 is zeroed
        expected_full_pages = torch.tensor([[4, 5], [2, 0]], dtype=torch.int32)
        self.assertTrue(
            torch.equal(
                backend.full_cg_prefill_metadata.page_table[:, :2],
                expected_full_pages,
            )
        )

        # Check SWA page_table: (expected_slots + 1000) // page_size with masked entry zeroed
        # req 0: 1064 // 16 = 66, 1080 // 16 = 67
        # req 1: 1032 // 16 = 64, page 1 masked to 0
        expected_swa_pages = torch.tensor([[66, 67], [64, 0]], dtype=torch.int32)
        self.assertTrue(
            torch.equal(
                backend.full_cg_prefill_metadata.swa_page_table[:, :2],
                expected_swa_pages,
            )
        )
        # During capture, swa_out_cache_loc is zeroed and max_seq_len_k is baked to max_context_len
        self.assertEqual(
            backend.full_cg_prefill_metadata.max_seq_len_k, max_context_len
        )
        self.assertTrue(
            torch.equal(
                backend.full_cg_prefill_metadata.swa_out_cache_loc,
                torch.zeros(4, dtype=torch.int64),
            )
        )

        # Replay (in_capture=False) with prefix hit (seq_lens != extend_seq_lens) and shorter out_cache_loc:
        # verifies separate cu_seqlens_q/k buffers, dynamic max_seq_len_k update, and swa_out_cache_loc translation + tail zeroing
        replay_batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([32, 0], dtype=torch.int32),
            extend_seq_lens=torch.tensor([16, 0], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([32, 0], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 0], dtype=torch.int64),
            out_cache_loc=torch.tensor([10, 20], dtype=torch.int64),
            positions=torch.arange(2, dtype=torch.int64),
        )
        backend._init_full_cg_prefill_metadata(replay_batch, in_capture=False)
        m = backend.full_cg_prefill_metadata
        self.assertEqual(m.max_seq_len_k, 32)
        self.assertTrue(
            torch.equal(m.cu_seqlens_k, torch.tensor([0, 32, 32], dtype=torch.int32))
        )
        self.assertTrue(
            torch.equal(m.cu_seqlens_q, torch.tensor([0, 16, 16], dtype=torch.int32))
        )
        self.assertTrue(
            torch.equal(
                m.swa_out_cache_loc, torch.tensor([1010, 1020], dtype=torch.int64)
            )
        )
        self.assertTrue(
            torch.equal(
                backend.full_cg_prefill_swa_out_cache_loc[2:],
                torch.zeros(2, dtype=torch.int64),
            )
        )

    def test_forward_extend_hybrid_swa_and_irope_rejection(self):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = 1024
        backend.dcp_size = 1
        backend.topk = 1

        # Case 1: layer with use_irope=True, but local_attn_metadata is None -> MUST raise
        metadata = SimpleNamespace(local_attn_metadata=None)
        backend.forward_metadata = metadata
        layer_irope = SimpleNamespace(
            use_irope=True,
            is_cross_attention=False,
            attn_type=None,
            sliding_window_size=-1,
        )
        forward_batch = SimpleNamespace(
            batch_size=1,
            out_cache_loc=None,
            encoder_out_cache_loc=None,
            forward_mode=SimpleNamespace(is_target_verify=lambda: False),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Full prefill graph does not support models with attention_chunk_size and use_irope",
        ):
            backend.forward_extend(
                q=torch.zeros((1, 1, 16)),
                k=None,
                v=None,
                layer=layer_irope,
                forward_batch=forward_batch,
                save_kv_cache=False,
            )

    def test_full_prefill_rejects_attention_chunk_size(self):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = 1024
        forward_batch = SimpleNamespace(
            batch_size=1,
            seq_lens=torch.tensor([16], dtype=torch.int32),
        )
        with self.assertRaisesRegex(
            ValueError,
            "Full prefill graph does not support models with attention_chunk_size",
        ):
            backend._init_full_cg_prefill_metadata(forward_batch, in_capture=True)

    def test_prefill_cuda_graph_runner_rejects_attention_chunk_size_under_full_graph(
        self,
    ):
        override = get_context().override_server_args(
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(
                    backend="full",
                    bs=[1],
                    max_context_size=64,
                    full_prefill_max_req=1,
                )
            ),
        )
        override.install()
        self.addCleanup(override.restore)

        for owner_name in ("model_runner", "model_config", "attn_backend"):
            with self.subTest(owner=owner_name):

                class _FakeModelRunner:
                    device = "cpu"
                    is_draft_worker = False
                    attention_chunk_size = 512 if owner_name == "model_runner" else None
                    attn_backend = SimpleNamespace(
                        attention_chunk_size=(
                            512 if owner_name == "attn_backend" else None
                        ),
                        dllm_attention=None,
                        prefill_cuda_graph_default_max_seq_len=None,
                    )
                    req_to_token_pool = SimpleNamespace(
                        size=16,
                        req_to_token=torch.zeros((16, 64), dtype=torch.int32),
                        row_width=64,
                    )
                    model_config = SimpleNamespace(
                        is_multimodal=False,
                        hidden_size=64,
                        attention_chunk_size=(
                            512 if owner_name == "model_config" else None
                        ),
                        hf_config=SimpleNamespace(model_type=None),
                    )
                    model = SimpleNamespace(quant_config=None)
                    lora_manager = None
                    is_generation = True
                    spec_algorithm = SimpleNamespace(
                        is_eagle=lambda: False,
                        is_dflash_family=lambda: False,
                        uses_block_verify=lambda: False,
                    )
                    dtype = torch.float16
                    pp_group = SimpleNamespace(is_first_rank=True)
                    get_pp_proxy_topk_size = lambda self: 0
                    get_pp_proxy_residual_num_blocks = lambda self: 0
                    get_pp_proxy_dspark_hidden_size = lambda self: 0
                    attn_tp_sequence_sharded = lambda self: False
                    attention_layers = []
                    mha_companion_layers = []
                    moe_layers = []
                    moe_fusions = []

                with (
                    patch(
                        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.resolve_prefill_backend",
                        return_value=FullXPUGraphBackend.__new__(FullXPUGraphBackend),
                    ),
                    self.assertRaisesRegex(
                        ValueError,
                        "Full prefill XPU graph does not support models with "
                        "attention_chunk_size or use_irope",
                    ),
                ):
                    PrefillCudaGraphRunner(_FakeModelRunner())

    def test_full_prefill_context_aware_max_context_override(self):
        """Verify that max_seq_len_override sizes the capture page table and bounds max_seq_len_k."""
        page_size = 16
        configured_max_context = 1024
        override_max_context = 64

        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = None
        backend.use_sliding_window_kv_pool = False
        backend.page_size = page_size
        backend.max_kv_len = configured_max_context
        backend.max_num_pages = -(-configured_max_context // page_size)
        backend.full_cg_prefill_metadata = None
        backend.req_to_token = torch.zeros((1, override_max_context), dtype=torch.int32)

        forward_batch = SimpleNamespace(
            batch_size=1,
            seq_lens=torch.tensor([32], dtype=torch.int32),
            extend_seq_lens=torch.tensor([32], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([32], dtype=torch.int32),
            req_pool_indices=torch.tensor([0], dtype=torch.int64),
            out_cache_loc=None,
            positions=torch.arange(32, dtype=torch.int64),
            max_seq_len_override=override_max_context,
        )

        backend._init_full_cg_prefill_metadata(forward_batch, in_capture=True)

        m = backend.full_cg_prefill_metadata
        expected_pages = (override_max_context + page_size - 1) // page_size
        self.assertEqual(m.page_table.shape[1], expected_pages)
        self.assertEqual(
            backend.full_cg_prefill_strided_indices.numel(), expected_pages
        )
        self.assertEqual(m.max_seq_len_k, override_max_context)

        backend.dcp_size = 1
        backend.topk = 1
        backend.use_mla = False
        backend.num_splits = 0
        backend.is_encoder_decoder = False
        backend.bidirectional_block_ids = None
        backend.bidirectional_sliding_layers_only = False
        k_cache = torch.zeros((4, page_size, 1, 16))
        v_cache = torch.zeros((4, page_size, 1, 16))
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda layer_id: SimpleNamespace(kv=lambda: (k_cache, v_cache))
            )
        )
        layer = SimpleNamespace(
            layer_id=0,
            sliding_window_size=-1,
            is_cross_attention=False,
            attn_type=None,
            tp_k_head_num=1,
            tp_v_head_num=1,
            tp_q_head_num=1,
            head_dim=16,
            v_head_dim=16,
            scaling=0.25,
            logit_cap=0.0,
        )
        forward_batch.forward_mode = SimpleNamespace(is_target_verify=lambda: False)
        forward_batch._attn_output = None
        captured = {}

        def fake_fa(**kwargs):
            captured.update(kwargs)
            return torch.zeros((32, 1, 16))

        with patch(
            "sglang.srt.layers.attention.xpu_backend.flash_attn_with_kvcache",
            side_effect=fake_fa,
        ):
            backend.forward_extend(
                q=torch.zeros((32, 16)),
                k=None,
                v=None,
                layer=layer,
                forward_batch=forward_batch,
                save_kv_cache=False,
            )
        self.assertEqual(captured["max_seqlen_k"], override_max_context)

    def test_xpu_attention_backend_max_context_capabilities(self):
        """Verify that XPUAttentionBackend declares prefill max context capability,
        while keeping chunked-prefix FullCG disabled (as XPU uses plain EXTEND full graph).
        """
        from sglang.srt.arg_groups.choices import (
            CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS,
        )

        self.assertTrue(
            XPUAttentionBackend.supports_prefill_cuda_graph_max_context_size
        )
        self.assertFalse(
            getattr(
                XPUAttentionBackend,
                "supports_full_cuda_graph_chunked_prefix",
                False,
            )
        )
        self.assertNotIn("intel_xpu", CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS)

    def test_decode_full_graph_context_optimization_and_bakes_bound(self):
        """Verify capture bakes variant-specific max_seq_len_k bounds and replay updates dynamically."""
        page_size = 64
        max_context_len = 32768
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = None
        backend.use_sliding_window_kv_pool = False
        backend.page_size = page_size
        backend.max_kv_len = max_context_len
        backend.max_num_pages = -(-max_context_len // page_size)
        backend.is_encoder_decoder = False
        backend.device = "cpu"

        backend.req_to_token = torch.zeros((4, max_context_len), dtype=torch.int32)
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)

        self.assertEqual(
            backend.decode_cuda_graph_metadata["page_table"].shape, (2, 512)
        )

        def make_batch(seq_lens):
            return SimpleNamespace(
                batch_size=2,
                seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
                seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
                forward_mode=SimpleNamespace(
                    is_extend=lambda: False,
                    is_target_verify=lambda: False,
                    is_draft_extend_v2=lambda: False,
                    is_dllm_extend=lambda: False,
                    is_decode_or_idle=lambda: True,
                ),
                spec_info=None,
                out_cache_loc=None,
                encoder_lens=None,
            )

        with patch(
            "sglang.srt.layers.attention.xpu_backend.normal_decode_set_metadata"
        ):
            for variant, expected in (
                ("short", 2048),
                ("long", 32768),
                (None, 32768),
            ):
                with patch(
                    "sglang.srt.model_executor.runner_utils.capture_mode.get_capture_attention_variant",
                    return_value=variant,
                ):
                    backend._init_full_cg_decode_metadata(
                        make_batch([1, 1]), in_capture=True
                    )
                    self.assertEqual(backend.forward_metadata.max_seq_len_k, expected)

            with patch(
                "sglang.srt.model_executor.runner_utils.capture_mode.get_capture_attention_variant",
                return_value="unknown_tier",
            ):
                with self.assertRaises(ValueError):
                    backend._init_full_cg_decode_metadata(
                        make_batch([1, 1]), in_capture=True
                    )

            backend._init_full_cg_decode_metadata(
                make_batch([128, 64]), in_capture=False
            )
            self.assertEqual(backend.forward_metadata.max_seq_len_k, 128)

    def test_xpu_context_graph_variants_splits(self):
        """Verify XPUAttentionBackend.get_decode_graph_variants tiers and exclusions."""
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.page_size = 128  # 32 * 128 = 4096 threshold
        backend.use_mla = False
        backend.is_encoder_decoder = False

        # 1. Short context (<= 4096): single default tier (None returned -> 1 graph)
        backend.max_kv_len = 4096
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        # 2. Long context (> 4096): 2-tier short (<= 32 * page_size) and long (fallback)
        backend.max_kv_len = 32768
        variants_large = backend.get_decode_graph_variants(ForwardMode.DECODE, 1)
        self.assertIsNotNone(variants_large)
        self.assertEqual(variants_large.capture_labels, ("short", "long"))
        self.assertEqual(variants_large.graph_limits, (("short", 4096),))
        self.assertEqual(variants_large.fallback_label, "long")

        # 3. Selection based on seq_lens_cpu across the 4096 boundary
        fb_short = SimpleNamespace(seq_lens_cpu=torch.tensor([4096], dtype=torch.int32))
        self.assertEqual(variants_large.select(fb_short), "short")
        fb_long = SimpleNamespace(seq_lens_cpu=torch.tensor([4097], dtype=torch.int32))
        self.assertEqual(variants_large.select(fb_long), "long")

        # 4. page_size = 64 -> split_threshold = 32 * 64 = 2048
        backend.page_size = 64
        variants_small_page = backend.get_decode_graph_variants(ForwardMode.DECODE, 1)
        self.assertEqual(variants_small_page.capture_labels, ("short", "long"))
        self.assertEqual(variants_small_page.graph_limits, (("short", 2048),))

        # 5. MLA, encoder-decoder, breakable decode, and fixed num_splits (1 or >1) opt out of tiers.
        backend.use_mla = True
        backend.page_size = 128
        backend.max_kv_len = 32768
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        backend.use_mla = False
        backend.is_encoder_decoder = True
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        backend.is_encoder_decoder = False
        with patch(
            "sglang.srt.layers.attention.xpu_backend.check_cuda_graph_backend",
            side_effect=lambda phase, be: (
                phase == Phase.DECODE and be == Backend.BREAKABLE
            ),
        ):
            self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        backend.num_splits = 1
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))
        backend.num_splits = 4
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))
        backend.num_splits = 0

        # 6. Pure head_size_v >= 512 opts out of 32-page tiering.
        backend._decode_layer_shapes = ((512, -1),)
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))
        backend._decode_layer_shapes = ((256, -1),)
        self.assertIsNotNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        # 7. _decode_layer_shapes inspects RadixAttention layers (v_head_dim & SWA).
        class DummyHybridModel(torch.nn.Module):
            def __init__(
                self, full_v_dim: int, swa_window: int = 1023, full_window: int = -1
            ):
                super().__init__()
                self.swa = RadixAttention(
                    num_heads=8,
                    head_dim=256,
                    scaling=1.0,
                    num_kv_heads=2,
                    layer_id=0,
                    sliding_window_size=swa_window,
                )
                self.full = RadixAttention(
                    num_heads=8,
                    head_dim=512 if full_v_dim == 512 else 192,
                    v_head_dim=full_v_dim,
                    scaling=1.0,
                    num_kv_heads=1,
                    layer_id=1,
                    sliding_window_size=full_window,
                )

        # Gemma 4-style hybrid (SWA d_v=256/win=1023 + Full d_v=512/win=-1):
        # SWA layers already stay <= 1024 (<= 4096) and Full layers have d_v=512 -> opts out!
        backend.max_kv_len = 262144
        backend._decode_layer_shapes = _decode_layer_shapes(
            SimpleNamespace(model=DummyHybridModel(full_v_dim=512, swa_window=1023))
        )
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        # Hybrid where SWA window (8192) > 4096 with d_v=256 -> SWA layers benefit from 'short'!
        backend._decode_layer_shapes = _decode_layer_shapes(
            SimpleNamespace(model=DummyHybridModel(full_v_dim=512, swa_window=8191))
        )
        self.assertEqual(
            backend.get_decode_graph_variants(ForwardMode.DECODE, 1).graph_limits,
            (("short", 4096),),
        )

        # Asymmetric KV (head_dim=192, v_head_dim=128) -> uses v_head_dim (128 < 512) -> enabled
        backend.max_kv_len = 32768
        backend._decode_layer_shapes = _decode_layer_shapes(
            SimpleNamespace(model=DummyHybridModel(full_v_dim=128))
        )
        self.assertEqual(
            backend.get_decode_graph_variants(ForwardMode.DECODE, 1).graph_limits,
            (("short", 4096),),
        )

        # All-SWA model with window=1024 <= 32 * 128 -> opts out
        backend._decode_layer_shapes = _decode_layer_shapes(
            SimpleNamespace(
                model=DummyHybridModel(
                    full_v_dim=256, swa_window=1023, full_window=1023
                )
            )
        )
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

    def test_forward_decode_passes_int_max_seqlen_k_when_zero(self):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = None
        backend.dcp_size = 1
        backend.topk = 1
        backend.kv_cache_dtype_str = "auto"
        backend.use_mla = False
        backend.num_splits = 0
        backend.page_size = 64
        backend.is_encoder_decoder = False
        backend.use_sliding_window_kv_pool = False
        backend.forward_metadata = SimpleNamespace(
            page_table=torch.zeros((1, 1), dtype=torch.int32),
            cache_seqlens_int32=torch.zeros((1,), dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 0], dtype=torch.int32),
            max_seq_len_q=1,
            max_seq_len_k=0,
        )
        k_cache = torch.zeros((1, 64, 1, 16))
        v_cache = torch.zeros((1, 64, 1, 16))
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda layer_id: SimpleNamespace(kv=lambda: (k_cache, v_cache))
            )
        )
        layer = SimpleNamespace(
            layer_id=0,
            sliding_window_size=-1,
            is_cross_attention=False,
            attn_type=None,
            tp_k_head_num=1,
            tp_v_head_num=1,
            tp_q_head_num=1,
            head_dim=16,
            v_head_dim=16,
            scaling=0.25,
            logit_cap=0.0,
        )
        fb = SimpleNamespace(spec_info=None)
        captured = {}

        def fake_fa(**kwargs):
            captured["max_seqlen_k"] = kwargs["max_seqlen_k"]
            return torch.zeros((1, 1, 16))

        with patch(
            "sglang.srt.layers.attention.xpu_backend.flash_attn_with_kvcache",
            side_effect=fake_fa,
        ):
            backend.forward_decode(
                q=torch.zeros((1, 16)),
                k=None,
                v=None,
                layer=layer,
                forward_batch=fb,
                save_kv_cache=False,
            )
        self.assertIs(type(captured["max_seqlen_k"]), int)
        self.assertEqual(captured["max_seqlen_k"], 0)

    def test_full_prefill_metadata_rejects_mismatched_capture_override(self):
        page_size = 16
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = None
        backend.use_sliding_window_kv_pool = False
        backend.page_size = page_size
        backend.max_kv_len = 1024
        backend.max_num_pages = -(-1024 // page_size)
        backend.full_cg_prefill_metadata = None
        backend.req_to_token = torch.zeros((2, 128), dtype=torch.int32)

        def make_batch(max_seq_len_override, batch_size=1, seq_len=32):
            return SimpleNamespace(
                batch_size=batch_size,
                seq_lens=torch.tensor([seq_len] * batch_size, dtype=torch.int32),
                extend_seq_lens=torch.tensor([seq_len] * batch_size, dtype=torch.int32),
                seq_lens_cpu=torch.tensor([seq_len] * batch_size, dtype=torch.int32),
                req_pool_indices=torch.tensor(
                    list(range(batch_size)), dtype=torch.int64
                ),
                out_cache_loc=None,
                positions=torch.arange(seq_len * batch_size, dtype=torch.int64),
                max_seq_len_override=max_seq_len_override,
            )

        backend._init_full_cg_prefill_metadata(make_batch(64), in_capture=True)
        self.assertEqual(backend.full_cg_prefill_metadata.page_table.shape[1], 4)

        with self.assertRaisesRegex(ValueError, "one fixed max_seq_len_override"):
            backend._init_full_cg_prefill_metadata(make_batch(128), in_capture=True)

        with self.assertRaisesRegex(ValueError, "one fixed max_seq_len_override"):
            backend._init_full_cg_prefill_metadata(make_batch(32), in_capture=True)

        with self.assertRaisesRegex(ValueError, "one fixed max_seq_len_override"):
            backend._init_full_cg_prefill_metadata(
                make_batch(64, batch_size=2), in_capture=True
            )

        with self.assertRaisesRegex(ValueError, "exceeds captured full-CG prefill"):
            backend._init_full_cg_prefill_metadata(
                make_batch(64, seq_len=80), in_capture=False
            )

    def test_nested_output_copy_is_atomic_on_shape_mismatch(self):
        output_buffer = (torch.zeros(2, 3), torch.zeros(2, 4))
        output = (torch.ones(1, 3), torch.ones(1, 5))
        first_leaf_before = output_buffer[0].clone()

        self.assertIsNone(_copy_output_to_buffer(output, output_buffer))
        self.assertTrue(torch.equal(output_buffer[0], first_leaf_before))

    def test_namedtuple_output_buffer_reuse_preserves_type(self):
        Output = namedtuple("Output", ("hidden", "aux"))
        output = Output(torch.ones(1, 3), torch.ones(1, 2))
        output_buffer = _allocate_output_buffer(output)

        self.assertIsInstance(output_buffer, Output)
        shared_output = _copy_output_to_buffer(output, output_buffer)
        self.assertIsInstance(shared_output, Output)
        self.assertTrue(torch.equal(shared_output.hidden, output.hidden))
        self.assertIsNone(
            _copy_output_to_buffer((output.hidden, output.aux), output_buffer)
        )

        # Empty container or tuple containing None leaf disables buffer reuse
        self.assertIsNone(_allocate_output_buffer(()))
        self.assertIsNone(_allocate_output_buffer((torch.ones(1, 2), None)))

    def test_xpu_mem_get_info(self):
        """Verify XPU free-memory query, allocator upper-bound clamp, and fallback."""
        from sglang.srt.utils.device import get_available_gpu_memory

        gib = 1024**3
        fake_total = 16 * gib

        with (
            patch("torch.xpu.device_count", return_value=1),
            patch("torch.xpu.current_device", return_value=0),
            patch("sglang.srt.utils.device.empty_device_cache") as mock_empty_cache,
            patch("torch.xpu.memory_reserved", return_value=4 * gib),
            patch("torch.xpu.memory_allocated", return_value=2 * gib),
            patch(
                "torch.xpu.get_device_properties",
                return_value=SimpleNamespace(total_memory=fake_total),
            ),
        ):
            # 1. Normal driver report (10 GiB <= 16 - 4 = 12 GiB): uses driver free.
            with patch(
                "torch.xpu.mem_get_info", return_value=(10 * gib, fake_total)
            ) as mock_mem_info:
                self.assertAlmostEqual(
                    get_available_gpu_memory("xpu", 0), 10.0, places=2
                )
                mock_empty_cache.assert_called_once()
                mock_mem_info.assert_called_once_with(0)

            # 2. Frozen Sysman report (free == total): clamped by total - reserved.
            with patch("torch.xpu.mem_get_info", return_value=(fake_total, fake_total)):
                self.assertAlmostEqual(
                    get_available_gpu_memory("xpu", 0), 12.0, places=2
                )

            # 3. Unsupported Sysman (RuntimeError): falls back to total_memory - reserved.
            with patch("torch.xpu.mem_get_info", side_effect=RuntimeError("no sysman")):
                self.assertAlmostEqual(
                    get_available_gpu_memory("xpu", 0), 12.0, places=2
                )

    def test_sgl_kernel_scratchpad_custom_op_schema(self):
        """Verify that scratchpad custom ops are registered with symbolic SymInt schemas."""
        patch_sgl_kernel_scratchpad_buffers()
        self.assertIn("SymInt[]", str(torch.ops.sgl_xpu.get_moe_ws_op.default._schema))
        self.assertIn(
            "SymInt nbytes", str(torch.ops.sgl_xpu.get_gdn_ws_op.default._schema)
        )

    def test_sgl_kernel_scratchpad_owner_refcount_and_gc(self):
        """Verify multi-instance owner reference counting, idempotent unregister, and GC cleanup."""
        gc.collect()
        saved_finalizers = dict(_ACTIVE_GRAPH_FINALIZERS)
        _ACTIVE_GRAPH_FINALIZERS.clear()
        reset_sgl_kernel_graph_scratchpads()

        def _restore():
            reset_sgl_kernel_graph_scratchpads()
            _ACTIVE_GRAPH_FINALIZERS.clear()
            _ACTIVE_GRAPH_FINALIZERS.update(saved_finalizers)

        self.addCleanup(_restore)

        class DummyOwner:
            pass

        owner1 = DummyOwner()
        owner2 = DummyOwner()
        register_graph_scratchpad_owner(owner1)
        register_graph_scratchpad_owner(owner2)
        self.assertIn(id(owner1), _ACTIVE_GRAPH_FINALIZERS)
        self.assertIn(id(owner2), _ACTIVE_GRAPH_FINALIZERS)

        # Populate dummy cache
        _GRAPH_SCRATCHPAD_STATE["moe_cache"]["test_key"] = torch.empty(1)

        # Discarding one owner does NOT clear containers
        unregister_graph_scratchpad_owner(owner1)
        self.assertNotIn(id(owner1), _ACTIVE_GRAPH_FINALIZERS)
        self.assertIn(id(owner2), _ACTIVE_GRAPH_FINALIZERS)
        self.assertEqual(len(_GRAPH_SCRATCHPAD_STATE["moe_cache"]), 1)

        # Idempotent unregister on already-unregistered owner is a no-op
        unregister_graph_scratchpad_owner(owner1)
        self.assertEqual(len(_GRAPH_SCRATCHPAD_STATE["moe_cache"]), 1)

        # Discarding all owners triggers reset
        unregister_graph_scratchpad_owner(owner2)
        self.assertEqual(len(_ACTIVE_GRAPH_FINALIZERS), 0)
        self.assertTrue(all(len(c) == 0 for c in _GRAPH_SCRATCHPAD_STATE.values()))

        # Idempotent unregister on empty finalizers does not falsely crash or reset non-empty cache
        _GRAPH_SCRATCHPAD_STATE["moe_cache"]["test_key2"] = torch.empty(1)
        unregister_graph_scratchpad_owner(owner2)
        unregister_graph_scratchpad_owner(DummyOwner())
        self.assertEqual(len(_GRAPH_SCRATCHPAD_STATE["moe_cache"]), 1)
        _GRAPH_SCRATCHPAD_STATE["moe_cache"].clear()

        # Implicit GC of last owner (without explicit unregister) also triggers reset
        owner3 = DummyOwner()
        register_graph_scratchpad_owner(owner3)
        _GRAPH_SCRATCHPAD_STATE["moe_cache"]["test_key3"] = torch.empty(1)
        self.assertGreater(len(_GRAPH_SCRATCHPAD_STATE["moe_cache"]), 0)
        del owner3
        gc.collect()
        self.assertEqual(len(_ACTIVE_GRAPH_FINALIZERS), 0)
        self.assertTrue(all(len(c) == 0 for c in _GRAPH_SCRATCHPAD_STATE.values()))

    def test_sgl_kernel_scratchpad_dual_compatibility_and_recursion_guard(self):
        """Verify dual compatibility bypass when _XPU_GRAPH_SAFE=True and self-patch recursion guard."""
        import sglang.srt.hardware_backend.xpu.xpu_scratchpad_patch as xpu_sp_patch

        def orig_moe_fn(*a, **kw):
            return None

        def orig_gdn_fn(*a, **kw):
            return None

        mock_moe = SimpleNamespace(
            _XPU_GRAPH_SAFE=True,
            _get_moe_ws=orig_moe_fn,
        )
        mock_gdn = SimpleNamespace(
            _XPU_GRAPH_SAFE=False,
            _get_gdn_workspace=orig_gdn_fn,
        )
        mock_pkg = SimpleNamespace(moe=mock_moe, gdn_attn=mock_gdn)
        saved_orig_moe = xpu_sp_patch._orig_moe_ws
        saved_orig_gdn = xpu_sp_patch._orig_gdn_ws

        try:
            with patch.dict(
                sys.modules,
                {
                    "sgl_kernel": mock_pkg,
                    "sgl_kernel.moe": mock_moe,
                    "sgl_kernel.gdn_attn": mock_gdn,
                },
            ):
                patch_sgl_kernel_scratchpad_buffers()
                # _XPU_GRAPH_SAFE=True on moe leaves it untouched without blocking gdn
                self.assertIs(mock_moe._get_moe_ws, orig_moe_fn)
                self.assertFalse(getattr(mock_moe, "_xpu_graph_safe_ws_patched", False))
                self.assertIs(mock_gdn._get_gdn_workspace, safe_get_gdn_workspace)
                self.assertTrue(getattr(mock_gdn, "_xpu_graph_safe_ws_patched", False))

                # Self-patch guard: resetting _xpu_graph_safe_ws_patched must not bind
                # _orig_gdn_ws to safe_get_gdn_workspace
                mock_gdn._xpu_graph_safe_ws_patched = False
                patch_sgl_kernel_scratchpad_buffers()
                self.assertIs(xpu_sp_patch._orig_gdn_ws, orig_gdn_fn)
                self.assertIsNot(xpu_sp_patch._orig_gdn_ws, safe_get_gdn_workspace)
                self.assertIsNot(xpu_sp_patch._orig_moe_ws, safe_get_moe_ws)
        finally:
            xpu_sp_patch._orig_moe_ws = saved_orig_moe
            xpu_sp_patch._orig_gdn_ws = saved_orig_gdn

    def test_sgl_kernel_scratchpad_realloc_safety_under_graph(self):
        """Verify that sgl_kernel internal scratchpad buffers (MoE and GDN)
        are graph-safe, memory-efficient, and fully compatible under XPU Graph execution:
        1. Capture state (stream capturing): all graphs and layers share a single
           dedicated graph workspace buffer (reused via narrow slice).
        2. Capture expansion (small -> large capture): retired buffers are retained
           so earlier captured graph pointers remain valid.
        3. GDN workspace coverage: small -> large capture retains retired GDN buffers.
        4. Real GPU replay test: verifies that graph execution accurately reads and writes
           tensors through the shared workspace and matches eager ground truth.
        """
        # Isolate active finalizer / scratchpad state from prior tests in this process.
        gc.collect()
        saved_finalizers = dict(_ACTIVE_GRAPH_FINALIZERS)
        _ACTIVE_GRAPH_FINALIZERS.clear()
        reset_sgl_kernel_graph_scratchpads()

        def _restore_scratchpad_test_state():
            reset_sgl_kernel_graph_scratchpads()
            _ACTIVE_GRAPH_FINALIZERS.clear()
            _ACTIVE_GRAPH_FINALIZERS.update(saved_finalizers)

        self.addCleanup(_restore_scratchpad_test_state)
        patch_sgl_kernel_scratchpad_buffers()

        try:
            import sgl_kernel.gdn_attn as sk_gdn
            import sgl_kernel.moe as sk_moe
        except ImportError:
            self.skipTest("sgl_kernel not available")

        if not torch.xpu.is_available():
            self.skipTest("torch.xpu not available")

        device = torch.device("xpu:0")
        pool = torch.xpu.graph_pool_handle()

        # 1. Under graph capture (large to small): all graphs share ONE workspace
        if hasattr(sk_moe, "_get_moe_ws"):
            g4 = torch.xpu.XPUGraph()
            with torch.xpu.graph(g4, pool=pool):
                buf_g4 = sk_moe._get_moe_ws(
                    "test_shared_ws", (4, 128), torch.bfloat16, device
                )

            g1 = torch.xpu.XPUGraph()
            with torch.xpu.graph(g1, pool=pool):
                buf_g1 = sk_moe._get_moe_ws(
                    "test_shared_ws", (1, 128), torch.bfloat16, device
                )

            # Both graphs must share the exact same underlying buffer pointer under our patch
            if not getattr(sk_moe, "_XPU_GRAPH_SAFE", False):
                self.assertEqual(buf_g4.data_ptr(), buf_g1.data_ptr())

        # 2. Under graph capture (small to large): expansion retains retired buffer
        if hasattr(sk_moe, "_get_moe_ws"):
            g_expand_small = torch.xpu.XPUGraph()
            with torch.xpu.graph(g_expand_small, pool=pool):
                buf_small = sk_moe._get_moe_ws(
                    "test_expand_ws", (1, 64), torch.bfloat16, device
                )
            ptr_small = buf_small.data_ptr()

            g_expand_large = torch.xpu.XPUGraph()
            with torch.xpu.graph(g_expand_large, pool=pool):
                buf_large = sk_moe._get_moe_ws(
                    "test_expand_ws", (16, 64), torch.bfloat16, device
                )
            ptr_large = buf_large.data_ptr()
            if not getattr(sk_moe, "_XPU_GRAPH_SAFE", False):
                self.assertNotEqual(ptr_small, ptr_large)
                retired_moe = _GRAPH_SCRATCHPAD_STATE["moe_retired"]
                self.assertTrue(any(b.data_ptr() == ptr_small for b in retired_moe))

        # 3. GDN workspace expansion retains retired GDN buffers
        if hasattr(sk_gdn, "_get_gdn_workspace"):
            g_gdn1 = torch.xpu.XPUGraph()
            with torch.xpu.graph(g_gdn1, pool=pool):
                gdn_ws1 = sk_gdn._get_gdn_workspace(1024, device)
            ptr_gdn1 = gdn_ws1.data_ptr()

            g_gdn2 = torch.xpu.XPUGraph()
            with torch.xpu.graph(g_gdn2, pool=pool):
                gdn_ws2 = sk_gdn._get_gdn_workspace(8192, device)
            ptr_gdn2 = gdn_ws2.data_ptr()
            if not getattr(sk_gdn, "_XPU_GRAPH_SAFE", False):
                self.assertNotEqual(ptr_gdn1, ptr_gdn2)
                retired_gdn = _GRAPH_SCRATCHPAD_STATE["gdn_retired"]
                self.assertTrue(any(b.data_ptr() == ptr_gdn1 for b in retired_gdn))

        # 4. Real GPU execution & replay correctness under expansion + eager shock
        from sgl_kernel import fused_experts

        E, hidden, inter, topk = 8, 256, 512, 2
        torch.manual_seed(42)

        # Test M=1 input and ground truth
        a_in1 = torch.randn((1, hidden), dtype=torch.bfloat16, device=device)
        w1 = torch.randn((E, 2 * inter, hidden), dtype=torch.bfloat16, device=device)
        w2 = torch.randn((E, hidden, inter), dtype=torch.bfloat16, device=device)
        score1 = torch.softmax(
            torch.randn((1, E), dtype=torch.float32, device=device), dim=-1
        )
        topk_w1, topk_i1 = torch.topk(score1, topk)
        expected_out1 = fused_experts(a_in1, w1, w2, topk_w1, topk_i1.int()).clone()

        # Capture M=1 small graph
        replay_graph1 = torch.xpu.XPUGraph()
        with torch.xpu.graph(replay_graph1, pool=pool):
            graph_out1 = fused_experts(a_in1, w1, w2, topk_w1, topk_i1.int())

        # Test M=16 input and ground truth (triggers capture expansion)
        a_in16 = torch.randn((16, hidden), dtype=torch.bfloat16, device=device)
        score16 = torch.softmax(
            torch.randn((16, E), dtype=torch.float32, device=device), dim=-1
        )
        topk_w16, topk_i16 = torch.topk(score16, topk)
        expected_out16 = fused_experts(a_in16, w1, w2, topk_w16, topk_i16.int()).clone()

        # Capture M=16 expanded graph
        replay_graph16 = torch.xpu.XPUGraph()
        with torch.xpu.graph(replay_graph16, pool=pool):
            graph_out16 = fused_experts(a_in16, w1, w2, topk_w16, topk_i16.int())

        # Simulate large eager allocation (512 tokens)
        a_eager = torch.randn((512, hidden), dtype=torch.bfloat16, device=device)
        score_e = torch.softmax(
            torch.randn((512, E), dtype=torch.float32, device=device), dim=-1
        )
        topk_we, topk_ie = torch.topk(score_e, topk)
        fused_experts(a_eager, w1, w2, topk_we, topk_ie.int())

        # Replay both graphs and assert numeric correctness
        replay_graph1.replay()
        torch.xpu.synchronize()
        self.assertTrue(torch.allclose(graph_out1, expected_out1, atol=1e-2, rtol=1e-2))

        replay_graph16.replay()
        torch.xpu.synchronize()
        self.assertTrue(
            torch.allclose(graph_out16, expected_out16, atol=1e-2, rtol=1e-2)
        )

        # Verify dynamic torch.compile fullgraph execution with SymInt shapes
        if (
            hasattr(sk_moe, "_get_moe_ws")
            and hasattr(sk_gdn, "_get_gdn_workspace")
            and not getattr(sk_moe, "_XPU_GRAPH_SAFE", False)
            and not getattr(sk_gdn, "_XPU_GRAPH_SAFE", False)
        ):

            def _compiled_ws_fn(x: torch.Tensor) -> int:
                m = x.shape[0]
                moe_ws = sk_moe._get_moe_ws(
                    "test_dyn_ws", (m * 2, 16), x.dtype, x.device
                )
                gdn_ws = sk_gdn._get_gdn_workspace(m * 64, x.device)
                return moe_ws.shape[0] + gdn_ws.shape[0]

            compiled_ws = torch.compile(_compiled_ws_fn, dynamic=True, fullgraph=True)
            self.assertEqual(
                compiled_ws(torch.empty((4, 8), dtype=torch.bfloat16, device=device)),
                4 * 2 + 4 * 64,
            )
            self.assertEqual(
                compiled_ws(torch.empty((7, 8), dtype=torch.bfloat16, device=device)),
                7 * 2 + 7 * 64,
            )

        # Verify torch.compile + XPUGraph joint capture & replay across 2 back-to-back layers
        from sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner import (
            register_fake_ops,
        )
        from sglang.srt.utils import register_xpu_device_properties_for_dynamo

        register_fake_ops()
        register_xpu_device_properties_for_dynamo()

        def _two_layer_compiled_moe(x, w1_p, w2_p, tw, ti):
            h = fused_experts(x, w1_p, w2_p, tw, ti)
            return fused_experts(h, w1_p, w2_p, tw, ti)

        compiled_two_layer = torch.compile(_two_layer_compiled_moe, dynamic=False)
        expected_joint = compiled_two_layer(
            a_in16, w1, w2, topk_w16, topk_i16.int()
        ).clone()

        joint_graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(joint_graph, pool=pool):
            joint_out = compiled_two_layer(a_in16, w1, w2, topk_w16, topk_i16.int())

        # Trigger large eager compiled run to ensure graph workspace stays isolated
        compiled_two_layer(a_eager, w1, w2, topk_we, topk_ie.int())

        joint_graph.replay()
        torch.xpu.synchronize()
        self.assertTrue(torch.allclose(joint_out, expected_joint, atol=1e-2, rtol=1e-2))

    def test_full_xpu_graph_backend_retains_capture_inputs_and_cleans_up(self):
        from contextlib import nullcontext

        backend = FullXPUGraphBackend.__new__(FullXPUGraphBackend)
        backend._graphs = {}
        backend._outputs = {}
        backend._capture_inputs = {}
        backend._output_buffer = None
        backend._pool = None
        backend._reuse_output_buffer = False
        backend._cuda_graph_runner = SimpleNamespace(enable_profile_cuda_graph=False)
        backend._device_module = SimpleNamespace(
            synchronize=lambda: None,
            graph=lambda **kw: nullcontext(),
        )
        backend._tp_group = SimpleNamespace(barrier=lambda: None)
        backend._capture_stream = None

        reset_called = []
        mock_graph = SimpleNamespace(reset=lambda: reset_called.append(True))

        shape_key = 128
        dummy_input = SimpleNamespace(global_num_tokens_gpu=torch.tensor([128]))

        with patch("torch.xpu.XPUGraph", return_value=mock_graph):
            backend.capture_one(
                shape_key=shape_key,
                forward_fn=lambda: torch.tensor([1.0]),
                capture_inputs=dummy_input,
            )

        self.assertIs(backend._capture_inputs[shape_key], dummy_input)
        self.assertIn(shape_key, backend._graphs)

        backend.cleanup()
        self.assertEqual(len(backend._capture_inputs), 0)
        self.assertEqual(len(backend._graphs), 0)
        self.assertEqual(len(backend._outputs), 0)
        self.assertEqual(reset_called, [True])

    def test_full_prefill_metadata_clears_bidirectional_block_ids(self):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = None
        backend.page_size = 64
        backend.max_kv_len = 256
        backend.max_num_pages = 4
        backend.use_sliding_window_kv_pool = False
        backend.req_to_token = torch.zeros((4, 256), dtype=torch.int32)
        backend.bidirectional_block_ids = torch.zeros((8,), dtype=torch.int32)
        backend.bidirectional_sliding_layers_only = True

        forward_batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([16, 0], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([16, 0], dtype=torch.int64),
            extend_seq_lens=torch.tensor([16, 0], dtype=torch.int64),
            req_pool_indices=torch.tensor([1, 0], dtype=torch.int64),
            out_cache_loc=torch.zeros((32,), dtype=torch.int64),
            positions=torch.zeros((32,), dtype=torch.int64),
        )
        backend._init_full_cg_prefill_metadata(forward_batch, in_capture=True)
        self.assertIsNone(backend.bidirectional_block_ids)
        self.assertFalse(backend.bidirectional_sliding_layers_only)

    def test_full_prefill_bidirectional_mm_routes_to_eager(self):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        fake_model = SimpleNamespace(prepare_attn_masks=lambda *args, **kwargs: None)
        backend.model_runner = SimpleNamespace(model=fake_model)

        with patch.object(backend, "_is_full_prefill_graph", return_value=True):
            # 1. Multimodal forward batch should be rejected under full prefill graph
            mm_batch = SimpleNamespace(
                contains_mm_inputs=lambda: True,
            )
            self.assertFalse(backend.can_run_prefill_cuda_graph(mm_batch))

            # 2. Text-only forward batch is accepted
            text_batch = SimpleNamespace(
                contains_mm_inputs=lambda: False,
            )
            self.assertTrue(backend.can_run_prefill_cuda_graph(text_batch))

            # 3. Schedule batch with multimodal input votes false
            mm_item = SimpleNamespace(contains_mm_input=lambda: True)
            sched_batch_mm = SimpleNamespace(multimodal_inputs=[mm_item])
            self.assertFalse(backend.vote_prefill_cuda_graph(sched_batch_mm))

            # 4. Schedule batch without multimodal input votes true
            sched_batch_text = SimpleNamespace(multimodal_inputs=[])
            self.assertTrue(backend.vote_prefill_cuda_graph(sched_batch_text))

        with patch.object(backend, "_is_full_prefill_graph", return_value=False):
            # Under breakable prefill graph (BCG), multimodal is allowed
            self.assertTrue(backend.can_run_prefill_cuda_graph(mm_batch))
            self.assertTrue(backend.vote_prefill_cuda_graph(sched_batch_mm))

    def test_forward_decode_rejects_missing_local_attn_metadata_with_irope(self):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = 1024
        backend.dcp_size = 1
        backend.topk = 1
        backend.forward_metadata = SimpleNamespace(local_attn_metadata=None)

        layer_irope = SimpleNamespace(
            use_irope=True,
            is_cross_attention=False,
            attn_type=None,
            sliding_window_size=-1,
        )
        forward_batch = SimpleNamespace(
            batch_size=1,
            spec_info=None,
            out_cache_loc=None,
            encoder_out_cache_loc=None,
        )

        with self.assertRaisesRegex(
            ValueError,
            "XPU decode graph does not support models with attention_chunk_size and use_irope",
        ):
            backend.forward_decode(
                q=torch.zeros((1, 1, 16)),
                k=None,
                v=None,
                layer=layer_irope,
                forward_batch=forward_batch,
                save_kv_cache=False,
            )

    def test_decode_metadata_rejects_topk_gt_1_and_handles_variable_draft_extend(self):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.device = "cpu"
        backend.page_size = 64
        backend.max_kv_len = 256
        backend.max_num_pages = 4
        backend.use_mla = False
        backend.use_sliding_window_kv_pool = False
        backend.is_encoder_decoder = False
        backend.req_to_token = torch.zeros((4, 256), dtype=torch.int32)
        backend._set_decode_page_metadata = lambda **kwargs: None
        backend._get_decode_tier_limits = lambda: ()
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)

        # 1. topk > 1 must fail fast with NotImplementedError in graph mode
        backend.topk = 2
        spec_verify_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
            seq_lens=torch.tensor([32, 48], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([32, 48], dtype=torch.int64),
            spec_info=SimpleNamespace(num_tokens_per_req=4),
        )
        with self.assertRaisesRegex(
            NotImplementedError,
            "does not yet support tree speculative decoding with topk > 1",
        ):
            backend._init_full_cg_decode_metadata(spec_verify_batch, in_capture=True)

        # 2. DRAFT_EXTEND_V2 variable extend_seq_lens_tensor updates cu_seqlens_q
        backend.topk = 1
        plain_decode_capture_bs1 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([1], dtype=torch.int64),
            seq_lens=torch.tensor([23], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([23], dtype=torch.int64),
            spec_info=None,
        )
        backend._init_full_cg_decode_metadata(plain_decode_capture_bs1, in_capture=True)
        m1 = backend.decode_cuda_graph_metadata[1]

        draft_extend_capture = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int64),
            seq_lens=torch.tensor([20, 30, 1], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([20, 30, 1], dtype=torch.int64),
            spec_info=SimpleNamespace(
                num_tokens_per_req=4,
                extend_seq_lens_tensor=torch.tensor([4, 4, 4], dtype=torch.int32),
                extend_seq_lens_cpu=[4, 4, 4],
            ),
        )
        backend._init_full_cg_decode_metadata(draft_extend_capture, in_capture=True)
        m = backend.decode_cuda_graph_metadata[3]
        self.assertEqual(m.max_seq_len_q, 4)
        self.assertTrue(
            torch.equal(m.cu_seqlens_q, torch.tensor([0, 4, 8, 12], dtype=torch.int32))
        )

        # Replay with variable accepted lengths [2, 3, 4] (req0 accepted 2, req1 accepted 3, req2 padded 4)
        draft_extend_replay = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int64),
            seq_lens=torch.tensor([22, 33, 1], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([22, 33, 1], dtype=torch.int64),
            spec_info=SimpleNamespace(
                num_tokens_per_req=4,
                extend_seq_lens_tensor=torch.tensor([2, 3, 4], dtype=torch.int32),
                extend_seq_lens_cpu=[2, 3, 4],
            ),
        )
        backend._init_full_cg_decode_metadata(draft_extend_replay, in_capture=False)
        self.assertEqual(m.max_seq_len_q, 4)
        self.assertTrue(
            torch.equal(m.cu_seqlens_q, torch.tensor([0, 2, 5, 9], dtype=torch.int32))
        )

        # Replay with unpadded extend_seq_lens_tensor (length 2 < bs 3)
        draft_extend_unpadded = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int64),
            seq_lens=torch.tensor([22, 33, 1], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([22, 33, 1], dtype=torch.int64),
            spec_info=SimpleNamespace(
                num_tokens_per_req=4,
                extend_seq_lens_tensor=torch.tensor([2, 3], dtype=torch.int32),
                extend_seq_lens_cpu=[2, 3],
            ),
        )
        backend._init_full_cg_decode_metadata(draft_extend_unpadded, in_capture=False)
        self.assertEqual(m.max_seq_len_q, 3)
        self.assertTrue(
            torch.equal(m.cu_seqlens_q, torch.tensor([0, 2, 5, 5], dtype=torch.int32))
        )

        # Replay with extend_seq_lens_cpu=None (falls back to q_len_per_req without D2H sync)
        draft_extend_no_cpu = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int64),
            seq_lens=torch.tensor([22, 33, 1], dtype=torch.int64),
            seq_lens_cpu=None,
            spec_info=SimpleNamespace(
                num_tokens_per_req=4,
                extend_seq_lens_tensor=torch.tensor([2, 3, 4], dtype=torch.int32),
                extend_seq_lens_cpu=None,
            ),
        )
        backend._init_full_cg_decode_metadata(draft_extend_no_cpu, in_capture=False)
        self.assertEqual(m.max_seq_len_q, 4)

        # 3. Switching back to plain DECODE:
        # First replay bs=1, which must fully restore the underlying identity ramp.
        plain_decode_bs1 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([1], dtype=torch.int64),
            seq_lens=torch.tensor([23], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([23], dtype=torch.int64),
            spec_info=None,
        )
        backend._init_full_cg_decode_metadata(plain_decode_bs1, in_capture=False)
        self.assertEqual(m1.max_seq_len_q, 1)
        self.assertTrue(
            torch.equal(m1.cu_seqlens_q, torch.tensor([0, 1], dtype=torch.int32))
        )

        # Next replay bs=3: slots [2..3] must not contain stale values [5, 9] from DRAFT_EXTEND!
        plain_decode = SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int64),
            seq_lens=torch.tensor([23, 34, 15], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([23, 34, 15], dtype=torch.int64),
            spec_info=None,
        )
        backend._init_full_cg_decode_metadata(plain_decode, in_capture=False)
        self.assertEqual(m.max_seq_len_q, 1)
        self.assertTrue(
            torch.equal(m.cu_seqlens_q, torch.tensor([0, 1, 2, 3], dtype=torch.int32))
        )

    def test_breakable_backend_registers_xpu_scratchpad_owner(self):
        import sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner as xpu_gr
        from sglang.srt.hardware_backend.xpu.graph_runner.breakable_xpu_graph_backend import (
            BreakableXPUGraphBackend,
        )
        from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
            BreakableCudaGraphBackend,
        )
        from sglang.srt.model_executor.runner_utils.pool import (
            get_global_graph_memory_pool,
            set_global_graph_memory_pool,
        )

        reset_sgl_kernel_graph_scratchpads()
        saved_pool = get_global_graph_memory_pool()
        set_global_graph_memory_pool(None)
        self.addCleanup(lambda: set_global_graph_memory_pool(saved_pool))
        shared_logits_buf = torch.zeros((16, 16), dtype=torch.float32)
        sync_called = []
        dm = SimpleNamespace(
            graph_pool_handle=lambda: (0, 1),
            synchronize=lambda: sync_called.append(True),
        )
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(device="xpu", token_to_kv_pool=None),
            device_module=dm,
            buffers=SimpleNamespace(next_token_logits_buffer=shared_logits_buf),
            cuda_graph_output_rows=lambda out: None,
            cuda_graph_output_capacity_rows=lambda out: None,
        )
        tp_patch = SimpleNamespace(tp_group=SimpleNamespace(barrier=lambda: None))
        with (
            patch(
                "sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend.get_parallel",
                return_value=tp_patch,
            ),
            patch(
                "sglang.srt.hardware_backend.xpu.graph_runner.xpu_full_graph_backend.get_parallel",
                return_value=tp_patch,
            ),
        ):
            # 1. Generic BreakableCudaGraphBackend stays device-neutral (never touches XPU state)
            cuda_bcg = BreakableCudaGraphBackend(runner, enable_memory_saver=False)
            self.assertNotIn(id(cuda_bcg), _ACTIVE_GRAPH_FINALIZERS)
            cuda_bcg.cleanup()

            # 1b. XPUGraphRunner initializes runtime without registering itself as scratchpad owner
            from sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner import (
                XPUGraphRunner,
            )
            from sglang.srt.model_executor.runner import DecodeCudaGraphRunner

            def _fake_decode_runner_init(self, mr):
                self.enable_two_batch_overlap = False
                self.require_mlp_tp_gather = False
                self.require_mlp_sync = False
                self.require_gathered_buffer = False

            with (
                patch(
                    "sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner.get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_memory_saver=False)
                    ),
                ),
                patch.object(
                    DecodeCudaGraphRunner, "__init__", _fake_decode_runner_init
                ),
            ):
                xpu_runner = XPUGraphRunner(SimpleNamespace())
                self.assertNotIn(id(xpu_runner), _ACTIVE_GRAPH_FINALIZERS)

            # 2. BreakableXPUGraphBackend + FullXPUGraphBackend co-own scratchpads cleanly
            bcg_backend = BreakableXPUGraphBackend(runner, enable_memory_saver=False)
            full_backend = FullXPUGraphBackend(runner, enable_memory_saver=False)
            self.assertIsNone(bcg_backend.build_deduped_cuda_graph())
            self.assertIn(id(bcg_backend), _ACTIVE_GRAPH_FINALIZERS)
            # FullXPUGraphBackend registers immediately on instantiation (before capture_session)
            self.assertIn(id(full_backend), _ACTIVE_GRAPH_FINALIZERS)
            with full_backend.capture_session(stream=None):
                self.assertIn(id(full_backend), _ACTIVE_GRAPH_FINALIZERS)
            if torch.xpu.is_available():
                self.assertTrue(xpu_gr._fake_ops_registered)

            # 2b. _precarve isolation in BreakableXPUGraphBackend under SGLANG_ENABLE_GRAPH_POOL_PRECARVE=1
            with patch.dict(os.environ, {"SGLANG_ENABLE_GRAPH_POOL_PRECARVE": "1"}):
                for _ in range(2):
                    with bcg_backend._precarve.measure():
                        pass
                bcg_backend._precarve.mint()
                self.assertTrue(bcg_backend._precarve.minted)

            # 3a. Prefill BCG tensor buffer allocation, copy, and slicing
            out_tokens = torch.ones((16, 8), dtype=torch.float32)
            self.assertEqual(bcg_backend._output_rows(out_tokens, 16), 16)
            buf = bcg_backend._alloc_full_buffer(out_tokens, 16)
            self.assertEqual(buf.shape, (16, 8))
            live_out = torch.full((10, 8), 3.0, dtype=torch.float32)
            bcg_backend._copy_output_to_buffer(live_out, buf, 10)
            sliced = bcg_backend._slice_output(buf, 10)
            self.assertEqual(sliced.shape, (10, 8))
            self.assertTrue(torch.all(sliced == 3.0).item())

            # 3b. Decode BCG LogitsProcessorOutput buffer allocation, copy, and slicing
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput

            out_logits = LogitsProcessorOutput(
                next_token_logits=shared_logits_buf[:4],
                hidden_states=torch.ones((12, 8), dtype=torch.float32),
            )
            self.assertEqual(bcg_backend._output_rows(out_logits, 4), 4)
            buf_logits = bcg_backend._alloc_full_buffer(out_logits, 4)
            self.assertIsInstance(buf_logits, LogitsProcessorOutput)
            self.assertEqual(
                buf_logits.next_token_logits.data_ptr(), shared_logits_buf.data_ptr()
            )
            self.assertEqual(buf_logits.next_token_logits.shape, (4, 16))
            self.assertEqual(buf_logits.hidden_states.shape, (12, 8))
            live_logits = LogitsProcessorOutput(
                next_token_logits=shared_logits_buf[:2],
                hidden_states=torch.full((6, 8), 7.0, dtype=torch.float32),
            )
            bcg_backend._copy_output_to_buffer(live_logits, buf_logits, 2)
            sliced_logits = bcg_backend._slice_output(buf_logits, 2)
            self.assertEqual(sliced_logits.next_token_logits.shape, (2, 16))
            self.assertEqual(sliced_logits.hidden_states.shape, (6, 8))
            self.assertTrue(torch.all(sliced_logits.hidden_states == 7.0).item())

            # Fail-fast if tensor presence changes between capture sizes
            mismatched_logits = LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=torch.ones((6, 8), dtype=torch.float32),
            )
            with self.assertRaisesRegex(ValueError, "changed between capture sizes"):
                bcg_backend._copy_output_to_buffer(mismatched_logits, buf_logits, 2)

            # 4. Cleaning up FullXPUGraphBackend keeps scratchpads alive for BreakableXPUGraphBackend
            full_backend.cleanup()
            self.assertNotIn(id(full_backend), _ACTIVE_GRAPH_FINALIZERS)
            self.assertIn(id(bcg_backend), _ACTIVE_GRAPH_FINALIZERS)
            self.assertEqual(sync_called, [])

            seg_reset_called = []
            bcg_backend._graphs[64] = SimpleNamespace(
                _segments=[
                    SimpleNamespace(reset=lambda: seg_reset_called.append(True))
                ],
                _break_fns=[lambda: None],
            )
            bcg_backend.cleanup()
            self.assertEqual(seg_reset_called, [True])
            self.assertEqual(sync_called, [True])
            self.assertNotIn(id(bcg_backend), _ACTIVE_GRAPH_FINALIZERS)
            self.assertEqual(len(_ACTIVE_GRAPH_FINALIZERS), 0)

        # 5. On non-XPU hosts (is_xpu() == False), init_xpu_graph_runtime never mutates dynamo.config
        import torch._dynamo.config as dynamo_cfg

        saved_suppress = dynamo_cfg.suppress_errors
        dynamo_cfg.suppress_errors = False
        try:
            with patch.object(xpu_gr, "is_xpu", return_value=False):
                xpu_gr.init_xpu_graph_runtime()
                self.assertFalse(dynamo_cfg.suppress_errors)
        finally:
            dynamo_cfg.suppress_errors = saved_suppress

        # 6. Breakable decode routes to BreakableXPUGraphBackend
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang.srt.model_executor.runner_backend import utils as backend_utils
        from sglang.srt.runtime_context import get_parallel

        with (
            get_parallel().override(tp_group=SimpleNamespace(barrier=lambda: None)),
            patch.object(
                backend_utils,
                "get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(
                        cuda_graph_config=SimpleNamespace(
                            decode=SimpleNamespace(backend=Backend.BREAKABLE),
                            prefill=SimpleNamespace(backend=Backend.BREAKABLE),
                        ),
                        debug_cuda_graph=False,
                    ),
                    features=SimpleNamespace(enable_memory_saver=False),
                ),
            ),
        ):
            decode_bcg = backend_utils.resolve_decode_backend(runner)
            self.assertIsInstance(decode_bcg, BreakableXPUGraphBackend)
            decode_bcg.cleanup()

    def test_breakable_capture_exception_safety(self):
        from unittest.mock import Mock

        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            BreakableCUDAGraph,
            BreakableCUDAGraphCapture,
        )

        mock_graph = SimpleNamespace(
            capture_begin=lambda pool: None,
            capture_end=Mock(),
        )
        bcg = BreakableCUDAGraph()
        arc_ctx = SimpleNamespace(
            __enter__=Mock(),
            __exit__=Mock(return_value=False),
        )

        with (
            patch(
                "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph._device_graph_cls",
                return_value=lambda: mock_graph,
            ),
            patch(
                "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph.get_device_module",
                return_value=SimpleNamespace(
                    current_stream=lambda *args, **kwargs: None,
                    is_current_stream_capturing=lambda: False,
                    Stream=SimpleNamespace(wait_stream=lambda s1, s2: None),
                ),
            ),
            patch(
                "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph._is_xpu",
                True,
            ),
            patch(
                "sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard.arc_allreduce_graph_capture",
                return_value=arc_ctx,
            ),
        ):
            capture = BreakableCUDAGraphCapture(cuda_graph=bcg)

            # Case 1: Exception during capture body
            with self.assertRaises(ValueError):
                with capture:
                    raise ValueError("simulated capture error")

            # Incomplete segment must not be appended
            self.assertEqual(len(bcg._segments), 0)
            # Current graph must be reset
            self.assertIsNone(capture._current_graph)
            # Capture must be safely ended on the stream
            mock_graph.capture_end.assert_called_once()
            # exc_info must be forwarded to arc_capture_ctx
            self.assertEqual(arc_ctx.__exit__.call_args[0][0], ValueError)

            # Case 2: Even if arc_capture_ctx.__exit__ itself raises, capture_end still runs
            mock_graph.capture_end.reset_mock()
            failing_arc_ctx = SimpleNamespace(
                __enter__=Mock(),
                __exit__=Mock(side_effect=RuntimeError("arc exit failure")),
            )
            with patch(
                "sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard.arc_allreduce_graph_capture",
                return_value=failing_arc_ctx,
            ):
                with self.assertRaises(RuntimeError):
                    with capture:
                        raise ValueError("inner error")

                self.assertEqual(len(bcg._segments), 0)
                self.assertIsNone(capture._current_graph)
                mock_graph.capture_end.assert_called_once()

    def test_decode_context_tier_limits_kernel_delegation_and_fallback(self):
        import sglang.srt.layers.attention.xpu_backend as xpu_backend_mod
        from sglang.srt.layers.attention.xpu_backend import (
            _decode_context_tier_limits,
            _decode_layer_shapes,
        )

        # 1. _decode_layer_shapes detects attention sink modules as 3-tuples
        class SinkAttentionBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sinks = torch.nn.Parameter(torch.zeros(8))
                self.attn = RadixAttention(
                    num_heads=8,
                    head_dim=64,
                    scaling=1.0,
                    num_kv_heads=2,
                    layer_id=0,
                )

        sink_shapes = _decode_layer_shapes(SimpleNamespace(model=SinkAttentionBlock()))
        self.assertEqual(sink_shapes, ((64, -1, True),))

        # Direct attribute or nested wrapper around RadixAttention is also detected
        nested_attn = RadixAttention(
            num_heads=8, head_dim=64, scaling=1.0, num_kv_heads=2, layer_id=0
        )
        nested_attn.sinks = torch.nn.Parameter(torch.zeros(8))
        self.assertEqual(
            _decode_layer_shapes(
                SimpleNamespace(model=torch.nn.Sequential(nested_attn))
            ),
            ((64, -1, True),),
        )

        # 2. Live sgl_kernel query path (architecture-agnostic: matches Xe20 & Xe35)
        kernel_fn = xpu_backend_mod._kernel_get_decode_context_tier_limits
        if kernel_fn is not None:
            for shapes in (((128, -1),), sink_shapes):
                self.assertEqual(
                    _decode_context_tier_limits(32768, 64, shapes),
                    kernel_fn(32768, 64, shapes),
                )

        with patch.object(
            xpu_backend_mod, "_kernel_get_decode_context_tier_limits", None
        ):
            self.assertEqual(
                _decode_context_tier_limits(32768, 128, ((128, -1),)),
                (("short", 4096),),
            )
            self.assertEqual(
                _decode_context_tier_limits(32768, 128, ((512, -1),)),
                (),
            )
            self.assertEqual(
                _decode_context_tier_limits(32768, 64, sink_shapes),
                (("short", 2048),),
            )

        # 3. Simulated Xe35 kernel response (1023 for non-sink, () for sink)
        def fake_xe35_tier_limits(max_ctx, page_size, layer_shapes):
            has_splittable = any(
                not (len(s) > 2 and s[2])
                and (min(max_ctx, s[1] + 1) if s[1] >= 0 else max_ctx) > 1023
                for s in layer_shapes
            )
            return (("short", 1023),) if has_splittable else ()

        with patch.object(
            xpu_backend_mod,
            "_kernel_get_decode_context_tier_limits",
            side_effect=fake_xe35_tier_limits,
        ):
            self.assertEqual(
                _decode_context_tier_limits(32768, 128, ((128, -1),)),
                (("short", 1023),),
            )
            self.assertEqual(
                _decode_context_tier_limits(32768, 64, sink_shapes),
                (),
            )

    def test_register_fake_ops_traces_fwd_and_mla_decode(self):
        if not torch.xpu.is_available():
            self.skipTest("torch.xpu not available")

        from torch._subclasses.fake_tensor import FakeTensorMode

        from sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner import (
            register_fake_ops,
        )

        register_fake_ops()
        device = torch.device("xpu:0")

        with FakeTensorMode():
            q = torch.empty((2, 8, 128), dtype=torch.bfloat16, device=device)
            k_cache = torch.empty((4, 64, 2, 128), dtype=torch.bfloat16, device=device)
            v_cache = torch.empty_like(k_cache)
            cu_q = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
            sk = torch.tensor([32, 48], dtype=torch.int32, device=device)
            pt = torch.zeros((2, 1), dtype=torch.int32, device=device)
            out, lse = torch.ops.sgl_kernel.fwd.default(
                q,
                k_cache,
                v_cache,
                None,
                cu_q,
                sk,
                1,
                64,
                pt,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0.1,
                None,
                True,
                -1,
                -1,
                0.0,
                False,
                None,
                0,
                None,
                0,
                None,
                True,
            )
            self.assertEqual(out.shape, (2, 8, 128))
            self.assertEqual(lse.shape, (8, 2))

            # 4D non-varlen Q: LSE shape should be (batch, num_heads, seqlen_q)
            q_4d = torch.empty((2, 5, 8, 128), dtype=torch.bfloat16, device=device)
            out_4d, lse_4d = torch.ops.sgl_kernel.fwd.default(
                q_4d,
                k_cache,
                v_cache,
                None,
                cu_q,
                sk,
                5,
                64,
                pt,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0.1,
                None,
                True,
                -1,
                -1,
                0.0,
                False,
                None,
                0,
                None,
                0,
                None,
                True,
            )
            self.assertEqual(out_4d.shape, (2, 5, 8, 128))
            self.assertEqual(lse_4d.shape, (2, 8, 5))

            if hasattr(torch.ops.sgl_kernel, "weak_ref_tensor"):
                wr_in = torch.empty((3, 4), dtype=torch.bfloat16, device=device)
                wr_out = torch.ops.sgl_kernel.weak_ref_tensor.default(wr_in)
                self.assertEqual(wr_out.shape, wr_in.shape)
                self.assertEqual(wr_out.stride(), wr_in.stride())
                self.assertEqual(wr_out.dtype, wr_in.dtype)

            if hasattr(torch.ops.sgl_kernel, "flash_mla_decode"):
                mla_out = torch.empty((2, 16, 512), dtype=torch.bfloat16, device=device)
                q_nope = torch.empty((2, 16, 512), dtype=torch.bfloat16, device=device)
                q_pe = torch.empty((2, 16, 64), dtype=torch.bfloat16, device=device)
                kv = torch.empty((4, 64, 576), dtype=torch.bfloat16, device=device)
                ws = torch.empty((1024,), dtype=torch.uint8, device=device)
                torch.ops.sgl_kernel.flash_mla_decode.default(
                    mla_out, None, q_nope, q_pe, kv, sk, pt, ws, 0.1, 1
                )


if __name__ == "__main__":
    unittest.main()
