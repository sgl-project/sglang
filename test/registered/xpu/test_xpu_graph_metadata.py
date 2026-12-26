import gc
import inspect
import os
import sys
import unittest
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sgl_kernel import merge_state_v2

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.configs.model_config import AttentionArch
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
    _check_tree_spec_compat,
    _decode_layer_shapes,
    _needs_host_seq_lens,
    _tree_expand_entry_shapes,
    _tree_expand_scratch_layout,
)
from sglang.srt.layers.attention.xpu_tree_verify import (
    TREE_MLA_SCRATCH_PAGE,
    TreeCascade,
    apply_attention_sinks,
    tree_chunked_local_cascade,
    tree_expand_attention,
    tree_expand_mla_attention,
    tree_expand_scratch_buffers,
    tree_expand_scratch_page,
    tree_mla_prefix_attention,
    tree_mla_workspace,
    tree_prefix_attention,
    tree_sliding_window_cascade,
    tree_verify_expand_metadata,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.cuda_graph_config import (
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")


def _make_xpu_attention_backend(
    *,
    model=None,
    **backend_kwargs,
):
    req_to_token = torch.zeros((4, 256), dtype=torch.int32)
    model_runner = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_attention_heads=8),
            is_encoder_decoder=False,
            attention_arch=None,
            has_attention_sinks=False,
            v_head_dim=128,
            head_dim=128,
        ),
        req_to_token_pool=SimpleNamespace(row_width=256, req_to_token=req_to_token),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(routes_to=lambda _kind: False)
        ),
        runner_ids=(),
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        page_size=64,
        device=torch.device("cpu"),
        sliding_window_size=None,
        is_hybrid_swa=False,
        attention_chunk_size=None,
        is_draft_worker=False,
    )
    parallel = SimpleNamespace(
        tp_size=1,
        attn_dcp_size=1,
        attn_dcp_rank=0,
        dcp_group=None,
        dcp_comm_backend=None,
    )
    exec_state = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False),
        kernel=SimpleNamespace(enable_xpu_monokernel=False),
    )
    spec_state = SimpleNamespace(
        speculative_algorithm=None,
        speculative_eagle_topk=0,
        speculative_num_draft_tokens=0,
    )
    with (
        patch(
            "sglang.srt.layers.attention.xpu_backend.get_parallel",
            return_value=parallel,
        ),
        patch(
            "sglang.srt.layers.attention.xpu_backend.get_exec",
            return_value=exec_state,
        ),
        patch(
            "sglang.srt.layers.attention.xpu_backend.get_spec",
            return_value=spec_state,
        ),
    ):
        return XPUAttentionBackend(model_runner, **backend_kwargs)


def _constructed_backend(
    test,
    *,
    device,
    page_size=1,
    speculative_algorithm=None,
    speculative_eagle_topk=None,
    speculative_num_draft_tokens=None,
):
    """XPUAttentionBackend built through its constructor from a minimal runner:
    two request slots of 64 tokens, MHA, no SWA, graphs disabled."""
    override = get_context().override_server_args(
        speculative_algorithm=speculative_algorithm,
        speculative_eagle_topk=speculative_eagle_topk,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(), prefill=PhaseConfig()),
    )
    override.install()
    test.addCleanup(override.restore)
    test.enterContext(
        get_parallel().override(tp_size=1, attn_dcp_size=1, attn_dcp_rank=0)
    )
    req_to_token = torch.arange(2 * 64, dtype=torch.int32, device=device).view(2, 64)
    model_runner = SimpleNamespace(
        sliding_window_size=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            attention_arch=AttentionArch.MHA,
            hf_text_config=SimpleNamespace(num_attention_heads=4),
            head_dim=64,
            has_attention_sinks=False,
        ),
        model=None,
        device=device,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token, row_width=64),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(routes_to=lambda kind: False)
        ),
        runner_ids=None,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        page_size=page_size,
        is_hybrid_swa=False,
        attention_chunk_size=None,
        is_draft_worker=False,
    )
    return XPUAttentionBackend(model_runner)


class TestXPUGraphMetadata(CustomTestCase):
    def test_attention_sinks_layer_shape_initializes_backend(self):
        attn = RadixAttention(
            num_heads=8,
            head_dim=128,
            scaling=1.0,
            num_kv_heads=8,
            layer_id=0,
            sliding_window_size=127,
        )
        attn.sinks = torch.nn.Parameter(torch.zeros(8))
        backend = _make_xpu_attention_backend(model=torch.nn.ModuleList([attn]))

        self.assertEqual(backend._decode_layer_shapes, ((128, 127, True),))
        self.assertEqual(backend._tree_sliding_windows, (127,))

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
                        hf_config=SimpleNamespace(model_type=None, architectures=[]),
                    )
                    model = SimpleNamespace(quant_config=None)
                    lora_manager = None
                    is_generation = True
                    spec_algorithm = SimpleNamespace(
                        is_eagle=lambda: False,
                        is_dflash_family=lambda: False,
                        is_dfly=lambda: False,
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

    def _make_mla_backend(self, req_slots, num_heads=40, max_kv_len=32768):
        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.attention_chunk_size = None
        backend.use_sliding_window_kv_pool = False
        backend.use_mla = True
        backend.page_size = 128
        backend.max_kv_len = max_kv_len
        backend.max_num_pages = -(-max_kv_len // 128)
        backend.is_encoder_decoder = False
        backend.device = "cpu"
        backend.topk = 1
        backend.is_draft_runner = False
        backend.skip_prefill = False
        backend.speculative_num_draft_tokens = None
        backend.num_local_heads = num_heads
        backend.req_to_token = torch.zeros((req_slots, 8), dtype=torch.int32)
        backend.workspace_decode = torch.empty(0, dtype=torch.uint8)
        backend.workspace_prefill = torch.empty(0, dtype=torch.uint8)
        return backend

    def test_mla_workspace_size_overflow_fails_loudly(self):
        """A negative size from the kernel's int32 computation raises, not torch.empty."""
        backend = self._make_mla_backend(req_slots=16)
        for kind in ("decode", "prefill"):
            with self.subTest(kind=kind):
                with patch(
                    f"sglang.srt.layers.attention.xpu_backend.flash_mla_{kind}_get_workspace_size",
                    return_value=-2058313728,
                ):
                    with self.assertRaisesRegex(RuntimeError, "overflowed"):
                        getattr(backend, f"_ensure_mla_{kind}_workspace")(2049)

    def test_mla_workspaces_preallocated_once_and_never_rebound(self):
        """Large request pools (int32 overflow with num_kv_splits=-1) must not crash init,
        must create both workspaces, and no later call may rebind them (identity check)."""
        for req_slots in (16, 257, 2049, 4097):
            with self.subTest(req_slots=req_slots):
                backend = self._make_mla_backend(req_slots)
                backend.init_cuda_graph_state(max_bs=8, max_num_tokens=8)
                decode_ws = backend.workspace_decode
                prefill_ws = backend.workspace_prefill
                backend.init_prefill_cuda_graph_state(max_num_tokens=8, max_req_slots=8)
                # Eager / replay calls up to (and beyond) the request-pool size.
                for batch_size in (1, 4, 8, 64, req_slots):
                    backend._ensure_mla_decode_workspace(batch_size)
                    backend._ensure_mla_prefill_workspace(batch_size)
                self.assertIs(backend.workspace_decode, decode_ws)
                self.assertIs(backend.workspace_prefill, prefill_ws)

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
        backend.topk = 1
        # __init__ always sets use_mla; this fixture bypasses __init__.
        backend.use_mla = False
        backend.is_draft_runner = False
        backend.skip_prefill = False
        backend.speculative_num_draft_tokens = None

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

    def test_tree_expand_scratch_follows_layer_kv_shapes(self):
        """topk > 1 scratch is sized from the layers' KV entry shapes, never the
        pool's (hybrid linear-attention and routed pools have no v_head_dim):
        one entry per distinct shape, as sliding-window and full layers can
        differ, and each scratch page holds that shape's KV."""

        # (num_kv_heads, head_dim, v_head_dim, sliding_window_size) per layer.
        layer_shapes = ((2, 128, 96, 127), (1, 256, 256, -1), (2, 128, 96, 127))

        class DummySwaModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    RadixAttention(
                        num_heads=8,
                        head_dim=head_dim,
                        v_head_dim=v_head_dim,
                        scaling=1.0,
                        num_kv_heads=num_kv_heads,
                        layer_id=layer_id,
                        sliding_window_size=window,
                    )
                    for layer_id, (num_kv_heads, head_dim, v_head_dim, window) in (
                        enumerate(layer_shapes)
                    )
                )

        # A runner with only the model: the shapes must not come from a pool.
        model_runner = SimpleNamespace(model=DummySwaModel())
        shapes = (((2, 128), (2, 96)), ((1, 256), (1, 256)))
        self.assertEqual(_tree_expand_entry_shapes(model_runner, use_mla=False), shapes)
        self.assertEqual(
            _tree_expand_entry_shapes(model_runner, use_mla=True),
            (((128,), None), ((256,), None)),
        )

        page_size = 64
        for k_shape, v_shape in shapes:
            with self.subTest(k_shape=k_shape):
                scratch_k, scratch_v, page_table = tree_expand_scratch_buffers(
                    rows=12,
                    width=11,
                    k_shape=k_shape,
                    v_shape=v_shape,
                    dtype=torch.bfloat16,
                    device="cpu",
                    page=page_size,
                )
                self.assertEqual(tuple(scratch_k.shape), (12, page_size, *k_shape))
                self.assertEqual(tuple(scratch_v.shape), (12, page_size, *v_shape))
                self.assertEqual(tuple(page_table.shape), (12, 1))

    def test_tree_scratch_layout_without_a_tree(self):
        """A backend without a topk > 1 tree, whose width is None when
        speculative decoding is off, gets no expand-pass scratch."""
        for topk, width in ((0, None), (1, 4)):
            for use_mla in (False, True):
                with self.subTest(topk=topk, use_mla=use_mla):
                    self.assertEqual(
                        _tree_expand_scratch_layout(
                            topk=topk,
                            width=width,
                            use_mla=use_mla,
                            has_sliding_window=True,
                        ),
                        (0, 0),
                    )
        layout = dict(topk=2, use_mla=False, has_sliding_window=False)
        self.assertEqual(_tree_expand_scratch_layout(width=6, **layout), (6, 64))
        self.assertEqual(_tree_expand_scratch_layout(width=100, **layout), (100, 128))
        layout["has_sliding_window"] = True
        self.assertEqual(_tree_expand_scratch_layout(width=40, **layout), (79, 128))
        layout["use_mla"] = True
        self.assertEqual(
            _tree_expand_scratch_layout(width=6, **layout),
            (11, TREE_MLA_SCRATCH_PAGE),
        )

    def test_tree_spec_compat_rejects_unsupported_models(self):
        """topk > 1 refuses at startup what its cascade cannot serve, instead of
        failing at the first verify; each supported feature, and topk 1 with
        any of them, stays allowed."""
        supported = dict(
            topk=2,
            tree_width=6,
            use_mla=False,
            sliding_windows=(),
            has_attention_sinks=False,
            attention_chunk_size=None,
            page_size=64,
        )
        for override in (
            {"use_mla": True},
            {"has_attention_sinks": True, "sliding_windows": (127,)},
            {"attention_chunk_size": 8192},
            {"sliding_windows": (6,)},
            {"topk": 1, "use_mla": True, "sliding_windows": (3, 5)},
        ):
            with self.subTest(supported=override):
                _check_tree_spec_compat(**{**supported, **override})
        for override, name in (
            ({"use_mla": True, "has_attention_sinks": True}, "MLA with"),
            ({"use_mla": True, "sliding_windows": (127,)}, "MLA with"),
            ({"use_mla": True, "attention_chunk_size": 8192}, "MLA with"),
            ({"sliding_windows": (127, 511)}, "different sliding windows"),
            ({"sliding_windows": (5,)}, "no wider than the draft tree depth"),
            ({"attention_chunk_size": 100}, "not a multiple of the page size"),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    _check_tree_spec_compat(**{**supported, **override})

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

        # 5. MLA, encoder-decoder, and fixed num_splits (1 or >1) opt out of tiers.
        backend.use_mla = True
        backend.page_size = 128
        backend.max_kv_len = 32768
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        backend.use_mla = False
        backend.is_encoder_decoder = True
        self.assertIsNone(backend.get_decode_graph_variants(ForwardMode.DECODE, 1))

        backend.is_encoder_decoder = False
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

        runner = SimpleNamespace(
            enable_profile_cuda_graph=False,
            device_module=SimpleNamespace(
                synchronize=lambda: None,
                graph=lambda **kw: nullcontext(),
            ),
        )
        tp_group = SimpleNamespace(barrier=lambda: None)
        with patch(
            "sglang.srt.hardware_backend.xpu.graph_runner.xpu_full_graph_backend.get_parallel",
            return_value=SimpleNamespace(tp_group=tp_group),
        ):
            backend = FullXPUGraphBackend(runner)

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
        backend = _make_xpu_attention_backend()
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
        backend = _make_xpu_attention_backend()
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
        backend = _make_xpu_attention_backend()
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

    def test_mla_decode_workspace_is_not_reallocated_after_graph_capture(self):
        backend = _make_xpu_attention_backend()
        backend.device = torch.device("cpu")
        backend.page_size = 64
        backend.max_kv_len = 256
        backend.max_num_pages = 4
        backend.num_local_heads = 4
        backend.use_mla = True
        backend.use_sliding_window_kv_pool = False
        backend.is_encoder_decoder = False
        backend.dcp_size = 1
        backend.topk = 1
        backend.attention_chunk_size = None
        backend.workspace_decode = None
        backend.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros((4, 256), dtype=torch.int32)
        )

        decode_splits = []
        prefill_splits = []

        def decode_workspace_size(**kwargs):
            num_kv_splits = kwargs["num_kv_splits"]
            decode_splits.append(num_kv_splits)
            return 64 if num_kv_splits == 1 else 128

        def prefill_workspace_size(**kwargs):
            prefill_splits.append(kwargs["num_kv_splits"])
            return 32

        forward_batch = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([8], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
            req_pool_indices=torch.tensor([0], dtype=torch.int64),
            spec_info=None,
            encoder_lens=None,
            out_cache_loc=None,
        )

        with (
            patch(
                "sglang.srt.layers.attention.xpu_backend.flash_mla_decode_get_workspace_size",
                side_effect=decode_workspace_size,
            ),
            patch(
                "sglang.srt.layers.attention.xpu_backend.flash_mla_prefill_get_workspace_size",
                side_effect=prefill_workspace_size,
            ),
        ):
            backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)
            self.assertIsNotNone(backend.workspace_decode)
            captured_workspace_ptr = backend.workspace_decode.data_ptr()

            backend.init_forward_metadata(forward_batch)

        self.assertEqual(backend.workspace_decode.data_ptr(), captured_workspace_ptr)
        self.assertEqual(decode_splits, [1, 1, 1])
        self.assertEqual(prefill_splits, [1, 1])

    def test_decode_metadata_handles_variable_draft_extend_and_restores_identity_ramp(
        self,
    ):
        backend = _make_xpu_attention_backend()
        backend.device = "cpu"
        backend.page_size = 64
        backend.max_kv_len = 256
        backend.max_num_pages = 4
        backend.use_mla = False
        backend.use_sliding_window_kv_pool = False
        backend.is_encoder_decoder = False
        backend.topk = 1
        backend.req_to_token = torch.zeros((4, 256), dtype=torch.int32)
        backend._set_decode_page_metadata = lambda **kwargs: None
        backend._get_decode_tier_limits = lambda: ()
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)

        # DRAFT_EXTEND_V2 variable extend_seq_lens_tensor updates cu_seqlens_q.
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
        sync_called = []
        dm = SimpleNamespace(
            graph_pool_handle=lambda: (0, 1),
            synchronize=lambda: sync_called.append(True),
        )
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(device="xpu", token_to_kv_pool=None),
            device_module=dm,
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

            # 2b. XPU leaves pre-carving off by default and rejects it when enabled.
            with patch.dict(os.environ, {"SGLANG_ENABLE_GRAPH_POOL_PRECARVE": "0"}):
                for _ in range(2):
                    with bcg_backend._precarve.measure():
                        pass
                bcg_backend._precarve.mint()
                self.assertTrue(bcg_backend._precarve.minted)
            with patch.dict(os.environ, {"SGLANG_ENABLE_GRAPH_POOL_PRECARVE": "1"}):
                with self.assertRaisesRegex(
                    NotImplementedError, "only supported on CUDA devices"
                ):
                    with bcg_backend._precarve.measure():
                        pass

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

            # 4. Cleaning up FullXPUGraphBackend keeps scratchpads alive for BreakableXPUGraphBackend
            full_backend.cleanup()
            self.assertNotIn(id(full_backend), _ACTIVE_GRAPH_FINALIZERS)
            self.assertIn(id(bcg_backend), _ACTIVE_GRAPH_FINALIZERS)
            self.assertEqual(sync_called, [])

            seg_reset_called = []
            bcg_backend._graphs[64] = SimpleNamespace(
                reset=lambda: seg_reset_called.append(True)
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

        delegated_calls = []

        def fake_kernel_tier_limits(max_ctx, page_size, layer_shapes):
            delegated_calls.append((max_ctx, page_size, layer_shapes))
            return (("short", 2048),)

        with patch.object(
            xpu_backend_mod,
            "_kernel_get_decode_context_tier_limits",
            side_effect=fake_kernel_tier_limits,
        ):
            self.assertEqual(
                _decode_context_tier_limits(32768, 64),
                (("short", 2048),),
            )
        self.assertEqual(delegated_calls, [(32768, 64, ((128, -1),))])

        with patch.object(
            xpu_backend_mod,
            "_kernel_get_decode_context_tier_limits",
            None,
        ):
            self.assertEqual(
                _decode_context_tier_limits(32768, 64),
                (("short", 2048),),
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
            xpu_backend_mod,
            "_kernel_get_decode_context_tier_limits",
            side_effect=AttributeError("legacy API"),
        ):
            self.assertEqual(
                _decode_context_tier_limits(32768, 64, ((128, -1),)),
                (("short", 2048),),
            )

        with patch.object(
            xpu_backend_mod,
            "_kernel_get_decode_context_tier_limits",
            side_effect=RuntimeError("kernel failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "kernel failure"):
                _decode_context_tier_limits(32768, 64, ((128, -1),))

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

        import sgl_kernel  # noqa: F401
        from torch._subclasses.fake_tensor import FakeTensorMode

        from sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner import (
            fake_fwd,
            register_fake_ops,
        )

        schema = torch.ops.sgl_kernel.fwd.default._schema
        drift_msg = (
            "sgl_kernel::fwd schema drifted; update fake_fwd in xpu_graph_runner.py"
        )
        core_params = [
            name
            for name, param in inspect.signature(fake_fwd).parameters.items()
            if param.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
        schema_args = [arg.name for arg in schema.arguments]
        self.assertGreaterEqual(len(schema_args), len(core_params), drift_msg)
        self.assertEqual(schema_args[: len(core_params)], core_params, drift_msg)
        self.assertEqual(
            [str(r.type) for r in schema.returns],
            ["Tensor", "Optional[Tensor]"],
            drift_msg,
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
            self.assertEqual(out.stride(), (1024, 128, 1))
            self.assertEqual(out.dtype, q.dtype)
            self.assertEqual(lse.shape, (8, 2))
            self.assertEqual(lse.stride(), (2, 1))
            self.assertEqual(lse.dtype, torch.float32)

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
            self.assertEqual(out_4d.stride(), (5120, 1024, 128, 1))
            self.assertEqual(out_4d.dtype, q_4d.dtype)
            self.assertEqual(lse_4d.shape, (2, 8, 5))
            self.assertEqual(lse_4d.stride(), (40, 5, 1))
            self.assertEqual(lse_4d.dtype, torch.float32)

            wr_in = torch.empty_strided(
                (3, 4), (7, 1), dtype=torch.bfloat16, device=device
            )
            wr_out = torch.ops.sgl_kernel.weak_ref_tensor.default(wr_in)
            self.assertEqual(wr_out.shape, wr_in.shape)
            self.assertEqual(wr_out.stride(), wr_in.stride())
            self.assertEqual(wr_out.dtype, wr_in.dtype)
            self.assertTrue(torch._C._is_alias_of(wr_out, wr_in))

            mla_out = torch.empty((2, 16, 512), dtype=torch.bfloat16, device=device)
            q_nope = torch.empty((2, 16, 512), dtype=torch.bfloat16, device=device)
            q_pe = torch.empty((2, 16, 64), dtype=torch.bfloat16, device=device)
            kv = torch.empty((4, 64, 576), dtype=torch.bfloat16, device=device)
            ws = torch.empty((1024,), dtype=torch.uint8, device=device)
            torch.ops.sgl_kernel.flash_mla_decode.default(
                mla_out, None, q_nope, q_pe, kv, sk, pt, ws, 0.1, 1
            )
            self.assertEqual(mla_out.shape, (2, 16, 512))
            self.assertEqual(mla_out.stride(), (8192, 512, 1))
            self.assertEqual(mla_out.dtype, torch.bfloat16)

    def _graph_verify_backend(self):
        backend = _constructed_backend(
            self,
            device="xpu",
            speculative_algorithm="DSPARK",
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=8,
        )
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=16)

        def run(seq_lens, *, in_capture, ragged_verify_layout=None):
            backend._init_full_cg_decode_metadata(
                SimpleNamespace(
                    batch_size=2,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=SimpleNamespace(num_tokens_per_req=8),
                    seq_lens=torch.tensor(seq_lens, dtype=torch.int64, device="xpu"),
                    seq_lens_cpu=None,
                    req_pool_indices=torch.tensor([0, 1], device="xpu"),
                    encoder_lens=None,
                    out_cache_loc=None,
                    ragged_verify_layout=ragged_verify_layout,
                ),
                in_capture=in_capture,
            )
            return backend.decode_cuda_graph_metadata[2]

        return run

    @unittest.skipUnless(torch.xpu.is_available(), "Intel XPU not available")
    def test_verify_mask_layout_follows_topk(self):
        """topk > 1 cascade verify extracts the tree mask in FULL_MASK layout, so only a
        chain (topk 1) may declare the compact unread mask."""
        for topk, expect_mask in ((1, True), (2, False)):
            with self.subTest(topk=topk):
                backend = _constructed_backend(
                    self,
                    device="xpu",
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=topk,
                    speculative_num_draft_tokens=4,
                )
                backend.init_cuda_graph_state(max_bs=2, max_num_tokens=8)
                mask = backend.verify_mask
                if expect_mask:
                    self.assertEqual(mask.mode, TreeMaskMode.QLEN_ONLY)
                    self.assertFalse(mask.is_read)
                else:
                    self.assertIsNone(mask)

    @unittest.skipUnless(torch.xpu.is_available(), "Intel XPU not available")
    def test_graph_replay_without_host_lens_bounds_the_key_span(self):
        """DSpark replays its graphs without a host copy of seq_lens; the page-table
        fill sized by the key bound runs at replay, so a capture-time bound left
        stale there hides most of the KV cache."""
        run = self._graph_verify_backend()
        run([1, 1], in_capture=True)
        metadata = run([40, 50], in_capture=False)
        self.assertGreaterEqual(metadata.max_seq_len_k, 50 + 8)
        self.assertTrue(
            torch.equal(
                metadata.cache_seqlens_int32.cpu(),
                torch.tensor([48, 58], dtype=torch.int32),
            )
        )

    @unittest.skipUnless(torch.xpu.is_available(), "Intel XPU not available")
    def test_graph_replay_follows_the_ragged_verify_layout(self):
        """A compact (ragged) verify graph packs only each request's verify_len
        queries; replaying the uniform ramp would misalign every request after the
        first and give each a full window of keys."""
        run = self._graph_verify_backend()
        capture = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=[8, 8], device=torch.device("xpu"), grid=[16]
        )
        run([1, 1], in_capture=True, ragged_verify_layout=capture)
        # A tier that fits exactly, so no padding tokens join the last row.
        live = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=[3, 7], device=torch.device("xpu"), grid=[10, 16]
        )
        metadata = run([40, 50], in_capture=False, ragged_verify_layout=live)
        self.assertEqual(metadata.max_seq_len_q, 8)
        self.assertTrue(
            torch.equal(
                metadata.cu_seqlens_q.cpu(), torch.tensor([0, 3, 10], dtype=torch.int32)
            )
        )
        self.assertTrue(
            torch.equal(
                metadata.cache_seqlens_int32.cpu(),
                torch.tensor([43, 57], dtype=torch.int32),
            )
        )

    def test_eager_target_verify_follows_ragged_layout(self):
        """A compact (ragged) DSpark verify packs only each request's verify_len
        queries; uniform-width metadata would misalign every request after the
        first and read past the packed query buffer. DSpark runs without a host
        copy of seq_lens, so the metadata must also build from device lens alone."""
        for host_lens in (True, False):
            with self.subTest(host_lens=host_lens):
                self._check_eager_ragged_target_verify(host_lens=host_lens)

    def _check_eager_ragged_target_verify(self, *, host_lens):
        backend = _constructed_backend(
            self,
            device="cpu",
            speculative_algorithm="DSPARK",
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=8,
        )
        verify_lens = [3, 7]
        seq_lens = torch.tensor([32, 33], dtype=torch.int64)
        layout = RaggedVerifyLayout(
            verify_lens=torch.tensor(verify_lens, dtype=torch.int32),
            graph_num_tokens=sum(verify_lens),
            extend_start_loc=torch.tensor([0, 3], dtype=torch.int32),
            qo_indptr_device=torch.tensor([0, 3, 10], dtype=torch.int32),
            verify_lens_cpu=verify_lens,
            total_verify_tokens=sum(verify_lens),
        )
        forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens if host_lens else None,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            spec_info=SimpleNamespace(num_tokens_per_req=8),
            ragged_verify_layout=layout,
            encoder_lens=None,
            out_cache_loc=None,
        )

        backend.init_forward_metadata(forward_batch)

        metadata = backend.forward_metadata
        self.assertTrue(
            torch.equal(
                metadata.cu_seqlens_q, torch.tensor([0, 3, 10], dtype=torch.int32)
            )
        )
        self.assertEqual(metadata.max_seq_len_q, 7)
        self.assertTrue(
            torch.equal(
                metadata.cache_seqlens_int32, torch.tensor([35, 40], dtype=torch.int32)
            )
        )
        self.assertTrue(
            torch.equal(
                metadata.cu_seqlens_k, torch.tensor([0, 35, 75], dtype=torch.int32)
            )
        )
        expected_max_k = (33 if host_lens else backend.max_kv_len) + 8
        self.assertEqual(metadata.max_seq_len_k, expected_max_k)

    def test_eager_draft_extend_builds_from_device_lens(self):
        """EAGLE and DFLASH overlapped draft extends arrive without host copies of
        seq_lens and extend_seq_lens; the metadata must still bound every row's
        queries and keys, or the extend reads a truncated window."""
        for host_lens in (True, False):
            with self.subTest(host_lens=host_lens):
                self._check_eager_draft_extend(host_lens=host_lens)

    def test_host_lens_dropped_only_on_paged_kv(self):
        """Page size 1 gathers keys per layer across the page-table width, which a
        device-only key bound widens to the whole KV table; DFLASH and EAGLE must
        keep the host lens there, and an unlisted algorithm keeps them everywhere."""
        algo = SpeculativeAlgorithm
        for spec_algorithm in (algo.DFLASH, algo.EAGLE, algo.EAGLE3):
            with self.subTest(spec_algorithm=spec_algorithm):
                self.assertTrue(
                    _needs_host_seq_lens(spec_algorithm=spec_algorithm, page_size=1)
                )
                self.assertFalse(
                    _needs_host_seq_lens(spec_algorithm=spec_algorithm, page_size=64)
                )
        self.assertFalse(_needs_host_seq_lens(spec_algorithm=algo.DSPARK, page_size=1))
        self.assertTrue(
            _needs_host_seq_lens(spec_algorithm=algo.STANDALONE, page_size=64)
        )

    def _check_eager_draft_extend(self, *, host_lens):
        backend = _constructed_backend(
            self,
            device="cpu",
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
        )
        extend_lens = [2, 4]
        seq_lens = torch.tensor([30, 41], dtype=torch.int64)
        forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens if host_lens else None,
            extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
            extend_seq_lens_cpu=extend_lens if host_lens else None,
            extend_prefix_lens_cpu=None,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            spec_info=None,
            encoder_lens=None,
            out_cache_loc=None,
        )

        backend.init_forward_metadata(forward_batch)

        metadata = backend.forward_metadata
        self.assertEqual(metadata.max_seq_len_q, 4)
        self.assertTrue(
            torch.equal(
                metadata.cu_seqlens_q, torch.tensor([0, 2, 6], dtype=torch.int32)
            )
        )
        # Page size 1 keeps the host lens, so a batch without them reads them back.
        self.assertEqual(metadata.max_seq_len_k, 41)
        for row, seq_len in enumerate(seq_lens.tolist()):
            self.assertTrue(
                torch.equal(
                    metadata.page_table[row, :seq_len],
                    backend.req_to_token_pool.req_to_token[row, :seq_len],
                )
            )


_TREE_HQ, _TREE_HK, _TREE_D = 32, 8, 128
_TREE_PAGE_SIZE = 64


def _tree_inputs(device, prefix_lens, branches):
    """Two requests sharing one tree shape; ``branches[i]`` lists the draft
    columns query row i attends. Slots are a fixed permutation so a wrong
    gather cannot accidentally read the right KV."""
    num_draft = len(branches)
    num_slots = 4 * _TREE_PAGE_SIZE
    perm = torch.randperm(num_slots, generator=torch.Generator().manual_seed(0))
    width = max(prefix_lens) + num_draft
    req_to_token = torch.stack(
        [perm[r * width : (r + 1) * width] for r in range(len(prefix_lens))]
    ).to(device=device, dtype=torch.int32)
    rows = []
    for prefix_len in prefix_lens:
        for branch in branches:
            row = [True] * prefix_len + [j in branch for j in range(num_draft)]
            rows.append(torch.tensor(row))
    custom_mask = torch.cat(rows).to(device)
    seq_lens = torch.tensor(prefix_lens, device=device, dtype=torch.int64)
    req_pool_indices = torch.arange(len(prefix_lens), device=device)
    return req_to_token, custom_mask, seq_lens, req_pool_indices


def _reference(q, k_flat, v_flat, page_table, cache_seqlens, scale):
    rows, width = page_table.shape
    keys = k_flat[page_table.long()].float()
    values = v_flat[page_table.long()].float()
    scores = torch.einsum(
        "rhgd,rkhd->rhgk",
        q.float().view(rows, _TREE_HK, _TREE_HQ // _TREE_HK, _TREE_D),
        keys,
    )
    scores = scores * scale
    valid = torch.arange(width, device=q.device) < cache_seqlens[:, None]
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    out = torch.einsum("rhgk,rkhd->rhgd", torch.softmax(scores, dim=-1), values)
    return out.reshape(rows, _TREE_HQ, _TREE_D), torch.logsumexp(scores, -1).reshape(
        rows, _TREE_HQ
    )


class TestXPUTreeVerifyExpand(CustomTestCase):
    """topk > 1 target-verify expand: each draft query row attends exactly
    its tree branch, and the scratch-page pass replays under XPU graphs."""

    def test_metadata_selects_each_rows_tree_branch(self):
        """Rows list exactly their branch slots first, also for the second
        request's offset mask rows and for a padded row past the real mask."""
        device = "xpu"
        branches = [[0], [0, 1], [0, 2], [0, 1, 3]]
        prefix_lens = [5, 9]
        req_to_token, custom_mask, seq_lens, req_pool_indices = _tree_inputs(
            device, prefix_lens, branches
        )
        page_table, cache_seqlens = tree_verify_expand_metadata(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            custom_mask=custom_mask,
            num_draft_tokens=len(branches),
        )
        for req, prefix_len in enumerate(prefix_lens):
            for i, branch in enumerate(branches):
                row = req * len(branches) + i
                want = [int(req_to_token[req, prefix_len + j]) for j in branch]
                self.assertEqual(int(cache_seqlens[row]), len(branch))
                self.assertEqual(page_table[row, : len(branch)].tolist(), want)

        # Graph replay pads the batch but keeps the real (smaller) custom_mask.
        padded_seq_lens = torch.cat([seq_lens, seq_lens.new_ones(1)])
        padded_indices = torch.cat([req_pool_indices, req_pool_indices.new_zeros(1)])
        page_table, cache_seqlens = tree_verify_expand_metadata(
            req_to_token=req_to_token,
            req_pool_indices=padded_indices,
            seq_lens=padded_seq_lens,
            custom_mask=custom_mask,
            num_draft_tokens=len(branches),
        )
        real_rows = len(prefix_lens) * len(branches)
        self.assertEqual(
            cache_seqlens[:real_rows].tolist(),
            [len(b) for b in branches] * len(prefix_lens),
        )
        self.assertTrue(bool((cache_seqlens[real_rows:] >= 1).all()))

    def test_expand_attention_matches_reference_in_graph(self):
        """Eager and XPU-graph replay both match an fp32 reference (output
        and natural-log LSE, which merge_state_v2 consumes)."""
        device = torch.device("xpu")
        gen = torch.Generator(device=device).manual_seed(0)
        num_draft = 8
        rows = 3 * num_draft
        num_pages = 32
        k_cache = torch.randn(
            num_pages,
            _TREE_PAGE_SIZE,
            _TREE_HK,
            _TREE_D,
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        v_cache = torch.randn_like(k_cache)
        k_flat = k_cache.view(-1, _TREE_HK, _TREE_D)
        v_flat = v_cache.view(-1, _TREE_HK, _TREE_D)

        def random_tree():
            slots = torch.stack(
                [
                    torch.randperm(
                        num_pages * _TREE_PAGE_SIZE, device=device, generator=gen
                    )[:num_draft]
                    for _ in range(rows)
                ]
            ).to(torch.int32)
            lens = torch.randint(
                1,
                num_draft + 1,
                (rows,),
                device=device,
                dtype=torch.int32,
                generator=gen,
            )
            return slots, lens

        q = torch.randn(
            rows, _TREE_HQ, _TREE_D, device=device, dtype=torch.bfloat16, generator=gen
        )
        page_table, cache_seqlens = random_tree()
        cu_seqlens_q = torch.arange(rows + 1, device=device, dtype=torch.int32)
        page = tree_expand_scratch_page(num_draft)
        scratch_k = torch.zeros(
            rows, page, _TREE_HK, _TREE_D, device=device, dtype=torch.bfloat16
        )
        scratch_v = torch.zeros_like(scratch_k)
        scratch_page_table = torch.arange(rows, device=device, dtype=torch.int32)[
            :, None
        ]
        scale = _TREE_D**-0.5

        def run():
            return tree_expand_attention(
                q=q,
                key_cache=k_cache,
                value_cache=v_cache,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                scratch_k=scratch_k,
                scratch_v=scratch_v,
                scratch_page_table=scratch_page_table,
                scale=scale,
                softcap=0.0,
            )

        def check(out, lse):
            ref_out, ref_lse = _reference(
                q, k_flat, v_flat, page_table, cache_seqlens, scale
            )
            torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(lse.T.float(), ref_lse, atol=1e-3, rtol=1e-3)

        out, lse, *_ = run()
        check(out, lse)

        stream = torch.xpu.Stream()
        with torch.xpu.stream(stream):
            run()
        torch.xpu.synchronize()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph, stream=stream):
            graph_out, graph_lse, *_ = run()

        new_page_table, new_cache_seqlens = random_tree()
        page_table.copy_(new_page_table)
        cache_seqlens.copy_(new_cache_seqlens)
        q.copy_(torch.randn(q.shape, device=device, dtype=q.dtype, generator=gen))
        graph.replay()
        torch.xpu.synchronize()
        check(graph_out, graph_lse)


# Draft columns of each query row's branch, root first; a parent precedes its
# children, as in an EAGLE or NGRAM tree.
_CASCADE_BRANCHES = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 1, 3, 4], [0, 2, 5]]
_CASCADE_PAGE = 64


def _paged_tree_batch(device, prefix_lens, gen):
    """Requests whose prefix and draft tokens sit on page-contiguous slots, as
    the paged allocator lays them out: page table, req_to_token, custom_mask
    and the full cascade over them."""
    num_draft = len(_CASCADE_BRANCHES)
    pages_per_req = max(-(-(n + num_draft) // _CASCADE_PAGE) for n in prefix_lens)
    num_pages = len(prefix_lens) * pages_per_req + 1
    page_ids = torch.randperm(num_pages - 1, generator=gen)[
        : len(prefix_lens) * pages_per_req
    ].view(len(prefix_lens), pages_per_req)
    width = pages_per_req * _CASCADE_PAGE
    offsets = torch.arange(width)
    req_to_token = (
        page_ids[:, offsets // _CASCADE_PAGE] * _CASCADE_PAGE + offsets % _CASCADE_PAGE
    ).to(device=device, dtype=torch.int32)
    rows = [
        torch.tensor([True] * n + [j in b for j in range(num_draft)])
        for n in prefix_lens
        for b in _CASCADE_BRANCHES
    ]
    seq_lens = torch.tensor(prefix_lens, device=device)
    req_pool_indices = torch.arange(len(prefix_lens), device=device)
    expand_page_table, expand_lens = tree_verify_expand_metadata(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        custom_mask=torch.cat(rows).to(device),
        num_draft_tokens=num_draft,
    )
    total_rows = len(prefix_lens) * num_draft
    full = TreeCascade(
        prefix_page_table=req_to_token[:, ::_CASCADE_PAGE] // _CASCADE_PAGE,
        prefix_cache_seqlens=seq_lens.to(torch.int32),
        prefix_cu_seqlens_q=torch.arange(
            0, total_rows + 1, num_draft, device=device, dtype=torch.int32
        ),
        prefix_max_seqlen_q=num_draft,
        prefix_max_seqlen_k=max(prefix_lens),
        expand_page_table=expand_page_table,
        expand_cache_seqlens=expand_lens,
        expand_cu_seqlens_q=torch.arange(
            total_rows + 1, device=device, dtype=torch.int32
        ),
    )
    return num_pages, req_to_token, req_pool_indices, full


def _cascade_reference_keys(req_to_token, prefix_lens, *, window=None, chunk=None):
    """Per query row, the KV slots it attends: prefix positions and its
    ancestors (draft depth i at position seq_len + i), cut to the window or
    to its own chunk."""
    keys = []
    for req, prefix_len in enumerate(prefix_lens):
        for branch in _CASCADE_BRANCHES:
            pos = prefix_len + len(branch) - 1
            lo = 0
            if window is not None:
                lo = max(lo, pos - window)
            if chunk is not None:
                lo = max(lo, pos // chunk * chunk)
            cols = [j for j in range(prefix_len) if j >= lo] + [
                prefix_len + c
                for depth, c in enumerate(branch)
                if prefix_len + depth >= lo
            ]
            keys.append(req_to_token[req, cols].long())
    return keys


def _attention_reference(q, k_flat, v_flat, keys, scale, sinks=None):
    """fp32 GQA attention of each row of ``q`` over its own key slots."""
    hq, hk = q.shape[1], k_flat.shape[1]
    outs = []
    for row, slots in enumerate(keys):
        k = k_flat[slots].float().repeat_interleave(hq // hk, dim=1)
        v = v_flat[slots].float().repeat_interleave(hq // hk, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), k) * scale
        if sinks is not None:
            scores = torch.cat([scores, sinks.float()[:, None]], dim=1)
            v = torch.cat([v, v.new_zeros(1, *v.shape[1:])])
        outs.append(torch.einsum("hk,khd->hd", torch.softmax(scores, -1), v))
    return torch.stack(outs)


class TestXPUTreeCascade(CustomTestCase):
    """topk > 1 cascade (prefix pass + expand pass + LSE merge) for each layer
    kind matches an fp32 reference built from token positions."""

    def _run_mha(self, *, prefix_lens, derive, window=None, chunk=None, sinks=None):
        device = torch.device("xpu")
        gen = torch.Generator().manual_seed(0)
        num_pages, req_to_token, req_pool_indices, full = _paged_tree_batch(
            device, prefix_lens, gen
        )
        cascade = derive(full, req_to_token, req_pool_indices)
        rows = cascade.expand_page_table.shape[0]
        hq, hk, d = 8, 2, 128

        def randn(*shape):
            return torch.randn(*shape, generator=gen).to(device, torch.bfloat16)

        k_cache = randn(num_pages, _CASCADE_PAGE, hk, d)
        v_cache = randn(num_pages, _CASCADE_PAGE, hk, d)
        q = randn(rows, hq, d)
        scale = d**-0.5
        out, lse = tree_prefix_attention(
            q=q,
            key_cache=k_cache,
            value_cache=v_cache,
            cascade=cascade,
            scale=scale,
            softcap=0.0,
            num_splits=0,
        )
        scratch_k, scratch_v, scratch_page_table = tree_expand_scratch_buffers(
            rows=rows,
            width=cascade.expand_page_table.shape[1],
            k_shape=(hk, d),
            v_shape=(hk, d),
            dtype=torch.bfloat16,
            device=device,
        )
        out_expand, lse_expand, *_ = tree_expand_attention(
            q=q,
            key_cache=k_cache,
            value_cache=v_cache,
            page_table=cascade.expand_page_table,
            cache_seqlens=cascade.expand_cache_seqlens,
            cu_seqlens_q=cascade.expand_cu_seqlens_q,
            scratch_k=scratch_k,
            scratch_v=scratch_v,
            scratch_page_table=scratch_page_table,
            scale=scale,
            softcap=0.0,
        )
        out, lse = merge_state_v2(out, lse, out_expand, lse_expand.T.contiguous())
        if sinks is not None:
            out = apply_attention_sinks(out=out, lse=lse, sinks=sinks)
        keys = _cascade_reference_keys(
            req_to_token.cpu(), prefix_lens, window=window, chunk=chunk
        )
        ref = _attention_reference(
            q.cpu(),
            k_cache.cpu().view(-1, hk, d),
            v_cache.cpu().view(-1, hk, d),
            keys,
            scale,
            None if sinks is None else sinks.cpu(),
        )
        torch.testing.assert_close(out.float().cpu(), ref, atol=2e-2, rtol=2e-2)

    def test_sliding_window_reads_each_rows_window(self):
        """Window starts differ by depth: the prefix pass keeps the window all
        rows share, and each row's remainder joins its expand pass. One request
        is shorter than the window, one cuts its prefix mid page."""
        window = 20

        def derive(full, req_to_token, req_pool_indices):
            return tree_sliding_window_cascade(
                full=full,
                prefix_page_table=full.prefix_page_table,
                req_to_token=req_to_token,
                req_pool_indices=req_pool_indices,
                window=window,
                max_depth=len(_CASCADE_BRANCHES) - 1,
                to_window_slots=None,
            )

        self._run_mha(prefix_lens=[7, 100, 150], derive=derive, window=window)

    def test_chunked_local_starts_each_row_at_its_chunk(self):
        """A branch crossing into the next chunk skips the prefix and its own
        tokens before that chunk; a prefix ending on the boundary is skipped by
        every row; a long prefix starts its pass at a later page."""
        chunk = 2 * _CASCADE_PAGE

        def derive(full, req_to_token, req_pool_indices):
            return tree_chunked_local_cascade(
                full=full,
                prefix_page_table=full.prefix_page_table,
                chunk_size=chunk,
                page_size=_CASCADE_PAGE,
                to_window_slots=None,
            )

        self._run_mha(prefix_lens=[126, 128, 200], derive=derive, chunk=chunk)

    def test_sinks_fold_into_the_merged_softmax(self):
        """The kernel returns no LSE with sinks, so both passes run without
        them and the merged output is rescaled by sigmoid(lse - sink)."""
        sinks = (torch.randn(8, generator=torch.Generator().manual_seed(1)) * 2).to(
            "xpu", torch.bfloat16
        )
        self._run_mha(
            prefix_lens=[3, 90],
            derive=lambda full, *_: full,
            sinks=sinks,
        )

    def test_mla_rows_fold_into_heads(self):
        """flash_mla_decode masks a request's query rows causally, so the MLA
        prefix pass carries them in the head dim, in several calls once they
        exceed 128 heads."""
        device = torch.device("xpu")
        gen = torch.Generator().manual_seed(0)
        prefix_lens = [5, 140]
        num_pages, req_to_token, _, full = _paged_tree_batch(device, prefix_lens, gen)
        rows = full.expand_page_table.shape[0]
        d_latent, d_rope, heads = 512, 64, 32
        kv_cache = (
            torch.randn(num_pages, _CASCADE_PAGE, d_latent + d_rope, generator=gen)
            * 0.3
        ).to(device, torch.bfloat16)
        q_nope = (torch.randn(rows, heads, d_latent, generator=gen) * 0.3).to(
            device, torch.bfloat16
        )
        q_rope = (torch.randn(rows, heads, d_rope, generator=gen) * 0.3).to(
            device, torch.bfloat16
        )
        scale = (d_latent + d_rope) ** -0.5
        workspace = tree_mla_workspace(
            max_seq_len=req_to_token.shape[1],
            max_rows=rows,
            page_size=_CASCADE_PAGE,
            device=device,
        )
        out, lse = tree_mla_prefix_attention(
            q_nope=q_nope,
            q_rope=q_rope,
            kv_cache=kv_cache,
            cascade=full,
            workspace=workspace,
            scale=scale,
        )
        scratch, _, scratch_page_table = tree_expand_scratch_buffers(
            rows=rows,
            width=full.expand_page_table.shape[1],
            k_shape=(d_latent + d_rope,),
            v_shape=None,
            dtype=torch.bfloat16,
            device=device,
            page=TREE_MLA_SCRATCH_PAGE,
        )
        out_expand, lse_expand = tree_expand_mla_attention(
            q_nope=q_nope,
            q_rope=q_rope,
            kv_cache=kv_cache,
            page_table=full.expand_page_table,
            cache_seqlens=full.expand_cache_seqlens,
            scratch=scratch,
            scratch_page_table=scratch_page_table,
            workspace=workspace,
            scale=scale,
        )
        out, _ = merge_state_v2(out, lse, out_expand, lse_expand)

        kv_flat = kv_cache.cpu().view(-1, 1, d_latent + d_rope)
        ref = _attention_reference(
            torch.cat([q_nope, q_rope], dim=-1).cpu(),
            kv_flat,
            kv_flat[..., :d_latent],
            _cascade_reference_keys(req_to_token.cpu(), prefix_lens),
            scale,
        )
        torch.testing.assert_close(out.float().cpu(), ref, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
