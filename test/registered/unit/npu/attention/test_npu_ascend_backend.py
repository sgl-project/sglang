"""
Unit tests for the Ascend attention backends.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()  # must precede any import that pulls in torch_npu

from sglang.srt import runtime_context as rc
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention import (
    ascend_backend,
    ascend_dsa_backend,
)
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    AscendAttnMaskBuilder,
    ForwardMetadata,
    _expand_dsa_sparse_indices,
    _reshape_kv_for_fia_nz,
)
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    NPUDecodeContextParallelMetadata,
)
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor import forward_context as fc
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

with (
    patch("sglang.srt.utils.is_npu", return_value=False),
    patch("sglang.srt.utils.device.is_npu", return_value=False),
):
    from sglang.srt.hardware_backend.npu.modules import (
        deepseek_v2_attention_mla_npu as mla_npu,
    )


def _make_flash_attn_backend(
    model=None, *, cp_size=1, page_size=128, quant=False, kernel_output=None
):
    flash_attn = MagicMock(side_effect=kernel_output)
    quant_flash_attn = MagicMock(side_effect=kernel_output)
    flash_metadata = MagicMock(return_value=torch.zeros(4, dtype=torch.int32))
    quant_metadata = MagicMock(return_value=torch.zeros(4, dtype=torch.int32))
    cache_layout = (
        SimpleNamespace(layout="gqa_mxfp8", local_kv_heads=2, key_head_dim=128)
        if quant
        else None
    )
    runner = SimpleNamespace(
        device="cpu",
        is_draft_worker=False,
        is_hybrid_swa=False,
        use_mla_backend=False,
        page_size=page_size,
        model=torch.nn.Module() if model is None else model,
        model_config=SimpleNamespace(
            attention_arch=ascend_backend.AttentionArch.MHA,
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            has_attention_sinks=False,
            get_num_attention_heads=lambda tp_size: 4,
            get_num_kv_heads=lambda tp_size: 2,
            head_dim=128,
        ),
        kv_cache_dtype=torch.bfloat16,
        modelslim_cache_layout=cache_layout,
        req_to_token_pool=SimpleNamespace(req_to_token=None, row_width=128),
        token_to_kv_pool=SimpleNamespace(_mxfp8_scales_initialized=True),
        server_args=None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    parallel = SimpleNamespace(
        attn_cp_size=cp_size, attn_tp_size=1, attn_dcp_size=1, attn_dcp_rank=0
    )
    offset = torch.tensor(1)
    with (
        envs.SGLANG_NPU_USE_CANN_FLASH_ATTN.override(True),
        patch.object(ascend_backend.torch, "tensor", return_value=offset),
        patch.object(ascend_backend, "AscendAttnMaskBuilder"),
        patch.object(ascend_backend, "get_parallel", return_value=parallel),
        patch.object(ascend_backend, "get_flags") as flags,
        patch.object(ascend_backend, "get_spec") as spec,
        patch.object(ascend_backend, "get_sparse_kv_offload_mode", return_value=None),
        patch.object(ascend_backend.DllmConfig, "from_server_args", return_value=None),
        patch.multiple(
            "sgl_kernel_npu.operators.attention",
            flash_attn=flash_attn,
            flash_attn_metadata=flash_metadata,
            quant_flash_attn=quant_flash_attn,
            quant_flash_attn_metadata=quant_metadata,
            create=True,
        ),
    ):
        flags.return_value.capture.enable_torch_compile = False
        spec.return_value.speculative_num_draft_tokens = None
        backend = AscendAttnBackend(runner)
    return backend, flash_attn, quant_flash_attn, flash_metadata, quant_metadata


class TestCannFlashAttnInitialization(CustomTestCase):
    def test_sliding_window_and_context_parallelism_keep_fia(self):
        full = RadixAttention(4, 128, 128**-0.5, 2, 0)
        sliding = RadixAttention(4, 128, 128**-0.5, 2, 1, sliding_window_size=127)
        wrapped = torch.nn.Module()
        wrapped.attention_instances = {1: sliding}

        for name, model, cp_size, expected in (
            ("full", torch.nn.ModuleList([full]), 1, True),
            ("context_parallel", torch.nn.ModuleList([full]), 2, False),
            ("uniform_sliding", torch.nn.ModuleList([sliding]), 1, False),
            ("mixed", torch.nn.ModuleList([full, sliding]), 1, False),
            ("transformers_mapping", wrapped, 1, False),
        ):
            with self.subTest(model=name):
                backend, *_ = _make_flash_attn_backend(model, cp_size=cp_size)
                self.assertEqual(backend.use_flash_attn, expected)
                self.assertEqual(hasattr(backend, "flash_attn"), expected)


class TestCannFlashAttnMetadata(CustomTestCase):
    def test_graph_replay_keeps_buffers_and_masks_padding(self):
        for quant in (False, True):
            with self.subTest(quant=quant):
                backend, _, _, flash_metadata, quant_metadata = (
                    _make_flash_attn_backend(quant=quant)
                )
                backend.graph_mode = True
                metadata = ForwardMetadata(uniform_query_len=1)
                seq_lens = torch.tensor([3, 4], dtype=torch.int32)
                backend._prepare_flash_attn_metadata(
                    metadata, seq_lens, ForwardMode.TARGET_VERIFY
                )
                buffers = (
                    metadata.seq_lens,
                    metadata.cu_seqlens_q,
                    metadata.fa_metadata,
                )
                seq_lens.copy_(torch.tensor([6, 0], dtype=torch.int32))
                backend._prepare_flash_attn_metadata(
                    metadata, seq_lens, ForwardMode.TARGET_VERIFY
                )

                self.assertEqual(seq_lens.tolist(), [6, 0])
                self.assertEqual(metadata.seq_lens.tolist(), [7, 0])
                self.assertIs(metadata.seq_lens, buffers[0])
                self.assertIs(metadata.cu_seqlens_q, buffers[1])
                self.assertIs(metadata.fa_metadata, buffers[2])
                active, inactive = (
                    (quant_metadata, flash_metadata)
                    if quant
                    else (flash_metadata, quant_metadata)
                )
                self.assertEqual(active.call_count, 2)
                inactive.assert_not_called()


class TestForwardPagedFlashAttn(CustomTestCase):
    def test_query_padding_and_kernel_dispatch(self):
        def kernel_output(query, *args, **kwargs):
            return query.new_ones((query.shape[0], 2, 3)), None

        q = torch.ones(4, 8, dtype=torch.bfloat16)
        k = torch.ones(2, 4, 1, 4, dtype=q.dtype)
        v = torch.ones(2, 4, 1, 3, dtype=q.dtype)
        mask = torch.zeros(2, 2, dtype=torch.int8)
        scale = torch.full((1,), 127, dtype=torch.uint8)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=4,
            v_head_dim=3,
            scaling=0.5,
            scheme=SimpleNamespace(
                prepare_query=lambda query, layout: (query, scale), p_scale=0.5
            ),
        )
        for quant in (False, True):
            with self.subTest(quant=quant):
                metadata = ForwardMetadata(
                    block_tables=torch.zeros(4, 2, dtype=torch.int32),
                    cu_seqlens_q=torch.arange(5, dtype=torch.int32),
                    seq_lens=torch.tensor([6, 7, 9, 0], dtype=torch.int32),
                    uniform_query_len=1,
                    fa_layout_q_descale="N2TGD" if quant else None,
                )
                backend, flash_attn, quant_flash_attn, _, _ = _make_flash_attn_backend(
                    page_size=4, quant=quant, kernel_output=kernel_output
                )
                backend.forward_metadata = metadata
                backend.token_to_kv_pool.get_kv_scale_buffer = lambda layer_id: (
                    scale,
                    scale,
                )
                active, inactive = (
                    (quant_flash_attn, flash_attn)
                    if quant
                    else (flash_attn, quant_flash_attn)
                )

                output = backend._forward_paged_flash_attn(
                    q, k, v, layer, attn_mask=None, mask_mode=0
                )
                self.assertEqual(output.shape, (4, 6))
                self.assertEqual(active.call_args.args[0].shape[0], 4)
                self.assertIs(active.call_args.kwargs["seqused_kv"], metadata.seq_lens)

                output = backend._forward_paged_flash_attn(
                    q,
                    k,
                    v,
                    layer,
                    attn_mask=mask,
                    mask_mode=3,
                    num_query_tokens=3,
                    pad_to_num_tokens=4,
                )
                self.assertEqual(active.call_args.args[0].shape[0], 3)
                self.assertIs(active.call_args.kwargs["attn_mask"], mask)
                self.assertEqual(active.call_args.kwargs["mask_mode"], 3)
                self.assertTrue(torch.equal(output[:3], torch.ones_like(output[:3])))
                self.assertTrue(torch.equal(output[3:], torch.zeros_like(output[3:])))

                output = backend._forward_paged_flash_attn(
                    q,
                    k,
                    v,
                    layer,
                    attn_mask=mask,
                    mask_mode=3,
                    num_query_tokens=0,
                    pad_to_num_tokens=4,
                )
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.shape, (4, 6))
                self.assertEqual(torch.count_nonzero(output).item(), 0)
                self.assertEqual(active.call_count, 2)
                inactive.assert_not_called()


class TestSparseKVGraphCapacity(CustomTestCase):
    def test_graph_batch_is_checked_before_graph_state_allocation(self):
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
            BudgetPlan,
        )

        plan = BudgetPlan.__new__(BudgetPlan)
        plan.resident_rows = 3
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.use_fused_sparse_kv = True
        backend.sparse_kv_manager = SimpleNamespace(budget=plan)
        with self.assertRaisesRegex(ValueError, "graph.*exceeds.*resident_rows=3"):
            backend.init_cuda_graph_state(8, 8)


class TestExpandDsaSparseIndices(CustomTestCase):
    def test_2d_input_adds_unsqueeze(self):
        """A [T, K] tensor becomes [T, 1, K]."""
        topk = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.shape, (2, 1, 3))
        self.assertTrue(torch.equal(result.squeeze(1), topk))

    def test_3d_input_passthrough(self):
        topk = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.shape, (2, 2, 2))
        self.assertTrue(torch.equal(result, topk))


class TestReshapeKvForFiaNz(CustomTestCase):
    def test_output_shape(self):
        """Output shape is (-1, 1, num_heads*head_dim//16, page_size, 16)."""
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 1 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (1, 1, num_heads * head_dim // 16, page_size, 16)
        )

    def test_element_preservation(self):
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 2 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(result.numel(), tensor.numel())
        self.assertTrue(torch.equal(result.flatten(), tensor))

    def test_different_parameters(self):
        num_heads = 4
        head_dim = 128
        page_size = 32
        total = 3 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.randn(total)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (3, 1, num_heads * head_dim // 16, page_size, 16)
        )

    def test_view_relationship(self):
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 1 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(result.data_ptr(), tensor.data_ptr())

    def test_float8_uses_32_element_tile(self):
        """float8_e4m3fn is tiled at 32 elements, not 16."""
        num_heads = 2
        head_dim = 64
        page_size = 16
        tile = 32
        blocks = 2
        total = blocks * 1 * (num_heads * head_dim // tile) * page_size * tile
        tensor = torch.arange(total).to(torch.float8_e4m3fn)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (blocks, 1, num_heads * head_dim // tile, page_size, tile)
        )
        self.assertEqual(result.dtype, torch.float8_e4m3fn)
        # ``torch.equal`` is not implemented for fp8 on CPU; compare raw bytes.
        self.assertTrue(
            torch.equal(result.flatten().view(torch.uint8), tensor.view(torch.uint8))
        )


class _HostLengthCopies:
    """Count host uploads; return separate storage as a real H2D copy would."""

    def __init__(self, tensor):
        self.tensor = tensor
        self.copies = 0

    def to(self, *args, **kwargs):
        self.copies += 1
        return self.tensor.to(*args, **kwargs).clone()


class SparseAttentionCPU:
    """Exercise the sparse path with CPU buffers and no NPU runtime."""

    init_forward_metadata = AscendAttnBackend.init_forward_metadata
    forward_sparse = AscendAttnBackend.forward_sparse
    _forward_fp8_sparse = AscendAttnBackend._forward_fp8_sparse
    _pad_topk_indices = AscendAttnBackend._pad_topk_indices
    _get_ragged_verify_layout = AscendAttnBackend._get_ragged_verify_layout
    _create_forward_metadata = AscendAttnBackend._create_forward_metadata
    _get_sparse_attn_kv_lens = AscendAttnBackend._get_sparse_attn_kv_lens
    _forward_unquantized_sparse = AscendAttnBackend._forward_unquantized_sparse


class TestSparseAttentionLengthLifetime(CustomTestCase):
    """Eager layers must share one upload without reusing a previous batch's
    lengths or replacing the CPU lengths adjusted for speculative decoding.
    """

    def _backend(self, *, packed=False):
        backend = SparseAttentionCPU()
        backend.device = "cpu"
        backend.dspark_dsa_ragged_verify = False
        backend.dsa_dcp_target = False
        backend.dense_mla_dcp_target = False
        backend.page_size = 2
        backend.speculative_step_id = 1
        backend.speculative_num_draft_tokens = 3
        backend.is_hybrid_swa = False
        backend.use_sliding_window_kv_pool = False
        backend.use_mla = False
        backend.use_quant_flash_attn = False
        backend.use_flash_mla = False
        backend.use_paged_mtp = False
        backend.use_int8_quant_indexer = False
        backend.kv_cache_dtype = torch.float8_e4m3fn if packed else torch.bfloat16
        backend.kv_capability = SimpleNamespace(
            main_kv_packed=packed, kv_cache_dtype=torch.int8
        )
        backend.qk_rope_head_dim = 2
        backend.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(2 * 64).view(2, 64)
        )
        backend.token_to_kv_pool = SimpleNamespace(
            dsa_kv_cache_store_fp8=packed,
            get_kv_buffer=lambda layer_id: (
                torch.zeros(1, dtype=torch.int8 if packed else torch.bfloat16),
                torch.zeros(1),
            ),
        )
        return backend

    def _batch(self, mode, *, draft=False):
        return SimpleNamespace(
            forward_mode=mode,
            attn_dcp_metadata=None,
            spec_info=SimpleNamespace(draft_token_num=3) if draft else None,
            spec_algorithm=None,
            # The CPU mirror may be ahead under overlap scheduling.
            seq_lens=torch.tensor([6, 10]),
            seq_lens_cpu=torch.tensor([7, 11]),
            req_pool_indices=torch.arange(2),
            extend_seq_lens=torch.tensor([2, 3]),
            extend_seq_lens_cpu=[2, 3],
            extend_prefix_lens_cpu=[0, 0],
            out_cache_loc=None,
        )

    def _layer(self, backend, batch):
        # The vendor boundary returns the lengths it consumes. The tests assert
        # those values as well as uploads, so a stale/wrong-source cache fails.
        def attention(**kwargs):
            lengths = kwargs["actual_seq_lengths_kv"].clone()
            return (
                lengths
                if backend.kv_capability.main_kv_packed
                else (lengths, None, None)
            )

        with (
            get_parallel().override(attn_cp_size=1, attn_tp_size=1),
            patch(
                "sglang.srt.hardware_backend.npu.attention.ascend_backend."
                "torch_npu.npu_sparse_flash_attention",
                side_effect=attention,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.attention.ascend_backend."
                "kv_quant_sparse_flash_attention_torch_npu",
                side_effect=attention,
            ),
        ):
            return backend.forward_sparse(
                torch.zeros(5, 1, 4, dtype=torch.bfloat16),
                None,
                None,
                SimpleNamespace(layer_id=0, scaling=1.0),
                batch,
                save_kv_cache=False,
                q_rope=torch.zeros(5, 1, 2, dtype=torch.bfloat16),
                topk_indices=torch.zeros(5, 1, dtype=torch.int32),
            )

    def test_eager_layers_upload_offset_adjusted_lengths_once(self):
        for packed in (False, True):
            for mode, draft, expected in (
                (ForwardMode.EXTEND, False, [7, 11]),
                (ForwardMode.DECODE, False, [7, 11]),
                (ForwardMode.TARGET_VERIFY, True, [10, 14]),
                (ForwardMode.DECODE, True, [9, 13]),
                (ForwardMode.DRAFT_EXTEND_V2, True, [7, 11]),
            ):
                with self.subTest(mode=mode, draft=draft, packed=packed):
                    backend = self._backend(packed=packed)
                    batch = self._batch(mode, draft=draft)
                    backend.init_forward_metadata(batch)
                    host = _HostLengthCopies(backend.forward_metadata.seq_lens_cpu_int)
                    backend.forward_metadata.seq_lens_cpu_int = host
                    for _ in range(4):
                        self.assertEqual(self._layer(backend, batch).tolist(), expected)
                    self.assertEqual(host.copies, 1)

    def test_new_forward_refreshes_lengths(self):
        backend = self._backend()
        batch = self._batch(ForwardMode.DECODE)
        backend.init_forward_metadata(batch)
        self.assertEqual(self._layer(backend, batch).tolist(), [7, 11])
        batch.seq_lens_cpu = torch.tensor([13, 17])
        backend.init_forward_metadata(batch)
        self.assertEqual(self._layer(backend, batch).tolist(), [13, 17])

    def test_graph_lengths_stay_live_without_cpu_mirror(self):
        backend = self._backend()
        batch = self._batch(ForwardMode.DECODE)
        backend.forward_metadata = ForwardMetadata(
            seq_lens=torch.tensor([7, 11], dtype=torch.int64),
            actual_seq_lengths_q=torch.tensor([1, 2], dtype=torch.int32),
        )
        self.assertEqual(self._layer(backend, batch).tolist(), [7, 11])
        backend.forward_metadata.seq_lens.copy_(torch.tensor([13, 17]))
        self.assertEqual(self._layer(backend, batch).tolist(), [13, 17])

    def test_explicit_lengths_override_an_existing_cpu_upload(self):
        backend = self._backend()
        batch = self._batch(ForwardMode.DECODE)
        backend.init_forward_metadata(batch)
        self.assertEqual(self._layer(backend, batch).tolist(), [7, 11])
        backend.forward_metadata.actual_seq_lengths_kv = torch.tensor([3, 5])
        self.assertEqual(self._layer(backend, batch).tolist(), [3, 5])


class TestGenerateMaskFlag(CustomTestCase):
    def test_shape(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(8)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype_bool(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(4)
        self.assertEqual(mask.dtype, torch.bool)

    def test_upper_triangular_pattern(self):
        """generate_mask_flag returns ~tril, i.e. True above the diagonal."""
        mask = AscendAttnMaskBuilder.generate_mask_flag(4)
        self.assertTrue(mask[0, 1].item())
        self.assertTrue(mask[0, 3].item())
        self.assertTrue(mask[2, 3].item())
        self.assertFalse(mask[0, 0].item())
        self.assertFalse(mask[1, 0].item())
        self.assertFalse(mask[3, 3].item())

    def test_diagonal_is_false(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(5)
        for i in range(5):
            self.assertFalse(mask[i, i].item())

    def test_1x1(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(1)
        self.assertEqual(mask.shape, (1, 1))
        self.assertFalse(mask[0, 0].item())

    def test_symmetric_upper(self):
        n = 6
        mask = AscendAttnMaskBuilder.generate_mask_flag(n)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertTrue(mask[i, j].item())
                self.assertFalse(mask[j, i].item())


class TestGenerateAttnMask(CustomTestCase):
    def test_shape(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(8, "norm", torch.float16)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)

    def test_default_dtype_float16(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm")
        self.assertEqual(mask.dtype, torch.float16)

    def test_mix_mode_float16(self):
        """mix + float16 -> upper triangle is -inf, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.float16)
        self.assertEqual(mask.dtype, torch.float16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[0, 0].item(), 0.0)
        self.assertEqual(mask[1, 0].item(), 0.0)

    def test_mix_mode_bfloat16(self):
        """mix + bfloat16 -> upper triangle is -inf, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[1, 1].item(), 0.0)

    def test_norm_mode_float16(self):
        """norm + float16 -> upper triangle is -inf (overflow), lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.float16)
        self.assertEqual(mask.dtype, torch.float16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_norm_mode_bfloat16(self):
        """norm + bfloat16 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_norm_mode_float32(self):
        """norm + float32 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_mix_mode_float32(self):
        """mix + float32 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_lower_triangle_all_zero(self):
        """The lower triangle (including diagonal) is always zero."""
        n = 6
        mask = AscendAttnMaskBuilder.generate_attn_mask(n, "norm", torch.float32)
        for i in range(n):
            for j in range(i + 1):
                self.assertEqual(mask[i, j].item(), 0.0)

    def test_upper_triangle_all_masked(self):
        n = 6
        mask = AscendAttnMaskBuilder.generate_attn_mask(n, "norm", torch.float32)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertEqual(mask[i, j].item(), 1.0)

    def test_diagonal_is_zero(self):
        """Diagonal is always zero regardless of mode/dtype."""
        for mode in ("mix", "norm"):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                mask = AscendAttnMaskBuilder.generate_attn_mask(4, mode, dtype)
                for i in range(4):
                    self.assertEqual(mask[i, i].item(), 0.0)


class TestGetAttentionMaskId(CustomTestCase):
    def test_flat_tensor(self):
        """Produces a flat tensor of arange ranges concatenated."""
        seq_lens = torch.tensor([10, 20])
        extend_lens = torch.tensor([3, 5])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([7, 8, 9, 15, 16, 17, 18, 19])
        self.assertEqual(result.dim(), 1)
        self.assertTrue(torch.equal(result, expected))

    def test_single_sequence(self):
        seq_lens = torch.tensor([5])
        extend_lens = torch.tensor([2])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([3, 4])
        self.assertTrue(torch.equal(result, expected))

    def test_multiple_sequences(self):
        seq_lens = torch.tensor([3, 6, 10])
        extend_lens = torch.tensor([1, 2, 4])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([2, 4, 5, 6, 7, 8, 9])
        self.assertTrue(torch.equal(result, expected))

    def test_values_correct(self):
        seq_lens = torch.tensor([4, 8])
        extend_lens = torch.tensor([2, 3])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        self.assertEqual(result[0].item(), 2)
        self.assertEqual(result[1].item(), 3)
        self.assertEqual(result[2].item(), 5)
        self.assertEqual(result[4].item(), 7)


class TestUpdateAttnCache(CustomTestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_seqlen_greater_than_cached(self):
        """When seqlen > cached, the mask is regenerated and cache updated."""
        old_mask = torch.zeros(4, 4)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=8,
            mask_cache=old_mask,
            seq_len_cached=4,
            dtype=torch.float16,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertEqual(result_mask.shape, (8, 8))
        self.assertEqual(result_mask.dtype, torch.float16)

    def test_seqlen_less_equal_cached(self):
        """When seqlen <= cached, the existing mask is kept."""
        old_mask = torch.ones(8, 8, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=4,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float16,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertIs(result_mask, old_mask)

    def test_dtype_change(self):
        """When dtype differs, the mask is converted but not regenerated."""
        old_mask = torch.ones(8, 8, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=4,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float32,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertEqual(result_mask.dtype, torch.float32)
        self.assertIsNot(result_mask, old_mask)

    def test_regenerating_with_a_larger_seqlen_applies_the_requested_mode(self):
        """Regeneration must forward ``mode`` to ``generate_attn_mask``.

        bfloat16 distinguishes the modes: "norm" masks with 1 while "mix"
        masks with -inf. (float16 cannot: the float32-min "norm" mask
        overflows to -inf, so both modes look alike.)
        """
        for mode, expected_upper in (("norm", 1.0), ("mix", float("-inf"))):
            with self.subTest(mode=mode):
                old_mask = torch.zeros(4, 4, dtype=torch.bfloat16)
                result_mask, result_len = self.builder.update_attn_cache(
                    seqlen=8,
                    mask_cache=old_mask,
                    seq_len_cached=4,
                    dtype=torch.bfloat16,
                    mode=mode,
                )
                self.assertEqual(result_len, 8)
                self.assertEqual(result_mask.shape, (8, 8))
                self.assertEqual(result_mask.dtype, torch.bfloat16)
                self.assertEqual(result_mask[0, 1].item(), expected_upper)
                self.assertEqual(result_mask[1, 0].item(), 0.0)

    def test_seqlen_greater_and_dtype_change(self):
        """Both regeneration and dtype conversion happen."""
        old_mask = torch.zeros(4, 4, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=16,
            mask_cache=old_mask,
            seq_len_cached=4,
            dtype=torch.float32,
            mode="norm",
        )
        self.assertEqual(result_len, 16)
        self.assertEqual(result_mask.shape, (16, 16))
        self.assertEqual(result_mask.dtype, torch.float32)

    def test_seqlen_equal_cached_no_regen(self):
        """seqlen == cached should not trigger regeneration."""
        old_mask = torch.ones(8, 8, dtype=torch.float32)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=8,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float32,
            mode="mix",
        )
        self.assertEqual(result_len, 8)
        self.assertIs(result_mask, old_mask)


class TestGetSplitfuseAttnMask(CustomTestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_output_shape(self):
        mask = self.builder.get_splitfuse_attn_mask(8)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype_int8(self):
        mask = self.builder.get_splitfuse_attn_mask(4)
        self.assertEqual(mask.dtype, torch.int8)

    def test_upper_triangular(self):
        """Upper triangle (excluding diagonal) is 1, rest is 0."""
        mask = self.builder.get_splitfuse_attn_mask(4)
        self.assertEqual(mask[0, 1].item(), 1)
        self.assertEqual(mask[0, 3].item(), 1)
        self.assertEqual(mask[0, 0].item(), 0)
        self.assertEqual(mask[1, 0].item(), 0)
        self.assertEqual(mask[1, 1].item(), 0)

    def test_lower_triangle_zero(self):
        n = 5
        mask = self.builder.get_splitfuse_attn_mask(n)
        for i in range(n):
            for j in range(i + 1):
                self.assertEqual(mask[i, j].item(), 0)

    def test_upper_triangle_one(self):
        n = 5
        mask = self.builder.get_splitfuse_attn_mask(n)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertEqual(mask[i, j].item(), 1)


class TestGetSwaMask(CustomTestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_output_shape(self):
        """Output shape is (batch, 1, s2)."""
        seq_lens = torch.tensor([5, 10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.shape, (2, 1, 15))

    def test_1d_input_unsqueezed(self):
        """1-D input of shape (B,) is handled; output still (B, 1, s2)."""
        seq_lens = torch.tensor([3, 6, 9])
        mask = self.builder.get_swa_mask(seq_lens, s2=12, left_context=512)
        self.assertEqual(mask.shape, (3, 1, 12))

    def test_2d_input(self):
        """2-D input of shape (B, 1) is also accepted."""
        seq_lens = torch.tensor([[5], [10]])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.shape, (2, 1, 15))

    def test_mask_values_large_left_context(self):
        """With left_context >= max seq_len, only indices >= seq_lens are True."""
        seq_lens = torch.tensor([3, 5])
        mask = self.builder.get_swa_mask(seq_lens, s2=8, left_context=512)
        row0 = mask[0, 0]
        self.assertFalse(row0[0].item())
        self.assertFalse(row0[2].item())
        self.assertTrue(row0[3].item())
        self.assertTrue(row0[7].item())
        row1 = mask[1, 0]
        self.assertFalse(row1[4].item())
        self.assertTrue(row1[5].item())
        self.assertTrue(row1[7].item())

    def test_mask_values_small_left_context(self):
        """With a small left_context, earlier positions are also masked."""
        seq_lens = torch.tensor([10, 20])
        mask = self.builder.get_swa_mask(seq_lens, s2=30, left_context=5)
        row0 = mask[0, 0]
        self.assertTrue(row0[0].item())
        self.assertTrue(row0[4].item())
        self.assertFalse(row0[5].item())
        self.assertFalse(row0[9].item())
        self.assertTrue(row0[10].item())
        self.assertTrue(row0[29].item())
        row1 = mask[1, 0]
        self.assertTrue(row1[0].item())
        self.assertTrue(row1[14].item())
        self.assertFalse(row1[15].item())
        self.assertFalse(row1[19].item())
        self.assertTrue(row1[20].item())

    def test_clamp_to_zero(self):
        """When seq_len < left_context, start is clamped to 0."""
        seq_lens = torch.tensor([2])
        mask = self.builder.get_swa_mask(seq_lens, s2=5, left_context=10)
        row = mask[0, 0]
        self.assertFalse(row[0].item())
        self.assertFalse(row[1].item())
        self.assertTrue(row[2].item())
        self.assertTrue(row[4].item())

    def test_default_left_context(self):
        """Default left_context is 512."""
        seq_lens = torch.tensor([10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15)
        self.assertEqual(mask.shape, (1, 1, 15))
        row = mask[0, 0]
        self.assertFalse(row[9].item())
        self.assertTrue(row[10].item())

    def test_dtype_bool(self):
        seq_lens = torch.tensor([5, 10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.dtype, torch.bool)


class TestGenerateAlibiBias(CustomTestCase):
    def setUp(self):
        self.backend = object.__new__(AscendAttnBackend)

    def test_shape(self):
        """Output shape is (num_heads, 1, seq_len)."""
        slopes = torch.tensor([0.1, 0.2, 0.3, 0.4])
        result = self.backend._generate_alibi_bias(
            seq_len=8,
            slopes=slopes,
            num_heads=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(result.shape, (4, 1, 8))

    def test_values(self):
        """Each element is slopes[h] * position."""
        slopes = torch.tensor([1.0, 2.0, 3.0, 4.0])
        seq_len = 5
        result = self.backend._generate_alibi_bias(
            seq_len=seq_len,
            slopes=slopes,
            num_heads=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        for h in range(4):
            for p in range(seq_len):
                expected = slopes[h].item() * p
                self.assertAlmostEqual(result[h, 0, p].item(), expected, places=5)

    def test_dtype(self):
        slopes = torch.tensor([0.5, 1.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        self.assertEqual(result.dtype, torch.bfloat16)

    def test_single_head(self):
        slopes = torch.tensor([1.5])
        result = self.backend._generate_alibi_bias(
            seq_len=3,
            slopes=slopes,
            num_heads=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(result.shape, (1, 1, 3))
        self.assertAlmostEqual(result[0, 0, 0].item(), 0.0)
        self.assertAlmostEqual(result[0, 0, 1].item(), 1.5)
        self.assertAlmostEqual(result[0, 0, 2].item(), 3.0)

    def test_zero_position_is_zero(self):
        """Position 0 always yields 0 regardless of slopes."""
        slopes = torch.tensor([1.0, 2.0, 3.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=3,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        for h in range(3):
            self.assertAlmostEqual(result[h, 0, 0].item(), 0.0)

    def test_default_dtype_bfloat16(self):
        slopes = torch.tensor([0.5, 1.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
        )
        self.assertEqual(result.dtype, torch.bfloat16)


class TestPrefillMetadata(CustomTestCase):
    def test_prefill_metadata_uses_host_lengths(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_backend as mod

        runner = MagicMock(device="cpu", is_draft_worker=True, page_size=64)
        runner.model_config.attention_arch = mod.AttentionArch.MHA
        runner.model_config.hf_config = SimpleNamespace(
            architectures=["LlamaForCausalLM"]
        )
        runner.modelslim_cache_layout = None
        runner.req_to_token_pool.req_to_token = torch.arange(384).reshape(2, 192)
        runner.is_hybrid_swa = runner.use_mla_backend = False
        runner.spec_algorithm.is_dspark.return_value = False
        parallel = SimpleNamespace(attn_tp_size=1, attn_cp_size=1)
        # Keep the constructor's NPU-only speculative offset on CPU.
        offset = torch.tensor(1)
        with (
            patch.object(mod.torch, "tensor", return_value=offset),
            patch.object(mod, "AscendAttnMaskBuilder"),
            patch.object(mod, "get_parallel", return_value=parallel),
            patch.object(mod, "get_flags"),
            patch.object(mod, "get_spec"),
            patch.object(mod, "get_sparse_kv_offload_mode", return_value=None),
            patch.object(mod.DllmConfig, "from_server_args", return_value=None),
        ):
            backend = AscendAttnBackend(runner)

        lengths = torch.tensor([128, 129], dtype=torch.int32)
        device_lengths = MagicMock(wraps=lengths.clone())
        device_lengths.max.side_effect = AssertionError("device scalar read")
        device_extend_lengths = MagicMock()
        device_extend_lengths.cpu.side_effect = AssertionError("device copy to host")
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            spec_info=None,
            seq_lens=device_lengths,
            seq_lens_cpu=lengths,
            extend_seq_lens=device_extend_lengths,
            extend_seq_lens_cpu=[128, 1],  # The second request has 128 cached tokens.
            req_pool_indices=torch.tensor([1, 0]),
        )

        backend.init_forward_metadata(batch)

        metadata = backend.forward_metadata
        torch.testing.assert_close(
            metadata.block_tables, torch.tensor([[3, 4, 5], [0, 1, 2]])
        )
        torch.testing.assert_close(
            metadata.extend_seq_lens_cpu_int, torch.tensor([128, 1], dtype=torch.int32)
        )
        self.assertIs(metadata.extend_seq_lens, device_extend_lengths)


class TestMlaPrefixCacheDcp(CustomTestCase):
    def test_fp8_prefix_dequantized_before_projection_or_dcp_gather(self):
        from sglang.srt.hardware_backend.npu.attention.mla_cache import (
            build_mla_prefix_token_indices,
        )

        module = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        page = 4
        for local_lens in ([5, 3], [4, 4]):
            counts = [(length + page - 1) // page for length in local_lens]
            blocks = sum(counts)
            ids = torch.arange(blocks - 1, -1, -1)
            latent = (
                (torch.arange(blocks * page * 32).remainder(97) - 48)
                .reshape(blocks, page, 1, 32)
                .to(torch.float8_e4m3fn)
            )
            rope = (
                torch.arange(blocks * page * 32).reshape(blocks, page, 1, 32).bfloat16()
            )
            expected_k, expected_pe, offset = [], [], 0
            for length, count in zip(local_lens, counts):
                request_ids = ids[offset : offset + count]
                expected_k.append(latent.float()[request_ids].flatten(0, 1)[:length])
                expected_pe.append(rope[request_ids].flatten(0, 1)[:length])
                offset += count
            expected_k = torch.cat(expected_k)
            expected_pe = torch.cat(expected_pe)
            expected_dequantized = (expected_k * 0.25).bfloat16()

            for is_nz in (False, True):

                def encode(data):
                    if not is_nz:
                        return data
                    tile = 32 if data.dtype == torch.float8_e4m3fn else 16
                    backing = data.view(torch.uint8) if tile == 32 else data
                    return (
                        backing.reshape(blocks, page, 32 // tile, tile)
                        .permute(0, 2, 1, 3)
                        .contiguous()
                        .reshape_as(backing)
                        .view(data.dtype)
                    )

                for size in (1, 2):
                    with self.subTest(lengths=local_lens, nz=is_nz, dcp_size=size):
                        backend = AscendAttnBackend.__new__(AscendAttnBackend)
                        backend.dcp_size, backend.page_size = size, page
                        backend.kv_lora_rank = backend.qk_rope_head_dim = 32
                        global_lens = (
                            local_lens
                            if size == 1
                            else ([9, 5] if local_lens == [5, 3] else [8, 8])
                        )
                        backend.forward_metadata = ForwardMetadata(
                            prefix_lens=torch.tensor(global_lens),
                            flatten_prefix_block_tables=ids,
                            prefix_token_indices=(
                                build_mla_prefix_token_indices(
                                    local_lens, page, device=torch.device("cpu")
                                )
                                if any(length % page for length in local_lens)
                                else None
                            ),
                        )
                        k_buffer, pe_buffer = encode(latent), encode(rope)
                        backend.token_to_kv_pool = SimpleNamespace(
                            get_key_buffer=lambda _: k_buffer,
                            get_value_buffer=lambda _: pe_buffer,
                        )
                        dequantize = MagicMock(
                            side_effect=lambda value: (
                                (value.float() * 0.25).bfloat16(),
                                None,
                            )
                        )
                        full_prefix = torch.randn(sum(global_lens), 1, 64).bfloat16()
                        with (
                            patch(f"{module}.is_fia_nz", return_value=is_nz),
                            patch(
                                f"{module}.all_gather_kv_cache_for_dcp",
                                return_value=full_prefix,
                            ) as gather,
                        ):
                            result_k, result_pe = backend._load_mla_prefix_cache(
                                SimpleNamespace(
                                    layer_id=0,
                                    scheme=SimpleNamespace(dequantize_cache=dequantize),
                                )
                            )
                        dequantize.assert_called_once()
                        encoded = dequantize.call_args.args[0]
                        self.assertEqual(encoded.dtype, torch.float8_e4m3fn)
                        torch.testing.assert_close(
                            encoded.float(), expected_k, atol=0, rtol=0
                        )
                        if size == 1:
                            gather.assert_not_called()
                            torch.testing.assert_close(
                                result_k, expected_dequantized, atol=0, rtol=0
                            )
                            torch.testing.assert_close(
                                result_pe, expected_pe, atol=0, rtol=0
                            )
                        else:
                            gather.assert_called_once()
                            torch.testing.assert_close(
                                gather.call_args.args[0],
                                expected_dequantized,
                                atol=0,
                                rtol=0,
                            )
                            torch.testing.assert_close(
                                gather.call_args.args[1], expected_pe, atol=0, rtol=0
                            )
                            self.assertIs(
                                gather.call_args.args[2],
                                backend.forward_metadata.prefix_lens,
                            )
                            self.assertEqual(
                                gather.call_args.kwargs.get("interleave_size", 1), 1
                            )
                            torch.testing.assert_close(
                                torch.cat((result_k, result_pe), -1),
                                full_prefix,
                                atol=0,
                                rtol=0,
                            )

    def _check_prefix_cache(self, lengths, page_size, size, rank, is_nz, mode):
        module = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        queries = torch.tensor([3, 1, 1], dtype=torch.int32)
        prefix_lens = torch.tensor(lengths, dtype=torch.int32)
        seq_lens = prefix_lens + queries
        stride = page_size * size
        cycles = (int(seq_lens.max()) + stride - 1) // stride
        mapping = torch.arange(3 * cycles * stride).reshape(3, -1)
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.use_quant_flash_attn = backend.use_flash_attn = False
        backend.device = torch.device("cpu")
        backend.use_mla = True
        backend.use_dsa = False
        backend.dcp_size, backend.dcp_rank = size, rank
        backend.use_flash_mla = backend.use_paged_mtp = False
        backend.dense_mla_dcp_target = size > 1
        backend.dsa_dcp_target = False
        backend.is_hybrid_swa = False
        backend.use_sliding_window_kv_pool = False
        backend.page_size = page_size
        backend.kv_lora_rank, backend.qk_rope_head_dim = 32, 16
        backend.req_to_token = mapping
        backend.req_to_token_pool = SimpleNamespace(req_to_token=mapping)
        batch = SimpleNamespace(
            forward_mode=mode,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            extend_seq_lens=queries,
            extend_seq_lens_cpu=queries.tolist(),
            extend_prefix_lens=prefix_lens,
            extend_prefix_lens_cpu=lengths,
            req_pool_indices=torch.tensor([2, 0, 1]),
            spec_info=None,
            out_cache_loc=None,
        )
        parallel = SimpleNamespace(attn_dcp_size=size, attn_dcp_rank=rank)
        with (
            patch(f"{module}.get_parallel", return_value=parallel),
            patch(
                f"{module}.build_mla_prefix_token_indices",
                wraps=sys.modules[module].build_mla_prefix_token_indices,
            ) as build_indices,
        ):
            backend.init_forward_metadata(batch)
        metadata = backend.forward_metadata
        self.assertEqual(metadata.prefix_lens.tolist(), lengths)

        full, local = [], []
        for request, length in enumerate(lengths):
            values = torch.arange(length * 48, dtype=torch.float32).reshape(
                length, 1, 48
            )
            values = values + request * 10000
            full.append(values)
            positions = torch.arange(length)
            local.append(values[positions % size == rank])
        expected_local = torch.cat(local)
        expected_full = torch.cat(full)
        needs_compaction = any(len(values) % page_size for values in local)
        if needs_compaction:
            self.assertEqual(
                metadata.prefix_token_indices.numel(), expected_local.shape[0]
            )
        else:
            self.assertIsNone(metadata.prefix_token_indices)
        self.assertEqual(build_indices.call_count, int(needs_compaction))

        blocks = metadata.flatten_prefix_block_tables.tolist()
        pages = torch.full((max(blocks, default=0) + 1, page_size, 1, 48), -999.0)
        offset = 0
        for values in local:
            count = (len(values) + page_size - 1) // page_size
            if count:
                request_pages = pages.new_full((count * page_size, 1, 48), -999)
                request_pages[: len(values)] = values
                pages[blocks[offset : offset + count]] = request_pages.reshape(
                    count, page_size, 1, 48
                )
            offset += count

        def encode(cache):
            if not is_nz:
                return cache
            return (
                cache.reshape(cache.shape[0], page_size, -1, 16)
                .permute(0, 2, 1, 3)
                .contiguous()
                .reshape_as(cache)
            )

        latent, rope = encode(pages[..., :32]), encode(pages[..., 32:])
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: latent,
            get_value_buffer=lambda _: rope,
        )

        def gather(kv, pe, global_lens, *, interleave_size=1):
            torch.testing.assert_close(kv, expected_local[..., :32], atol=0, rtol=0)
            torch.testing.assert_close(pe, expected_local[..., 32:], atol=0, rtol=0)
            self.assertEqual(global_lens.tolist(), lengths)
            self.assertEqual(interleave_size, 1)
            return expected_full

        with (
            patch(f"{module}.is_fia_nz", return_value=is_nz),
            patch(
                f"{module}.all_gather_kv_cache_for_dcp", side_effect=gather
            ) as collective,
        ):
            actual_kv, actual_pe = backend._load_mla_prefix_cache(
                SimpleNamespace(layer_id=0)
            )
        torch.testing.assert_close(actual_kv, expected_full[..., :32], atol=0, rtol=0)
        torch.testing.assert_close(actual_pe, expected_full[..., 32:], atol=0, rtol=0)
        self.assertEqual(collective.call_count, int(size > 1))

    def test_rank_local_compaction_and_global_prefix_contract(self):
        for lengths, page in (
            ([5, 3, 0], 4),
            ([0, 9, 2], 4),
            ([128, 255, 129], 128),
            ([4, 8, 0], 4),
            ([128, 256, 0], 128),
        ):
            for size in (1, 2, 4):
                for rank in range(size):
                    for is_nz in (False, True):
                        for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
                            with self.subTest(
                                lengths=lengths,
                                size=size,
                                rank=rank,
                                nz=is_nz,
                                mode=mode,
                            ):
                                self._check_prefix_cache(
                                    lengths, page, size, rank, is_nz, mode
                                )


class TestMlaPrefixFia(CustomTestCase):
    @staticmethod
    def _fia_reference(**kwargs):
        q, k, v = (kwargs[name] for name in ("query", "key", "value"))
        for name in ("query", "key", "value", "query_rope", "key_rope"):
            assert kwargs[name].is_contiguous(), name
        assert kwargs["input_layout"] == "TND"
        assert kwargs["return_softmax_lse"]
        assert kwargs["num_query_heads"] == q.shape[1]
        assert kwargs["num_key_value_heads"] == k.shape[1]
        q = torch.cat((q, kwargs["query_rope"]), dim=-1).float()
        k = torch.cat((k, kwargs["key_rope"]), dim=-1).float()
        output = v.new_empty(q.shape[0], q.shape[1], v.shape[-1])
        lse = q.new_empty(q.shape[0], q.shape[1], 1)
        q_start = kv_start = 0
        for q_end, kv_end in zip(kwargs["actual_seq_qlen"], kwargs["actual_seq_kvlen"]):
            if kv_start == kv_end:
                output[q_start:q_end] = float("nan")
                lse[q_start:q_end] = float("inf")
            else:
                scores = (
                    torch.einsum("thd,shd->hts", q[q_start:q_end], k[kv_start:kv_end])
                    * kwargs["softmax_scale"]
                )
                if kwargs["sparse_mode"] == 3:
                    assert kwargs["next_tokens"] == 0
                    assert kwargs["atten_mask"].dtype == torch.bool
                    mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
                    scores.masked_fill_(mask, -float("inf"))
                else:
                    assert kwargs["sparse_mode"] == 0
                    assert kwargs.get("atten_mask") is None
                output[q_start:q_end] = torch.einsum(
                    "hts,shd->thd", scores.softmax(-1), v[kv_start:kv_end].float()
                ).to(v.dtype)
                lse[q_start:q_end] = scores.logsumexp(-1).T.unsqueeze(-1)
            q_start, kv_start = q_end, kv_end
        assert q_start == q.shape[0]
        assert kv_start == k.shape[0]
        return output, lse

    @staticmethod
    def _update_reference(lse, outputs, update_type):
        assert update_type == 0
        assert all(x.ndim == 1 and x.dtype == torch.float32 for x in lse)
        assert all(x.ndim == 2 and x.dtype == torch.float32 for x in outputs)
        assert all(x.is_contiguous() for x in (*lse, *outputs))
        weights = torch.stack(lse).softmax(0).unsqueeze(-1)
        return (torch.stack(outputs) * weights).sum(0), None

    def _check_prefix(
        self,
        query_lens,
        prefix_lens,
        dtype,
        padding,
        heads,
        magnitude=1,
        use_fia=False,
        page_size=1,
    ):
        torch.manual_seed(47)
        tokens, prefix_tokens = sum(query_lens), sum(prefix_lens)
        q = torch.randn(tokens + padding, heads, 208, dtype=dtype)[..., :192]
        k = torch.randn(tokens + padding, heads, 208, dtype=dtype)[..., :192]
        v = torch.randn(tokens + padding, heads, 144, dtype=dtype)[..., :128]
        q.mul_(magnitude)
        k.mul_(magnitude)
        cached = torch.randn(prefix_tokens + 3, 1, 1, 32, dtype=dtype)
        cached_rope = torch.randn(prefix_tokens + 3, 1, 1, 64, dtype=dtype)
        indices = torch.randperm(prefix_tokens + 3)[:prefix_tokens]
        row_index = None
        weight = torch.randn(32, heads * 256, dtype=dtype) / 32**0.5

        if page_size > 1:
            # Simulate the real page-granular gather: every request's prefix
            # is rounded up to whole pages, so garbage tails trail each
            # request's rows in the gathered output.
            rounded_lens = [
                -(-prefix_len // page_size) * page_size for prefix_len in prefix_lens
            ]
            num_pages = (
                sum(rounded_len // page_size for rounded_len in rounded_lens) + 1
            )  # one spare page never referenced by the block table
            cached = torch.randn(num_pages, page_size, 1, 32, dtype=dtype)
            cached_rope = torch.randn(num_pages, page_size, 1, 64, dtype=dtype)
            page_parts, row_parts = [], []
            next_page = row_start = 0
            for prefix_len, rounded_len in zip(prefix_lens, rounded_lens):
                page_parts.extend(
                    range(next_page, next_page + rounded_len // page_size)
                )
                row_parts.extend(range(row_start, row_start + prefix_len))
                next_page += rounded_len // page_size
                row_start += rounded_len
            indices = torch.tensor(page_parts, dtype=torch.int32)
            if any(prefix_len % page_size for prefix_len in prefix_lens):
                row_index = torch.tensor(row_parts, dtype=torch.int64)

        def project(x):
            return x @ weight, None

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.dcp_size = 1
        backend.use_mla = True
        backend.use_fia = use_fia
        backend.is_dllm_model = False
        backend.qk_nope_head_dim = 128
        backend.qk_rope_head_dim = 64
        backend.fia_mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1)
        backend.forward_metadata = ForwardMetadata(
            extend_seq_lens_cpu_int=torch.tensor(query_lens, dtype=torch.int32),
            prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32),
            flatten_prefix_block_tables=indices,
            prefix_token_indices=row_index,
        )
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: cached,
            get_value_buffer=lambda _: cached_rope,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            tp_k_head_num=heads,
            qk_head_dim=192,
            v_head_dim=128,
            kv_b_proj=project,
            scaling=192**-0.5,
        )
        batch = SimpleNamespace(
            global_num_token_non_padded_cpu=tokens,
            extend_prefix_lens_cpu=prefix_lens,
            forward_mode=SimpleNamespace(
                is_target_verify=lambda: False,
                is_draft_extend_v2=lambda: False,
            ),
        )
        module_name = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        with (
            patch(f"{module_name}.is_mla_preprocess_enabled", return_value=False),
            patch(
                f"{module_name}.fused_infer_attention_score_v2",
                side_effect=self._fia_reference,
            ) as fia,
            patch(
                f"{module_name}.attention_update",
                side_effect=self._update_reference,
            ) as update,
            patch(f"{module_name}.torch_npu.atb", None),
        ):
            actual = backend.forward_extend(q, k, v, layer, batch, save_kv_cache=False)
        self.assertEqual(fia.call_count, 2)
        self.assertEqual(update.call_count, 1)

        if page_size > 1:
            # Exact prefix rows scattered across the page-rounded layout.
            key_rows = cached.view(-1, 32)[row_parts].unsqueeze(1)
            rope_rows = cached_rope.view(-1, 1, 64)[row_parts].unsqueeze(1)
        else:
            key_rows, rope_rows = cached[indices], cached_rope[indices]
        prefix_k, prefix_v = (
            project(key_rows)[0].view(prefix_tokens, heads, 256).split(128, dim=-1)
        )
        prefix_k = torch.cat(
            (prefix_k, rope_rows.flatten(0, 1).expand(-1, heads, -1)),
            dim=-1,
        )
        expected = torch.zeros(tokens + padding, heads, 128, dtype=dtype)
        q_start = prefix_start = 0
        for q_len, prefix_len in zip(query_lens, prefix_lens):
            q_end, prefix_end = q_start + q_len, prefix_start + prefix_len
            full_k = torch.cat((prefix_k[prefix_start:prefix_end], k[q_start:q_end]))
            full_v = torch.cat((prefix_v[prefix_start:prefix_end], v[q_start:q_end]))
            allowed = torch.arange(prefix_len + q_len)[None, :] <= (
                prefix_len + torch.arange(q_len)[:, None]
            )
            expected[q_start:q_end] = (
                torch.nn.functional.scaled_dot_product_attention(
                    q[q_start:q_end].float().transpose(0, 1),
                    full_k.float().transpose(0, 1),
                    full_v.float().transpose(0, 1),
                    attn_mask=allowed,
                    scale=layer.scaling,
                )
                .transpose(0, 1)
                .to(dtype)
            )
            q_start, prefix_start = q_end, prefix_end
        self.assertEqual(actual.dtype, dtype)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        self.assertEqual(torch.count_nonzero(actual[tokens:]).item(), 0)

    def test_prefix_matches_dense_attention(self):
        for dtype in (torch.float16, torch.bfloat16):
            for queries, prefixes, padding, heads in (
                ([3, 1, 2], [0, 5, 2], 3, 4),
                ([2, 4, 1], [5, 0, 0], 0, 2),
                ([1, 1], [2, 3], 2, 4),
                ([4], [7], 0, 2),
            ):
                with self.subTest(dtype=dtype, queries=queries, prefixes=prefixes):
                    self._check_prefix(queries, prefixes, dtype, padding, heads)

    def test_large_logits_merge_stably(self):
        self._check_prefix([3, 2], [4, 7], torch.bfloat16, 1, 4, magnitude=8)

    def test_prefix_ignores_fia_flag(self):
        for dtype in (torch.float16, torch.bfloat16):
            for use_fia in (False, True):
                with self.subTest(dtype=dtype, use_fia=use_fia):
                    self._check_prefix(
                        [3, 1, 2], [0, 5, 2], dtype, 3, 4, use_fia=use_fia
                    )

    def test_unaligned_prefix_trimmed_to_exact_rows(self):
        """Page-rounded prefix gathers are trimmed to exact rows (TND tiling
        requires prefix_lens.cumsum == gathered row count). Unaligned prefixes
        arise from mixed batches (--enable-mixed-chunk), where decode rows run
        as 1-token extends with prefix = seq_len - 1; without the trim the
        kernel rejects the batch (error 561002)."""
        for dtype in (torch.float16, torch.bfloat16):
            for queries, prefixes in (
                ([3, 1, 2], [5, 2, 7]),
                ([1, 4], [0, 9]),
                ([2], [17]),
                ([4, 1, 2], [16, 3, 8]),
            ):
                with self.subTest(dtype=dtype, queries=queries, prefixes=prefixes):
                    self._check_prefix(queries, prefixes, dtype, 0, 4, page_size=16)

    def test_aligned_prefix_skips_trim(self):
        """Page-aligned prefixes leave prefix_token_indices as None and
        keep the un-trimmed gather path."""
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._check_prefix([3, 1], [16, 32], dtype, 0, 4, page_size=16)


class TestDcpExtendMetadata(unittest.TestCase):
    def test_replicated_draft_without_target_fields_skips_gather(self):
        backend = SimpleNamespace(is_draft_worker=True)
        for active in (backend, SimpleNamespace(full_attn_backend=backend)):
            with (
                self.subTest(wrapped=active is not backend),
                fc.forward_context(fc.ForwardContext(attn_backend=active)),
                patch.object(
                    mla_npu, "prepare_decode_context_parallel_metadata"
                ) as plan,
            ):
                # NextN has no target-only use_dsa field.
                self.assertIsNone(
                    mla_npu.prepare_dcp_extend_metadata_npu(
                        SimpleNamespace(), torch.bfloat16, 1, [0]
                    )
                )
            plan.assert_not_called()

    def test_extend_metadata_reconstructs_token_owned_kv(self):
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.device = torch.device("cpu")
        backend.page_size, backend.dcp_size, backend.dcp_rank = 128, 2, 0
        backend.use_mla = backend.use_dsa = backend.dsa_dcp_target = True
        backend.use_quant_flash_attn = backend.dense_mla_dcp_target = False
        backend.use_flash_attn = False
        backend.use_flash_mla = backend.use_paged_mtp = False
        backend.is_hybrid_swa = backend.use_sliding_window_kv_pool = False
        backend.req_to_token = torch.arange(768).reshape(1, -1)
        backend.req_to_token_pool = SimpleNamespace(req_to_token=backend.req_to_token)
        backend.token_to_kv_pool = SimpleNamespace(shard_index_k=False)
        metadata = NPUDecodeContextParallelMetadata()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor([603]),
            seq_lens_cpu=torch.tensor([603]),
            extend_seq_lens=torch.tensor([91]),
            extend_seq_lens_cpu=[91],
            extend_prefix_lens=torch.tensor([512]),
            extend_prefix_lens_cpu=[512],
            req_pool_indices=torch.tensor([0]),
            spec_info=None,
            out_cache_loc=None,
            origin_out_cache_loc=None,
            attn_dcp_metadata=metadata,
        )
        with (
            rc.get_parallel().override(
                dcp_enabled=True,
                dcp_size=2,
                dcp_rank=0,
                attn_dcp_size=2,
                attn_dcp_rank=0,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.dcp_extend_gather.dsa_use_prefill_cp",
                return_value=False,
            ),
        ):
            backend.init_forward_metadata(batch)
        # The generic planner suite covers other sizes, tails and empty ranks.
        # Here check that the NPU backend selects token ownership at page=128.
        prefix, own = torch.arange(512), torch.arange(512, 603)
        sends = [prefix[rank::2] for rank in range(2)]
        actual = torch.full((603,), -1)
        for piece in metadata.extend_gather_plan.pieces:
            scratch = torch.cat(
                [send[piece.send_start : piece.send_end] for send in sends]
                + [own[piece.extend_start : piece.extend_end]]
            )
            actual[piece.out_start : piece.out_end] = scratch[piece.index]
        self.assertTrue(torch.equal(actual, torch.arange(603)))


class TestAscendKPoolPrefillCP(CustomTestCase):
    def setUp(self):
        self.strategy = InterleaveCPStrategy(cp_size=2)
        self.enterContext(get_parallel().override(attn_cp_size=2, attn_cp_rank=1))
        self.enterContext(patch.object(cp_base, "_STRATEGY", self.strategy))

        # The requests extend prefixes of 6 and 14 tokens. Rank 1 gets
        # global rows 1, 3, 5, and 7 of this uneven batch.
        extend_lens = [3, 6]
        cp_metadata = self.strategy.build_metadata(9, None, extend_lens)
        pad_logical_token_to_physical(cp_metadata)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            extend_seq_lens_cpu=extend_lens,
            extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
            positions=torch.tensor([6, 7, 8, 14, 15, 16, 17, 18, 19]),
            attn_cp_metadata=cp_metadata,
        )

    def test_indexer_reads_each_query_at_its_original_causal_boundary(self):
        """Interleaved queries cross a request boundary and an 8-token pool."""
        backend_cls = ascend_dsa_backend.AscendDSAAttnBackend
        backend = backend_cls.__new__(backend_cls)
        backend.use_dsa = True
        backend.dsa_index_kpool = 8
        page_table = torch.tensor([[11, 12], [21, 22]], dtype=torch.int32)
        backend.forward_metadata = ascend_dsa_backend.AscendDSAForwardMetadata(
            pool_page_table=page_table,
            block_tables=page_table.clone(),
        )
        global_positions = self.batch.positions.clone()

        backend.prepare_dsa_cp_metadata(self.batch)

        metadata = backend.forward_metadata
        torch.testing.assert_close(self.batch.positions, global_positions)
        read = metadata.cp_read_metadata
        self.assertEqual(read.pool_query_ends.tolist(), [1, 2, 3, 4])
        self.assertEqual(read.pool_key_lens.tolist(), [1, 1, 2, 2])
        self.assertEqual(read.pool_tail_lens.tolist(), [0, 7, 1, 3])
        self.assertEqual(
            read.pool_page_table.tolist(), [[11, 12], [21, 22], [21, 22], [21, 22]]
        )
        self.assertEqual(metadata.pool_page_table.tolist(), [[11, 12], [21, 22]])
        self.assertEqual(metadata.actual_seq_lengths_kv.tolist(), [8, 15, 17, 19, 1, 1])


class TestMiniMaxPagedCache(CustomTestCase):
    def test_rejects_mismatched_kv_heads(self):
        from sglang.srt.layers.attention.minimax_sparse.npu_backend import (
            _kv_cache_to_bnsd,
        )

        k = torch.empty(384, 1, 4, 16)
        v = torch.empty(384, 1, 3, 16)
        with self.assertRaisesRegex(ValueError, "KV heads"):
            _kv_cache_to_bnsd(k, v, 128)

    def test_fia_slots_share_page_offsets_with_indexer(self):
        """Physical page IDs must address the same slots in both caches."""
        from sglang.srt.layers.attention.minimax_sparse.npu_backend import (
            _idx_cache_to_bnsd,
            _kv_cache_to_bnsd,
        )

        for shape in [(384, 1, 1), (384, 1, 1, 1), (3, 128, 1, 1)]:
            with self.subTest(shape=shape):
                slots = torch.arange(384).view(shape)
                k, v, pages, _, _ = _kv_cache_to_bnsd(slots, slots + 1, 128)
                idx, idx_v, _, _ = _idx_cache_to_bnsd(slots, None, 128)
                self.assertEqual(pages, 3)
                self.assertIsNone(idx_v)
                self.assertEqual(v[1, 127].item(), 256)
                slots.view(-1)[256] = -1
                self.assertEqual(k[2, 0].item(), -1)
                self.assertEqual(idx[2, 0].item(), -1)


if __name__ == "__main__":
    unittest.main()
