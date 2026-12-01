"""CPU-only tests for the NPU DSA+DCP implementation.

The index arithmetic, buffer geometry, and metadata contracts run on CPU. NPU
extension modules and operators are stubbed because their numerical kernels are
covered by the operator-library tests.
"""

from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

# Loaded before the torch_npu mock below: importing transformers runs
# accelerate's find_spec("torch_npu"), which fails on a mock without __spec__.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=9, suite="extra-a-test-npu")

# Avoid importing the real extensions on CPU.  ``layers.dcp`` performs optional
# kernel discovery during import, so temporarily force the platform probe to
# report CPU while loading the modules under test.
sys.modules.setdefault("sgl_kernel_npu", types.ModuleType("sgl_kernel_npu"))
_sgl_operators = types.ModuleType("sgl_kernel_npu.operators")
_sgl_attention = types.ModuleType("sgl_kernel_npu.operators.attention")
# dsa_dcp imports the public operator at module load; the real function needs
# the NPU extension, so the tests patch this placeholder per case.
_sgl_attention.sparse_flash_attention = None
sys.modules.setdefault("sgl_kernel_npu.operators", _sgl_operators)
sys.modules.setdefault("sgl_kernel_npu.operators.attention", _sgl_attention)
sys.modules.setdefault("torch_npu", MagicMock(name="torch_npu"))
import sglang.srt.utils as _utils  # noqa: E402
from sglang.srt.utils import device as _device_utils  # noqa: E402

_real_is_npu = _device_utils.is_npu
_real_utils_is_npu = _utils.is_npu
_device_utils.is_npu = lambda: False
_utils.is_npu = _device_utils.is_npu
try:
    from sglang.srt import runtime_context as rc
    from sglang.srt.hardware_backend.npu.attention import dsa_dcp as _dsa_dcp
    from sglang.srt.hardware_backend.npu.attention.dsa_dcp import (
        forward_dcp_sparse_attention,
    )
    from sglang.srt.hardware_backend.npu.memory_pool_npu import (
        NPUDSATokenToKVPool,
        NPUMLATokenToKVPool,
    )
    from sglang.srt.layers.dcp.comm import cp_lse_ag_out_rs_mla_npu
    from sglang.srt.layers.dcp.layout import (
        filter_dcp_local_chunk_kv_indices,
        get_dcp_chain_spec_lens,
        get_dcp_lens,
        localize_dcp_indices,
        remap_dcp_sparse_indices,
    )
finally:
    _device_utils.is_npu = _real_is_npu
    _utils.is_npu = _real_utils_is_npu


class _Mode:
    def __init__(self, target_verify: bool):
        self._target_verify = target_verify

    def is_target_verify(self):
        return self._target_verify


class _FakeGroup:
    """Deterministic all-to-all transport around the real NPU LSE operator."""

    def __init__(self, world_size: int, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.calls = []

    def all_to_all_single(self, output, input_tensor):
        self.calls.append((output.shape, input_tensor.shape))
        # Exchange rank 0/1 chunks. The real npu_attention_update below then
        # merges the exchanged partials.
        if self.world_size == 2:
            output.copy_(input_tensor.flip(0))
        else:
            output.copy_(input_tensor)


class TestNpuDcpLengths(unittest.TestCase):
    PAGE_SIZE = 4

    def test_owner_counts_cover_every_position(self):
        for size in (1, 2, 3, 4, 8):
            for length in range(0, 65):
                lens = [
                    int(
                        get_dcp_lens(
                            torch.tensor([length]),
                            size,
                            rank,
                            interleave_size=self.PAGE_SIZE,
                        )[0]
                    )
                    for rank in range(size)
                ]
                self.assertEqual(sum(lens), length)

    def test_owner_counts_follow_absolute_start(self):
        for size in (2, 3, 4, 8):
            for start in (0, 1, 2, 7, 31):
                for length in (0, 1, 2, 5, 17, 64):
                    got = [
                        int(
                            get_dcp_lens(
                                torch.tensor([length]),
                                size,
                                rank,
                                start=torch.tensor([start]),
                                interleave_size=self.PAGE_SIZE,
                            )[0]
                        )
                        for rank in range(size)
                    ]
                    expected = [
                        sum(
                            pos // self.PAGE_SIZE % size == rank
                            for pos in range(start, start + length)
                        )
                        for rank in range(size)
                    ]
                    self.assertEqual(got, expected)

    def test_chain_lengths_are_request_major(self):
        total = torch.tensor([8, 11], dtype=torch.int32)
        got = get_dcp_chain_spec_lens(
            total,
            3,
            dcp_size=4,
            dcp_rank=1,
            interleave_size=self.PAGE_SIZE,
        )
        # Global frontiers are [6, 7, 8] and [9, 10, 11]. Rank 1 owns the
        # complete page at positions [4, 8), hence [2, 3, 4] and [4, 4, 4].
        self.assertEqual(got.tolist(), [2, 3, 4, 4, 4, 4])

    def test_chain_lengths_zero_short_requests(self):
        total = torch.tensor([0, 1, 2], dtype=torch.int64)
        for rank in range(4):
            got = get_dcp_chain_spec_lens(
                total, 3, 4, rank, interleave_size=self.PAGE_SIZE
            )
            self.assertEqual(got.tolist(), [0] * 9)

    def test_chain_lengths_reject_non_positive_speculation(self):
        with self.assertRaisesRegex(ValueError, "tokens_per_req"):
            get_dcp_chain_spec_lens(torch.tensor([4]), 0, 2, 0)

    def test_chunk_filter_uses_start_phase(self):
        starts = torch.tensor([1, 7, 12])
        lengths = torch.tensor([5, 4, 6])
        values = torch.arange(15)
        with rc.get_parallel().override(dcp_enabled=True, dcp_size=4, dcp_rank=2):
            got = filter_dcp_local_chunk_kv_indices(values, starts, lengths)
        # The first owned offset is (rank-start) mod size for each chunk.
        expected = torch.tensor([1, 8, 11])
        self.assertTrue(torch.equal(got, expected))


class TestNpuDcpSparseIndexRemap(unittest.TestCase):
    PAGE_SIZE = 4

    def test_rank_zero_compacts_valid_entries_stably(self):
        topk = torch.tensor([[7, 4, 2, -1, 8, 0], [3, 1, -1, 6, 5, -1]])
        got = remap_dcp_sparse_indices(
            topk,
            dcp_size=2,
            dcp_rank=0,
            interleave_size=self.PAGE_SIZE,
        )
        expected = torch.tensor([[2, 4, 0, -1, -1, -1], [3, 1, -1, -1, -1, -1]])
        self.assertTrue(torch.equal(got, expected))

    def test_rank_one_preserves_score_order_before_padding(self):
        topk = torch.tensor([[7, 4, 2, -1, 8, 0]])
        got = remap_dcp_sparse_indices(
            topk,
            dcp_size=2,
            dcp_rank=1,
            interleave_size=self.PAGE_SIZE,
        )
        self.assertEqual(got.tolist(), [[3, 0, -1, -1, -1, -1]])

    def test_negative_padding_never_becomes_a_valid_index(self):
        topk = torch.tensor([[-1, -3, 2, 6, -1]], dtype=torch.int64)
        for rank in range(3):
            got = remap_dcp_sparse_indices(
                topk, 3, rank, interleave_size=self.PAGE_SIZE
            )
            self.assertTrue(torch.all((got == -1) | (got >= 0)))
            expected_count = int(
                ((topk >= 0) & (topk // self.PAGE_SIZE % 3 == rank)).sum()
            )
            self.assertEqual(int((got >= 0).sum()), expected_count)

    def test_single_rank_is_identity_object(self):
        topk = torch.tensor([[0, 3, -1]])
        got = remap_dcp_sparse_indices(topk, 1, 0)
        self.assertTrue(torch.equal(got, topk))

    def test_wide_integer_values_use_float32_owner_arithmetic(self):
        # Values around 2**24 expose accidental float16 arithmetic.  The
        # implementation deliberately promotes to float32 before remainder.
        topk = torch.tensor(
            [[16_777_216, 16_777_220, 16_777_218, -1]], dtype=torch.int64
        )
        got = remap_dcp_sparse_indices(topk, 4, 0, interleave_size=self.PAGE_SIZE)
        self.assertEqual(got.tolist(), [[4_194_304, 4_194_306, -1, -1]])

    def test_shape_and_dtype_are_preserved(self):
        topk = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
        got = remap_dcp_sparse_indices(topk, 4, 0, interleave_size=self.PAGE_SIZE)
        self.assertEqual(got.shape, topk.shape)
        self.assertEqual(got.dtype, topk.dtype)

    def test_global_indices_map_one_page_at_a_time(self):
        indices = torch.arange(0, 24)
        got = localize_dcp_indices(
            indices, dcp_size=3, dcp_rank=1, interleave_size=self.PAGE_SIZE
        )
        self.assertEqual(
            got.tolist(),
            [-1] * 4 + [0, 1, 2, 3] + [-1] * 8 + [4, 5, 6, 7] + [-1] * 4,
        )


class TestNpuDcpSparseAttentionContract(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake_sparse_attention(**kwargs):
            self.calls.append(kwargs)
            rows, heads, dim = kwargs["query"].shape
            out = torch.arange(rows * heads * dim, dtype=torch.float32).view(
                rows, heads, dim
            )
            softmax_max = torch.zeros(heads, rows, 1)
            softmax_sum = torch.full((heads, rows, 1), 2.0)
            return out, softmax_max, softmax_sum

        self.fake_op = fake_sparse_attention

    def _metadata(self, rows=2):
        return SimpleNamespace(
            dcp_block_tables=torch.tensor([[10, 11]] * rows, dtype=torch.int32),
            dcp_seq_lens=torch.arange(5, 5 + rows, dtype=torch.int32),
            dcp_spec_block_tables=torch.arange(rows * 2).view(rows, 2),
            dcp_spec_seq_lens=torch.arange(3, 3 + rows, dtype=torch.int32),
        )

    def _inputs(self, rows=2):
        q_nope = torch.ones(rows, 2, 4, dtype=torch.float16)
        q_rope = torch.zeros_like(q_nope)
        k_nope = torch.ones(rows, 2, 4, dtype=torch.float16)
        k_rope = torch.zeros_like(k_nope)
        topk = torch.tensor([[0, 2, -1], [1, -1, -1]] * rows)[:rows]
        return q_nope, q_rope, k_nope, k_rope, topk

    def test_decode_passes_rank_local_metadata_to_operator(self):
        q, rope, k_nope, k_rope, topk = self._inputs()
        batch = SimpleNamespace(forward_mode=_Mode(False))
        metadata = self._metadata()
        with patch.object(_dsa_dcp, "sparse_flash_attention", self.fake_op):
            out, lse = forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=k_nope,
                k_rope=k_rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([1, 2], dtype=torch.int64),
                forward_metadata=metadata,
                forward_batch=batch,
                speculative_num_draft_tokens=None,
                scaling=0.25,
            )
        call = self.calls[0]
        self.assertEqual(call["actual_seq_lengths_query"].dtype, torch.int32)
        self.assertEqual(call["actual_seq_lengths_query"].tolist(), [1, 2])
        self.assertIs(call["block_table"], metadata.dcp_block_tables)
        self.assertEqual(call["sparse_mode"], 0)
        self.assertEqual(call["attention_mode"], 2)
        self.assertEqual(call["layout_kv"], "PA_BSND")
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(lse.shape, (2, 2))
        expected_lse = torch.full((2, 2), torch.log(torch.tensor(2.0)))
        self.assertTrue(torch.allclose(lse, expected_lse))

    def test_verify_replaces_query_lengths_and_uses_spec_metadata(self):
        rows = 4
        q, rope, k_nope, k_rope, topk = self._inputs(rows)
        batch = SimpleNamespace(forward_mode=_Mode(True))
        metadata = self._metadata(rows=rows)
        with patch.object(_dsa_dcp, "sparse_flash_attention", self.fake_op):
            forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=k_nope,
                k_rope=k_rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([99]),
                forward_metadata=metadata,
                forward_batch=batch,
                speculative_num_draft_tokens=2,
                scaling=1.0,
            )
        call = self.calls[0]
        self.assertEqual(call["actual_seq_lengths_query"].tolist(), [1, 2, 3, 4])
        self.assertTrue(
            torch.equal(call["block_table"], metadata.dcp_spec_block_tables)
        )
        self.assertTrue(
            torch.equal(call["actual_seq_lengths_kv"], metadata.dcp_spec_seq_lens)
        )

    def test_padded_query_heads_are_removed_from_output_and_lse(self):
        q = torch.ones(2, 96, 4, dtype=torch.bfloat16)
        _, _, k, k_rope, topk = self._inputs()

        def fake_sparse_attention(**kwargs):
            self.assertEqual(kwargs["query"].shape, (2, 128, 4))
            self.assertEqual(kwargs["query_rope"].shape, (2, 128, 4))
            stats = torch.arange(256, dtype=torch.float32).view(1, 2, 128)
            return kwargs["query"], stats, torch.ones_like(stats)

        with patch.object(_dsa_dcp, "sparse_flash_attention", fake_sparse_attention):
            out, lse = forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=q,
                k_nope=k,
                k_rope=k_rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([1, 2]),
                forward_metadata=self._metadata(),
                forward_batch=SimpleNamespace(forward_mode=_Mode(False)),
                speculative_num_draft_tokens=None,
                scaling=1.0,
            )
        torch.testing.assert_close(out, q)
        torch.testing.assert_close(
            lse, torch.arange(256, dtype=torch.float32).view(2, 128)[:, :96]
        )

    def test_missing_rank_local_metadata_fails_loudly(self):
        q, rope, _, _, topk = self._inputs()
        bad = SimpleNamespace(dcp_block_tables=None, dcp_seq_lens=None)
        with self.assertRaisesRegex(AssertionError, "rank-local paged-KV"):
            forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=q,
                k_rope=rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([1, 2]),
                forward_metadata=bad,
                forward_batch=SimpleNamespace(forward_mode=_Mode(False)),
                speculative_num_draft_tokens=None,
                scaling=1.0,
            )

    def test_packed_fp8_uses_native_kernel_for_prefill_decode_and_verify(self):
        q = torch.ones(2, 2, 512, dtype=torch.bfloat16)
        rope = torch.zeros(2, 2, 64, dtype=torch.bfloat16)
        packed = torch.zeros(3, 128, 1, 656, dtype=torch.float8_e4m3fn)
        topk = torch.tensor([[[2, -1]], [[-1, -1]]], dtype=torch.int32)
        # The packed kernel leaves zero output and max/sum for the empty row.
        attention_out = q.clone()
        attention_out[1].zero_()
        mock_op = MagicMock(
            return_value=(
                attention_out,
                torch.tensor([[[1.0, 1.0], [0.0, 0.0]]]),
                torch.tensor([[[2.0, 2.0], [0.0, 0.0]]]),
            )
        )
        for mode in ("prefill", "decode", "verify"):
            with self.subTest(mode=mode):
                mock_op.reset_mock()
                metadata = SimpleNamespace(
                    dcp_block_tables=torch.tensor([[1], [2]], dtype=torch.int32),
                    dcp_seq_lens=torch.tensor([5, 6], dtype=torch.int32),
                    dcp_spec_block_tables=torch.tensor([[1], [1]], dtype=torch.int32),
                    dcp_spec_seq_lens=torch.tensor([7, 8], dtype=torch.int32),
                )
                verify = mode == "verify"
                # Verify starts with one cumulative endpoint for two draft tokens.
                query_lens = torch.tensor([1, 2] if mode == "decode" else [2])
                expected_query_lens = torch.tensor(
                    [2] if mode == "prefill" else [1, 2], dtype=torch.int32
                )
                if mode == "prefill":
                    # Two query rows, one request, and one real KV length.
                    metadata.dcp_block_tables = metadata.dcp_block_tables[:1]
                    metadata.dcp_seq_lens = torch.tensor([128], dtype=torch.int32)
                out, lse = forward_dcp_sparse_attention(
                    q_nope=q,
                    q_rope=rope,
                    k_nope=packed,
                    k_rope=packed[..., :0],
                    topk_indices=topk,
                    actual_seq_lengths_query=query_lens,
                    forward_metadata=metadata,
                    forward_batch=SimpleNamespace(forward_mode=_Mode(verify)),
                    speculative_num_draft_tokens=2 if verify else None,
                    scaling=0.25,
                    fp8_attention=mock_op,
                )
                mock_op.assert_called_once()
                call = mock_op.call_args.kwargs
                self.assertIs(call["query"], q)
                self.assertIs(call["query_rope"], rope)
                self.assertEqual(call["packed_kv"].data_ptr(), packed.data_ptr())
                self.assertEqual(call["packed_kv"].dtype, torch.uint8)
                self.assertEqual(call["packed_kv"].shape, packed.shape)
                self.assertIs(call["sparse_indices"], topk)
                self.assertEqual(call["scale_value"], 0.25)
                torch.testing.assert_close(
                    call["actual_seq_lengths_query"], expected_query_lens
                )
                self.assertIs(
                    call["block_table"],
                    metadata.dcp_spec_block_tables
                    if verify
                    else metadata.dcp_block_tables,
                )
                self.assertIs(
                    call["actual_seq_lengths_kv"],
                    metadata.dcp_spec_seq_lens if verify else metadata.dcp_seq_lens,
                )
                self.assertTrue(torch.equal(out[0], q[0]))
                self.assertTrue(torch.equal(out[1], torch.zeros_like(q[1])))
                self.assertTrue(
                    torch.allclose(lse[0], 1 + torch.log(torch.full((2,), 2.0)))
                )
                self.assertTrue(torch.isneginf(lse[1]).all())

    def test_verify_row_mismatch_fails_before_operator(self):
        q, rope, _, _, topk = self._inputs(2)
        metadata = self._metadata(rows=3)
        with self.assertRaisesRegex(AssertionError, "block-table rows"):
            forward_dcp_sparse_attention(
                q_nope=q,
                q_rope=rope,
                k_nope=q,
                k_rope=rope,
                topk_indices=topk,
                actual_seq_lengths_query=torch.tensor([1]),
                forward_metadata=metadata,
                forward_batch=SimpleNamespace(forward_mode=_Mode(True)),
                speculative_num_draft_tokens=2,
                scaling=1.0,
            )
        self.assertEqual(self.calls, [])


class TestNpuDcpBufferAndLseHelpers(unittest.TestCase):
    def test_hybrid_dsa_index_k_capacity(self):
        with patch(
            "sglang.srt.hardware_backend.npu.memory_pool_npu.get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=2, attn_dcp_rank=0),
        ):
            for shard_index_k, index_pages in ((False, 4), (True, 3)):
                pool = NPUDSATokenToKVPool(
                    size=256,
                    page_size=128,
                    kv_lora_rank=512,
                    dtype=torch.bfloat16,
                    qk_rope_head_dim=64,
                    layer_num=2,
                    device="cpu",
                    index_head_dim=128,
                    enable_memory_saver=False,
                    skip_topk_layers=[False, True],
                    shard_index_k=shard_index_k,
                )
                self.assertEqual(pool.size, 256)
                self.assertEqual(pool.index_size, 256)
                self.assertEqual(
                    pool.index_k_buffer.shape,
                    (1, index_pages, 128, 1, 128),
                )

    def test_sharded_index_k_cpu_copy_restores_only_owned_rows(self):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool.shard_index_k = True
        pool.dcp_size, pool.dcp_rank, pool.page_size = 2, 1, 2
        pool.layer_num, pool.start_layer, pool.index_kpool = 1, 0, 1
        pool.indexer_layer_id_to_slot = {0: 0}
        pool.index_k_scale_buffer = None
        pool.dsa_kv_cache_store_c8 = False
        pool.cpu_offloading_chunk_size = 4
        pool.index_k_buffer = torch.arange(4).view(1, 2, 2, 1, 1)
        indices = torch.tensor([4, 5, 6, 7])

        saved = pool._get_index_cache_cpu_copy(indices)
        self.assertEqual(saved[0][0][0].flatten().tolist(), [2, 3])

        pool.index_k_buffer.fill_(-1)
        pool._load_index_cache_cpu_copy(saved, indices)
        self.assertEqual(pool.index_k_buffer.flatten().tolist(), [-1, -1, 2, 3])

    def test_retraction_indices_map_target_kv_to_rank_local_slots(self):
        pool = SimpleNamespace(dcp_size=4, dcp_rank=2, page_size=2)
        indices = torch.tensor([0, 1, 4, 5, 6, 7, 12, 13], dtype=torch.int64)
        got = NPUMLATokenToKVPool._copy_indices_for_buffer(
            pool, indices, uses_global_slots=False
        )
        self.assertEqual(got.tolist(), [0, 1, 2, 3])

    def test_retraction_indices_keep_indexer_slots_global(self):
        pool = SimpleNamespace(dcp_size=4, dcp_rank=2, page_size=2)
        indices = torch.tensor([0, 1, 2, 7], dtype=torch.int64)
        got = NPUMLATokenToKVPool._copy_indices_for_buffer(
            pool, indices, uses_global_slots=True
        )
        self.assertTrue(torch.equal(got, indices))

    def test_retraction_indices_are_identity_without_dcp(self):
        pool = SimpleNamespace(dcp_size=1, dcp_rank=0, page_size=2)
        indices = torch.tensor([0, 3, 8], dtype=torch.int64)
        got = NPUMLATokenToKVPool._copy_indices_for_buffer(
            pool, indices, uses_global_slots=False
        )
        self.assertTrue(torch.equal(got, indices))

    def test_pd_buffer_infos_expand_only_global_page_strides(self):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool.use_combined_kv_buffer = False
        pool.shard_index_k = False
        pool.k_buffer = [torch.empty(4, 8, 1, 2)]
        pool.v_buffer = [torch.empty(4, 8, 1, 1)]
        pool.dcp_size = 4
        pool.is_draft_worker = False
        pool.dsa_kv_cache_store_c8 = False
        pool.index_head_dim = 2
        pool.page_size = 8
        pool.index_page_size = 8
        pool.index_k_buffer = [torch.empty(4, 8, 1, 2)]
        pool.index_k_scale_buffer = [torch.empty(4, 8, 1)]
        pool.start_layer = 0
        pool.layer_num = 1
        pool.indexer_layer_ids = (0,)

        ptrs, lens, item_lens = pool.get_contiguous_buf_infos()
        buffers = (
            pool.k_buffer
            + pool.v_buffer
            + pool.index_k_buffer
            + pool.index_k_scale_buffer
        )

        self.assertEqual(ptrs, [buffer.data_ptr() for buffer in buffers])
        self.assertEqual(lens, [buffer.nbytes for buffer in buffers])
        self.assertEqual(
            item_lens,
            [
                pool.k_buffer[0][0].nbytes,
                pool.v_buffer[0][0].nbytes,
                pool.index_k_buffer[0][0].nbytes * pool.dcp_size,
                pool.index_k_scale_buffer[0][0].nbytes * pool.dcp_size,
            ],
        )
        self.assertEqual(
            pool.get_dcp_remote_decode_layout(), [False, False, True, True]
        )
        pool.shard_index_k = True
        self.assertEqual(pool.get_dcp_remote_decode_layout(), [False] * 4)
        self.assertEqual(
            pool.get_contiguous_buf_infos()[2], [buffer[0].nbytes for buffer in buffers]
        )

    def test_lse_merge_world_size_one_is_identity(self):
        group = _FakeGroup(world_size=1)
        out = torch.randn(2, 3, 4)
        lse = torch.randn(2, 3)
        got = cp_lse_ag_out_rs_mla_npu(out, lse, group)
        self.assertIs(got, out)
        self.assertEqual(group.calls, [])

    def test_lse_merge_calls_npu_update_for_multi_rank(self):
        group = _FakeGroup(world_size=2)
        out = torch.arange(2 * 4 * 3, dtype=torch.float16).view(2, 4, 3)
        lse = torch.zeros(2, 4)
        updates = []

        def fake_update(lses, outputs, _zero):
            updates.append((len(lses), len(outputs)))
            return outputs[0], lses[0]

        fake_torch_npu = types.SimpleNamespace(npu_attention_update=fake_update)
        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            got = cp_lse_ag_out_rs_mla_npu(out, lse, group)
        self.assertEqual(updates, [(2, 2)])
        self.assertEqual(group.calls[0][0], group.calls[0][1])
        self.assertEqual(got.shape, (2, 2, 3))
        self.assertEqual(got.dtype, out.dtype)


if __name__ == "__main__":
    unittest.main()
