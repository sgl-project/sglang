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

register_npu_ci(est_time=9, suite="base-a-test-npu")

# Avoid importing the real extensions on CPU.  ``layers.dcp`` performs optional
# kernel discovery during import, so temporarily force the platform probe to
# report CPU while loading the modules under test.
sys.modules.setdefault("sgl_kernel_npu", types.ModuleType("sgl_kernel_npu"))
sys.modules.setdefault("torch_npu", MagicMock(name="torch_npu"))
import sglang.srt.utils as _utils
from sglang.srt.utils import device as _device_utils

_real_is_npu = _device_utils.is_npu
_real_utils_is_npu = _utils.is_npu
_device_utils.is_npu = lambda: False
_utils.is_npu = _device_utils.is_npu
try:
    from sglang.srt import runtime_context as rc
    from sglang.srt.hardware_backend.npu.attention import dcp as npu_dcp
    from sglang.srt.hardware_backend.npu.attention.dsa_dcp import (
        forward_dcp_sparse_attention,
        pinned_dcp_verify_lens,
    )
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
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

    def test_pinned_verify_lengths_match_reference(self):
        lengths = torch.tensor([0, 2, 4, 128, 129, 510, 514, 131075], dtype=torch.int32)
        make_tensor = torch.tensor

        def unpinned_tensor(*args, pin_memory=False, **kwargs):
            self.assertTrue(pin_memory)
            return make_tensor(*args, **kwargs)

        for dcp_size in (2, 4):
            for rank in range(dcp_size):
                expected = get_dcp_chain_spec_lens(
                    lengths, 4, dcp_size, rank, interleave_size=128
                )
                with patch.object(torch, "tensor", side_effect=unpinned_tensor):
                    actual = pinned_dcp_verify_lens(lengths, 4, dcp_size, rank, 128)
                torch.testing.assert_close(actual, expected)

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
        with patch.object(
            torch.ops.npu,
            "sgl_sparse_flash_attention",
            self.fake_op,
            create=True,
        ):
            out, (softmax_max, softmax_sum) = forward_dcp_sparse_attention(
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
        torch.testing.assert_close(softmax_max, torch.zeros(2, 2, 1))
        torch.testing.assert_close(softmax_sum, torch.full((2, 2, 1), 2.0))

    def test_verify_replaces_query_lengths_and_uses_spec_metadata(self):
        rows = 4
        q, rope, k_nope, k_rope, topk = self._inputs(rows)
        batch = SimpleNamespace(forward_mode=_Mode(True))
        metadata = self._metadata(rows=rows)
        with patch.object(
            torch.ops.npu,
            "sgl_sparse_flash_attention",
            self.fake_op,
            create=True,
        ):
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
        pool.k_buffer = [torch.empty(4, 8, 1, 2)]
        pool.v_buffer = [torch.empty(4, 8, 1, 1)]
        pool.dcp_size = 4
        pool.is_draft_worker = False
        pool.dsa_kv_cache_store_fp8 = False
        pool.index_head_dim = 2
        pool.page_size = 8
        pool.index_page_size = 8
        pool.index_k_buffer = [torch.empty(4, 8, 1, 2)]
        pool.index_k_scale_buffer = [torch.empty(4, 8, 1)]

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


class TestNpuDcpAivRouting(unittest.TestCase):
    def test_dcp_hccl_options_write_back_the_complete_config(self):
        from sglang.srt.distributed import parallel_state

        class CopyingOptions:
            def __init__(self):
                self._config = {}

            @property
            def hccl_config(self):
                return dict(self._config)

            @hccl_config.setter
            def hccl_config(self, value):
                self._config = dict(value)

        fake_npu = SimpleNamespace(
            _C=SimpleNamespace(
                _distributed_c10d=SimpleNamespace(
                    ProcessGroupHCCL=SimpleNamespace(Options=CopyingOptions)
                )
            )
        )
        with (
            patch.dict(sys.modules, {"torch_npu": fake_npu}),
            patch.object(parallel_state, "_is_npu", True),
            patch.object(
                parallel_state.envs.SGLANG_NPU_DSA_DCP_HCCL_AIV,
                "get",
                return_value=True,
            ),
            patch.dict("os.environ", {"DEEPEP_HCCL_BUFFSIZE": "720"}),
        ):
            options = parallel_state.get_torch_distributed_pg_options("dcp")
            self.assertEqual(
                options.hccl_config,
                {"hccl_buffer_size": 720, "hccl_op_expansion_mode": 3},
            )
            self.assertIsNone(parallel_state.get_torch_distributed_pg_options("tp"))
            self.assertEqual(
                parallel_state.get_torch_distributed_pg_options("moe").hccl_config,
                {"hccl_buffer_size": 720},
            )

    def test_q_dynamic_shapes_use_native_and_legacy_routes(self):
        for peers in (2, 4):
            for rows in (0, 1, 3, 4, 16, 33, 129):
                combined = torch.zeros(rows, 16, 576, dtype=torch.bfloat16)
                q, rope = combined[..., :512], combined[..., 512:]
                for enabled, verify in ((True, True), (True, False), (False, True)):
                    with self.subTest(
                        peers=peers, rows=rows, enabled=enabled, verify=verify
                    ):
                        context = object()
                        expected = object()
                        with (
                            patch.object(
                                npu_dcp,
                                "get_parallel",
                                return_value=SimpleNamespace(
                                    dcp_group=SimpleNamespace(world_size=peers)
                                ),
                            ),
                            patch.object(
                                npu_dcp.envs.SGLANG_NPU_DSA_DCP_AIV_Q,
                                "get",
                                return_value=enabled,
                            ),
                            patch.object(
                                npu_dcp, "initialize_dcp_aiv", return_value=context
                            ) as initialize,
                            patch.object(
                                npu_dcp, "_aiv_gather_q", return_value=expected
                            ) as native,
                            patch.object(
                                npu_dcp,
                                "all_gather_q_for_mla_decode",
                                return_value=expected,
                            ) as legacy,
                        ):
                            got = npu_dcp.gather_mla_dsa_q_npu(
                                q, rope, fuse_layout=True, is_target_verify=verify
                            )
                            self.assertIs(got, expected)
                            if enabled and verify:
                                initialize.assert_called_once_with(rows)
                                native.assert_called_once_with(q, rope, context)
                                legacy.assert_not_called()
                            else:
                                initialize.assert_not_called()
                                native.assert_not_called()
                                legacy.assert_called_once_with(
                                    q, rope, fuse_layout=True
                                )

    def test_output_native_route_preserves_dp_padding_contract(self):
        for peers in (2, 4):
            for real_rows, padded_rows in ((1, 1), (4, 4), (33, 33), (3, 4), (0, 4)):
                with self.subTest(
                    peers=peers, real_rows=real_rows, padded_rows=padded_rows
                ):
                    heads = 16 * peers
                    output = torch.ones(padded_rows, heads, 512, dtype=torch.bfloat16)
                    maxima = torch.zeros(real_rows, heads).t().unsqueeze(-1)
                    sums = torch.full_like(maxima, 2)
                    module = SimpleNamespace(
                        attn_mqa_for_dcp_decode=MagicMock(
                            return_value=(output, (maxima, sums))
                        ),
                        num_local_heads=16,
                        kv_lora_rank=512,
                    )
                    backend = SimpleNamespace(
                        uses_dcp_partial_attention=lambda _: True,
                        use_dsa=True,
                        dcp_size=peers,
                    )
                    batch = SimpleNamespace(
                        forward_mode=SimpleNamespace(
                            is_target_verify=lambda: True, is_decode=lambda: False
                        )
                    )
                    context = object()
                    with (
                        patch.object(
                            npu_dcp,
                            "get_parallel",
                            return_value=SimpleNamespace(
                                dcp_group=SimpleNamespace(world_size=peers)
                            ),
                        ),
                        patch.object(
                            npu_dcp.envs.SGLANG_NPU_DSA_DCP_AIV_OUTPUT,
                            "get",
                            return_value=True,
                        ),
                        patch.object(
                            npu_dcp.envs.SGLANG_NPU_DSA_DCP_FUSED_A2A,
                            "get",
                            return_value=False,
                        ),
                        patch.object(
                            npu_dcp, "initialize_dcp_aiv", return_value=context
                        ) as initialize,
                        patch.object(
                            npu_dcp,
                            "_aiv_output_reduce",
                            side_effect=lambda out, *args: out[:, :16].contiguous(),
                        ) as native,
                        patch.object(
                            npu_dcp,
                            "cp_lse_ag_out_rs_mla_npu",
                            side_effect=lambda out, *args: out[:, :16].contiguous(),
                        ) as legacy,
                    ):
                        got = npu_dcp.forward_mla_attention_npu(
                            module, backend, batch, None, None, None, None
                        )
                        self.assertEqual(got.shape, (padded_rows, 16, 512))
                        self.assertTrue(torch.all(got[:real_rows] == 1))
                        self.assertTrue(torch.all(got[real_rows:] == 0))
                        if real_rows == padded_rows:
                            initialize.assert_called_once_with(real_rows)
                            native.assert_called_once()
                            self.assertIs(native.call_args.args[3], context)
                            torch.testing.assert_close(
                                native.call_args.args[1], torch.zeros(real_rows, heads)
                            )
                            torch.testing.assert_close(
                                native.call_args.args[2],
                                torch.full((real_rows, heads), 2.0),
                            )
                            legacy.assert_not_called()
                        else:
                            initialize.assert_not_called()
                            native.assert_not_called()
                            self.assertEqual(legacy.call_count, int(real_rows > 0))


class TestNpuDcpOutputPadding(unittest.TestCase):
    def test_prefill_merge_excludes_dp_padding_and_restores_rows(self):
        group = SimpleNamespace(world_size=4)
        output = torch.ones(160, 64, 512, dtype=torch.bfloat16)
        for real_rows in (0, 157, 160):
            with patch.object(
                npu_dcp,
                "cp_lse_ag_out_rs_mla_npu",
                side_effect=lambda out, lse, group: out[:, :16].contiguous(),
            ) as merge:
                result = npu_dcp._merge_padded_dcp_output(
                    output, torch.zeros(real_rows, 64), group
                )
                self.assertEqual(result.shape, (160, 16, 512))
                self.assertTrue(torch.all(result[:real_rows] == 1))
                self.assertTrue(torch.all(result[real_rows:] == 0))
                if real_rows:
                    self.assertEqual(merge.call_args.args[0].shape[0], real_rows)
                else:
                    merge.assert_not_called()

    def test_hccl_output_routing_preserves_stats_and_dp_padding(self):
        for peers in (2, 4):
            heads = 16 * peers
            for verify, enabled, real_rows, padded_rows in (
                (True, True, 4, 4),
                (True, False, 4, 4),
                (False, True, 4, 4),
                (True, True, 3, 4),
                (True, True, 0, 0),
                (True, True, 0, 4),
            ):
                with self.subTest(
                    peers=peers,
                    verify=verify,
                    enabled=enabled,
                    real_rows=real_rows,
                    padded_rows=padded_rows,
                ):
                    output = torch.ones(padded_rows, heads, 512, dtype=torch.bfloat16)
                    # Exercise [H,N,1] statistics over query-major storage.
                    maxima = torch.zeros(real_rows, heads).t().unsqueeze(-1)
                    sums = torch.full_like(maxima, 2.0)
                    attention = MagicMock(return_value=(output, (maxima, sums)))
                    module = SimpleNamespace(
                        attn_mqa_for_dcp_decode=attention,
                        num_local_heads=16,
                        kv_lora_rank=512,
                    )
                    backend = SimpleNamespace(
                        uses_dcp_partial_attention=lambda batch: True,
                        use_dsa=True,
                        dcp_size=peers,
                    )
                    group = SimpleNamespace(world_size=peers)
                    with (
                        patch.object(
                            npu_dcp,
                            "get_parallel",
                            return_value=SimpleNamespace(dcp_group=group),
                        ),
                        patch.object(
                            npu_dcp.envs.SGLANG_NPU_DSA_DCP_FUSED_A2A,
                            "get",
                            return_value=enabled,
                        ),
                        patch.object(
                            npu_dcp,
                            "dcp_a2a_lse_reduce",
                            side_effect=lambda out, *args, **kwargs: out[
                                :, :16
                            ].contiguous(),
                        ) as native,
                        patch.object(
                            npu_dcp,
                            "cp_lse_ag_out_rs_mla_npu",
                            side_effect=lambda out, *args, **kwargs: out[
                                :, :16
                            ].contiguous(),
                        ) as hccl,
                    ):
                        result = npu_dcp.forward_mla_attention_npu(
                            module,
                            backend,
                            SimpleNamespace(
                                forward_mode=SimpleNamespace(
                                    is_target_verify=lambda: verify,
                                    is_decode=lambda: False,
                                )
                            ),
                            None,
                            None,
                            None,
                            None,
                        )
                        self.assertEqual(result.shape, (padded_rows, 16, 512))
                        self.assertTrue(torch.all(result[:real_rows] == 1))
                        self.assertTrue(torch.all(result[real_rows:] == 0))
                        use_native = (
                            enabled
                            and verify
                            and real_rows == padded_rows
                            and real_rows > 0
                        )
                        self.assertEqual(native.call_count, int(use_native))
                        self.assertEqual(
                            hccl.call_count, int(not use_native and real_rows > 0)
                        )
                        if use_native:
                            torch.testing.assert_close(
                                native.call_args.args[1], torch.zeros(real_rows, heads)
                            )
                            torch.testing.assert_close(
                                native.call_args.kwargs["softmax_sum"],
                                torch.full((real_rows, heads), 2.0),
                            )
                        elif real_rows:
                            torch.testing.assert_close(
                                hccl.call_args.args[1],
                                torch.full(
                                    (real_rows, heads), torch.log(torch.tensor(2.0))
                                ),
                            )


if __name__ == "__main__":
    unittest.main()
