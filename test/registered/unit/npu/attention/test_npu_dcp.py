"""CPU regressions and an optional device test for NPU DSA+DCP.

The index arithmetic, buffer geometry, and metadata contracts run on CPU. NPU
extension modules and operators are stubbed when unavailable. The device test
checks the INT8-to-BF16 path against an independent CPU attention reference.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")

# Avoid importing the real extensions on CPU.  ``layers.dcp`` performs optional
# kernel discovery during import, so temporarily force the platform probe to
# report CPU while loading the modules under test.
maybe_stub_modules("torch_npu", "sgl_kernel_npu")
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
    from sglang.srt.hardware_backend.npu.attention.mla_cache import (
        dequantize_dsa_int8_kv,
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


class TestNpuDcpLengths(CustomTestCase):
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


class TestNpuDcpSparseIndexRemap(CustomTestCase):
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


class TestNpuDcpSparseAttentionContract(CustomTestCase):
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


class TestNpuDcpInt8(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(7)
        latent = torch.randint(-128, 128, (32, 512), dtype=torch.int8)
        scales = torch.rand(32, 4) * 0.02 + 0.001
        self.rope = torch.randn(32, 64).bfloat16()
        self.latent = (
            (latent.float().reshape(32, 4, 128) * scales[:, :, None])
            .reshape(32, 512)
            .bfloat16()
        )
        self.rows = torch.cat(
            (
                latent.view(torch.uint8),
                self.rope.view(torch.uint8),
                scales.view(torch.uint8),
            ),
            dim=-1,
        ).view(torch.int8)
        self.cache = self.rows.reshape(8, 4, 1, 656)
        self.query = torch.randn(4, 2, 512).bfloat16() * 0.05
        self.query_rope = torch.randn(4, 2, 64).bfloat16() * 0.05

    @staticmethod
    def _attention(**kwargs):
        """Independent TND softmax reference, including the kernel's -1 stop rule."""
        query, key, rope = kwargs["query"], kwargs["key"], kwargs["key_rope"]
        assert kwargs["layout_kv"] == "TND" and "block_table" not in kwargs
        assert key.dtype == rope.dtype == torch.bfloat16
        assert key.is_contiguous() and rope.is_contiguous()
        outputs, maxima, sums = [], [], []
        start = 0
        for i, end in enumerate(kwargs["actual_seq_lengths_kv"].tolist()):
            indices = kwargs["sparse_indices"][i, 0].tolist()
            if -1 in indices:
                stop = indices.index(-1)
                assert all(x == -1 for x in indices[stop:])
                indices = indices[:stop]
            selected = torch.tensor(indices) + start
            scores = (
                query[i].float() @ key[selected, 0].float().T
                + kwargs["query_rope"][i].float() @ rope[selected, 0].float().T
            ) * kwargs["scale_value"]
            maximum = scores.max(-1).values
            weights = (scores - maximum[:, None]).exp()
            outputs.append(
                (weights @ key[selected, 0].float()) / weights.sum(-1)[:, None]
            )
            maxima.append(maximum)
            sums.append(weights.sum(-1))
            start = end
        return (
            torch.stack(outputs).to(query.dtype),
            torch.stack(maxima)[None],
            torch.stack(sums)[None],
        )

    def test_selected_records_preserve_signed_latent_rope_and_fp32_scales(self):
        for rope_dim in (0, 64):
            rows = (
                self.rows
                if rope_dim
                else torch.cat((self.rows[:, :512], self.rows[:, 640:]), dim=-1)
            )
            for loc in (torch.tensor([7, 0, 4, 7]), torch.empty(0, dtype=torch.long)):
                with self.subTest(rope_dim=rope_dim, loc=loc):
                    key, rope = dequantize_dsa_int8_kv(rows[loc], 512, rope_dim)
                    torch.testing.assert_close(
                        key[:, 0], self.latent[loc], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        rope[:, 0], self.rope[loc, :rope_dim], atol=0, rtol=0
                    )
                    self.assertTrue(key.is_contiguous() and rope.is_contiguous())

    def test_pool_prefix_read_uses_physical_rows_and_layer_override(self):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool.dtype = pool.store_dtype = torch.int8
        pool.dsa_kv_cache_store_c8 = True
        pool.kv_cache_dim, pool.kv_lora_rank, pool.qk_rope_head_dim = 656, 512, 64
        pool.start_layer = 3
        pool.layer_transfer_counter = None
        pool.k_buffer = [torch.zeros_like(self.cache), self.cache]
        pool.v_buffer = [self.cache[..., :0], self.cache[..., :0]]
        loc = torch.tensor([29, 1, 12])
        key, rope = pool.get_mla_kv_buffer(
            SimpleNamespace(layer_id=3), loc, layer_id_override=4
        )
        torch.testing.assert_close(key[:, 0], self.latent[loc], atol=0, rtol=0)
        torch.testing.assert_close(rope[:, 0], self.rope[loc], atol=0, rtol=0)

    def test_decode_verify_and_short_extend_match_physical_page_reference(self):
        topk = torch.tensor(
            [[5, -1, 0], [1, 7, 4], [-1, -1, -1], [0, -1, 6]], dtype=torch.int32
        )
        md = SimpleNamespace(
            dcp_block_tables=torch.tensor([[3, 1], [6, 2], [5, 4], [1, 7]]),
            dcp_seq_lens=torch.tensor([6, 5, 0, 8]),
            dcp_spec_block_tables=torch.tensor([[2, 6], [1, 5], [4, 7], [6, 3]]),
            dcp_spec_seq_lens=torch.tensor([1, 5, 0, 7]),
        )
        for mode in ("decode", "verify", "extend"):
            with self.subTest(mode=mode):
                query_lens = torch.tensor(
                    [2, 4] if mode == "extend" else [1, 2, 3, 4], dtype=torch.int32
                )
                quant = MagicMock(
                    side_effect=AssertionError("INT8 DCP must use BF16 attention")
                )
                with patch.object(
                    _dsa_dcp, "sparse_flash_attention", side_effect=self._attention
                ):
                    out, lse = forward_dcp_sparse_attention(
                        q_nope=self.query,
                        q_rope=self.query_rope,
                        k_nope=self.cache,
                        k_rope=self.cache[..., :0],
                        topk_indices=topk[:, None],
                        actual_seq_lengths_query=query_lens,
                        forward_metadata=md,
                        forward_batch=SimpleNamespace(
                            forward_mode=_Mode(mode == "verify")
                        ),
                        speculative_num_draft_tokens=2 if mode == "verify" else None,
                        scaling=0.1,
                        fp8_attention=quant,
                    )
                quant.assert_not_called()
                tables = (
                    md.dcp_spec_block_tables
                    if mode == "verify"
                    else md.dcp_block_tables
                )
                lengths = md.dcp_spec_seq_lens if mode == "verify" else md.dcp_seq_lens
                for i in range(4):
                    request = int(torch.searchsorted(query_lens, i, right=True))
                    selected = [int(x) for x in topk[i] if 0 <= x < lengths[request]]
                    if not selected:
                        self.assertFalse(out[i].any())
                        self.assertTrue(torch.isneginf(lse[i]).all())
                        continue
                    physical = [
                        int(tables[request, x // 4]) * 4 + x % 4 for x in selected
                    ]
                    scores = (
                        self.query[i].float() @ self.latent[physical].float().T
                        + self.query_rope[i].float() @ self.rope[physical].float().T
                    ) * 0.1
                    expected = scores.softmax(-1) @ self.latent[physical].float()
                    torch.testing.assert_close(out[i], expected.bfloat16())
                    torch.testing.assert_close(lse[i], scores.logsumexp(-1))

    def test_two_rank_lse_merge_matches_unsplit_attention(self):
        topk = torch.tensor([[[0, 6, 9, 15, 20, 27, 30, -1]]], dtype=torch.int32)
        partials, lses = [], []
        for rank in range(2):
            owned = [p for p in range(32) if (p // 4) % 2 == rank]
            cache = self.rows[owned].reshape(4, 4, 1, 656)
            md = SimpleNamespace(
                dcp_block_tables=torch.arange(4).view(1, 4),
                dcp_seq_lens=torch.tensor([16]),
            )
            with patch.object(
                _dsa_dcp, "sparse_flash_attention", side_effect=self._attention
            ):
                out, lse = forward_dcp_sparse_attention(
                    q_nope=self.query[:1],
                    q_rope=self.query_rope[:1],
                    k_nope=cache,
                    k_rope=cache[..., :0],
                    topk_indices=remap_dcp_sparse_indices(
                        topk, 2, rank, interleave_size=4
                    ),
                    actual_seq_lengths_query=torch.tensor([1], dtype=torch.int32),
                    forward_metadata=md,
                    forward_batch=SimpleNamespace(forward_mode=_Mode(False)),
                    speculative_num_draft_tokens=None,
                    scaling=0.1,
                )
            partials.append(out.float())
            lses.append(lse)
        merged = (torch.stack(lses).softmax(0)[..., None] * torch.stack(partials)).sum(
            0
        )
        selected = topk[0, 0, :-1]
        scores = (
            self.query[0].float() @ self.latent[selected].float().T
            + self.query_rope[0].float() @ self.rope[selected].float().T
        ) * 0.1
        expected = scores.softmax(-1) @ self.latent[selected].float()
        torch.testing.assert_close(merged[0], expected, atol=0.004, rtol=0.004)

    def test_empty_rope0_rank_needs_no_tensor_to_host_branch(self):
        rows = torch.cat((self.rows[:, :512], self.rows[:, 640:]), dim=-1)
        with (
            patch.object(
                _dsa_dcp, "sparse_flash_attention", side_effect=self._attention
            ),
            patch.object(
                torch.Tensor,
                "__bool__",
                side_effect=AssertionError("device-to-host branch"),
            ),
        ):
            out, lse = forward_dcp_sparse_attention(
                q_nope=self.query,
                q_rope=self.query_rope[..., :0],
                k_nope=rows.reshape(8, 4, 1, 528),
                k_rope=None,
                topk_indices=torch.full((4, 1, 8), -1, dtype=torch.int32),
                actual_seq_lengths_query=torch.arange(1, 5, dtype=torch.int32),
                forward_metadata=SimpleNamespace(
                    dcp_block_tables=torch.zeros(4, 1, dtype=torch.int32),
                    dcp_seq_lens=torch.zeros(4, dtype=torch.int32),
                ),
                forward_batch=SimpleNamespace(forward_mode=_Mode(False)),
                speculative_num_draft_tokens=None,
                scaling=0.1,
            )
        self.assertFalse(out.any())
        self.assertTrue(torch.isneginf(lse).all())

    def test_zero_query_or_zero_topk_returns_empty_partial(self):
        for count, width in ((0, 8), (4, 0)):
            with (
                self.subTest(count=count, width=width),
                patch.object(_dsa_dcp, "sparse_flash_attention") as kernel,
            ):
                out, lse = forward_dcp_sparse_attention(
                    q_nope=self.query[:count],
                    q_rope=self.query_rope[:count],
                    k_nope=self.cache,
                    k_rope=None,
                    topk_indices=torch.empty(count, 1, width, dtype=torch.int32),
                    actual_seq_lengths_query=torch.arange(
                        1, count + 1, dtype=torch.int32
                    ),
                    forward_metadata=SimpleNamespace(
                        dcp_block_tables=torch.zeros(count, 1, dtype=torch.int32),
                        dcp_seq_lens=torch.zeros(count, dtype=torch.int32),
                    ),
                    forward_batch=SimpleNamespace(forward_mode=_Mode(False)),
                    speculative_num_draft_tokens=None,
                    scaling=0.1,
                )
                self.assertEqual(out.shape, self.query[:count].shape)
                self.assertFalse(out.any())
                self.assertTrue(torch.isneginf(lse).all())
                kernel.assert_not_called()

    @unittest.skipUnless(_real_is_npu(), "Ascend NPU required")
    def test_real_npu_partial_matches_cpu_reference(self):
        """Exercise INT8 dequantization and the BF16 LSE kernel on the device."""
        topk = torch.full((4, 1, 2048), -1, dtype=torch.int32)
        topk[:, 0, :3] = torch.tensor([[5, -1, 0], [1, 7, 4], [-1, -1, -1], [0, -1, 6]])
        tables = torch.tensor([[3, 1], [6, 2], [5, 4], [1, 7]], dtype=torch.int32)
        lengths = torch.tensor([6, 5, 0, 8], dtype=torch.int32)

        def run(device):
            return forward_dcp_sparse_attention(
                q_nope=self.query.to(device),
                q_rope=self.query_rope.to(device),
                k_nope=self.cache.to(device),
                k_rope=None,
                topk_indices=topk.to(device),
                actual_seq_lengths_query=torch.arange(
                    1, 5, dtype=torch.int32, device=device
                ),
                forward_metadata=SimpleNamespace(
                    dcp_block_tables=tables.to(device), dcp_seq_lens=lengths.to(device)
                ),
                forward_batch=SimpleNamespace(forward_mode=_Mode(False)),
                speculative_num_draft_tokens=None,
                scaling=0.1,
            )

        with patch.object(
            _dsa_dcp, "sparse_flash_attention", side_effect=self._attention
        ):
            expected_out, expected_lse = run("cpu")
        out, lse = run("npu")
        torch.testing.assert_close(out.cpu(), expected_out, atol=0.01, rtol=0.02)
        torch.testing.assert_close(lse.cpu(), expected_lse, atol=0.01, rtol=0.01)


class TestNpuDcpBufferAndLseHelpers(CustomTestCase):
    def test_retraction_indices_map_target_kv_to_rank_local_slots(self):
        pool = SimpleNamespace(dcp_size=4, dcp_rank=2, page_size=2)
        indices = torch.tensor([0, 1, 2, 4, 5, 6, 7, 10, 12, 13, 14], dtype=torch.int64)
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

    def test_pd_exports_attention_kv_and_replicated_indexer_state(self):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool.use_combined_kv_buffer = False
        # Match the pool's stacked [layer, page, token, head, dim] tensors.
        pool.k_buffer = torch.empty(2, 4, 8, 1, 2, dtype=torch.float32)
        pool.v_buffer = torch.empty(2, 4, 8, 1, 1, dtype=torch.float32)
        pool.dcp_size = 4
        pool.dsa_kv_cache_store_c8 = False
        pool.index_head_dim = 2
        pool.page_size = 8
        pool.index_page_size = 8
        pool.index_k_buffer = torch.empty(2, 4, 8, 1, 2, dtype=torch.float32)
        pool.index_k_scale_buffer = torch.empty(2, 4, 8, 1, dtype=torch.float32)
        pool.start_layer = 0
        pool.layer_num = 2
        pool.indexer_layer_ids = (0, 1)

        buffers = list(pool.k_buffer) + list(pool.v_buffer)
        state_buffers = list(pool.index_k_buffer) + list(pool.index_k_scale_buffer)
        for is_draft in (False, True):
            with self.subTest(is_draft=is_draft):
                pool.is_draft_worker = is_draft
                ptrs, lens, item_lens = pool.get_contiguous_buf_infos()
                self.assertEqual(ptrs, [buffer.data_ptr() for buffer in buffers])
                self.assertEqual(lens, [buffer.nbytes for buffer in buffers])
                # Eight float32 tokens per page: latent=64 B, RoPE=32 B.
                self.assertEqual(
                    item_lens, [256, 256, 128, 128] if is_draft else [64, 64, 32, 32]
                )
                state_ptrs, _, state_item_lens = pool.get_state_buf_infos()
                self.assertEqual(
                    state_ptrs, [buffer.data_ptr() for buffer in state_buffers]
                )
                self.assertEqual(state_item_lens, [64, 64, 32, 32])
                self.assertTrue(set(ptrs).isdisjoint(state_ptrs))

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

        with patch(
            "sglang.srt.layers.dcp.comm.attention_update", fake_update, create=True
        ):
            got = cp_lse_ag_out_rs_mla_npu(out, lse, group)
        self.assertEqual(updates, [(2, 2)])
        self.assertEqual(group.calls[0][0], group.calls[0][1])
        self.assertEqual(got.shape, (2, 2, 3))
        self.assertEqual(got.dtype, out.dtype)


if __name__ == "__main__":
    unittest.main()
