"""CPU unit test for the NPU DCP extend-gather plan.

Pins ``plan_dcp_extend_gather`` (``hardware_backend/npu/dcp_extend_gather.py``). Under DCP each rank
holds a 1/dcp_size share of every request's prefix KV, in runs of
``interleave`` positions. At extend the NPU path all-gathers those shares piece
by piece -- a piece's scratch is its gathered rows, then this chunk's own KV for
the requests that end in it -- and writes each piece into its place in the
output with one ``index_select``. The plan is the pieces and their indices.

A wrong entry puts real KV at the wrong position, and attention reads it without
complaint -- output stays fluent and stops following the prompt. So the test
builds every rank's share from a known KV, lays each piece out the way
``all_gather_into_tensor`` does (rank 0's rows, then rank 1's, ...), fills
padding and the output with NaN, and requires the result to equal the
position-ordered KV exactly. A pad row, a neighbour's row or a row no piece
wrote cannot pass.

Usage:
    python -m pytest test_dcp_extend_gather_plan.py -v
    python test_dcp_extend_gather_plan.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.arg_groups import overrides as arg_overrides
from sglang.srt.arg_groups.attention_hook import _check_ascend_gqa_dcp
from sglang.srt.hardware_backend.npu import dcp_extend_gather
from sglang.srt.hardware_backend.npu.attention.dcp_metadata import (
    build_gqa_dcp_extend_layout,
)
from sglang.srt.hardware_backend.npu.attention.gqa_dcp import prepare_gqa_dcp_metadata
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    DCP_EXTEND_QUERY_GATHER_MAX_TOKENS,
    build_dcp_extend_gather_plan,
    dcp_extend_crop_free,
    dcp_extend_gather_buffer,
    dcp_extend_gathers_kv,
    plan_dcp_extend_gather,
)
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.layers.dcp.layout import (
    dcp_local_row,
    filter_dcp_local_chunk_kv_indices,
    localize_dcp_indices,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestAscendGQADCPValidation(CustomTestCase):
    @staticmethod
    def _server_args(**overrides):
        attrs = dict(
            attention_backend="ascend",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            nnodes=1,
            pp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            tp_size=8,
            dcp_size=2,
            speculative_algorithm=None,
            dllm_algorithm=None,
            disaggregation_mode="null",
            enable_hierarchical_cache=False,
            enable_unified_memory=False,
            dcp_comm_backend="a2a",
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    @staticmethod
    def _model_config(**overrides):
        attrs = dict(
            get_total_num_kv_heads=lambda: 2,
            head_dim=256,
            v_head_dim=256,
            is_encoder_decoder=False,
            sliding_window_size=None,
            attention_chunk_size=None,
            hf_text_config=SimpleNamespace(is_causal=True),
            hf_config=SimpleNamespace(is_causal=True),
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    def test_accepts_causal_gqa_with_a2a(self):
        _check_ascend_gqa_dcp(self._server_args(), self._model_config())

    def test_rejects_noncausal_attention(self):
        for model_config in (
            self._model_config(hf_text_config=SimpleNamespace(is_causal=False)),
            self._model_config(hf_config=SimpleNamespace(is_causal=False)),
        ):
            with self.subTest(model_config=model_config):
                with self.assertRaisesRegex(ValueError, "causal attention"):
                    _check_ascend_gqa_dcp(self._server_args(), model_config)

    def test_rejects_dllm(self):
        with self.assertRaisesRegex(ValueError, "causal attention"):
            _check_ascend_gqa_dcp(
                self._server_args(dllm_algorithm="LowConfidence"),
                self._model_config(),
            )

    def test_rejects_explicit_ag_rs_comm_backend(self):
        with self.assertRaisesRegex(ValueError, "--dcp-comm-backend a2a"):
            _check_ascend_gqa_dcp(
                self._server_args(dcp_comm_backend="ag_rs"),
                self._model_config(),
            )

    def test_comm_backend_default_selects_a2a_for_ascend_gqa_only(self):
        platform = SimpleNamespace(
            is_cuda=False, is_hip=False, is_xpu=False, is_npu=True
        )
        view = self._server_args(dcp_comm_backend=None)
        with (
            patch.object(arg_overrides, "get_platform", return_value=platform),
            patch.object(arg_overrides, "is_fi_a2a_supported", return_value=False),
            patch.object(arg_overrides, "use_mla_backend", return_value=False),
        ):
            self.assertEqual(
                arg_overrides._dcp_comm_backend_default(view),
                {"dcp_comm_backend": "a2a"},
            )
        with (
            patch.object(arg_overrides, "get_platform", return_value=platform),
            patch.object(arg_overrides, "is_fi_a2a_supported", return_value=False),
            patch.object(arg_overrides, "use_mla_backend", return_value=True),
        ):
            self.assertEqual(
                arg_overrides._dcp_comm_backend_default(view),
                {"dcp_comm_backend": "ag_rs"},
            )


class TestGQADecodeMetadata(CustomTestCase):
    def test_empty_local_shards(self):
        page_size = 128
        dcp_size, dcp_rank = 2, 1
        page_stride = page_size * dcp_size
        # Two allocator pages per request, each spanning both ranks.
        page_ids = torch.tensor([[4, 7], [3, 8], [2, 6]])
        req_to_token = page_ids[..., None] * page_stride + torch.arange(page_stride)
        req_to_token = req_to_token.flatten(1)
        req_to_token[2, page_size:] = 0
        backend = SimpleNamespace(
            page_size=page_size,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            req_to_token=req_to_token,
        )
        req_pool_indices = torch.tensor([2, 0])
        for lengths, local_lens, block_table, empty_shards in (
            ([1, 128], [0, 0], [[2], [4]], [True, True]),
            ([128, 385], [0, 129], [[2, 0], [4, 7]], [True, False]),
        ):
            with self.subTest(lengths=lengths):
                seq_lens = torch.tensor(lengths)
                cache_locs = localize_dcp_indices(
                    req_to_token[req_pool_indices, seq_lens - 1],
                    dcp_size,
                    dcp_rank,
                    page_size,
                )
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(
                        is_decode=lambda: True, is_extend=lambda: False
                    ),
                    out_cache_loc=cache_locs,
                    seq_lens=seq_lens,
                    seq_lens_cpu=seq_lens,
                    req_pool_indices=req_pool_indices,
                )
                meta = prepare_gqa_dcp_metadata(backend, batch)
                self.assertEqual(meta.local_lens, local_lens)
                torch.testing.assert_close(
                    meta.block_table, torch.tensor(block_table, dtype=torch.int32)
                )
                torch.testing.assert_close(
                    meta.empty_shards, torch.tensor(empty_shards)
                )


class TestGQAPagedExtendLayout(CustomTestCase):
    def test_uneven_request_lengths_round_trip_through_page_table(self):
        page_size = 128
        lengths = [127, 0, 129, 257]
        table, rows, capacity = build_gqa_dcp_extend_layout(lengths, page_size)
        self.assertEqual(table.dtype, torch.int32)
        self.assertEqual(capacity, 6 * page_size)
        original = torch.arange(sum(lengths))
        packed = torch.full((capacity,), -1).index_copy_(0, rows, original)
        for request, (length, tokens) in enumerate(
            zip(lengths, original.split(lengths))
        ):
            page_count = (length + page_size - 1) // page_size
            pages = table[request, :page_count]
            physical = (pages[:, None] * page_size + torch.arange(page_size)).flatten()
            torch.testing.assert_close(packed[physical[:length]], tokens)
        self.assertEqual(int((packed < 0).sum()), capacity - sum(lengths))

    def test_cache_writes_ignore_mlp_sync_padding_and_non_owners(self):
        for extend_lens, real_owned_rows in (
            ([127], torch.arange(127)),
            ([129, 124], torch.cat((torch.arange(128), torch.arange(129, 253)))),
        ):
            with self.subTest(extend_lens=extend_lens):
                num_tokens = sum(extend_lens)
                cache_locs = torch.zeros((num_tokens + 7) // 8 * 8, dtype=torch.long)
                cache_locs[:num_tokens] = -1
                cache_locs[real_owned_rows] = real_owned_rows + 1
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(
                        is_decode=lambda: False, is_extend=lambda: True
                    ),
                    out_cache_loc=cache_locs,
                    extend_prefix_lens_cpu=[0] * len(extend_lens),
                    extend_seq_lens_cpu=extend_lens,
                    req_pool_indices=torch.arange(len(extend_lens)),
                )
                meta = prepare_gqa_dcp_metadata(SimpleNamespace(page_size=128), batch)
                torch.testing.assert_close(meta.write_rows, real_owned_rows)
                torch.testing.assert_close(meta.write_locs, real_owned_rows + 1)


DCP_SIZES = [1, 2, 3, 4, 16]
# 1 is the round-robin rule; NPU serves at its page size.
INTERLEAVES = [1, 4, 128]
DIM = 3
# The SGLANG_NPU_DCP_EXTEND_GATHER_PIECE_ROWS default the NPU path serves with.
SERVED_PIECE_ROWS = 1 << 18
# From a cut at every local row up to the served budget, where every case
# below fits in one piece.
PIECE_ROWS = [1, 5, 16, 64, 4096, SERVED_PIECE_ROWS]

# (prefix_lens, extend_lens). The first rows are what a prefix-cache hit and a
# chunked prefill produce -- page-aligned prefixes -- and the rest are the
# general case the plan still has to get right.
CASES = [
    ([0], [7]),
    ([16], [5]),
    ([2048 * 3], [1558]),
    ([16384, 32768], [16384, 1]),
    ([5], [3]),
    ([1], [1]),
    ([33, 0, 48, 7], [1, 9, 16, 2]),
    ([48, 5], [0, 3]),
    ([0, 0], [4, 4]),
    ([300, 2048 + 77], [5, 6]),
]


def _owned(prefix_len, dcp_size, rank, interleave):
    """The positions of one prefix a rank holds, walked one by one."""
    return [p for p in range(prefix_len) if (p // interleave) % dcp_size == rank]


def _combinations():
    for prefix_lens, extend_lens in CASES:
        for dcp_size in DCP_SIZES:
            for interleave in INTERLEAVES:
                for piece_rows in PIECE_ROWS:
                    # Thousands of one-row pieces test nothing a few hundred do not.
                    if sum(prefix_lens) <= 256 * piece_rows:
                        yield prefix_lens, extend_lens, dcp_size, piece_rows, interleave


def _gather(prefix_lens, extend_lens, dcp_size, piece_rows, interleave, seed=0):
    """Run the plan against a simulated all-gather. Returns (out, expected, plans)."""
    g = torch.Generator().manual_seed(seed)
    prefixes = [torch.randn(p, 1, DIM, generator=g) for p in prefix_lens]
    extends = [torch.randn(e, 1, DIM, generator=g) for e in extend_lens]
    plans = [
        plan_dcp_extend_gather(
            prefix_lens, extend_lens, dcp_size, rank, piece_rows, interleave
        )
        for rank in range(dcp_size)
    ]

    sends = []
    for rank, plan in enumerate(plans):
        local = [kv[_owned(kv.shape[0], dcp_size, rank, interleave)] for kv in prefixes]
        send = torch.full((plan.send_rows, 1, DIM), float("nan"))
        dst = 0
        for shard, local_len, padded_len in zip(
            local, plan.local_lens, plan.padded_lens
        ):
            assert shard.shape[0] == local_len, (shard.shape[0], local_len)
            send[dst : dst + local_len] = shard
            dst += padded_len
        sends.append(send)

    own = torch.cat(extends)
    expected = torch.cat([torch.cat([p, e]) for p, e in zip(prefixes, extends)])
    out = torch.full_like(expected, float("nan"))
    for piece in plans[0].pieces:
        gathered = [send[piece.send_start : piece.send_end] for send in sends]
        scratch = torch.cat(gathered + [own[piece.extend_start : piece.extend_end]])
        out[piece.out_start : piece.out_end] = scratch.index_select(0, piece.index)
    return out, expected, plans


class TestDcpExtendGatherPlan(CustomTestCase):
    def test_the_pieces_rebuild_every_request_in_position_order(self):
        for args in _combinations():
            with self.subTest(args=args):
                out, expected, _ = _gather(*args)
                self.assertTrue(torch.equal(out, expected))

    def test_every_rank_plans_the_same_collectives(self):
        # all_gather_into_tensor needs equal sends on every rank, and every rank
        # must run the same collectives in the same order.
        for args in _combinations():
            _, _, plans = _gather(*args)
            for plan in plans[1:]:
                self.assertEqual(plan.send_rows, plans[0].send_rows)
                self.assertEqual(len(plan.pieces), len(plans[0].pieces))
                for piece, first in zip(plan.pieces, plans[0].pieces):
                    self.assertEqual(piece[:6], first[:6])
                    self.assertTrue(torch.equal(piece.index, first.index))

    def test_the_pieces_tile_the_sends_the_extends_and_the_output(self):
        for prefix_lens, extend_lens, dcp_size, piece_rows, b in _combinations():
            plan = plan_dcp_extend_gather(
                prefix_lens, extend_lens, dcp_size, 0, piece_rows, b
            )
            send = extend = out = 0
            for piece in plan.pieces:
                self.assertEqual(
                    (piece.send_start, piece.extend_start, piece.out_start),
                    (send, extend, out),
                )
                send, extend, out = piece.send_end, piece.extend_end, piece.out_end
                self.assertLessEqual(
                    piece.send_end - piece.send_start, max(b, piece_rows // dcp_size)
                )
                self.assertEqual(piece.index.numel(), piece.out_end - piece.out_start)
                self.assertGreaterEqual(int(piece.index.min()), 0)
                self.assertLess(int(piece.index.max()), piece.scratch_rows)
            self.assertEqual(
                (send, extend, out),
                (plan.send_rows, sum(extend_lens), sum(prefix_lens) + sum(extend_lens)),
            )


class TestDcpLocalChunkOffsetsAtInterleaveOne(CustomTestCase):
    """The interleaved filter's offsets, run at interleave 1, must select what
    the round-robin slice selects -- including chunks that start mid-cycle."""

    def test_matches_the_round_robin_slice(self):
        starts_cases = [[0], [5], [0, 3, 17], [1, 1, 1, 1], [33, 0, 48, 7]]
        for (prefix_lens, _), starts in zip(CASES * 2, starts_cases * 4):
            starts = (starts * len(prefix_lens))[: len(prefix_lens)]
            kv = torch.arange(sum(prefix_lens), dtype=torch.int64)
            for dcp_size in DCP_SIZES[1:]:
                for rank in range(dcp_size):
                    with rc.get_parallel().override(
                        dcp_enabled=True, dcp_size=dcp_size, dcp_rank=rank
                    ):
                        expected = filter_dcp_local_chunk_kv_indices(
                            kv, torch.tensor(starts), torch.tensor(prefix_lens)
                        )
                    offsets = dcp_layout._dcp_local_chunk_offsets(
                        starts, prefix_lens, dcp_size, rank, 1
                    )
                    self.assertEqual(
                        kv[offsets].tolist(),
                        expected.tolist(),
                        (prefix_lens, starts, dcp_size, rank),
                    )


class TestDcpLocalPrefixRows(CustomTestCase):
    """The planner's read of this rank's prefix rows -- the chunk filter, then
    ``dcp_local_row`` -- must land on the rows the pool's write put them in
    (``localize_dcp_indices``), in the order the gather plan expects. Selection
    is by position and mapping by slot, so an off-by-one reads real KV of the
    wrong position: right shapes, fluent output that stops following the prompt.

    Each rank's pool is written through the write mapping, slots come from
    widened allocator pages handed out in shuffled order, and every row read
    must carry the tag of the position it was planned for."""

    def test_every_rank_reads_back_what_the_write_stored(self):
        g = torch.Generator().manual_seed(0)
        for prefix_lens, _ in CASES:
            for dcp_size in DCP_SIZES:
                for interleave in INTERLEAVES:
                    page = dcp_size * interleave
                    pages = [-(-p // page) for p in prefix_lens]
                    order = torch.randperm(sum(pages), generator=g)
                    slots, used = [], 0
                    for prefix_len, n in zip(prefix_lens, pages):
                        pos = torch.arange(prefix_len)
                        table = order[used : used + n]
                        slots.append(table[pos // page] * page + pos % page)
                        used += n
                    slots = torch.cat(slots)
                    # Tag = offset into the concatenated prefixes, + 1 so a row
                    # that was never written (NaN) or a zero cannot pass.
                    tags = torch.arange(1, slots.numel() + 1, dtype=torch.float64)
                    for rank in range(dcp_size):
                        with self.subTest(
                            prefix_lens=prefix_lens,
                            dcp_size=dcp_size,
                            interleave=interleave,
                            rank=rank,
                        ):
                            pool = torch.full(
                                (sum(pages) * interleave,),
                                float("nan"),
                                dtype=torch.float64,
                            )
                            loc = localize_dcp_indices(
                                slots, dcp_size, rank, interleave
                            )
                            pool[loc[loc >= 0]] = tags[loc >= 0]
                            with rc.get_parallel().override(
                                dcp_enabled=dcp_size > 1,
                                dcp_size=dcp_size,
                                dcp_rank=rank,
                            ):
                                owned_slots = filter_dcp_local_chunk_kv_indices(
                                    slots,
                                    torch.zeros(len(prefix_lens), dtype=torch.int64),
                                    torch.tensor(prefix_lens),
                                    interleave_size=interleave,
                                )
                            rows = dcp_local_row(owned_slots, dcp_size, interleave)
                            owned, offset = [], 0
                            for p in prefix_lens:
                                owned += [
                                    offset + x
                                    for x in _owned(p, dcp_size, rank, interleave)
                                ]
                                offset += p
                            self.assertTrue(torch.equal(pool[rows], tags[owned]))


class TestDcpExtendGathersKv(CustomTestCase):
    """The per-forward choice between gathering the query and gathering the
    prefix KV. GLM-5.2's dims put the byte crossover at exactly prefix / 178;
    a tail past the query gather's memory cap gathers the KV regardless."""

    GLM52 = dict(num_heads=64, kv_lora_rank=512, qk_rope_head_dim=64, kv_elem_size=2)

    def test_the_crossover_is_prefix_over_178_and_a_tie_gathers_kv(self):
        self.assertTrue(dcp_extend_gathers_kv([178_000], [1000], **self.GLM52))
        self.assertFalse(dcp_extend_gathers_kv([178_000], [999], **self.GLM52))

    def test_it_sums_over_the_batch(self):
        self.assertTrue(dcp_extend_gathers_kv([89_000] * 2, [500, 500], **self.GLM52))
        self.assertFalse(dcp_extend_gathers_kv([89_000] * 2, [500, 499], **self.GLM52))

    def test_a_long_tail_gathers_kv_whatever_the_bytes(self):
        # Three long-prefix requests in one chunk favour the query by bytes, but
        # its fp32 merge does not fit beside them.
        prefix = [178 * (DCP_EXTEND_QUERY_GATHER_MAX_TOKENS + 1)] * 3
        tail = [DCP_EXTEND_QUERY_GATHER_MAX_TOKENS]
        self.assertFalse(dcp_extend_gathers_kv(prefix, tail, **self.GLM52))
        tail = [DCP_EXTEND_QUERY_GATHER_MAX_TOKENS + 1]
        self.assertTrue(dcp_extend_gathers_kv(prefix, tail, **self.GLM52))


class TestBuildDcpExtendGatherPlanDecides(CustomTestCase):
    """``build_dcp_extend_gather_plan`` is the one place a forward picks the KV
    gather; every layer only tests its result for None. Target verify and DSA
    prefill CP must get None, and a target-verify batch may carry no
    ``extend_seq_lens_cpu``, so planning one anyway crashes metadata init."""

    def _batch(self, *, extend=True, target_verify=False, extend_lens=(3,)):
        mode = SimpleNamespace(
            is_extend=lambda: extend,
            is_target_verify=lambda: target_verify,
            is_context_parallel_extend=lambda: False,
        )
        return SimpleNamespace(
            forward_mode=mode,
            attn_cp_metadata=None,
            attn_dcp_metadata=None,
            extend_prefix_lens_cpu=[16],
            extend_seq_lens_cpu=None if extend_lens is None else list(extend_lens),
        )

    def _build(self, batch, prefill_cp=False):
        # dsa_use_prefill_cp reads server-wide CP state no CPU test sets up.
        with (
            rc.get_parallel().override(dcp_enabled=True, dcp_size=2, dcp_rank=0),
            patch.object(
                dcp_extend_gather, "dsa_use_prefill_cp", return_value=prefill_cp
            ),
        ):
            return build_dcp_extend_gather_plan(
                batch, interleave_size=4, device=torch.device("cpu")
            )

    def test_a_plain_extend_gets_a_plan(self):
        self.assertIsNotNone(self._build(self._batch()))

    def test_target_verify_gets_none_without_reading_extend_lens(self):
        batch = self._batch(target_verify=True, extend_lens=None)
        self.assertIsNone(self._build(batch))

    def test_a_forward_that_is_not_an_extend_gets_none(self):
        self.assertIsNone(self._build(self._batch(extend=False, extend_lens=None)))

    def test_dsa_prefill_cp_gets_none(self):
        self.assertIsNone(self._build(self._batch(), prefill_cp=True))


class TestDcpExtendCropFree(CustomTestCase):
    """When every prefix reaches ``index_topk`` the top-k can no longer take a
    future key, so the gathered-KV operator may drop its causal crop
    (sparse_mode 0). One prefix token short and the crop is the only thing
    keeping the result causal -- a wrong True here is a silent accuracy bug,
    not a crash."""

    def test_every_prefix_at_index_topk_is_crop_free(self):
        # Boundary: prefix 2047 puts the first extend token at position 2047,
        # which already reaches the 2048-key top-k, so no future key is ever
        # reachable and the crop is redundant.
        self.assertTrue(dcp_extend_crop_free([2047, 4096], 2048))

    def test_a_prefix_under_index_topk_keeps_the_crop(self):
        self.assertFalse(dcp_extend_crop_free([2046, 4096], 2048))
        # A prefix-less request still attends within its own extend tokens, and
        # under index_topk the top-k takes them all: the crop stays.
        self.assertFalse(dcp_extend_crop_free([0, 4096], 2048))

    def test_no_indexer_means_no_crop_free(self):
        self.assertFalse(dcp_extend_crop_free([4096], None))


class TestDcpExtendGatherBuffer(CustomTestCase):
    """Pins ``dcp_extend_gather_buffer``, the reuse the gather allocates from.

    The failure that reuse introduces is aliasing: two tensors that must differ
    handed the same storage writes one over the other, and attention then reads
    real KV from the wrong place, which a model answers fluently and off-prompt
    rather than crashing.
    """

    def setUp(self):
        super().setUp()
        dcp_extend_gather._dcp_extend_gather_buffers.clear()
        self.addCleanup(dcp_extend_gather._dcp_extend_gather_buffers.clear)
        # Only dtype, device and the trailing shape are read off the reference.
        self.ref = torch.empty((0, 4), dtype=torch.float32)

    def test_two_names_with_identical_shapes_get_different_storage(self):
        latent = dcp_extend_gather_buffer("latent", self.ref, 8)
        rope = dcp_extend_gather_buffer("rope", self.ref, 8)
        self.assertNotEqual(latent.data_ptr(), rope.data_ptr())


if __name__ == "__main__":
    unittest.main()
