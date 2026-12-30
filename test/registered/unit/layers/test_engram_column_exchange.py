"""CPU checks for fixed-size Engram column exchanges."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers import engram
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Group:
    def __init__(self, exchanges):
        self.exchanges = list(exchanges)

    def all_to_all_single(self, output, input_):
        sent, received = self.exchanges.pop(0)
        torch.testing.assert_close(input_, sent, rtol=0, atol=0)
        output.copy_(received)


class TestEngramColumnExchange(unittest.TestCase):
    def setUp(self):
        config = engram.EngramConfig(lookup=engram.EngramLookup.ALL_REDUCE)
        self.parallel = SimpleNamespace(attn_dp_size=8, tp_size=8, tp_rank=0)
        self.batch = SimpleNamespace(
            is_extend_in_batch=True,
            dp_padding_mode=engram.DpPaddingMode.SUM_LEN,
            original_global_num_tokens_cpu=[5] * 8,
            global_num_tokens_padded_cpu=[5] * 8,
        )
        self.enterContext(
            patch.object(engram, "get_parallel", return_value=self.parallel)
        )
        self.enterContext(
            patch.object(engram, "world_dp_gather_enabled", return_value=False)
        )
        self.enterContext(patch.object(engram, "_get_model_ops", return_value=None))
        with (
            patch.object(engram, "resolve_engram_config", return_value=config),
            patch.object(
                engram, "_engram_column_exchange_phase", return_value="prefill"
            ),
        ):
            self.embed = engram.EngramEmbedding(
                num_embeddings=24, dim=4, layer_id=0, column_bounds=tuple(range(25))
            )

    def test_request_and_reply_layout_matches_reference(self):
        for rows in (1, 5):
            with self.subTest(rows=rows):
                self.batch.original_global_num_tokens_cpu = [rows] * self.embed.tp_size
                self.batch.global_num_tokens_padded_cpu = [rows] * self.embed.tp_size
                self._check_request_and_reply_layout(rows)

    def _check_request_and_reply_layout(self, rows):
        world, cols = self.embed.tp_size, self.embed._cols_per_rank
        # Each column has a disjoint ID range and each source sends distinct rows.
        ids = torch.arange(world * rows).reshape(world, rows, 1) + torch.arange(
            world * cols
        ) * (world * rows)
        dim = self.embed.dim
        table = (
            torch.arange(world * rows * world * cols * dim).view(-1, dim) % 509
        ).to(torch.bfloat16)
        table[0, 0] = -0.0
        rank_owners = torch.arange(world).reshape(-1, 1, 1, 1, 1)
        from_owner = ids[None, ..., None] // (cols * world * rows) == rank_owners
        # Reference behavior is a sparse local lookup followed by reduction.
        expected = torch.where(from_owner, table[ids], 0.0).sum(dim=0)
        shards = [slice(i * cols, (i + 1) * cols) for i in range(world)]

        for rank in range(world):
            with self.subTest(rank=rank):
                local_ids = ids[rank]
                ids_for_owner = torch.cat(
                    [ids[source, :, shards[rank]] for source in range(world)]
                )
                group = _Group(
                    [
                        (
                            torch.cat(
                                [local_ids[:, part] for part in shards]
                            ).flatten(),
                            ids_for_owner.flatten(),
                        ),
                        (
                            (table[ids_for_owner] + 0.0).flatten(),
                            torch.cat(
                                [expected[rank, :, part] for part in shards]
                            ).flatten(),
                        ),
                    ]
                )
                self.parallel.tp_group = group
                self.parallel.attn_dp_rank = rank
                self.parallel.tp_rank = rank
                self.embed.rows = cols * world * rows
                self.embed.row_start = rank * cols * world * rows

                def lookup(hashed):
                    torch.testing.assert_close(
                        hashed, ids_for_owner - self.embed.row_start, rtol=0, atol=0
                    )
                    return (
                        table[hashed + self.embed.row_start]
                        .transpose(1, 2)
                        .contiguous()
                        .transpose(1, 2)
                    )

                shaped_ids = local_ids.reshape(rows, 2, -1)
                shaped_ids = shaped_ids.transpose(0, 1).contiguous().transpose(0, 1)
                with patch.object(
                    self.embed, "_dequant_device_rows", side_effect=lookup
                ):
                    output = self.embed(shaped_ids, self.batch)
                self.assertEqual(output.shape, (*shaped_ids.shape, dim))
                self.assertTrue(
                    torch.equal(
                        output.view(rows, -1, dim).view(torch.int16),
                        expected[rank].view(torch.int16),
                    )
                )
                self.assertFalse(group.exchanges)

    def test_fp8_dequant_and_masked_lookup_use_e8m0_exponents(self):
        self.embed.dim = engram.FP8_BLOCK_SIZE * 2
        self.embed.row_start, self.embed.rows = 101, 7
        local_ids = torch.tensor([[0, 6, 3], [2, 5, 1]])
        weight = torch.arange(self.embed.rows * self.embed.dim).reshape(
            self.embed.rows, self.embed.dim
        )
        self.embed.weight = torch.nn.Parameter(
            ((weight % 7) - 3).float().to(torch.float8_e4m3fn), requires_grad=False
        )
        scale_bytes = torch.arange(120, 134, dtype=torch.uint8).view(7, 2)
        self.embed.scale = torch.nn.Parameter(
            scale_bytes.view(torch.float8_e8m0fnu), requires_grad=False
        )
        scales = torch.exp2(scale_bytes.float() - 127).repeat_interleave(
            engram.FP8_BLOCK_SIZE, dim=-1
        )
        expected = (self.embed.weight.float() * scales).to(torch.bfloat16)
        self._check_dequant_and_masked_lookup(local_ids, expected)

    def test_mxfp4_byte_gather_dequantizes_packed_rows(self):
        self.embed.dim = 128
        self.embed.row_start, self.embed.rows = 101, 4
        self.embed.mxfp4 = True
        codes = (torch.arange(4 * self.embed.dim).reshape(4, -1) % 16).to(torch.uint8)
        self.embed.weight = torch.nn.Parameter(
            codes[:, 0::2] | (codes[:, 1::2] << 4), requires_grad=False
        )
        scale_bytes = torch.tensor([126, 127, 128, 129], dtype=torch.uint8)
        self.embed.scale = torch.nn.Parameter(
            scale_bytes.repeat(4, 1).view(torch.float8_e8m0fnu), requires_grad=False
        )

        magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        values = torch.cat((magnitudes, -magnitudes))
        scales = torch.tensor([0.5, 1, 2, 4]).repeat_interleave(engram.FP8_BLOCK_SIZE)
        expected = (values[codes.long()] * scales).to(torch.bfloat16)
        local_ids = torch.tensor([[0, 3], [2, 1]])

        self._check_dequant_and_masked_lookup(local_ids, expected)

    def _check_dequant_and_masked_lookup(self, local_ids, expected):
        start = self.embed.row_start
        outside = torch.tensor([start - 1, start + self.embed.rows])
        global_ids = torch.cat((outside[:1], local_ids.flatten() + start, outside[1:]))
        selected = expected[local_ids]
        for byte_gather in (False, True):
            with (
                self.subTest(byte_gather=byte_gather),
                patch.object(
                    engram,
                    "_get_model_ops",
                    return_value=SimpleNamespace(
                        needs_fp8_byte_gather=lambda: byte_gather
                    ),
                ),
            ):
                actual = self.embed._dequant_device_rows(local_ids)
                torch.testing.assert_close(actual, selected, rtol=0, atol=0)
                masked = self.embed._owned_rows(global_ids)
                torch.testing.assert_close(
                    masked[1:-1].view_as(selected), selected, rtol=0, atol=0
                )
                self.assertEqual(torch.count_nonzero(masked[[0, -1]]).item(), 0)

    def test_hash_ids_stay_inside_the_routed_column_shard(self):
        primes = torch.tensor(
            [
                [31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79],
                [83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139],
            ]
        )
        sizes = primes.flatten()
        bounds = torch.cat((torch.zeros(1, dtype=torch.long), sizes.cumsum(0)))
        tokens = torch.tensor([[8, 1, 2], [11, 8, 1], [13, 11, 8], [0, 0, 0]])
        ids = engram.compute_engram_hash_ids(
            tokens=tokens,
            blocked=torch.tensor(
                [[False, True, True], [False, False, True], [False] * 3, [True] * 3]
            ),
            pad_id=0,
            token_map=torch.arange(16),
            multipliers=engram.compute_hash_multipliers((0,), 3, 16),
            primes=primes.unsqueeze(0),
            offsets=bounds[:-1].unsqueeze(0),
        ).squeeze(1)
        for rank, columns in enumerate(ids.split(3, dim=-1)):
            lo, hi = engram.shard_range(
                int(bounds[-1]), tuple(bounds.tolist()), rank, self.embed.tp_size
            )
            self.assertTrue(torch.all((lo <= columns) & (columns < hi)))

    def test_ineligible_batches_use_default_lookup(self):
        balanced = [5] * 8
        uneven = [4] + [5] * 7
        cases = {
            "empty": ([0] * 8, [0] * 8),
            "idle": ([0] + [5] * 7, [0] + [5] * 7),
            "uneven": (uneven, uneven),
            "padded": (uneven, balanced),
            "rewritten": (balanced, [8] * 8),
            "missing": (None, balanced),
        }
        ids = torch.zeros((5, 24), dtype=torch.int64)
        for name, (original, padded) in cases.items():
            batch = SimpleNamespace(
                is_extend_in_batch=True,
                dp_padding_mode=engram.DpPaddingMode.SUM_LEN,
                original_global_num_tokens_cpu=original,
                global_num_tokens_padded_cpu=padded,
            )
            with (
                self.subTest(name=name),
                patch.object(
                    self.embed, "_dp_global_buffer_lookup", return_value=ids
                ) as baseline,
            ):
                self.assertIs(self.embed(ids, batch), ids)
                baseline.assert_called_once_with(ids, batch)

        with patch.object(self.batch, "dp_padding_mode", engram.DpPaddingMode.MAX_LEN):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)
        with patch.object(engram, "world_dp_gather_enabled", return_value=True):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)

    def test_decode_and_target_verify_graph_buckets_use_column_exchange(self):
        self.embed._column_exchange_phase = "decode"
        for mode, rows in ((ForwardMode.DECODE, 1), (ForwardMode.TARGET_VERIFY, 5)):
            with self.subTest(mode=mode):
                self.batch = SimpleNamespace(
                    forward_mode=mode,
                    global_forward_mode=mode,
                    is_extend_in_batch=False,
                    dp_padding_mode=engram.DpPaddingMode.MAX_LEN,
                    global_num_tokens_padded_cpu=None,
                    original_global_num_tokens_cpu=None,
                    global_num_tokens_cpu=[rows] * self.embed.tp_size,
                    global_dp_buffer_len=rows * self.embed.tp_size,
                    can_run_decode_cuda_graph=True,
                )
                self._check_request_and_reply_layout(rows)
        with patch.object(self.batch, "forward_mode", ForwardMode.DRAFT_EXTEND_V2):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)
        with patch.object(self.batch, "global_dp_buffer_len", 120):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)
        with patch.object(self.batch, "global_num_tokens_cpu", [5] * 16):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)
        for missing_or_different in (None, ForwardMode.DECODE):
            with patch.object(self.batch, "global_forward_mode", missing_or_different):
                self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)
        with patch.object(self.batch, "global_num_tokens_cpu", [5] * 7 + [4]):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)

    def _set_int8_shard(self, rank):
        self.parallel.tp_rank = self.parallel.attn_dp_rank = rank
        self.embed.row_start = rank * self.embed.rows
        self.embed.dim = engram.FP8_BLOCK_SIZE
        # All rows are nonzero so an unmasked read of row zero is visible.
        values = torch.arange(1, self.embed.rows + 1, dtype=torch.int8)
        self.embed.weight = torch.nn.Parameter(
            values[:, None].repeat(1, self.embed.dim), requires_grad=False
        )
        self.embed.scale = torch.nn.Parameter(
            torch.full((self.embed.rows, 1), 127, dtype=torch.uint8),
            requires_grad=False,
        )

    def test_column_exchange_masks_invalid_ids_before_lookup(self):
        world, cols = self.embed.tp_size, self.embed._cols_per_rank
        ids = torch.arange(world * cols).view(1, -1)
        for rank in (1, 2, 7):
            with self.subTest(rank=rank):
                self._set_int8_shard(rank)
                start = self.embed.row_start
                received = torch.arange(start, start + cols).repeat(world, 1)
                received[0].zero_()  # Padding on a peer with no live tokens.
                received[3] = torch.tensor([start - 1, start + 1, start + cols])
                received[4] = torch.tensor([-1, start, torch.iinfo(torch.int64).max])
                replies = self.embed.weight.bfloat16().repeat(world, 1, 1)
                expected = replies.clone()
                expected[0].zero_()
                expected[3, [0, 2]] = 0
                expected[4, [0, 2]] = 0
                expected[4, 1] = 1
                self.parallel.tp_group = _Group(
                    [
                        (ids.flatten(), received.flatten()),
                        (expected.flatten(), replies.flatten()),
                    ]
                )
                out = self.embed._dp_column_exchange_lookup(ids, 1)
                torch.testing.assert_close(out, replies.view(1, -1), rtol=0, atol=0)
                self.assertFalse(self.parallel.tp_group.exchanges)

    def test_shape_mismatch_serves_peers_before_raising(self):
        self._set_int8_shard(0)
        world, cols = self.embed.tp_size, self.embed._cols_per_rank
        width = world * cols
        received = torch.arange(cols).repeat(world, 1)
        received[0].fill_(-1)
        replies = self.embed.weight.bfloat16().repeat(world, 1, 1)
        replies[0].zero_()
        # The first shape has the right total size but the wrong row count.
        for shape in ((2, width // 2), (1, width - 1), (0, width), (width,), ()):
            with self.subTest(shape=shape):
                self.parallel.tp_group = _Group(
                    [
                        (torch.full((width,), -1), received.flatten()),
                        (replies.flatten(), torch.zeros_like(replies).flatten()),
                    ]
                )
                ids = torch.zeros(shape, dtype=torch.int64)
                with self.assertRaisesRegex(ValueError, f"rows=1, IDs per row={width}"):
                    self.embed._dp_column_exchange_lookup(ids, 1)
                self.assertFalse(self.parallel.tp_group.exchanges)

    def test_single_row_keeps_wire_order_and_aliases_contiguous_buffers(self):
        self.embed.row_start = 0
        dim, columns = self.embed.dim, self.embed._cols_per_rank
        total_cols = self.embed.tp_size * columns
        values = torch.arange(total_cols * dim, dtype=torch.bfloat16).view(-1, dim)
        for indices in (
            torch.arange(total_cols).view(1, -1),
            torch.arange(2 * total_cols).view(1, -1)[:, ::2],
        ):
            with self.subTest(contiguous=indices.is_contiguous()):
                group = _Group(
                    [
                        (
                            indices.flatten(),
                            torch.arange(columns).repeat(self.embed.tp_size),
                        ),
                        (values.flatten(), values.flatten()),
                    ]
                )
                self.parallel.tp_group = group
                with (
                    patch.object(
                        self.embed,
                        "_dequant_device_rows",
                        return_value=values.view(-1, columns, dim).clone(),
                    ),
                    patch.object(
                        group, "all_to_all_single", wraps=group.all_to_all_single
                    ) as exchange,
                ):
                    out = self.embed._dp_column_exchange_lookup(indices, 1)
                first, second = (call.args for call in exchange.call_args_list)
                if indices.is_contiguous():
                    self.assertEqual(first[1].data_ptr(), indices.data_ptr())
                self.assertEqual(second[0].data_ptr(), out.data_ptr())
                self.assertTrue(torch.equal(out, values.view(1, -1)))

    def test_first_selection_is_logged_once(self):
        self.embed._log_first_column_exchange = True
        ids = torch.zeros((5, 24), dtype=torch.int64)
        payload = torch.zeros((5, 24 * self.embed.dim), dtype=torch.bfloat16)
        with (
            self.assertLogs(engram.logger, level="INFO") as log,
            patch.object(
                self.embed, "_dp_column_exchange_lookup", return_value=payload
            ),
        ):
            self.embed(ids, self.batch)
            self.embed(ids, self.batch)
        self.assertEqual(len(log.output), 1)
        self.assertIn(
            "Prefill column exchange selected for an eager batch", log.output[0]
        )

    def test_eager_decode_uses_column_exchange_only_with_equal_live_rows(self):
        self.embed._column_exchange_phase = "decode"
        self.batch.is_extend_in_batch = False
        self.batch.dp_padding_mode = engram.DpPaddingMode.MAX_LEN
        self._check_request_and_reply_layout(5)
        for live_sizes in ([0] + [5] * 7, [4] + [5] * 7, [0] * 8):
            self.batch.original_global_num_tokens_cpu = live_sizes
            for rank in range(self.embed.tp_size):
                # An idle rank can have five physical pad rows full of zero IDs.
                self.parallel.tp_rank = rank
                ids = torch.zeros((5, 24), dtype=torch.int64)
                with (
                    self.subTest(live_sizes=live_sizes, rank=rank),
                    patch.object(
                        self.embed, "_dp_global_buffer_lookup", return_value=ids
                    ) as baseline,
                ):
                    self.assertIs(self.embed(ids, self.batch), ids)
                    baseline.assert_called_once_with(ids, self.batch)


if __name__ == "__main__":
    unittest.main()
