"""An extend pass split into two micro-batches at its middle token: the cut, the
pass sizes that split, and each half's per-request lengths, prefixes and starts
when a request straddles the cut and when it does not. CPU-only."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.batch_overlap import prefill_micro_batches
from sglang.srt.batch_overlap.prefill_micro_batches import (
    MAX_MICRO_BATCH_TOKENS,
    MIN_MICRO_BATCH_TOKENS,
    lagged_stages,
    micro_batch_split_point,
    micro_batch_stages,
    shared_ffn_stages,
    split_extend_batch,
    splits_into_micro_batches,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_device, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _extend_batch(extend_lens: list[int], prefix_lens: list[int]) -> ForwardBatch:
    num_tokens = sum(extend_lens)
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    starts = [sum(extend_lens[:i]) for i in range(len(extend_lens))]
    positions = torch.cat(
        [torch.arange(p, p + e) for p, e in zip(prefix_lens, extend_lens)]
    )
    bs = len(extend_lens)
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=bs,
        input_ids=torch.arange(num_tokens),
        positions=positions,
        out_cache_loc=torch.arange(num_tokens),
        req_pool_indices=torch.arange(bs),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_sum=sum(seq_lens),
        extend_num_tokens=num_tokens,
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32),
        extend_start_loc=torch.tensor(starts, dtype=torch.int32),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens_cpu=list(prefix_lens),
        spec_info=None,
    )


def _split(batch: ForwardBatch) -> tuple[ForwardBatch, ForwardBatch]:
    # The torch_native backend computes the second half's starts without Triton.
    with (
        get_context().override_server_args(
            attention_backend="torch_native", moe_dense_tp_size=None
        ),
        get_parallel().override(attn_tp_size=1),
        get_device().override(device="cpu"),
    ):
        return split_extend_batch(batch)


class TestMicroBatchSplitPoint(CustomTestCase):
    def test_request_straddling_the_middle(self):
        self.assertEqual(micro_batch_split_point([3000, 5000]), (4000, 1, True))
        self.assertEqual(
            micro_batch_split_point([1000, 1000, 6000]), (4000, 2, True)
        )

    def test_single_request(self):
        self.assertEqual(micro_batch_split_point([8192]), (4096, 0, True))
        self.assertEqual(micro_batch_split_point([3]), (1, 0, True))

    def test_cut_on_a_request_boundary(self):
        self.assertEqual(micro_batch_split_point([4000, 4000]), (4000, 1, False))
        self.assertEqual(micro_batch_split_point([1, 1]), (1, 1, False))

    def test_halves_fit_a_micro_batch(self):
        for extend_lens in (
            [8192], [1, 8191], [4097, 4095], [8191], [4096], [4097], [3072], [3073], [1, 3071],
            [2304], [2305], [1, 2303],
        ):
            token_index, _, _ = micro_batch_split_point(extend_lens)
            for half in (token_index, sum(extend_lens) - token_index):
                self.assertGreaterEqual(half, MIN_MICRO_BATCH_TOKENS)
                self.assertLessEqual(half, MAX_MICRO_BATCH_TOKENS)


class TestSplitsIntoMicroBatches(CustomTestCase):
    def _splits(self, num_tokens, mode=ForwardMode.EXTEND, mixed=False):
        batch = SimpleNamespace(
            forward_mode=mode,
            eager_mixed_as_extend=mixed,
            input_embeds=None,
            replace_embeds=None,
            extend_num_tokens=num_tokens,
        )
        return splits_into_micro_batches(batch)

    def test_token_range(self):
        self.assertEqual(prefill_micro_batches._MIN_TOKENS, 2 * MIN_MICRO_BATCH_TOKENS)
        self.assertFalse(self._splits(2 * MIN_MICRO_BATCH_TOKENS - 1))
        self.assertTrue(self._splits(2 * MIN_MICRO_BATCH_TOKENS))
        self.assertTrue(self._splits(2 * MAX_MICRO_BATCH_TOKENS))
        self.assertFalse(self._splits(2 * MAX_MICRO_BATCH_TOKENS + 1))

    def test_sequence_parallel_minimum_raises_the_floor(self):
        with mock.patch.object(prefill_micro_batches, "_MIN_TOKENS", 6000):
            self.assertFalse(self._splits(5999))
            self.assertTrue(self._splits(6000))

    def test_plain_extend_only(self):
        self.assertFalse(self._splits(4096, mode=ForwardMode.MIXED))
        self.assertFalse(self._splits(4096, mixed=True))
        self.assertFalse(self._splits(4096, mode=ForwardMode.TARGET_VERIFY))
        self.assertFalse(self._splits(4096, mode=ForwardMode.DRAFT_EXTEND_V2))


class TestSplitExtendBatch(CustomTestCase):
    def _assert_rows(self, batch, first, second, token_index):
        self.assertTrue(torch.equal(first.input_ids, batch.input_ids[:token_index]))
        self.assertTrue(torch.equal(second.input_ids, batch.input_ids[token_index:]))
        self.assertTrue(torch.equal(first.positions, batch.positions[:token_index]))
        self.assertTrue(torch.equal(second.positions, batch.positions[token_index:]))
        self.assertEqual(first.extend_num_tokens, token_index)
        self.assertEqual(
            second.extend_num_tokens, batch.extend_num_tokens - token_index
        )
        self.assertEqual(first.global_num_token_non_padded_cpu, token_index)
        self.assertEqual(
            second.global_num_token_non_padded_cpu,
            batch.extend_num_tokens - token_index,
        )

    def _assert_lens(self, child, *, extend, prefix, seq, start):
        self.assertEqual(list(child.extend_seq_lens_cpu), extend)
        self.assertEqual(child.extend_seq_lens.tolist(), extend)
        self.assertEqual(list(child.extend_prefix_lens_cpu), prefix)
        self.assertEqual(child.extend_prefix_lens.tolist(), prefix)
        self.assertEqual(child.seq_lens_cpu.tolist(), seq)
        self.assertEqual(child.seq_lens.tolist(), seq)
        self.assertEqual(child.extend_start_loc.tolist(), start)
        self.assertEqual(child.batch_size, len(extend))

    def test_straddling_request_with_a_long_prefix(self):
        batch = _extend_batch([3000, 5000], [100, 80000])
        first, second = _split(batch)
        self._assert_rows(batch, first, second, 4000)
        self._assert_lens(
            first,
            extend=[3000, 1000],
            prefix=[100, 80000],
            seq=[3100, 81000],
            start=[0, 3000],
        )
        self._assert_lens(
            second, extend=[4000], prefix=[81000], seq=[85000], start=[0]
        )
        self.assertEqual(first.req_pool_indices.tolist(), [0, 1])
        self.assertEqual(second.req_pool_indices.tolist(), [1])
        # The parent keeps its own lengths.
        self.assertEqual(batch.extend_seq_lens_cpu, [3000, 5000])
        self.assertEqual(batch.extend_prefix_lens_cpu, [100, 80000])
        self.assertEqual(batch.seq_lens_cpu.tolist(), [3100, 85000])
        # The cut request's prefix is all of the second's prefix keys.
        self.assertEqual(first.micro_batch_prefix_rows, 80000)
        self.assertEqual(second.micro_batch_prefix_rows, 80000)

    def test_second_holds_other_prefixes(self):
        batch = _extend_batch([3000, 3000, 2000], [100, 80000, 50])
        first, second = _split(batch)
        self.assertEqual(second.extend_prefix_lens_cpu, [81000, 50])
        self.assertIsNone(first.micro_batch_prefix_rows)
        self.assertIsNone(second.micro_batch_prefix_rows)

    def test_single_request_without_prefix(self):
        batch = _extend_batch([8192], [0])
        first, second = _split(batch)
        self._assert_rows(batch, first, second, 4096)
        self._assert_lens(first, extend=[4096], prefix=[0], seq=[4096], start=[0])
        self._assert_lens(second, extend=[4096], prefix=[4096], seq=[8192], start=[0])
        self.assertIsNone(second.micro_batch_prefix_rows)

    def test_cut_on_a_request_boundary(self):
        batch = _extend_batch([1000, 3000, 2000, 2000], [0, 50, 7, 0])
        first, second = _split(batch)
        self._assert_rows(batch, first, second, 4000)
        self._assert_lens(
            first,
            extend=[1000, 3000],
            prefix=[0, 50],
            seq=[1000, 3050],
            start=[0, 1000],
        )
        self._assert_lens(
            second,
            extend=[2000, 2000],
            prefix=[7, 0],
            seq=[2007, 2000],
            start=[0, 2000],
        )

    def test_halves_start_unplanned(self):
        batch = _extend_batch([3000, 5000], [100, 80000])
        batch.forward_metadata_ready = True
        first, second = _split(batch)
        self.assertFalse(first.forward_metadata_ready)
        self.assertFalse(second.forward_metadata_ready)


class TestMicroBatchStages(CustomTestCase):
    """Walks a stage order with the exchanges each stage waits and issues: every
    micro-batch runs start, then attn, mid, ffn, end layer by layer; each wait
    finds its exchange issued; each exchange kind issues epoch e + 2 only after
    this rank consumed epoch e (ErgoSeqExchange's ring rule)."""

    def _walk(self, stages, num_layers):
        issued = {"ag": [], "rs": []}  # per kind, the micro-batch of each epoch
        consumed = {"ag": set(), "rs": set()}
        pending = {}  # micro-batch -> (kind, epoch) in flight
        done = {0: [], 1: []}

        def issue(mb, kind):
            epoch = len(issued[kind])
            if epoch >= 2:
                self.assertIn(epoch - 2, consumed[kind], f"{kind} epoch {epoch}")
            issued[kind].append(mb)
            pending[mb] = (kind, epoch)

        def consume(mb, kind):
            got = pending.pop(mb)
            self.assertEqual(got[0], kind)
            consumed[kind].add(got[1])

        order = ["attn", "mid", "ffn", "end"]
        for mb, layer, stage in stages:
            for m in (0, 1) if mb is None else (mb,):
                want = ("start", 0) if not done[m] else None
                if done[m]:
                    prev_stage, prev_layer = done[m][-1]
                    i = order.index(prev_stage) if prev_stage != "start" else -1
                    want = (order[(i + 1) % 4], prev_layer + (prev_stage == "end"))
                self.assertEqual((stage, layer), want, f"micro-batch {m}")
                done[m].append((stage, layer))
            if stage == "start":
                issue(mb, "ag")
            elif stage in ("attn", "ffn"):
                for m in (0, 1) if mb is None else (mb,):
                    consume(m, "ag")
                for m in (0, 1) if mb is None else (mb,):
                    issue(m, "rs")
            elif stage == "mid":
                consume(mb, "rs")
                issue(mb, "ag")
            else:
                consume(mb, "rs")
                if layer + 1 < num_layers:
                    issue(mb, "ag")
        self.assertEqual(pending, {})
        for m in (0, 1):
            self.assertEqual(done[m][-1], ("end", num_layers - 1))

    def test_lagged_order(self):
        for num_layers in (1, 2, 64):
            self._walk(lagged_stages(num_layers), num_layers)

    def test_shared_ffn_order(self):
        for num_layers in (1, 2, 64):
            self._walk(shared_ffn_stages(num_layers), num_layers)

    def test_order_by_pass_size(self):
        for tokens, shared in ((2304, True), (3071, True), (3072, False), (8192, False)):
            first_ffn = next(s for s in micro_batch_stages(tokens, 2) if s[2] == "ffn")
            self.assertEqual(first_ffn[0] is None, shared, tokens)


if __name__ == "__main__":
    unittest.main()
