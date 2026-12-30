"""SamplingParamsPool slot admission, gather, compaction, seeds, penalties, and watermark rows."""

import unittest

import torch

from sglang.srt.sampling.logit_bias import apply_logit_bias
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.sampling.watermarking.gumbel import adapter as gumbel_adapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sampling_test_utils import make_sampling_req, publish_sampling_context
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_ROWS = 8
VOCAB_SIZE = 8
DEVICE = "cpu"


def _make_pool():
    return SamplingParamsPool(num_rows=NUM_ROWS, vocab_size=VOCAB_SIZE, device=DEVICE)


def _req(slot, seed=None, **kwargs):
    return make_sampling_req(slot=slot, sampling_seed=seed, **kwargs)


def _gather(pool, slots, reqs=None) -> SamplingBatchInfo:
    indices = torch.tensor(slots, dtype=torch.int64)
    reqs = [_req(s) for s in slots] if reqs is None else reqs
    return pool.gather(reqs, indices, indices)


class _PoolTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        publish_sampling_context(self)


class TestSamplerParams(_PoolTestCase):
    def test_write_caps_top_k_past_int32(self):
        """A top_k past int32 that skipped SamplingParams must not raise
        OverflowError in write() (that killed the scheduler)."""
        pool = _make_pool()
        req = _req(3)
        req.sampling_params.top_k = 2**31
        pool.write([req])
        self.assertEqual(_gather(pool, [3]).top_ks.flatten().tolist(), [TOP_K_ALL])

    def test_gather_reads_each_slot_in_batch_order(self):
        pool = _make_pool()
        pool.write(
            [
                _req(5, temperature=0.7, top_p=0.9, top_k=20, min_p=0.05),
                _req(2, temperature=1.3, top_p=0.5, top_k=1, min_p=0.0),
            ]
        )

        params = _gather(pool, [2, 5])

        self.assertEqual(params.temperatures.shape, (2, 1))
        self.assertEqual(params.top_ks.dtype, torch.int32)
        torch.testing.assert_close(
            params.temperatures,
            torch.tensor([[1.3], [0.7]], dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        self.assertEqual(params.top_ps.tolist(), torch.tensor([0.5, 0.9]).tolist())
        self.assertEqual(params.top_ks.tolist(), [1, 20])
        self.assertEqual(params.min_ps.tolist(), torch.tensor([0.0, 0.05]).tolist())
        for field in (params.temperatures, params.top_ps, params.top_ks, params.min_ps):
            self.assertTrue(field.is_contiguous())

    def test_padding_slot_is_greedy(self):
        """A graph's padded rows read slot 0, which drafts greedily; an unwritten
        request slot keeps the whole vocabulary."""
        table = _make_pool().table
        slots = torch.tensor([0, 1])

        self.assertEqual(table.top_ks(slots).tolist(), [1, TOP_K_ALL])
        self.assertEqual(table.temperatures(slots).tolist(), [1.0, 1.0])

    def test_flags_follow_the_gathered_rows(self):
        # (top_ks, all_greedy, any_greedy, need_top_k, npu eligible, max_top_k)
        cases = (
            ((), True, False, False, True, None),
            ((1,), True, True, True, True, 1),
            ((1, 1024), False, True, True, True, 1024),
            ((1, 1025), False, True, True, False, 1025),
            ((20, 50), False, False, True, True, 50),
            ((20, TOP_K_ALL), False, False, True, False, None),
            ((TOP_K_ALL, TOP_K_ALL), False, False, False, False, None),
        )
        for top_ks, all_greedy, any_greedy, need_top_k, npu, max_top_k in cases:
            with self.subTest(top_ks=top_ks):
                pool = _make_pool()
                slots = list(range(1, len(top_ks) + 1))
                pool.write([_req(s, top_k=k) for s, k in zip(slots, top_ks)])

                params = _gather(pool, slots)

                self.assertEqual(
                    (
                        params.facts.all_greedy,
                        params.facts.any_greedy,
                        params.facts.need_top_k,
                        params.facts.npu_top_k_top_p_eligible,
                        params.facts.max_top_k,
                    ),
                    (all_greedy, any_greedy, need_top_k, npu, max_top_k),
                )

    def test_flags_drop_when_the_last_row_using_them_leaves(self):
        """Each gather derives need_top_p and need_min_p from
        its own rows, so they go off once the last top-p or min-p row leaves."""
        pool = _make_pool()
        pool.write([_req(1, top_p=0.9, min_p=0.1, top_k=1), _req(2, top_k=20)])

        both = _gather(pool, [1, 2])
        self.assertTrue(both.facts.need_top_p)
        self.assertTrue(both.facts.need_min_p)

        rest = _gather(pool, [2])
        self.assertFalse(rest.facts.need_top_p)
        self.assertFalse(rest.facts.need_min_p)
        self.assertFalse(rest.facts.any_greedy)
        self.assertEqual(rest.facts.max_top_k, 20)


class TestSeeds(_PoolTestCase):
    def test_deterministic_mode_seeds_every_row(self):
        """An explicit seed is kept and a missing one defaults to 42."""
        publish_sampling_context(self, enable_deterministic_inference=True)
        pool = _make_pool()
        pool.write([_req(1, seed=123), _req(2)])

        self.assertEqual(_gather(pool, [1, 2]).sampling_seeds.tolist(), [123, 42])
        self.assertEqual(_gather(pool, []).sampling_seeds.tolist(), [])

    def test_seed_without_deterministic_inference(self):
        """A non-greedy request's seed applies; a greedy seed, or speculative
        decoding, leaves the batch unseeded."""
        pool = _make_pool()
        pool.write([_req(1, seed=123, top_k=50), _req(2, seed=123, top_k=1)])

        self.assertEqual(_gather(pool, [1]).sampling_seeds.tolist(), [123])
        self.assertIsNone(_gather(pool, [2]).sampling_seeds)
        self.assertIsNone(_gather(pool, []).sampling_seeds)
        publish_sampling_context(self, speculative_algorithm="EAGLE")
        self.assertIsNone(_gather(pool, [1]).sampling_seeds)

    def test_unseeded_row_samples_with_its_filler_seed(self):
        """An unseeded request samples with its own filler seed in every seeded
        step, wherever its row is, and unseeded once no seeded row is left."""
        pool = _make_pool()
        pool.write(
            [
                _req(1, seed=123, top_k=50),
                _req(2, filler_seed=456),
                _req(3, filler_seed=789),
            ]
        )

        self.assertEqual(_gather(pool, [1, 2]).sampling_seeds.tolist(), [123, 456])
        self.assertEqual(
            _gather(pool, [3, 2, 1]).sampling_seeds.tolist(), [789, 456, 123]
        )
        self.assertIsNone(_gather(pool, [3, 2]).sampling_seeds)

    def test_every_int64_seed_reads_back_exactly(self):
        """Seeds are kept as two int32 halves; the gather rebuilds the int64."""
        seeds = [-(2**63), -1, 0, 2**31, 2**63 - 1]
        pool = _make_pool()
        pool.write([_req(i, seed=seed, top_k=50) for i, seed in enumerate(seeds)])

        rows = _gather(pool, list(range(len(seeds))))

        self.assertEqual(rows.sampling_seeds.dtype, torch.int64)
        self.assertEqual(rows.sampling_seeds.tolist(), seeds)


class TestPenaltyIndices(_PoolTestCase):
    def test_penalty_rows_take_the_rows_with_an_index(self):
        """admit allocates penalty indices and gather builds PenaltyRows in batch
        order for the penalized rows only."""
        pool = _make_pool()
        reqs = [
            _req(1),
            _req(2, frequency_penalty=0.5),
            _req(4),
            _req(5, repetition_penalty=1.5),
        ]
        pool.admit(reqs)

        step = _gather(pool, [1, 2, 4, 5], reqs=reqs).penalties

        self.assertEqual(step.batch_size, 4)
        self.assertEqual(step.rows.tolist(), [1, 3])
        self.assertEqual(
            step.penalty_indices.tolist(),
            [reqs[1].penalty_index, reqs[3].penalty_index],
        )
        self.assertEqual(step.penalty_indices.dtype, torch.int64)
        self.assertEqual(
            step.kinds,
            pool.penalty_state_pool.kinds[reqs[1].penalty_index]
            | pool.penalty_state_pool.kinds[reqs[3].penalty_index],
        )
        self.assertIsNone(_gather(pool, [1, 4], reqs=[reqs[0], reqs[2]]).penalties)


class TestSlotLifecycle(_PoolTestCase):
    def test_readmission_after_retraction_keeps_the_penalty_index(self):
        """A retraction frees the slot and keeps the penalty index; the
        re-admission writes both to the request's new slot."""
        pool = _make_pool()
        req = _req(1, seed=7, top_k=20, frequency_penalty=0.5)
        pool.admit([req])
        penalty_index = req.penalty_index
        req.kv.req_pool_idx = 6
        pool.admit([req])

        rows = _gather(pool, [6], reqs=[req])

        self.assertEqual(rows.penalties.penalty_indices.tolist(), [penalty_index])
        self.assertEqual(rows.sampling_seeds.tolist(), [7])
        self.assertEqual(rows.top_ks.tolist(), [20])

    def test_reused_slot_reads_only_the_new_request(self):
        """A finished request leaves its slot entry behind; the next admission to
        the slot overwrites every field, host copies included."""
        publish_sampling_context(
            self,
            enable_watermark=True,
            watermark_algorithm="synthid",
            watermark_default_enabled=True,
        )
        pool = _make_pool()
        first = _req(
            3,
            temperature=0.5,
            top_p=0.8,
            top_k=50,
            min_p=0.2,
            seed=5,
            frequency_penalty=0.5,
            logit_bias={"1": 2.0},
        )
        pool.admit([first])
        pool.release(first)

        second = _req(3, temperature=1.1, filler_seed=11)
        pool.admit([second])

        rows = _gather(pool, [3], reqs=[second])

        self.assertAlmostEqual(rows.temperatures.item(), 1.1, places=6)
        self.assertEqual(rows.top_ks.tolist(), [TOP_K_ALL])
        self.assertFalse(rows.facts.need_top_k)
        self.assertFalse(rows.facts.need_top_p)
        self.assertFalse(rows.facts.need_min_p)
        self.assertIsNone(rows.penalties)
        self.assertIsNone(rows.sampling_seeds)
        self.assertIsNone(rows.logit_bias)
        self.assertEqual(pool.table.values[pool.table.PENALTY_INDEX, 3].item(), -1)

        greedy = _req(3, top_k=1)
        pool.admit([greedy])
        greedy_rows = _gather(pool, [3], reqs=[greedy])
        self.assertTrue(greedy_rows.facts.any_greedy)
        self.assertIsNone(greedy_rows.watermark)
        self.assertEqual(pool.table.values[pool.table.WATERMARK, 3].item(), 0)

        reset = _req(3)
        pool.admit([reset])
        self.assertFalse(_gather(pool, [3], reqs=[reset]).facts.any_greedy)


BIAS_VOCAB_SIZE = 16


def _applied_bias(info: SamplingBatchInfo) -> torch.Tensor:
    """The gathered logit_bias added to zero logits, one row per batch row."""
    logits = torch.zeros(len(info.top_ks), BIAS_VOCAB_SIZE)
    apply_logit_bias(logits, info)
    return logits


def _dense(*row_biases) -> torch.Tensor:
    expected = torch.zeros(len(row_biases), BIAS_VOCAB_SIZE)
    for row, bias in enumerate(row_biases):
        for token_id, value in bias.items():
            expected[row, int(token_id)] = value
    return expected


class TestLogitBias(_PoolTestCase):
    def test_gather_reads_each_rows_entries_in_batch_order(self):
        pool = _make_pool()
        a, c = {"1": 2.0, "15": -1.5}, {"0": -100.0, "7": 0.25, "8": 3.0}
        pool.write([_req(5, logit_bias=a), _req(2), _req(4, logit_bias=c)])

        rows = _gather(pool, [4, 2, 5])

        self.assertTrue(torch.equal(_applied_bias(rows), _dense(c, {}, a)))

    def test_compaction_keeps_every_live_run(self):
        """Admissions of one to three requests past the store's capacity compact
        and grow it; every slot still reads its latest request's entries."""
        pool = _make_pool()
        generator = torch.Generator().manual_seed(0)
        latest = [{} for _ in range(NUM_ROWS)]
        for _ in range(40):
            num_reqs = int(torch.randint(1, 4, (1,), generator=generator))
            admitted = (1 + torch.randperm(NUM_ROWS - 1, generator=generator))[
                :num_reqs
            ]
            for slot in admitted.tolist():
                num_entries = int(
                    torch.randint(0, BIAS_VOCAB_SIZE, (1,), generator=generator)
                )
                token_ids = torch.randperm(BIAS_VOCAB_SIZE, generator=generator)[
                    :num_entries
                ]
                values = torch.randn(num_entries, generator=generator)
                latest[slot] = dict(zip(map(str, token_ids.tolist()), values.tolist()))
            pool.write([_req(s, logit_bias=latest[s]) for s in admitted.tolist()])

            slots = list(range(1, NUM_ROWS))
            rows = _gather(pool, slots)
            self.assertTrue(
                torch.equal(_applied_bias(rows), _dense(*(latest[s] for s in slots)))
            )
        self.assertLessEqual(
            pool.logit_bias_store.buffer.shape[1], 2 * BIAS_VOCAB_SIZE * NUM_ROWS
        )


class TestWatermarkFields(_PoolTestCase):
    def test_gumbel_rows_read_back_each_request_value(self):
        """Keys (negative ones included) are rebuilt exactly from two int32
        halves; a greedy or disabled row is no candidate."""
        publish_sampling_context(
            self,
            enable_watermark=True,
            watermark_algorithm="gumbel",
            watermark_key="0xfedcba9876543210",
            watermark_context_window=4,
            watermark_default_enabled=True,
            watermark_enforce_all=False,
        )
        pool = _make_pool()
        pool.write(
            [
                _req(1, top_k=50),
                _req(
                    2,
                    top_k=50,
                    watermark={"enabled": True, "key": "0x1234", "context_window": 2},
                ),
                _req(3, top_k=1),
                _req(4, top_k=50, watermark={"enabled": False}),
            ]
        )

        rows = _gather(pool, [4, 3, 2, 1]).watermark

        self.assertIsInstance(rows, gumbel_adapter.GumbelRows)
        default_key = 0xFEDCBA9876543210 - (1 << 64)
        self.assertEqual(rows.keys.dtype, torch.int64)
        self.assertEqual(rows.keys.tolist(), [0, default_key, 0x1234, default_key])
        self.assertEqual(rows.context_windows.dtype, torch.int32)
        self.assertEqual(rows.context_windows.tolist(), [4, 4, 2, 4])
        self.assertEqual(rows.enabled.dtype, torch.bool)
        self.assertEqual(rows.enabled.tolist(), [False, True, True, True])
        self.assertEqual(rows.candidates_host, [False, False, True, True])

        self.assertIsNone(_gather(pool, [4, 3]).watermark)


if __name__ == "__main__":
    unittest.main()
