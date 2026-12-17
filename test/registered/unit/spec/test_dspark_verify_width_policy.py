import itertools
import json
import os
import tempfile
import threading
import unittest

import torch

from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsAdditiveCostTable,
    SpsCostTable,
    VerifyWidthSpsTables,
    load_verify_width_sps_tables,
)
from sglang.srt.speculative.dspark_components.dspark_verify_width import (
    CorrectDraftHistogram,
    VerifyWidthController,
    VerifyWidthPolicy,
    VerifyWidthRuntime,
    parse_verify_widths,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FULL = 6
# DeepSeek-V4.1-Flash DSpark target verify on MI355X x4 (TP4/EP4, 4K prompts).
TABLE = SpsCostTable(
    sample_batch_tokens=[
        6,
        12,
        24,
        48,
        96,
        144,
        192,
        240,
        288,
        336,
        384,
        480,
        576,
        672,
        768,
        960,
        1152,
        1344,
        1536,
    ],
    sample_steps_per_sec=[
        94.4,
        82.3,
        74.3,
        63.7,
        52.4,
        43.5,
        39.7,
        37.1,
        33.3,
        31.2,
        29.8,
        25.5,
        22.8,
        20.8,
        19.5,
        16.3,
        14.8,
        13.2,
        12.2,
    ],
    max_batch_tokens=1536,
)
BS_PROBES = [1, 2, 4, 8, 16, 24, 32, 48, 64]


def _per_width(sps_4, sps_6):
    """Per-width tables keyed by ``bs * w`` tokens, from steps/s per probe bs."""
    return VerifyWidthSpsTables(
        per_width={
            w: SpsCostTable(
                sample_batch_tokens=[bs * w for bs in BS_PROBES],
                sample_steps_per_sec=list(sps),
                max_batch_tokens=BS_PROBES[-1] * w,
            )
            for w, sps in ((4, sps_4), (6, sps_6))
        }
    )


# Width 4 about 15 % faster per step than width 6 (P0's t3/t5 0.83-0.85).
SPS_6 = [150.0, 145.0, 140.0, 128.0, 110.0, 95.0, 84.0, 66.0, 54.0]
SPS_4 = [s / 0.85 for s in SPS_6]
PER_WIDTH = _per_width(SPS_4, SPS_6)


def _delta(policy, width, correct_counts):
    delta = torch.zeros((len(policy.widths), FULL), dtype=torch.int64)
    row = policy.widths.index(width)
    delta[row, : len(correct_counts)] = torch.tensor(correct_counts)
    return delta


def _counts_for(hazards, n=100_000):
    """A full-width correct-draft histogram whose measured hazards are ``hazards``."""
    counts, reach = [], float(n)
    for h in hazards:
        counts.append(reach * (1.0 - h))
        reach *= h
    counts.append(reach)
    return [round(c) for c in counts]


class TestVerifyWidthPolicy(CustomTestCase):
    def test_hazards_from_censored_widths(self):
        """A narrow width observes only its own drafts; deeper positions keep the
        estimate measured at full width."""
        policy = VerifyWidthPolicy(widths=[3], full_width=FULL, sps_table=TABLE)
        # 100 full-width requests: 20 with 0 correct drafts, then 20 each for 1..4.
        policy.update(_delta(policy, FULL, [20, 20, 20, 20, 20]))
        full = policy.hazards()
        self.assertAlmostEqual(full[0], 80 / 100)
        self.assertAlmostEqual(full[3], 20 / 40)
        # Width 3 verifies drafts 0 and 1: all 50 requests pass draft 0, none draft 1.
        policy.update(_delta(policy, 3, [0, 50, 0]))
        after = policy.hazards()
        self.assertGreater(after[0], full[0])
        self.assertLess(after[1], full[1])
        self.assertEqual(after[2:], full[2:])

    def test_full_width_until_every_position_is_measured(self):
        policy = VerifyWidthPolicy(widths=[3, 4], full_width=FULL, sps_table=TABLE)
        self.assertEqual(policy.choose(256), FULL)
        policy.update(_delta(policy, 3, [10, 10, 10]))
        self.assertEqual(policy.choose(256), FULL)

    def test_width_shrinks_with_batch_size(self):
        """Per-position acceptance of the measured V4.1 sweep; the policy must pick
        the full width at small batches and a narrow one at large batches."""
        # Correct-draft histogram whose mean accept length is ~3.25 at width 6.
        counts = [220, 200, 170, 130, 110, 170]
        results = {}
        for bs in (1, 8, 256):
            policy = VerifyWidthPolicy(
                widths=[3, 4], full_width=FULL, sps_table=TABLE, margin=0.0
            )
            policy.update(_delta(policy, FULL, counts))
            results[bs] = policy.choose(bs)
        self.assertEqual(results[1], FULL)
        self.assertEqual(results[8], FULL)
        self.assertLess(results[256], FULL)

    def test_margin_holds_the_current_width(self):
        policy = VerifyWidthPolicy(
            widths=[3, 4], full_width=FULL, sps_table=TABLE, margin=10.0
        )
        policy.update(_delta(policy, FULL, [220, 200, 170, 130, 110, 170]))
        self.assertEqual(policy.choose(256), FULL)

    def test_forced_width(self):
        policy = VerifyWidthPolicy(
            widths=[3, 4], full_width=FULL, sps_table=TABLE, forced_width=3
        )
        self.assertEqual(policy.choose(1), 3)
        with self.assertRaises(ValueError):
            VerifyWidthPolicy(
                widths=[3], full_width=FULL, sps_table=TABLE, forced_width=5
            )

    def test_parse_rejects_widths_outside_the_draft_block(self):
        self.assertEqual(parse_verify_widths(("4", "3", "4"), full_width=FULL), [3, 4])
        for bad in (("1",), ("6",), ("7",)):
            with self.assertRaises(ValueError):
                parse_verify_widths(bad, full_width=FULL)


class TestPerWidthTables(CustomTestCase):
    def test_choose_is_the_priced_comparison(self):
        """With per-width tables, a fresh policy picks 4 if and only if
        E[4] x SPS_4(bs) > E[6] x SPS_6(bs) x (1 + margin), on a grid of hazards
        and batch sizes."""
        grid = (0.3, 0.55, 0.75, 0.9, 0.97)
        checked = picked_4 = 0
        for h1, h2, h3, h4 in itertools.product(grid, repeat=4):
            hazards = [h1, h2, h3, h4, 0.6]
            for bs in (1, 3, 8, 13, 32, 50, 64):
                policy = VerifyWidthPolicy(
                    widths=[4], full_width=FULL, sps_table=PER_WIDTH
                )
                policy.update(_delta(policy, FULL, _counts_for(hazards)))
                measured = policy.hazards()
                e4 = policy.expected_accept_len(4, measured)
                e6 = policy.expected_accept_len(FULL, measured)
                sps = PER_WIDTH.per_width
                want = (
                    4
                    if e4 * sps[4].interp(bs * 4) > e6 * sps[6].interp(bs * 6) * 1.02
                    else FULL
                )
                self.assertEqual(policy.choose(bs), want, (hazards, bs))
                checked += 1
                picked_4 += want == 4
        # The grid exercises both outcomes.
        self.assertGreater(picked_4, 0)
        self.assertLess(picked_4, checked)

    def test_high_accept_keeps_full_width_low_accept_narrows(self):
        policy = VerifyWidthPolicy(widths=[4], full_width=FULL, sps_table=PER_WIDTH)
        # Random-like traffic (accept about 4.7 at width 6): deep drafts pay.
        policy.update(_delta(policy, FULL, _counts_for([0.95, 0.93, 0.9, 0.88, 0.85])))
        self.assertEqual(policy.choose(16), FULL)
        policy = VerifyWidthPolicy(widths=[4], full_width=FULL, sps_table=PER_WIDTH)
        # Low-acceptance traffic (accept about 2.8): drafts 4 and 5 rarely land.
        policy.update(_delta(policy, FULL, _counts_for([0.75, 0.6, 0.5, 0.4, 0.35])))
        self.assertEqual(policy.choose(16), 4)

    def test_current_width_is_per_batch_size(self):
        """The margin compares against the width last chosen at the same batch
        size, so a choice at one batch size does not hold another."""
        policy = VerifyWidthPolicy(widths=[4], full_width=FULL, sps_table=PER_WIDTH)
        policy.update(_delta(policy, FULL, _counts_for([0.75, 0.6, 0.5, 0.4, 0.35])))
        self.assertEqual(policy.choose(16), 4)
        policy.update(_delta(policy, FULL, _counts_for([0.97] * 5, n=10_000_000)))
        self.assertEqual(policy.choose(16), FULL)
        self.assertEqual(policy.choose(8), FULL)

    def test_explore_every_keeps_deep_positions_fresh(self):
        policy = VerifyWidthPolicy(
            widths=[4], full_width=FULL, sps_table=PER_WIDTH, explore_every=4
        )
        policy.update(_delta(policy, FULL, _counts_for([0.75, 0.6, 0.5, 0.4, 0.35])))
        self.assertEqual([policy.choose(16) for _ in range(8)], [4, 4, 4, 6] * 2)

    def test_forced_width_needs_no_table(self):
        policy = VerifyWidthPolicy(
            widths=[4], full_width=FULL, sps_table=None, forced_width=4
        )
        self.assertEqual(policy.choose(64), 4)
        with self.assertRaises(ValueError):
            VerifyWidthPolicy(widths=[4], full_width=FULL, sps_table=None)

    def test_tables_must_price_every_width(self):
        with self.assertRaises(ValueError):
            VerifyWidthPolicy(
                widths=[3, 4],
                full_width=FULL,
                sps_table=_per_width(SPS_4, SPS_6),
            )

    def test_load_per_width_and_diagonal(self):
        with tempfile.TemporaryDirectory() as tmp:
            per_width_path = os.path.join(tmp, "w46.json")
            with open(per_width_path, "w") as f:
                f.write(PER_WIDTH.to_json())
            loaded = load_verify_width_sps_tables(per_width_path)
            self.assertEqual(loaded, PER_WIDTH)
            self.assertAlmostEqual(
                loaded.steps_per_sec(width=4, bs=16), SPS_4[BS_PROBES.index(16)]
            )
            diag_path = os.path.join(tmp, "diag.json")
            with open(diag_path, "w") as f:
                f.write(TABLE.to_json())
            self.assertEqual(load_verify_width_sps_tables(diag_path), TABLE)
            additive_path = os.path.join(tmp, "add.json")
            additive = SpsAdditiveCostTable(
                bias_seconds=0.001,
                bs_probes=[1],
                alpha_seconds=[0.0],
                m_probes=[1],
                theta_seconds=[0.0],
            )
            with open(additive_path, "w") as f:
                f.write(additive.to_json())
            with self.assertRaises(ValueError):
                load_verify_width_sps_tables(additive_path)
            text = json.loads(PER_WIDTH.to_json())
            self.assertEqual(sorted(text["per_width"]), ["4", "6"])

    def test_interp(self):
        self.assertAlmostEqual(TABLE.interp(9), (94.4 + 82.3) / 2)
        self.assertEqual(TABLE.interp(1), 94.4)
        self.assertEqual(TABLE.interp(10_000), 12.2)

    def test_state_digest(self):
        a = VerifyWidthPolicy(widths=[4], full_width=FULL, sps_table=PER_WIDTH)
        b = VerifyWidthPolicy(widths=[4], full_width=FULL, sps_table=PER_WIDTH)
        self.assertEqual(a.state_digest(), b.state_digest())
        for p in (a, b):
            p.update(_delta(p, FULL, [5, 4, 3, 2, 1, 1]))
            p.choose(8)
        self.assertEqual(a.state_digest(), b.state_digest())
        b.update(_delta(b, 4, [1, 0, 0, 0]))
        self.assertNotEqual(a.state_digest(), b.state_digest())
        self.assertLess(a.state_digest(), 2**63)


class TestHistogram(CustomTestCase):
    def test_lagged_deltas(self):
        h = CorrectDraftHistogram(widths=[4, FULL], full_width=FULL, device="cpu")
        self.assertIsNone(h.take_delta())
        h.record(width=4, correct_len=torch.tensor([0, 3, 3]))
        h.snapshot()
        h.record(width=FULL, correct_len=torch.tensor([5, 9]))
        delta = h.take_delta()
        self.assertEqual(delta[0].tolist(), [1, 0, 0, 2, 0, 0])
        self.assertEqual(delta[1].tolist(), [0] * FULL)
        h.snapshot()
        delta = h.take_delta()
        # 9 is clamped into the last bucket.
        self.assertEqual(delta[1].tolist(), [0, 0, 0, 0, 0, 2])
        self.assertEqual(delta[0].tolist(), [0] * FULL)


def _runtime(width=4, capture_bs=(1, 2, 4, 8, 16, 32, 64)):
    return VerifyWidthRuntime(
        width=width,
        attn_backend="b",
        graph_runner="g",
        epilogue="e",
        capture_bs=capture_bs,
    )


class TestController(CustomTestCase):
    def _controller(self, gather=None, **kw):
        args = dict(
            widths=[4],
            full_width=FULL,
            forced_width=None,
            max_bs=64,
            sps_table=PER_WIDTH,
            device="cpu",
            gather_digests=gather,
            update_interval=2,
        )
        c = VerifyWidthController(**{**args, **kw})
        c.runtimes[4] = _runtime()
        return c

    def _step(self, c, bs, correct):
        width, runtime = c.select(bs=bs, eligible=True)
        c.observe(
            width=width,
            correct_len=torch.tensor([min(n, width - 1) for n in correct]),
        )
        return width

    def test_policy_needs_a_table_or_a_forced_width(self):
        with self.assertRaises(ValueError):
            self._controller(sps_table=None)
        c = self._controller(sps_table=None, forced_width=4)
        self.assertEqual(c.select(bs=8, eligible=True)[0], 4)

    def test_narrows_after_lagged_low_acceptance(self):
        c = self._controller()
        # Hazards 0.75, 0.67, 0.75, 0.67, 0.5: E[4] 2.625, E[6] 3.0.
        mixed = [0, 1, 1, 2, 3, 4, 0, 5]
        widths = [self._step(c, 8, mixed) for _ in range(8)]
        # Two steps fill the first snapshot, two more pass its lag: then narrow.
        self.assertEqual(widths[:4], [FULL] * 4)
        self.assertEqual(widths[4:], [4] * 4)
        self.assertEqual(c.num_steps[4], 4)
        self.assertEqual(c.num_steps[FULL], 4)

    def test_ineligible_and_large_steps(self):
        c = self._controller(forced_width=4)
        self.assertEqual(c.select(bs=8, eligible=False), (FULL, None))
        c.observe(width=FULL, correct_len=torch.tensor([5]))
        self.assertEqual(c.num_ineligible_steps, 1)
        # Not observed: the histogram saw nothing.
        self.assertEqual(int(c.histogram.counts.sum()), 0)
        self.assertEqual(c.select(bs=65, eligible=True), (FULL, None))
        c.observe(width=FULL, correct_len=torch.tensor([5]))
        self.assertEqual(int(c.histogram.counts.sum()), 1)
        self.assertEqual(c.select(bs=64, eligible=True), (4, c.runtimes[4]))

    def _run_ranks(self, per_rank_steps):
        """Run one controller a rank, each in its own thread; the digest gather
        meets at a barrier as an all-gather does. Returns each rank's error."""
        n = len(per_rank_steps)
        barrier = threading.Barrier(n, timeout=10)
        slots = [None] * n
        errors = [None] * n

        def gather_for(rank):
            def gather(digest):
                slots[rank] = digest
                barrier.wait()
                out = list(slots)
                barrier.wait()
                return out

            return gather

        def run(rank):
            c = self._controller(gather=gather_for(rank))
            try:
                for correct in per_rank_steps[rank]:
                    self._step(c, 8, correct)
            except RuntimeError as e:
                errors[rank] = e

        threads = [threading.Thread(target=run, args=(r,)) for r in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return errors

    def test_rank_check(self):
        same = [[0, 1, 2, 3, 4, 5]] * 8
        self.assertEqual(self._run_ranks([same, same]), [None, None])
        # Rank 1 sees other acceptance at its first step: the first update whose
        # lagged delta holds that step raises on both ranks.
        other = [[5, 5, 5, 5, 5, 5]] + same[1:]
        errors = self._run_ranks([same, other])
        for e in errors:
            self.assertIsInstance(e, RuntimeError)
            self.assertIn("ranks", str(e))

    def test_log_line_counts(self):
        c = self._controller(forced_width=4)
        for _ in range(3):
            self._step(c, 8, [0, 1])
        c.select(bs=8, eligible=False)
        c.observe(width=FULL, correct_len=torch.tensor([0]))
        line = c.policy_log_line()
        self.assertIn("steps total width4=3 width6=0 ineligible=1", line)
        self.assertIn("forced=4", line)


if __name__ == "__main__":
    unittest.main()
