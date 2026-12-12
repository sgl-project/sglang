"""CPU tests for the HiCache L3 write ledger and page-aligned threshold."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

import unittest

from sglang.srt.mem_cache.l3_backup_ledger import (
    L3BackupLedger,
    complete_page_tokens,
)


class TestCompletePageTokens(unittest.TestCase):
    def test_rounds_down_to_whole_page(self):
        self.assertEqual(complete_page_tokens(40000, 256), 39936)
        self.assertEqual(complete_page_tokens(61440, 256), 61440)
        self.assertEqual(complete_page_tokens(255, 256), 0)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            complete_page_tokens(100, 0)
        with self.assertRaises(ValueError):
            complete_page_tokens(-1, 256)


class TestL3BackupLedger(unittest.TestCase):
    def test_written_only_after_complete_ack(self):
        ledger = L3BackupLedger()
        self.assertTrue(ledger.mark_submitted(7, 100, "hash-a"))
        self.assertTrue(ledger.is_inflight(7))
        self.assertFalse(ledger.is_written("hash-a"))

        ledger.mark_acked(7, 100, complete=False)
        self.assertFalse(ledger.is_inflight(7))
        self.assertFalse(ledger.is_written("hash-a"))

        self.assertTrue(ledger.mark_submitted(7, 101, "hash-a"))
        ledger.mark_acked(7, 101, complete=True)
        self.assertTrue(ledger.is_written("hash-a"))
        self.assertFalse(ledger.is_inflight(7))

    def test_duplicate_submit_is_refused(self):
        ledger = L3BackupLedger()
        self.assertTrue(ledger.mark_submitted(3, 10, "hash-3"))
        self.assertFalse(ledger.mark_submitted(3, 11, "hash-3"))
        ledger.mark_acked(3, 11, complete=True)
        self.assertFalse(ledger.is_written("hash-3"))
        self.assertTrue(ledger.is_inflight(3))
        ledger.mark_acked(3, 10, complete=True)
        self.assertTrue(ledger.is_written("hash-3"))

    def test_none_hash_is_never_written(self):
        ledger = L3BackupLedger()
        self.assertFalse(ledger.is_written(None))
        ledger.mark_submitted(1, 1, None)
        ledger.mark_acked(1, 1, complete=True)
        self.assertFalse(ledger.is_written(None))

    def test_capacity_evicts_oldest_but_keeps_recent(self):
        ledger = L3BackupLedger(capacity=2)
        for i in range(3):
            ledger.mark_submitted(i, i, f"h{i}")
            ledger.mark_acked(i, i, complete=True)
        self.assertFalse(ledger.is_written("h0"))
        self.assertTrue(ledger.is_written("h1"))
        self.assertTrue(ledger.is_written("h2"))
        self.assertEqual(len(ledger), 2)
        self.assertTrue(ledger.mark_submitted(0, 9, "h0"))

    def test_clear_drops_written_and_inflight(self):
        ledger = L3BackupLedger()
        ledger.mark_submitted(1, 1, "h1")
        ledger.mark_acked(1, 1, complete=True)
        ledger.mark_submitted(2, 2, "h2")
        ledger.clear()
        self.assertFalse(ledger.is_written("h1"))
        self.assertFalse(ledger.is_inflight(2))
        self.assertEqual(len(ledger), 0)

    def test_rejects_non_positive_capacity(self):
        with self.assertRaises(ValueError):
            L3BackupLedger(capacity=0)


if __name__ == "__main__":
    unittest.main()
