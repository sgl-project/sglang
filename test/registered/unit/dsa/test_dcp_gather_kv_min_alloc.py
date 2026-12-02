"""The DSA DCP prefill hands sparse MLA a gathered KV buffer whose allocation
covers the TMA large-alloc minimum, however short the batch."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Bytes per row of the Kimi-K3.1 FP8 cache whose 192-token batches faulted.
KV_CACHE_DIM = 576
PAGE_SIZE = 64


class TestDCPGatherKVMinAlloc(CustomTestCase):
    def _gather(self, num_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = torch.randint(1, 256, (num_rows, KV_CACHE_DIM), dtype=torch.uint8)
        backend = SimpleNamespace(
            kv_cache_dim=KV_CACHE_DIM, physical_page_size=PAGE_SIZE
        )
        metadata = SimpleNamespace(dcp_local_kv_rows=torch.arange(num_rows))
        forward_batch = SimpleNamespace(seq_lens_cpu=torch.tensor([num_rows]))
        with (
            mock.patch.object(dsa_backend, "_IS_GFX95", False),
            mock.patch.object(
                dsa_backend,
                "dcp_gather_request_rows",
                lambda local_rows, seq_lens_cpu, **kwargs: local_rows.clone(),
            ),
        ):
            out = dsa_backend.DeepseekSparseAttnBackend.dcp_gather_kv_cache(
                backend, rows.view(-1), forward_batch, metadata
            )
        return rows, out.view(-1, KV_CACHE_DIM)

    def _check_page_padded(self, rows: torch.Tensor, out: torch.Tensor):
        padded = -(-rows.shape[0] // PAGE_SIZE) * PAGE_SIZE
        self.assertEqual(tuple(out.shape), (padded, KV_CACHE_DIM))
        torch.testing.assert_close(out[: rows.shape[0]], rows, rtol=0, atol=0)
        self.assertFalse(out[rows.shape[0] :].any())

    def test_short_batch_allocation_covers_tma_large_alloc_min(self):
        """A -1 top-k entry makes sparse MLA read up to 128 KiB past the K base;
        a short batch's buffer must be mapped that far, with zeros past its rows."""
        for num_rows in (1, 3, PAGE_SIZE, 192):
            rows, out = self._gather(num_rows)
            self._check_page_padded(rows, out)
            storage = torch.tensor([], dtype=torch.uint8).set_(out.untyped_storage())
            self.assertEqual(out.data_ptr(), storage.data_ptr())
            self.assertGreaterEqual(storage.numel(), 128 * 1024)
            self.assertFalse(storage[out.numel() :].any())

    def test_long_batch_keeps_its_page_padded_size(self):
        for num_rows in (300, 6 * PAGE_SIZE):
            rows, out = self._gather(num_rows)
            self._check_page_padded(rows, out)
            self.assertEqual(out.untyped_storage().nbytes(), out.numel())


if __name__ == "__main__":
    unittest.main()
