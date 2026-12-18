"""The static K mean file (--kv-cache-k-mean-path): loading, checks, and the KV heads each attention-TP rank holds."""

import os
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from sglang.srt.layers.quantization.kv_cache_k_mean import load_k_mean, local_heads
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKVCacheKMean(CustomTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def _write(self, tensors):
        path = os.path.join(self.dir.name, "k_mean.safetensors")
        save_file(tensors, path)
        return path

    def test_load(self):
        means = {f"layers.{i}.k_mean": torch.randn(4, 128) for i in range(3)}
        out = load_k_mean(self._write(means), 3, 4, 128)
        self.assertEqual(len(out), 3)
        for i, t in enumerate(out):
            self.assertEqual(t.dtype, torch.float32)
            self.assertTrue(torch.equal(t, means[f"layers.{i}.k_mean"]))

    def test_rejects_mismatched_files(self):
        good = {f"layers.{i}.k_mean": torch.randn(4, 128) for i in range(3)}
        cases = {
            "missing layer": ({k: v for k, v in good.items() if "2" not in k}, "no"),
            "extra layer": ({**good, "layers.3.k_mean": torch.randn(4, 128)}, "more"),
            "heads": ({**good, "layers.1.k_mean": torch.randn(2, 128)}, "shape"),
            "not finite": (
                {**good, "layers.0.k_mean": torch.full((4, 128), float("nan"))},
                "finite",
            ),
        }
        for name, (tensors, msg) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, msg):
                    load_k_mean(self._write(tensors), 3, 4, 128)

    def test_local_heads(self):
        mean = torch.arange(8.0)[:, None].expand(8, 128)
        # KV heads split across ranks
        self.assertTrue(
            torch.equal(local_heads(mean, 1, 4, 2)[:, 0], torch.tensor([2.0, 3.0]))
        )
        # more ranks than KV heads: each rank holds one replicated head
        self.assertEqual(local_heads(mean, 5, 16, 1)[0, 0].item(), 2.0)
        self.assertEqual(local_heads(mean, 15, 16, 1)[0, 0].item(), 7.0)
        # no TP
        self.assertTrue(torch.equal(local_heads(mean, 0, 1, 8), mean))


if __name__ == "__main__":
    unittest.main()
