import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.attention.aiter_backend import unified_window
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _triton_keys(q_pos, n_keys, sliding_window_size):
    # extend_attention._fwd_kernel keeps (q, k) iff k <= q and q <= k + window.
    k = torch.arange(n_keys)
    return (k <= q_pos) & (q_pos <= k + sliding_window_size)


def _unified_attention_keys(q_pos, n_keys, window_size):
    # aiter unified_attention: SLIDING_WINDOW = 1 + window_size[0], and a causal
    # query keeps keys with q - k < SLIDING_WINDOW.
    k = torch.arange(n_keys)
    return (k <= q_pos) & (q_pos - k < 1 + window_size[0])


class TestAiterUnifiedWindow(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._flag = envs.SGLANG_AITER_FULL_SLIDING_WINDOW.override(True)
        self._flag.__enter__()
        self.addCleanup(self._flag.__exit__, None, None, None)

    def test_no_window(self):
        for sliding_window_size in (None, -1):
            self.assertEqual(unified_window(sliding_window_size), (-1, -1))

    def test_default_off_retains_legacy_window(self):
        with envs.SGLANG_AITER_FULL_SLIDING_WINDOW.override(False):
            layer = SimpleNamespace(sliding_window_size=1023)
            self.assertEqual(
                aiter_backend.AiterAttnBackend._unified_window(
                    SimpleNamespace(), layer
                ),
                (1022, 0),
            )

    def test_window_tuple(self):
        # sliding_window_size is config.sliding_window - 1 for Gemma 2/3/4,
        # gpt-oss and Muse Spark.
        for sliding_window_size in (127, 1023, 2047, 4095):
            self.assertEqual(
                unified_window(sliding_window_size), (sliding_window_size, 0)
            )

    def test_matches_triton_key_set(self):
        # Gemma 4 (1023), gpt-oss (127): config.sliding_window keys per query,
        # the same set the Triton extend kernel attends.
        n_keys = 3000
        for sliding_window_size in (127, 1023):
            window = unified_window(sliding_window_size)
            for q_pos in (0, 5, sliding_window_size, sliding_window_size + 1, 2999):
                with self.subTest(w=sliding_window_size, q=q_pos):
                    got = _unified_attention_keys(q_pos, n_keys, window)
                    ref = _triton_keys(q_pos, n_keys, sliding_window_size)
                    self.assertTrue(torch.equal(got, ref))
            far = _unified_attention_keys(n_keys - 1, n_keys, window)
            self.assertEqual(int(far.sum()), sliding_window_size + 1)

    def test_muse_paths_keep_their_window(self):
        # Under the Muse Spark attention paths (gfx950) its sliding layers keep
        # the 2047-key window its kernels are built for; elsewhere, including
        # Muse Spark without those paths, a layer gets unified_window().
        backend_window = aiter_backend.AiterAttnBackend._unified_window
        muse_layer = SimpleNamespace(sliding_window_size=2047)
        on = SimpleNamespace(use_muse_attention_paths=True)
        off = SimpleNamespace(use_muse_attention_paths=False)
        self.assertEqual(backend_window(on, muse_layer), (2046, 0))
        self.assertEqual(backend_window(off, muse_layer), (2047, 0))
        for w in (-1, 1023):
            layer = SimpleNamespace(sliding_window_size=w)
            self.assertEqual(backend_window(on, layer), unified_window(w))
        # Backends built field by field (object.__new__ test fixtures) lack the
        # Muse flag; they get the generic window.
        bare = SimpleNamespace()
        self.assertEqual(backend_window(bare, muse_layer), (2047, 0))

    def test_backend_oldest_visible_key(self):
        backend = SimpleNamespace(use_muse_attention_paths=False)
        for width in (127, 1023, 2047):
            layer = SimpleNamespace(sliding_window_size=width)
            for full in (False, True):
                with (
                    self.subTest(width=width, full=full),
                    envs.SGLANG_AITER_FULL_SLIDING_WINDOW.override(full),
                ):
                    window = aiter_backend.AiterAttnBackend._unified_window(
                        backend, layer
                    )
                    # For query width + 1, key 1 is at the inclusive boundary.
                    keys = _unified_attention_keys(width + 1, width + 3, window)
                    self.assertFalse(keys[0].item())
                    self.assertEqual(keys[1].item(), full)
                    self.assertTrue(keys[2].item())
                    self.assertFalse(keys[-1].item())


if __name__ == "__main__":
    unittest.main()
