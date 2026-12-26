"""QSA relative prefill on CPU: the first use of a kernel signature compiles every
key-split level, so a later prefix-cache hit does not compile mid-serving."""

import unittest
from unittest.mock import patch

from sglang.srt.layers.attention.qsa import mqa
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_SIGNATURE = dict(
    heads=8, head_dim=128, block_n=64, block_q=16, num_stages=3, dtype="float8_e4m3fn"
)


class TestQSAPrefillKeySplitCompile(CustomTestCase):
    def setUp(self):
        self.compiled = []

        def fake_kernel(**kwargs):
            self.compiled.append(kwargs)
            return ("kernel", kwargs["key_splits"])

        patcher = patch.object(
            mqa, "_tilelang_qsa_mqa_prefill_relative_kernel", fake_kernel, create=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        signatures = patch.object(mqa, "_relative_prefill_signatures_compiled", set())
        signatures.start()
        self.addCleanup(signatures.stop)

    def _levels(self, **signature):
        return [
            c["key_splits"]
            for c in self.compiled
            if all(c[k] == v for k, v in signature.items())
        ]

    def test_first_use_compiles_every_level(self):
        kernel = mqa._relative_prefill_kernel(key_splits=2, **_SIGNATURE)

        self.assertEqual(kernel, ("kernel", 2))
        self.assertEqual(
            sorted(set(self._levels(**_SIGNATURE))),
            list(mqa._PREFILL_KEY_SPLIT_LEVELS),
        )

    def test_later_levels_do_not_recompile_the_sweep(self):
        mqa._relative_prefill_kernel(key_splits=1, **_SIGNATURE)
        before = len(self.compiled)

        kernel = mqa._relative_prefill_kernel(key_splits=64, **_SIGNATURE)

        self.assertEqual(kernel, ("kernel", 64))
        self.assertEqual(len(self.compiled), before + 1)

    def test_new_signature_gets_its_own_sweep(self):
        mqa._relative_prefill_kernel(key_splits=1, **_SIGNATURE)
        bf16 = {**_SIGNATURE, "dtype": "bfloat16"}

        mqa._relative_prefill_kernel(key_splits=1, **bf16)

        self.assertEqual(
            sorted(set(self._levels(**bf16))), list(mqa._PREFILL_KEY_SPLIT_LEVELS)
        )

    def test_failed_sweep_is_retried(self):
        compile_level = mqa._tilelang_qsa_mqa_prefill_relative_kernel

        def failing_kernel(**kwargs):
            if kwargs["key_splits"] == 8:
                raise RuntimeError("compile failed")
            return compile_level(**kwargs)

        with patch.object(
            mqa, "_tilelang_qsa_mqa_prefill_relative_kernel", failing_kernel
        ):
            with self.assertRaises(RuntimeError):
                mqa._relative_prefill_kernel(key_splits=1, **_SIGNATURE)
        self.compiled.clear()

        kernel = mqa._relative_prefill_kernel(key_splits=1, **_SIGNATURE)

        self.assertEqual(kernel, ("kernel", 1))
        self.assertEqual(
            sorted(set(self._levels(**_SIGNATURE))),
            list(mqa._PREFILL_KEY_SPLIT_LEVELS),
        )


if __name__ == "__main__":
    unittest.main()
