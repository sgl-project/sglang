"""CPU unit test for the MSA-v1 QMUL4 prefill/decode capability split.

Q8KV4 decode has an FP16 dequant fallback for targets whose NVCC rejects the QMUL4
PTX (sm_107a); Q8KV4 prefill does not. ``msa_v1_qmul4_prefill_capability`` therefore
probes MSA's dequant mode on SM107 only, and otherwise equals the decode capability.
The decode capability, target arch and MSA probe are mocked, so this needs no GPU
and no MSA install.
"""

import sys
import types
import unittest
from unittest import mock

from sglang.srt.layers.attention.minimax_sparse_ops import msa_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MSA_JIT = "inference.msa_v1.attention.decode.q8kv4.jit"


def _value_or_raise(value):
    if isinstance(value, Exception):
        raise value
    return value


class TestMSAV1QMUL4PrefillCapability(CustomTestCase):
    def _prefill_capability(self, arch, dequant_mode=None, decode=(True, None)):
        """Return the prefill capability and the targets MSA's probe was asked about.

        ``arch`` is the target arch MSA reports and ``dequant_mode`` what its probe
        selects; an Exception in either is raised instead.
        """
        probed = []

        def probe(target):
            probed.append(target)
            return _value_or_raise(dequant_mode)

        jit = types.ModuleType(_MSA_JIT)
        jit._dequant_mode = probe
        with (
            mock.patch.object(
                msa_plan, "msa_v1_qmul4_decode_capability", return_value=decode
            ),
            mock.patch.object(
                msa_plan, "_qmul4_target_arch", lambda: _value_or_raise(arch)
            ),
            mock.patch.dict(sys.modules, {_MSA_JIT: jit}),
        ):
            return msa_plan.msa_v1_qmul4_prefill_capability(), probed

    def test_sm100_sm103_follow_decode_without_probing(self):
        for arch in ("100a", "103a"):
            with self.subTest(arch=arch):
                self.assertEqual(self._prefill_capability(arch), ((True, None), []))

    def test_sm107_prefill_requires_qmul4(self):
        self.assertEqual(
            self._prefill_capability("107a", "qmul4"), ((True, None), ["107a"])
        )
        self.assertEqual(
            self._prefill_capability("107a", "fp16_fallback"),
            (
                (False, "selected NVCC does not accept QMUL4 PTX for sm_107a"),
                ["107a"],
            ),
        )

    def test_probe_errors_fall_back_to_q8kv8_prefill(self):
        self.assertEqual(
            self._prefill_capability("107a", RuntimeError("nvcc failed")),
            ((False, "nvcc failed"), ["107a"]),
        )
        self.assertEqual(
            self._prefill_capability(RuntimeError("no target arch")),
            ((False, "no target arch"), []),
        )

    def test_decode_unavailable_disables_prefill(self):
        reason = "QMUL4 requires CUDA compiler >=13.4, got 13.0"
        self.assertEqual(
            self._prefill_capability("107a", "qmul4", decode=(False, reason)),
            ((False, reason), []),
        )


if __name__ == "__main__":
    unittest.main()
