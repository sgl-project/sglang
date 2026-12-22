"""CPU checks of the Muse Spark sequence-parallel cutoff:
``SGLANG_ROCM_MUSE_SP_MIN_TOKENS`` sets ``SP_MIN_TOKENS`` (default 2048), which
``sp_shape`` and the expert placer read."""

import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.rocm_muse_spark import sequence_parallel

try:  # the placer's import chain reaches aiter (router kernels); absent on the CPU CI runner
    from sglang.srt.rocm_muse_spark import expert_placement
except ImportError:
    expert_placement = None
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MOD = "sglang.srt.rocm_muse_spark.sequence_parallel"
_TP8 = SimpleNamespace(tp_group=SimpleNamespace(world_size=8, rank_in_group=0))


def _reload():
    # Both modules bind the cutoff at import; the placer takes it from the SP module.
    importlib.reload(sequence_parallel)
    if expert_placement is not None:
        importlib.reload(expert_placement)


def _shape(num_tokens):
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    with (
        patch(f"{_MOD}.get_parallel", return_value=_TP8),
        patch(f"{_MOD}._PREFILL_SP", True),
    ):
        return sequence_parallel.sp_shape(batch, num_tokens, row_bytes=2)


class TestSPMinTokens(CustomTestCase):
    def tearDown(self):
        envs.SGLANG_ROCM_MUSE_SP_MIN_TOKENS.clear()
        _reload()

    def test_default_cutoff_is_2048(self):
        self.assertEqual(sequence_parallel.SP_MIN_TOKENS, 2048)
        if expert_placement is not None:
            self.assertEqual(expert_placement.SP_MIN_TOKENS, 2048)
        self.assertIsNone(_shape(2047))
        self.assertEqual(_shape(2048), sequence_parallel.SPShape(2048, 2048))

    def test_env_lowers_cutoff_for_every_reader(self):
        with envs.SGLANG_ROCM_MUSE_SP_MIN_TOKENS.override(1024):
            _reload()
            self.assertEqual(sequence_parallel.SP_MIN_TOKENS, 1024)
            if expert_placement is not None:
                self.assertEqual(expert_placement.SP_MIN_TOKENS, 1024)
            self.assertIsNone(_shape(1023))
            self.assertEqual(_shape(1024), sequence_parallel.SPShape(1024, 1024))
            # Unaligned batches pad to a multiple of TP.
            self.assertEqual(_shape(1030), sequence_parallel.SPShape(1030, 1032))


if __name__ == "__main__":
    unittest.main()
