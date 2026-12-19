"""Detailed step-span annotations for decode-family batches without a CPU length mirror.

The overlap scheduler, and speculative workers that defer the length gather, leave
``seq_lens_cpu`` unset; the generation sums then come from the device ``seq_lens``.
"""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.profile_utils import build_step_span_name

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Lens:
    """Stand-in for a lengths tensor (only ``tolist`` is read)."""

    def __init__(self, data):
        self._data = list(data)

    def tolist(self):
        return list(self._data)


def _batch(mode, *, seq_lens_cpu=None, seq_lens=None, num_tokens_per_req=None):
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=2,
        extend_num_tokens=None,
        seq_lens_cpu=None if seq_lens_cpu is None else _Lens(seq_lens_cpu),
        seq_lens=None if seq_lens is None else _Lens(seq_lens),
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
        spec_info=(
            None
            if num_tokens_per_req is None
            else SimpleNamespace(num_tokens_per_req=num_tokens_per_req)
        ),
    )


class TestStepSpanDeviceSeqLens(CustomTestCase):
    def _name(self, batch):
        return build_step_span_name(batch, detailed_annotations=True)

    def test_verify_without_cpu_mirror_reads_device_lengths(self):
        # 4 draft tokens a request over KV 10 and 20: sq=8, sqsq=2*16=32,
        # sqsk=4*10+4*20=120, sk=30.
        batch = _batch(
            ForwardMode.TARGET_VERIFY, seq_lens=[10, 20], num_tokens_per_req=4
        )
        self.assertEqual(
            self._name(batch),
            "step[VERIFY bs=2 g_sq=8 g_sqsq=32 g_sqsk=120 g_sk=30]",
        )

    def test_cpu_mirror_wins_over_device_lengths(self):
        batch = _batch(ForwardMode.DECODE, seq_lens_cpu=[10, 20], seq_lens=[99, 99])
        self.assertEqual(
            self._name(batch), "step[DECODE bs=2 g_sq=2 g_sqsq=2 g_sqsk=30 g_sk=30]"
        )

    def test_no_lengths_leaves_the_label_bare(self):
        self.assertEqual(self._name(_batch(ForwardMode.DECODE)), "step[DECODE bs=2]")


if __name__ == "__main__":
    unittest.main()
