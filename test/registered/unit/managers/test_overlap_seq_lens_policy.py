import unittest

from sglang.srt.environ import envs
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.overlap_utils import decide_needs_cpu_seq_lens

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Backend:
    def __init__(self, *, needs_cpu_seq_lens: bool = True):
        self.needs_cpu_seq_lens = needs_cpu_seq_lens


def _server_args(*, disable_overlap=False, enable_tbo=False):
    return ServerArgs(
        model_path="dummy",
        speculative_algorithm="NGRAM",
        disable_overlap_schedule=disable_overlap,
        enable_two_batch_overlap=enable_tbo,
    )


def _policy(server_args, backends):
    # Real namespace projection catches fields read from the wrong config bag.
    publish(server_args, role="test")
    return decide_needs_cpu_seq_lens(backends)


class TestOverlapSeqLensPolicy(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_ngram_without_precompute_keeps_cpu_lengths(self):
        backend = _Backend(needs_cpu_seq_lens=False)
        with envs.SGLANG_ENABLE_NGRAM_PRECOMPUTE.override(False):
            self.assertTrue(_policy(_server_args(), [backend]))

    def test_ngram_precompute_uses_gpu_only_lengths(self):
        backend = _Backend(needs_cpu_seq_lens=False)
        with envs.SGLANG_ENABLE_NGRAM_PRECOMPUTE.override(True):
            self.assertFalse(_policy(_server_args(), [backend]))

    def test_ngram_precompute_rejects_unsupported_backend(self):
        with envs.SGLANG_ENABLE_NGRAM_PRECOMPUTE.override(True):
            with self.assertRaisesRegex(ValueError, "_Backend"):
                _policy(_server_args(), [_Backend()])

    def test_ngram_precompute_rejects_disabled_overlap(self):
        backend = _Backend(needs_cpu_seq_lens=False)
        with envs.SGLANG_ENABLE_NGRAM_PRECOMPUTE.override(True):
            with self.assertRaisesRegex(ValueError, "overlap scheduling"):
                _policy(_server_args(disable_overlap=True), [backend])

    def test_ngram_precompute_rejects_tbo(self):
        backend = _Backend(needs_cpu_seq_lens=False)
        with envs.SGLANG_ENABLE_NGRAM_PRECOMPUTE.override(True):
            with self.assertRaisesRegex(ValueError, "two-batch overlap"):
                _policy(_server_args(enable_tbo=True), [backend])


if __name__ == "__main__":
    unittest.main()
