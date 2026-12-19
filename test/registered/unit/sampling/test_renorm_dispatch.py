"""CPU unit tests for which top-p / top-k renorm kernel sampling_renorm picks."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.layers import sampling_renorm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CUDA_PROBS = SimpleNamespace(is_cuda=True)
_CPU_PROBS = SimpleNamespace(is_cuda=False)


def _parallel(tp_size, attn_dp=False, attn_tp_size=None, attn_cp_size=1):
    return SimpleNamespace(
        tp_size=tp_size,
        attn_dp_enabled=attn_dp,
        attn_tp_size=tp_size if attn_tp_size is None else attn_tp_size,
        attn_cp_size=attn_cp_size,
    )


# Rank layouts and whether the top-k policy wants the deterministic kernel there.
_LAYOUTS = {
    "single rank": (_parallel(1), False),
    "tp 4": (_parallel(4), True),
    "attention dp 4, attention tp 1": (
        _parallel(4, attn_dp=True, attn_tp_size=1),
        False,
    ),
    "attention dp 2, attention tp 2": (
        _parallel(4, attn_dp=True, attn_tp_size=2),
        True,
    ),
    "attention dp 4, attention cp 2": (
        _parallel(8, attn_dp=True, attn_tp_size=1, attn_cp_size=2),
        True,
    ),
}


class TestRenormDispatch(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def kernel(name):
            def call(probs, arg, **kwargs):
                self.calls.append((name, kwargs))
                return name

            return call

        flashinfer = SimpleNamespace(
            top_p_renorm_probs=kernel("flashinfer.top_p"),
            top_k_renorm_probs=kernel("flashinfer.top_k"),
        )
        platform = SimpleNamespace(
            top_p_renorm_prob=kernel("platform.top_p"),
            top_k_renorm_prob=kernel("platform.top_k"),
        )
        for name, value in [
            ("_flashinfer_sampling", flashinfer),
            ("_platform", platform),
            ("_FI_TOP_P_DETERMINISTIC", True),
            ("_FI_TOP_K_DETERMINISTIC", True),
        ]:
            patcher = mock.patch.object(sampling_renorm, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.set_layout(_parallel(1))

    def set_layout(self, parallel, deterministic_inference=False):
        exec_cfg = SimpleNamespace(
            deterministic=SimpleNamespace(
                enable_deterministic_inference=deterministic_inference
            )
        )
        for name, value in [("get_parallel", parallel), ("get_exec", exec_cfg)]:
            patcher = mock.patch.object(sampling_renorm, name, lambda v=value: v)
            patcher.start()
            self.addCleanup(patcher.stop)

    def last_call(self):
        return self.calls[-1]

    def test_top_p_takes_the_deterministic_search_on_every_layout(self):
        for label, (parallel, _) in _LAYOUTS.items():
            with self.subTest(label):
                self.set_layout(parallel)
                sampling_renorm._top_p_renorm_prob(_CUDA_PROBS, 0.95)
                self.assertEqual(
                    self.last_call(),
                    ("flashinfer.top_p", {"is_deterministic": True}),
                )

    def test_top_p_without_flashinfer_deterministic_uses_the_platform_kernel(self):
        with mock.patch.object(sampling_renorm, "_FI_TOP_P_DETERMINISTIC", False):
            sampling_renorm._top_p_renorm_prob(_CUDA_PROBS, 0.95)
        self.assertEqual(self.last_call(), ("platform.top_p", {}))

    def test_top_p_on_a_non_cuda_tensor_uses_the_platform_kernel(self):
        sampling_renorm._top_p_renorm_prob(_CPU_PROBS, 0.95)
        self.assertEqual(self.last_call(), ("platform.top_p", {}))

    def test_top_k_follows_the_rank_layout(self):
        for label, (parallel, deterministic) in _LAYOUTS.items():
            with self.subTest(label):
                self.set_layout(parallel)
                self.assertEqual(sampling_renorm.renorm_deterministic(), deterministic)
                sampling_renorm._top_k_renorm_prob(_CUDA_PROBS, 50)
                expected = (
                    ("flashinfer.top_k", {"is_deterministic": True})
                    if deterministic
                    else ("platform.top_k", {})
                )
                self.assertEqual(self.last_call(), expected)

    def test_top_k_under_deterministic_inference(self):
        self.set_layout(_parallel(1), deterministic_inference=True)
        sampling_renorm._top_k_renorm_prob(_CUDA_PROBS, 50)
        self.assertEqual(
            self.last_call(), ("flashinfer.top_k", {"is_deterministic": True})
        )


if __name__ == "__main__":
    unittest.main()
