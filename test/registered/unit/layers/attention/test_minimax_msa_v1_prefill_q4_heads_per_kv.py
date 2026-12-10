"""CPU unit test for the MSA-v1 NVFP4 prefill kernel choice by Q heads per KV head.

At 16 Q heads per KV head ``MSAV1PrefillPlan`` runs the stock Q8KV4 kernel. At 8 it
runs the Q8KV4 kernel built for 8 when the installed MSA wrapper takes
``q_heads_per_kv`` and that kernel builds; otherwise it warns once and keeps the
dequantize + Q8K8 path. The MSA wrappers, the kernel build and the NVFP4 dequant
are faked, so this needs no GPU and no MSA install.
"""

import logging
import unittest
from unittest import mock

import torch

from sglang.srt.layers.attention.minimax_sparse_ops import msa_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PAGE = 128
_NUM_PAGES = 2


class _FakeWrapper:
    def __init__(self, *args, **kwargs):
        self.init_args = (args, kwargs)

    def plan(self, *args, **kwargs):
        self.plan_kwargs = kwargs

    def run(self, q, *args, **kwargs):
        return torch.zeros(q.shape, dtype=torch.bfloat16)


class _FakeQ4Wrapper(_FakeWrapper):
    pass


class _FakeQ8K8Wrapper(_FakeWrapper):
    pass


class _PatchedQ4Wrapper:
    def __init__(self, q_heads_per_kv: int = 16) -> None:
        pass


class _StockQ4Wrapper:
    def __init__(self) -> None:
        pass


def _fake_dequant(packed, scales):
    return torch.zeros((packed.shape[0], _PAGE, 128), dtype=torch.uint8)


def _plan(prefer_qmul4=True):
    plan = msa_plan.MSAV1PrefillPlan.__new__(msa_plan.MSAV1PrefillPlan)
    plan.prefer_qmul4 = prefer_qmul4
    plan.cu_seqlens_q = torch.tensor([0, 4], dtype=torch.int32)
    plan.cu_seqlens_k = torch.tensor([0, 4], dtype=torch.int32)
    plan.source_page_table = torch.zeros((1, 1), dtype=torch.int32)
    plan.page_table = torch.zeros((1, 1), dtype=torch.int32)
    plan.physical_pages = torch.zeros(1, dtype=torch.long)
    plan.total_k = 4
    plan.total_rows = 1
    plan.max_seqlen_q = 4
    plan.max_seqlen_k = 4
    plan.attention = None
    return plan


def _attend(plan, num_q_heads, num_kv_heads=1):
    cache_shape = (_NUM_PAGES, num_kv_heads, _PAGE, 64)
    scale_shape = (_NUM_PAGES, num_kv_heads, _PAGE, 8)
    plan.run_attention(
        torch.zeros((4, num_q_heads, 128)),
        torch.zeros(cache_shape, dtype=torch.uint8),
        torch.zeros(cache_shape, dtype=torch.uint8),
        torch.zeros((num_kv_heads, 4, 16), dtype=torch.int32),
        sm_scale=128**-0.5,
        k_scale=torch.zeros(scale_shape, dtype=torch.uint8),
        v_scale=torch.zeros(scale_shape, dtype=torch.uint8),
        global_scale=torch.ones(1, dtype=torch.float32),
    )
    return plan.attention


class TestMSAV1PrefillQ4HeadsPerKv(CustomTestCase):
    def setUp(self):
        self.builds = []
        self.build_error = None

        def build(device):
            self.builds.append(device)
            if self.build_error is not None:
                raise self.build_error

        patches = mock.patch.multiple(
            msa_plan,
            MSA_V1_PREFILL_ATTENTION_AVAILABLE=True,
            MSA_V1_PREFILL_ATTENTION_Q4_AVAILABLE=True,
            MSA_V1_PREFILL_DEQUANT_AVAILABLE=True,
            MSA_V1_PREFILL_ATTENTION_Q4_HALF_HEADS_AVAILABLE=True,
            _PrefillAttentionWrapper=_FakeQ8K8Wrapper,
            _PrefillAttentionQ4Wrapper=_FakeQ4Wrapper,
            _dequantize_nvfp4_to_fp8=_fake_dequant,
            _load_prefill_q4_half_heads_kernel=build,
            _prefill_q4_half_heads_ready=None,
        )
        patches.start()
        self.addCleanup(patches.stop)

    def _set_supported(self, supported):
        msa_plan.MSA_V1_PREFILL_ATTENTION_Q4_HALF_HEADS_AVAILABLE = supported

    def test_capability_reads_wrapper_signature(self):
        self.assertTrue(msa_plan._wrapper_takes_q_heads_per_kv(_PatchedQ4Wrapper))
        self.assertFalse(msa_plan._wrapper_takes_q_heads_per_kv(_StockQ4Wrapper))
        self.assertFalse(msa_plan._wrapper_takes_q_heads_per_kv(None))

    def test_8_heads_supported_runs_native_q8kv4(self):
        with self.assertNoLogs(msa_plan.logger, level=logging.WARNING):
            for _ in range(2):
                attention = _attend(_plan(), num_q_heads=8)
                self.assertIsInstance(attention, _FakeQ4Wrapper)
                self.assertEqual(attention.init_args, ((), {"q_heads_per_kv": 8}))
        self.assertEqual(len(self.builds), 1)  # built once per process

    def test_8_heads_two_kv_heads_runs_native_q8kv4(self):
        attention = _attend(_plan(), num_q_heads=16, num_kv_heads=2)
        self.assertEqual(attention.init_args, ((), {"q_heads_per_kv": 8}))

    def test_8_heads_unsupported_falls_back_with_one_warning(self):
        self._set_supported(False)
        with self.assertLogs(msa_plan.logger, level=logging.WARNING) as logs:
            for _ in range(3):
                self.assertIsInstance(_attend(_plan(), num_q_heads=8), _FakeQ8K8Wrapper)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("q_heads_per_kv", logs.records[0].getMessage())
        self.assertEqual(self.builds, [])

    def test_8_heads_build_failure_falls_back_with_one_warning(self):
        self.build_error = RuntimeError("nvcc failed")
        with self.assertLogs(msa_plan.logger, level=logging.WARNING) as logs:
            for _ in range(3):
                self.assertIsInstance(_attend(_plan(), num_q_heads=8), _FakeQ8K8Wrapper)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("nvcc failed", logs.records[0].getMessage())
        self.assertEqual(len(self.builds), 1)

    def test_16_heads_unchanged(self):
        for supported in (True, False):
            with self.subTest(supported=supported):
                self._set_supported(supported)
                msa_plan._prefill_q4_half_heads_ready = None
                with self.assertNoLogs(msa_plan.logger, level=logging.WARNING):
                    attention = _attend(_plan(), num_q_heads=16)
                self.assertIsInstance(attention, _FakeQ4Wrapper)
                self.assertEqual(attention.init_args, ((), {}))
                self.assertEqual(self.builds, [])
                self.assertIsNone(msa_plan._prefill_q4_half_heads_ready)

    def test_without_qmul4_8_heads_keeps_q8k8_without_probing(self):
        self._set_supported(False)
        with self.assertNoLogs(msa_plan.logger, level=logging.WARNING):
            attention = _attend(_plan(prefer_qmul4=False), num_q_heads=8)
        self.assertIsInstance(attention, _FakeQ8K8Wrapper)
        self.assertIsNone(msa_plan._prefill_q4_half_heads_ready)

    def test_other_ratios_keep_q8k8_without_probing(self):
        attention = _attend(_plan(), num_q_heads=4)
        self.assertIsInstance(attention, _FakeQ8K8Wrapper)
        self.assertEqual(self.builds, [])


if __name__ == "__main__":
    unittest.main()
