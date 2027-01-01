"""CPU ABI/loader contract checks for the NPU CopySFA adapter."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import npu_copy_sfa as adapter
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


def _inputs():
    query = torch.zeros(4, 4, 512, dtype=torch.bfloat16)
    rope = torch.zeros(4, 4, 64, dtype=query.dtype)
    metadata = [torch.empty(0, dtype=torch.int32) for _ in range(11)]
    metadata[3] = torch.zeros(4, 2048, dtype=torch.int32)
    metadata[4] = torch.zeros_like(metadata[3])
    return [
        query,
        rope,
        torch.empty(0),
        torch.empty(0),
        *metadata,
        123,
        torch.empty_like(query),
        0.1,
    ]


class TestCopySfaAdapterContract(CustomTestCase):
    def test_operator_receives_split_and_resident_contract(self):
        for full_visible, refresh in ((False, False), (True, False), (True, True)):
            with self.subTest(full_visible=full_visible, refresh=refresh):
                args = _inputs()
                resident = {
                    name: object()
                    for name in (
                        "current",
                        "positions",
                        "valid",
                        "request_slots",
                        "req_to_token",
                        "resident_end",
                        "host_token_capacity",
                        "dram_rope_dev_ptr",
                    )
                }
                calls = []

                def native_operator(
                    *native_args, full_visible, resident_refresh_tail, **kwargs
                ):
                    self.assertEqual(len(native_args), 18)
                    self.assertEqual(
                        [a is b for a, b in zip(native_args, args)],
                        [True] * 18,
                    )
                    self.assertEqual(native_args[7].shape, (4, 2048))
                    self.assertEqual(native_args[8].shape, (4, 2048))
                    self.assertEqual(kwargs, resident)
                    calls.append((full_visible, resident_refresh_tail))
                    native_args[16].fill_(2)

                adapter.fused_scatter_copy_sparse_flash_attention(
                    *args,
                    operator=native_operator,
                    full_visible=full_visible,
                    resident_refresh_tail=refresh,
                    **resident,
                )
                self.assertEqual(calls, [(full_visible, refresh)])
                self.assertTrue(torch.all(args[16] == 2))

    def test_missing_native_registration_fails_before_graph(self):
        package = ModuleType("sgl_kernel_npu")
        package.__path__ = []
        operators = ModuleType("sgl_kernel_npu.operators")
        operators.__path__ = []
        attention = ModuleType("sgl_kernel_npu.operators.attention")
        attention.__path__ = []
        attention.fused_scatter_copy_sparse_flash_attention_split = (
            lambda *args, **kwargs: None
        )
        with (
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": package,
                    "sgl_kernel_npu.operators": operators,
                    "sgl_kernel_npu.operators.attention": attention,
                },
            ),
            patch.object(torch.ops, "npu", SimpleNamespace()),
            self.assertRaisesRegex(
                RuntimeError,
                "Copy-SFA requires an sgl-kernel-npu A3 wheel",
            ),
        ):
            adapter.load_copy_sfa_operator()


if __name__ == "__main__":
    unittest.main()
