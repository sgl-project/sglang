# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA canonical rows bind the memory policy to the GPU's NUMA node while allocating."""

import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.scala import numa
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _fake_libnuma():
    lib = MagicMock()
    lib.numa_available.return_value = 0
    lib.numa_max_node.return_value = 1
    lib.get_mempolicy.return_value = 0
    lib.set_mempolicy.return_value = 0
    return lib


class TestMembindToGpuNode(CustomTestCase):
    def test_binds_gpu_node_and_restores(self):
        lib = _fake_libnuma()
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa.torch.cuda, "current_device", return_value=2),
            patch.object(numa, "get_libnuma", return_value=lib),
            patch.object(numa, "_query_numa_node_for_gpu", return_value=[1]),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(True),
        ):
            with numa.membind_to_gpu_node() as node:
                self.assertEqual(node, 1)
                mode, mask, maxnode = lib.set_mempolicy.call_args.args
                self.assertEqual(mode.value, numa._MPOL_BIND)
                self.assertEqual(int(mask[0]), 1 << 1)
                self.assertEqual(maxnode.value, 64)
        # the saved policy is restored on exit
        self.assertEqual(lib.set_mempolicy.call_count, 2)

    def test_noop_without_libnuma_or_node(self):
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa, "get_libnuma", return_value=None),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(True),
        ):
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
        lib = _fake_libnuma()
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa.torch.cuda, "current_device", return_value=0),
            patch.object(numa, "get_libnuma", return_value=lib),
            patch.object(numa, "_query_numa_node_for_gpu", return_value=[]),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(True),
        ):
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
        lib.set_mempolicy.assert_not_called()

    def test_disabled_by_auto_numa_bind_switch(self):
        lib = _fake_libnuma()
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa, "get_libnuma", return_value=lib),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(False),
        ):
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
        lib.set_mempolicy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
