# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA canonical rows bind the memory policy to the GPU's NUMA node while allocating."""

import ctypes
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.scala import numa
from sglang.srt.scala.canonical import CanonicalHostStorage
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
    def test_canonical_allocation_owns_exact_bytes_until_last_layer_view(self):
        """A non-power-of-two mirror must stay pinned while a transfer owns a view."""
        backing = torch.full((3, 5, 7), -1, dtype=torch.bfloat16)
        events = []

        @contextmanager
        def bind():
            events.append("bind")
            yield 1
            events.append("restore")

        def allocate(size):
            self.assertEqual(size, backing.nbytes)
            events.append("allocate")
            return ctypes.c_void_p(backing.data_ptr())

        with (
            patch("sglang.srt.scala.canonical.membind_to_gpu_node", bind),
            patch(
                "sglang.srt.distributed.device_communicators.cuda_wrapper.CudaRTLibrary"
            ) as runtime,
        ):
            runtime.return_value.cudaHostAlloc.side_effect = allocate
            runtime.return_value.cudaFreeHost.side_effect = lambda ptr: events.append(
                ptr.value
            )
            storage = CanonicalHostStorage.like(backing[0], layer_count=3)
        self.assertEqual(storage.nbytes, backing.nbytes)
        self.assertEqual(storage.buffer.shape, backing.shape)
        self.assertEqual(storage.buffer.dtype, backing.dtype)
        self.assertTrue(storage.buffer.is_contiguous())
        self.assertEqual(backing.count_nonzero().item(), 0)
        layer = storage.layers[-1]
        del storage
        self.assertEqual(events, ["bind", "allocate", "restore"])
        self.assertEqual(layer.data_ptr(), backing[-1].data_ptr())
        del layer
        self.assertEqual(events, ["bind", "allocate", "restore", backing.data_ptr()])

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
