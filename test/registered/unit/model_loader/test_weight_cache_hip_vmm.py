# SPDX-License-Identifier: Apache-2.0
import os
import socket
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.utils import hip_vmm_utils as hip
from sglang.srt.weight_cache import transport, vmm_driver
from sglang.srt.weight_cache.protocol import UnsupportedQuantForIPCError, recv_msg
from sglang.srt.weight_cache.transport import VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_driver import HipVmmDriver
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class HipVmmCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.moe = SimpleNamespace(enable_eplb=False)
        self.enterContext(mock.patch.object(transport, "is_hip", return_value=True))
        self.enterContext(
            mock.patch.object(
                transport, "get_exec", return_value=SimpleNamespace(moe=self.moe)
            )
        )

    def test_eplb_cannot_move_read_only_experts(self):
        self.moe.enable_eplb = True
        with self.assertRaisesRegex(ValueError, "--enable-eplb"):
            transport.check_hip_vmm_support("vmm_fd", "")
        transport.check_hip_vmm_support("torch_ipc", "")

    def test_fp8_normalization_requires_a_matching_post_load_dtype(self):
        fp8 = SimpleNamespace(is_fp8_fnuz=mock.Mock(return_value=True))
        with mock.patch.dict(
            sys.modules, {"sglang.kernels.ops.quantization.fp8_kernel": fp8}
        ):
            with self.assertRaisesRegex(
                UnsupportedQuantForIPCError, "MI300X.*e4m3fnuz"
            ):
                transport.check_hip_vmm_support("vmm_fd", "fp8")
            transport.check_hip_vmm_support("vmm_fd", "")
            transport.check_hip_vmm_support("torch_ipc", "fp8")
            with mock.patch.object(transport, "is_hip", return_value=False):
                transport.check_hip_vmm_support("vmm_fd", "fp8")
            fp8.is_fp8_fnuz.return_value = False
            transport.check_hip_vmm_support("vmm_fd", "fp8")


class HipDriverTest(unittest.TestCase):
    def setUp(self):
        self.lib = mock.Mock()
        for name in hip._PROTOTYPES:
            getattr(self.lib, name).return_value = 0
        self.lib.hipGetErrorString.return_value = b"test failure"
        self.enterContext(mock.patch.object(hip, "_hip", return_value=self.lib))
        # The transport resolves the device and reads free memory through the
        # platform, which on ROCm is torch.cuda. Stating it here keeps these
        # cases off the host's own platform, which need not be an AMD one and
        # on a GPU-less runner implements neither.
        self.enterContext(
            mock.patch.object(
                transport,
                "current_platform",
                SimpleNamespace(
                    device_type="rocm",
                    is_cuda_alike=lambda: True,
                    get_device=lambda device_id=0: torch.device("cpu"),
                    get_available_memory=lambda device_id=0: torch.cuda.mem_get_info(
                        device_id
                    ),
                    empty_cache=lambda: torch.cuda.empty_cache(),
                    synchronize=lambda: torch.cuda.synchronize(),
                ),
            )
        )
        self.fds = [os.memfd_create("mock-hip-native") for _ in range(2)]
        for fd in self.fds:
            self.addCleanup(os.close, fd)
        self.driver = HipVmmDriver()
        self.prop = self.driver.prop(3)
        for name, value in (
            ("hipMemGetAllocationGranularity", 512),
            ("hipMemAddressReserve", 8192),
            ("hipMemCreate", 123),
            ("hipMemImportFromShareableHandle", 456),
        ):
            getattr(self.lib, name).side_effect = self.write_output(value)

    @staticmethod
    def write_output(value):
        def write(out, *args):
            out._obj.value = value
            return 0

        return write

    def test_map_failure_rolls_back_and_releases_every_import(self):
        self.lib.hipMemSetAccess.side_effect = [0, 1]
        with (
            mock.patch("sglang.srt.weight_cache.transport.is_hip", return_value=True),
            mock.patch("torch.accelerator.current_device_index", return_value=3),
        ):
            backend = VmmFdTransportBackend()
            with self.assertRaisesRegex(RuntimeError, "hipMemSetAccess"):
                backend._map_imported(self.fds, [512, 512])
        self.assertEqual(self.lib.hipMemRelease.call_count, 2)
        self.assertEqual(self.lib.hipMemUnmap.call_count, 2)
        self.lib.hipMemAddressFree.assert_called_once()

    def test_client_maps_hip_fds_read_only(self):
        with (
            mock.patch.object(transport, "is_hip", return_value=True),
            mock.patch.object(
                hip, "export_hip_posix_fd", side_effect=lambda _: os.dup(self.fds[0])
            ),
            mock.patch("torch.accelerator.current_device_index", return_value=3),
        ):
            exporter = VmmFdTransportBackend()
            exporter._handles = [123, 124]
            exporter._alloc_sizes = [512, 1024]
            client = VmmFdTransportBackend()
            sender, receiver = socket.socketpair()
            with sender, receiver:
                try:
                    exporter.send_fetch_state_response(
                        sender, config={}, entries={}, pid=1
                    )
                    client.recv_fetch_state_response(receiver, recv_msg(receiver))
                    self.assertEqual(client.num_allocations, 2)
                    self.assertEqual(
                        [
                            call.args[2]._obj.flags
                            for call in self.lib.hipMemSetAccess.call_args_list
                        ],
                        [hip._HIP_MEM_ACCESS_FLAGS_PROT_READ] * 2,
                    )
                finally:
                    client.close()

    def test_rechecks_headroom_before_packing_each_allocation(self):
        with mock.patch.object(transport, "is_hip", return_value=True):
            backend = VmmFdTransportBackend(
                device=torch.device("cpu"),
                prop=self.prop,
                granularity=512,
                max_alloc_bytes=512,
            )
        inputs = {
            "first": (torch.full((512,), 1, dtype=torch.uint8), True),
            "second": (torch.full((512,), 2, dtype=torch.uint8), True),
        }
        packed = []

        def tensor_from_pointer(pointer, size, *, device_id):
            tensor = torch.empty(size, dtype=torch.uint8)
            packed.append(tensor)
            return tensor

        free = [(768, 2048), (768, 2048), (256, 2048), (768, 2048)]
        try:
            with (
                mock.patch("torch.accelerator.current_device_index", return_value=0),
                mock.patch("torch.cuda.mem_get_info", side_effect=free),
                mock.patch("torch.cuda.synchronize"),
                mock.patch("torch.cuda.empty_cache"),
                mock.patch.object(
                    transport, "tensor_from_pointer", side_effect=tensor_from_pointer
                ),
                mock.patch.object(
                    vmm_driver, "pack_slot", wraps=transport.pack_slot
                ) as spill,
            ):
                backend.prepare_export(inputs)
                spill.assert_called_once()
            self.assertEqual([tensor.unique().item() for tensor in packed], [1, 2])
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main()
