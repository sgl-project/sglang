import ctypes
import os
import unittest
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_utils as caru
from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.utils import device as device_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GPU_2 = "GPU-22222222-2222-2222-2222-222222222222"
GPU_7 = "GPU-77777777-7777-7777-7777-777777777777"
MIG_7 = f"MIG-{GPU_7}/0/0"


class TestP2pCacheFilename(CustomTestCase):
    def test_uuid_mig_and_integer_masks(self):
        filename_for = caru._gpu_p2p_cache_filename
        self.assertEqual(filename_for("7,2"), "gpu_p2p_access_cache_for_7,2.json")

        long_int = filename_for(",".join(str(i) for i in range(128)))
        self.assertTrue(long_int.startswith("gpu_p2p_access_cache_for_sha256-"))
        self.assertLessEqual(len(os.fsencode(long_int)), 255)

        uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        mask = ",".join(uuids)
        hashed = filename_for(mask)
        self.assertTrue(hashed.startswith("gpu_p2p_access_cache_for_sha256-"))
        self.assertLessEqual(len(os.fsencode(hashed)), 255)
        self.assertEqual(hashed, filename_for(mask))
        self.assertNotEqual(hashed, filename_for(",".join(reversed(uuids))))
        self.assertNotEqual(hashed, filename_for(",".join(uuids[:-1])))

        mig_hashed = filename_for(MIG_7)
        self.assertTrue(mig_hashed.startswith("gpu_p2p_access_cache_for_sha256-"))
        self.assertNotIn("/", mig_hashed)

    def test_hashed_cache_filename_is_deterministic_and_host_independent(self):
        filename_for = caru._gpu_p2p_cache_filename
        mask = f"{GPU_7},{GPU_2}"
        with patch.object(caru.socket, "gethostname", return_value="node-a"):
            name_a = filename_for(mask)
        with patch.object(caru.socket, "gethostname", return_value="node-b"):
            name_b = filename_for(mask)
        self.assertEqual(name_a, name_b)
        self.assertNotEqual(name_a, filename_for(f"{GPU_2},{GPU_7}"))
        self.assertNotEqual(name_a, filename_for(GPU_7))


class TestCudaVisibleDevices(CustomTestCase):
    def setUp(self):
        self.uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        self.uuids[2], self.uuids[7] = GPU_2, GPU_7
        self.nvml = self.enterContext(patch.object(cuda_vmm_utils, "pynvml"))
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        self.enterContext(patch.dict(os.environ))
        self._configure_nvml_mock()

    def _configure_nvml_mock(self):
        def handle_by_uuid(uuid_str):
            if uuid_str == MIG_7:
                return ("mig", 7)
            if uuid_str in self.uuids:
                return ("gpu", self.uuids.index(uuid_str))
            raise ValueError(f"unknown UUID {uuid_str}")

        self.nvml.nvmlDeviceGetHandleByUUID.side_effect = handle_by_uuid
        self.nvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle.side_effect = (
            lambda handle: ("gpu", handle[1])
        )
        self.nvml.nvmlDeviceGetCount.side_effect = lambda: len(self.uuids)
        self.nvml.nvmlDeviceGetHandleByIndex.side_effect = lambda idx: ("gpu", idx)
        self.nvml.nvmlDeviceGetUUID.side_effect = lambda handle: self.uuids[handle[1]]
        self.nvml.nvmlDeviceGetIndex.side_effect = lambda handle: handle[1]

    def test_unset_empty_and_integer_masks(self):
        resolve = cuda_vmm_utils.resolve_physical_device_index
        for value in (None, ""):
            with self.subTest(value=value):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                if value is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = value
                self.assertEqual(resolve(torch.device("cuda:3")), 3)

        os.environ["CUDA_VISIBLE_DEVICES"] = " 7 , 2 "
        self.assertEqual(resolve(torch.device("cuda:1")), 2)
        self.nvml.nvmlInit.assert_not_called()

    def test_uuid_full_prefix_mig_and_fallback(self):
        resolve = cuda_vmm_utils.resolve_physical_device_index
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        self.assertEqual(resolve(torch.device("cuda:0")), 7)
        self.assertEqual(resolve(torch.device("cuda:1")), 2)

        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-7777"
        self.assertEqual(resolve(torch.device("cuda:0")), 7)

        os.environ["CUDA_VISIBLE_DEVICES"] = MIG_7
        self.assertEqual(resolve(torch.device("cuda:0")), 7)

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_2},GPU-7777"
        self.uuids[0] = "GPU-77778888-7777-7777-7777-777777777777"
        with self.assertRaises(ValueError):
            resolve(torch.device("cuda:1"))

        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_7
        with (
            patch.object(cuda_vmm_utils, "pynvml", None),
            patch.object(torch.cuda, "_get_nvml_device_index", return_value=7),
        ):
            self.assertEqual(resolve(torch.device("cuda:0")), 7)

        with (
            patch.object(cuda_vmm_utils, "pynvml", None),
            patch.object(torch.cuda, "_get_nvml_device_index", None),
        ):
            with self.assertRaisesRegex(ValueError, "without pynvml"):
                resolve(torch.device("cuda:0"))

    def test_fabric_clique_manages_nvml_and_init_failure_still_gathers(self):
        class FabricInfo(ctypes.Structure):
            _fields_ = [
                ("clusterUuid", ctypes.c_ubyte * 16),
                ("state", ctypes.c_uint),
                ("partitionId", ctypes.c_uint),
            ]

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        self.nvml.c_nvmlGpuFabricInfo_t.return_value = FabricInfo(
            (ctypes.c_ubyte * 16)(*range(16)), 3, 12
        )
        with patch.object(cuda_vmm_utils, "_NVML_GPU_FABRIC_INFO_V3_TYPE", None):
            self.assertEqual(
                cuda_vmm_utils._gpu_fabric_clique(torch.device("cuda:0")),
                (bytes(range(16)), 12),
            )
            self.assertTrue(cuda_vmm_utils.is_gpu_fabric_ready(torch.device("cuda:0")))
        self.assertEqual(self.nvml.nvmlInit.call_count, 2)
        self.assertEqual(self.nvml.nvmlShutdown.call_count, 2)
        self.nvml.nvmlDeviceGetHandleByUUID.assert_called_with(GPU_7)

        with patch.object(cuda_vmm_utils, "pynvml", None):
            self.assertFalse(cuda_vmm_utils.is_gpu_fabric_ready(torch.device("cuda:0")))

        self.nvml.reset_mock()
        self.nvml.nvmlInit.side_effect = RuntimeError("NVML init failed")
        group = object()
        with patch.object(caru, "dist") as dist:
            dist.get_world_size.return_value = 2
            self.assertFalse(caru.is_one_nvlink_clique(group, torch.device("cuda:0")))
            dist.all_gather_object.assert_called_once_with(
                [None, None], None, group=group
            )
        self.nvml.nvmlShutdown.assert_not_called()

    def test_mnnvl_fabric_detection_rejects_zero_cluster_uuid_hgx(self):
        class FabricInfoV3(ctypes.Structure):
            _fields_ = [
                ("version", ctypes.c_uint),
                ("clusterUuid", ctypes.c_ubyte * 16),
                ("state", ctypes.c_uint),
                ("cliqueId", ctypes.c_uint),
            ]

        self.addCleanup(device_utils.is_mnnvl_fabric_device.cache_clear)
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

        def set_fabric(cluster_uuid: bytes, state: int = 3, clique_id: int = 0):
            info = FabricInfoV3(
                0, (ctypes.c_ubyte * 16)(*cluster_uuid), state, clique_id
            )

            def _fill(_handle, ptr):
                ctypes.memmove(ptr, ctypes.byref(info), ctypes.sizeof(FabricInfoV3))

            self.nvml.nvmlDeviceGetGpuFabricInfoV.side_effect = _fill

        with (
            patch.object(cuda_vmm_utils, "_NVML_GPU_FABRIC_INFO_V3_TYPE", FabricInfoV3),
            patch.object(cuda_vmm_utils, "_NVML_GPU_FABRIC_INFO_V3_VERSION", 1),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(device_utils, "is_sail", return_value=False),
        ):
            # Single-node HGX NVSwitch baseboard: COMPLETED with all-zero clusterUuid.
            set_fabric(bytes(16), state=3, clique_id=0)
            self.assertTrue(cuda_vmm_utils.is_gpu_fabric_ready(torch.device("cuda:0")))
            self.assertFalse(
                cuda_vmm_utils.is_mnnvl_fabric_ready(torch.device("cuda:0"))
            )
            for gpu_name in (
                "NVIDIA H100 80GB HBM3",
                "NVIDIA B200",
                "NVIDIA B300 SXM6 AC",
            ):
                with (
                    self.subTest(hgx_gpu=gpu_name),
                    patch.object(torch.cuda, "get_device_name", return_value=gpu_name),
                ):
                    device_utils.is_mnnvl_fabric_device.cache_clear()
                    self.assertFalse(device_utils.is_mnnvl_fabric_device())

            # Multi-node HGX B200/B300 (SM100) must enforce intra-node DCP divisibility.
            with (
                patch.object(torch.cuda, "get_device_name", return_value="NVIDIA B200"),
                patch.object(device_utils, "get_platform") as mock_platform,
            ):
                mock_platform.return_value.is_sm100 = True
                device_utils.is_mnnvl_fabric_device.cache_clear()
                self.assertTrue(
                    device_utils.is_fi_a2a_supported(
                        dcp_size=8, tp_size=16, pp_size=1, nnodes=2
                    )
                )
                self.assertFalse(
                    device_utils.is_fi_a2a_supported(
                        dcp_size=16, tp_size=16, pp_size=1, nnodes=2
                    )
                )

            # Multi-node MNNVL domain (e.g. OEM/SM107) with non-zero clusterUuid.
            # Keep clique_id=0 and only one non-zero byte to isolate any(clusterUuid).
            set_fabric(bytes(15) + b"\x01", state=3, clique_id=0)
            self.assertTrue(
                cuda_vmm_utils.is_mnnvl_fabric_ready(torch.device("cuda:0"))
            )
            with (
                patch.object(
                    torch.cuda,
                    "get_device_name",
                    return_value="NVIDIA Graphics Device",
                ),
                patch.object(device_utils, "get_platform") as mock_platform,
            ):
                mock_platform.return_value.is_sm100 = True
                device_utils.is_mnnvl_fabric_device.cache_clear()
                self.assertTrue(device_utils.is_mnnvl_fabric_device())
                self.assertTrue(
                    device_utils.is_fi_a2a_supported(
                        dcp_size=16, tp_size=16, pp_size=1, nnodes=2
                    )
                )

            # Non-completed fabric state remains False even with non-zero UUID.
            set_fabric(bytes(15) + b"\x01", state=1, clique_id=0)
            self.assertFalse(
                cuda_vmm_utils.is_mnnvl_fabric_ready(torch.device("cuda:0"))
            )

            # GB200/GB300 name fast path stays True without querying NVML.
            self.nvml.reset_mock()
            with patch.object(
                torch.cuda, "get_device_name", return_value="NVIDIA GB200"
            ):
                device_utils.is_mnnvl_fabric_device.cache_clear()
                self.assertTrue(device_utils.is_mnnvl_fabric_device())
            self.nvml.nvmlInit.assert_not_called()

            # NVML init failure fails closed to False.
            self.nvml.nvmlInit.side_effect = RuntimeError("NVML init failed")
            with patch.object(
                torch.cuda,
                "get_device_name",
                return_value="NVIDIA Graphics Device",
            ):
                device_utils.is_mnnvl_fabric_device.cache_clear()
                self.assertFalse(device_utils.is_mnnvl_fabric_device())


if __name__ == "__main__":
    unittest.main()
