import ctypes
import os
import unittest
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_utils
from sglang.srt.utils import cuda_vmm_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GPU_2 = "GPU-22222222-2222-2222-2222-222222222222"
GPU_7 = "GPU-77777777-7777-7777-7777-777777777777"


class TestP2pCacheFilename(CustomTestCase):
    def test_tp8_uuid_mask_has_short_and_order_sensitive_filename(self):
        uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        mask = ",".join(uuids)
        filename_for = custom_all_reduce_utils._gpu_p2p_cache_filename
        filename = filename_for(mask)

        self.assertLessEqual(len(os.fsencode(filename)), 255)
        self.assertEqual(filename, filename_for(mask))
        self.assertNotEqual(filename, filename_for(",".join(reversed(uuids))))
        self.assertNotEqual(filename, filename_for(",".join(uuids[:-1])))

    def test_short_integer_mask_keeps_legacy_filename(self):
        self.assertEqual(
            custom_all_reduce_utils._gpu_p2p_cache_filename("7,2"),
            "gpu_p2p_access_cache_for_7,2.json",
        )

    def test_long_integer_mask_also_has_short_filename(self):
        mask = ",".join(str(i) for i in range(128))
        filename = custom_all_reduce_utils._gpu_p2p_cache_filename(mask)
        self.assertLessEqual(len(os.fsencode(filename)), 255)

    def test_hashed_cache_filename_is_scoped_by_hostname(self):
        mask = "GPU-a,GPU-b"
        with patch.object(
            custom_all_reduce_utils.socket, "gethostname", return_value="node-a"
        ):
            name_a = custom_all_reduce_utils._gpu_p2p_cache_filename(mask)
            name_a_repeat = custom_all_reduce_utils._gpu_p2p_cache_filename(mask)
        with patch.object(
            custom_all_reduce_utils.socket, "gethostname", return_value="node-b"
        ):
            name_b = custom_all_reduce_utils._gpu_p2p_cache_filename(mask)
        self.assertEqual(name_a, name_a_repeat)
        self.assertNotEqual(name_a, name_b)


class TestCudaVisibleDevices(CustomTestCase):
    def setUp(self):
        uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        uuids[2], uuids[7] = GPU_2, GPU_7
        self.nvml_uuids = self.enterContext(
            patch.object(torch.cuda, "_raw_device_uuid_nvml", return_value=uuids)
        )
        self.nvml = self.enterContext(patch.object(cuda_vmm_utils, "pynvml"))
        self.enterContext(patch.dict(os.environ))

    def test_integer_mask(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "7,2"
        self.assertEqual(
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:1")), 2
        )
        self.nvml_uuids.assert_not_called()

    def test_unset_mask(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        with patch.object(torch.cuda, "device_count", return_value=8):
            self.assertEqual(
                cuda_vmm_utils.get_physical_device_id(torch.device("cuda:3")), 3
            )
        self.nvml_uuids.assert_not_called()

    def test_uuid_mask_preserves_order(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        self.assertEqual(
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:0")), 7
        )
        self.assertEqual(
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:1")), 2
        )

    def test_unique_uuid_prefix(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-7777"
        self.assertEqual(
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:0")), 7
        )

    def test_ambiguous_uuid_prefix(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_2},GPU-7777"
        self.nvml_uuids.return_value[0] = "GPU-77778888-7777-7777-7777-777777777777"
        with self.assertRaisesRegex(RuntimeError, "device 1 is not visible"):
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:1"))

    def test_uuid_mask_rejected_on_hip(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_7
        with (
            patch.object(torch.version, "hip", "7.0.0"),
            self.assertRaisesRegex(
                ValueError, "GPU UUID topology mapping requires CUDA"
            ),
        ):
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:0"))
        self.nvml_uuids.assert_not_called()

    def test_missing_nvml_device_index_helper(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_7
        with patch.object(torch.cuda, "_get_nvml_device_index", None):
            with self.assertRaisesRegex(RuntimeError, "NVML device-index helper"):
                cuda_vmm_utils.get_physical_device_id(torch.device("cuda:0"))
        self.nvml_uuids.assert_not_called()

    def test_unsupported_masks(self):
        masks = (f"{GPU_7},2", GPU_7.removeprefix("GPU-"), GPU_7.lower(), "invalid")
        for mask in masks:
            with self.subTest(mask=mask):
                os.environ["CUDA_VISIBLE_DEVICES"] = mask
                with self.assertRaisesRegex(ValueError, "only integer ordinals"):
                    cuda_vmm_utils.get_physical_device_id(torch.device("cuda:0"))
        self.nvml_uuids.assert_not_called()

    def test_mig_mask(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"MIG-{GPU_7}/0/0"
        with self.assertRaisesRegex(ValueError, "MIG devices cannot be mapped"):
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:0"))
        self.nvml_uuids.assert_not_called()

    def test_nvml_lookup_failure_is_shared_by_all_ranks(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"

        self.nvml_uuids.side_effect = [
            self.nvml_uuids.return_value,
            OSError("NVML UUID lookup failed"),
        ]
        group = object()
        with (
            patch.object(custom_all_reduce_utils, "dist") as dist,
            patch.object(
                custom_all_reduce_utils,
                "in_the_same_node_as",
                return_value=[True, True],
            ),
            patch.object(custom_all_reduce_utils, "is_full_nvlink") as is_full_nvlink,
            self.assertLogs(
                custom_all_reduce_utils.logger, level="WARNING"
            ) as warnings,
        ):
            dist.get_backend.return_value = "gloo"
            dist.get_world_size.return_value = 2
            for rank, local_index in enumerate((7, -1)):
                with self.subTest(rank=rank):
                    dist.get_rank.return_value = rank

                    def all_gather(outputs, value, *, group):
                        self.assertEqual(int(value), local_index)
                        outputs[0].fill_(7)
                        outputs[1].fill_(-1)

                    dist.all_gather.side_effect = all_gather
                    with self.assertRaisesRegex(RuntimeError, "on all ranks"):
                        custom_all_reduce_utils.can_use_custom_all_reduce_with_nvlink(
                            group, torch.device("cuda", rank), [2], "CustomAllreduce"
                        )
            self.assertEqual(dist.all_gather.call_count, 2)
            is_full_nvlink.assert_not_called()
        self.assertEqual(len(warnings.output), 1)
        self.assertIn("cuda:1: NVML UUID lookup failed", warnings.output[0])

    def test_nvlink_query_failure_is_shared_by_all_ranks(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        group = object()
        with (
            patch.object(custom_all_reduce_utils, "dist") as dist,
            patch.object(
                custom_all_reduce_utils,
                "in_the_same_node_as",
                return_value=[True, True],
            ),
            patch.object(
                custom_all_reduce_utils,
                "is_full_nvlink",
                side_effect=[True, RuntimeError("NVML link query failed")],
            ) as is_full_nvlink,
            patch.object(custom_all_reduce_utils, "can_p2p") as can_p2p,
            self.assertLogs(
                custom_all_reduce_utils.logger, level="WARNING"
            ) as warnings,
        ):
            dist.get_backend.return_value = "gloo"
            dist.get_world_size.return_value = 2
            for rank, local_nvlink in enumerate((1, -1)):
                with self.subTest(rank=rank):
                    dist.get_rank.return_value = rank
                    calls = {"n": 0}

                    def all_gather(outputs, value, *, group):
                        calls["n"] += 1
                        if calls["n"] == 1:
                            outputs[0].fill_(7)
                            outputs[1].fill_(2)
                        else:
                            self.assertEqual(int(value), local_nvlink)
                            outputs[0].fill_(1)
                            outputs[1].fill_(-1)

                    dist.all_gather.side_effect = all_gather
                    with self.assertRaisesRegex(
                        RuntimeError, "NVLink topology on all ranks"
                    ):
                        custom_all_reduce_utils.can_use_custom_all_reduce_with_nvlink(
                            group, torch.device("cuda", rank), [2], "CustomAllreduce"
                        )
            self.assertEqual(is_full_nvlink.call_count, 2)
            self.assertEqual(dist.all_gather.call_count, 4)
            can_p2p.assert_not_called()
        self.assertEqual(len(warnings.output), 1)
        self.assertIn("cuda:1: NVML link query failed", warnings.output[0])

    def test_fabric_clique_uses_physical_index(self):
        class FabricInfo(ctypes.Structure):
            _fields_ = [
                ("clusterUuid", ctypes.c_ubyte * 16),
                ("state", ctypes.c_uint),
                ("partitionId", ctypes.c_uint),
            ]

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        fabric = FabricInfo((ctypes.c_ubyte * 16)(*range(16)), 3, 12)
        self.nvml.c_nvmlGpuFabricInfo_t.return_value = fabric
        with patch.object(cuda_vmm_utils, "_NVML_GPU_FABRIC_INFO_V3_TYPE", None):
            self.assertEqual(
                cuda_vmm_utils._gpu_fabric_clique(torch.device("cuda:0")),
                (bytes(range(16)), 12),
            )
        self.nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(7)
        self.nvml.nvmlShutdown.assert_called_once()

    def test_fabric_clique_nvml_init_failure_still_gathers(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_7
        self.nvml.nvmlInit.side_effect = RuntimeError("NVML init failed")
        group = object()
        with patch.object(custom_all_reduce_utils, "dist") as dist:
            dist.get_world_size.return_value = 2
            self.assertFalse(
                custom_all_reduce_utils.is_one_nvlink_clique(
                    group, torch.device("cuda:0")
                )
            )
            dist.all_gather_object.assert_called_once_with(
                [None, None], None, group=group
            )
        self.nvml.nvmlShutdown.assert_not_called()


if __name__ == "__main__":
    unittest.main()
