"""Check collective configuration before the weight daemon creates groups."""

import unittest
from unittest import mock

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.runtime_context import get_context
from sglang.srt.weight_cache import daemon
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDaemonInit(CustomTestCase):
    def test_collective_flags_precede_group_creation(self):
        # Seed the process defaults and restore all four flags after the test.
        with (
            get_context().override_server_args(
                tp_size=2, disable_custom_all_reduce=True, enable_torch_symm_mem=True
            ) as args,
            mock.patch.object(
                daemon.current_platform, "get_device_uuid", return_value="gpu0"
            ),
            mock.patch.multiple(
                parallel_state,
                _ENABLE_CUSTOM_ALL_REDUCE=True,
                _ENABLE_TORCH_SYMM_MEM_ALL_REDUCE=False,
                _ENABLE_MSCCLPP=False,
                _ENABLE_FLASHINFER_ALLREDUCE_ONLY=False,
            ),
            mock.patch.object(
                parallel_state, "model_parallel_is_initialized", return_value=False
            ),
            mock.patch.object(torch.distributed, "is_initialized", return_value=False),
            mock.patch.object(
                parallel_state,
                "init_distributed_environment",
                side_effect=StopIteration,
            ) as init,
        ):
            cache = daemon.WeightCacheDaemon(
                args,
                gpu_id=0,
                tp_rank=0,
                pp_rank=0,
                dist_init_method="tcp://127.0.0.1:29500",
            )
            # Stop at the first group construction, without starting a real backend.
            with self.assertRaises(StopIteration):
                cache._init_distributed(args, None)
            init.assert_called_once()
            self.assertFalse(parallel_state._ENABLE_CUSTOM_ALL_REDUCE)
            self.assertTrue(parallel_state._ENABLE_TORCH_SYMM_MEM_ALL_REDUCE)


if __name__ == "__main__":
    unittest.main()
