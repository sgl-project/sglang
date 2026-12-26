import asyncio
import os
import unittest

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from transformers import AutoModelForCausalLM

from sglang.srt.distributed.parallel_state import get_default_distributed_backend
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    EndWeightUpdateReqInput,
    GetWeightsByNameReqInput,
)
from sglang.srt.utils import get_device, get_device_module
from sglang.srt.weight_sync.utils import update_weights
from sglang.test.ci.ci_register import register_cuda_ci, register_xpu_ci
from sglang.test.test_utils import DEFAULT_SMALL_MODEL_NAME_FOR_TEST, CustomTestCase

register_cuda_ci(est_time=49, stage="base-b", runner_config="1-gpu-small")
register_xpu_ci(est_time=65, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)


class AsyncEngine(Engine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    async def update_weights_from_tensor(self, update_weights_request):
        return await self.tokenizer_manager.update_weights_from_tensor(
            update_weights_request, None
        )

    async def begin_weight_update(self):
        return await self.tokenizer_manager.begin_weight_update(
            BeginWeightUpdateReqInput(), None
        )

    async def end_weight_update(self):
        return await self.tokenizer_manager.end_weight_update(
            EndWeightUpdateReqInput(), None
        )

    async def get_weights_by_name(self, name, truncate_size=2):
        return await self.tokenizer_manager.get_weights_by_name(
            GetWeightsByNameReqInput(name=name, truncate_size=truncate_size), None
        )


def is_distributed_available():
    """Check if distributed training environment is available"""
    required_vars = ["RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"]
    return all(var in os.environ for var in required_vars)


def setup_single_process_distributed():
    """Setup distributed environment for single process testing"""
    if not is_distributed_available():
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12356"
        os.environ["LOCAL_RANK"] = "0"


class TestUtilsUpdateWeights(CustomTestCase):
    """Test class for utils.update_weights function"""

    def _callTestMethod(self, method):
        # A failed attempt leaves mutated weights and a closed asyncio.run loop.
        # Retrying against the same Engine can hang waiting for its receive task.
        with envs.SGLANG_TEST_MAX_RETRY.override(0):
            return super()._callTestMethod(method)

    @classmethod
    def setUpClass(cls):
        """Setup distributed environment and test fixtures for the entire test class"""
        cls.setup_distributed()
        cls.setup_test_engine()
        cls.setup_test_model()
        cls.setup_device_mesh()

    @classmethod
    def tearDownClass(cls):
        """Cleanup after all tests"""
        if hasattr(cls, "engine") and cls.engine:
            cls.engine.shutdown()

        # Cleanup distributed
        if dist.is_initialized():
            dist.destroy_process_group()

    @classmethod
    def setup_distributed(cls):
        """Setup distributed environment for testing"""
        setup_single_process_distributed()

        if not dist.is_initialized():
            try:
                dist.init_process_group(
                    backend=get_default_distributed_backend(get_device())
                )
            except Exception as e:
                raise unittest.SkipTest(
                    f"Could not initialize distributed backend: {e}"
                )

        cls.rank = dist.get_rank()
        cls.world_size = dist.get_world_size()

        if get_device_module().is_available():
            get_device_module().set_device(
                cls.rank % get_device_module().device_count()
            )

        # Set up environment variables
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        os.environ["NCCL_CUMEM_ENABLE"] = "0"
        os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "4"
        os.environ["CUDA_MODULE_LOADING"] = "AUTO"

    @classmethod
    def setup_test_engine(cls):
        """Setup test engine"""
        if cls.rank == 0:
            cls.engine = AsyncEngine(
                model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
                dtype="bfloat16",
                mem_fraction_static=0.3,
                enable_memory_saver=True,
                tp_size=cls.world_size,
                disable_cuda_graph=False,
            )
        else:
            cls.engine = None

    @classmethod
    def setup_test_model(cls):
        """Load test model"""
        try:
            cls.model = AutoModelForCausalLM.from_pretrained(
                DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
                device_map="cpu",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                torch_dtype=(
                    torch.float16
                    if get_device_module().is_available()
                    else torch.float32
                ),
            )
        except Exception as e:
            raise unittest.SkipTest(f"Could not load test model: {e}")

    @classmethod
    def setup_device_mesh(cls):
        """Create device mesh for testing"""
        if not get_device_module().is_available():
            raise unittest.SkipTest("No accelerator available for device mesh")

        cls.device_mesh_key = "tp"
        cls.mesh = init_device_mesh(
            get_device(), (cls.world_size,), mesh_dim_names=(cls.device_mesh_key,)
        )

    def test_utils_update_weights(self):
        """A successful update must write each named tensor, and only those tensors."""

        async def async_test():
            # o_proj is not fused or tied to another parameter. Using two layers
            # with identical shapes and distinct, exactly representable values
            # also catches swapped name/tensor associations.
            updated_values = {
                "model.layers.0.self_attn.o_proj.weight": 1.25,
                "model.layers.1.self_attn.o_proj.weight": 1.5,
            }
            untouched_name = "model.layers.2.self_attn.o_proj.weight"
            truncate_size = 2

            async def read_weight(name):
                values = await self.engine.get_weights_by_name(name, truncate_size)
                self.assertIsNotNone(values, f"Weight readback failed: {name}")
                actual = torch.tensor(values, dtype=torch.float32)
                expected_shape = self.model.get_parameter(name)[:truncate_size].shape
                self.assertEqual(actual.shape, expected_shape, name)
                return actual

            before = {
                name: await read_weight(name)
                for name in [*updated_values, untouched_name]
            }
            params_batch = []
            for name, value in updated_values.items():
                self.assertFalse(
                    torch.equal(before[name], torch.full_like(before[name], value)),
                    f"Updated value must differ from the initial weight: {name}",
                )
                tensor = self.model.get_parameter(name)
                params_batch.append(
                    (name, torch.full_like(tensor, value).to(get_device()))
                )

            await self.engine.begin_weight_update()
            try:
                result = await update_weights(
                    engine=self.engine,
                    params_batch=params_batch,
                    device_mesh_key=self.device_mesh_key,
                    device_mesh=self.mesh,
                    load_format=None,
                )
            finally:
                await self.engine.end_weight_update()

            self.assertIn("Success", result)
            for name, value in updated_values.items():
                torch.testing.assert_close(
                    await read_weight(name),
                    torch.full_like(before[name], value),
                    rtol=0,
                    atol=0,
                    msg=f"Updated weight mismatch: {name}",
                )
            torch.testing.assert_close(
                await read_weight(untouched_name),
                before[untouched_name],
                rtol=0,
                atol=0,
                msg=f"Untouched weight changed: {untouched_name}",
            )

        # Run the async test
        asyncio.run(async_test())


if __name__ == "__main__":
    unittest.main()
