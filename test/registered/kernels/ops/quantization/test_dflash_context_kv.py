import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.linear import QKVParallelLinear
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.models.dflash import DFlashAttention
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@torch.inference_mode()
def _check_context_kv(rank: int):
    saver = TorchMemorySaverAdapter.create(enable=True)
    quant_config = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        packed_modules_mapping={},
    )
    quant_config.is_w4a16 = True
    x = torch.eye(256, device="cuda", dtype=torch.bfloat16)
    with published_topology(), torch.device("cuda", rank):
        for scale in (0.125, 0.25):
            with saver.region(tag="weights", enable_cpu_backup=True):
                layer = QKVParallelLinear(
                    hidden_size=256,
                    head_size=128,
                    total_num_heads=2,
                    total_num_kv_heads=1,
                    bias=False,
                    params_dtype=x.dtype,
                    quant_config=quant_config,
                    parallel_group="replicated",
                )
                layer.context_kv_width = 256
                # E2M1 codes 2, 4 and 6 represent 1, 2 and 4 respectively.
                layer.weight.fill_(0x22)
                layer.weight[256:384].fill_(0x44)
                layer.weight[384:].fill_(0x66)
                layer.weight_scale.fill_(1)
                layer.weight_scale_2.fill_(scale)
                layer.quant_method.process_weights_after_loading(layer)

            assert layer.context_kv_proj is not None
            assert not layer.context_kv_proj.state_dict()
            attn = SimpleNamespace(
                q_size=256, kv_size=128, v_scale=0.25, qkv_proj=layer
            )
            qkv, _ = layer(x)
            _, k, v = qkv.split([256, 128, 128], dim=-1)
            expected = k, v * attn.v_scale
            actual = DFlashAttention.kv_proj_only(attn, x)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            values = torch.full_like(k, 2 * scale)
            torch.testing.assert_close(actual, (values, values * 0.5), atol=0, rtol=0)
            saver.pause(tag="weights")
            saver.resume(tag="weights")
            restored = DFlashAttention.kv_proj_only(attn, x)
            torch.testing.assert_close(restored, actual, atol=0, rtol=0)


class TestDFlashContextKV(CustomTestCase):
    def test_full_qkv_parity_and_weight_resume(self):
        if get_platform().device_sm != 120:
            self.skipTest("Humming NVFP4 draft projection requires SM120")
        with TorchMemorySaverAdapter.create(enable=True).configure_subprocess():
            torch.multiprocessing.spawn(_check_context_kv, nprocs=1)


if __name__ == "__main__":
    unittest.main()
