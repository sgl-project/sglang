"""Wan2.2-T2V-A14B ModelSlim W4A4 dual-scale loading and inference on A5."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=45, suite="nightly-acc-test-4-npu-a5", nightly=True)


class TestWanDualScaleProjection(unittest.TestCase):
    @torch.inference_mode()
    def test_self_attention_q_tp8(self):
        import torch_npu
        from sgl_kernel_npu.operators import data_move, matmul, quant
        from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

        from sglang.multimodal_gen.configs.models.dits.wanvideo import (
            WanVideoArchConfig,
        )
        from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
        from sglang.multimodal_gen.runtime.layers.quantization.modelslim import (
            ModelSlimConfig,
        )
        from sglang.multimodal_gen.runtime.utils.quantization_utils import (
            process_model_weights_after_loading,
        )

        self.assertIs(get_hardware().generation, Generation.ARCH35)
        # Wan2.2 has 40 x 128 channels. A column-parallel Q projection needs
        # no collective: exercise one nonzero TP8 rank with the full checkpoint.
        width, tp, rank = 5120, 8, 3
        prefix = "blocks.0.attn1.to_q"
        scheme = "W4A4_MXFP4_DUALSCALE"
        config = ModelSlimConfig(
            {
                f"{prefix}.weight": scheme,
                f"{prefix}.weight_dual_scale": "FLOAT",
                f"{prefix}.weight_scale": "FLOAT",
                f"{prefix}.mul_scale": "FLOAT",
            },
            reverse_param_names_mapping=WanVideoArchConfig().reverse_param_names_mapping,
        )
        with torch.device("cpu"):
            proj = ColumnParallelLinear(
                width,
                width,
                bias=True,
                params_dtype=torch.bfloat16,
                prefix="blocks.0.to_q",
                quant_config=config,
                tp_group=SimpleNamespace(world_size=tp, rank_in_group=rank),
            )
            # One signed nonzero per output channel gives an independent exact
            # oracle for the TP slice, FP4 packing, both scales and the bias.
            rows = torch.arange(width)
            columns = (37 * rows) % width
            values = torch.where(rows % 2 == 0, 1.0, -2.0)
            weight = torch.zeros(width, width, dtype=torch.bfloat16)
            weight[rows, columns] = values.bfloat16()
            coarse = 2.0 ** ((rows[:, None] + torch.arange(width // 512)) % 3 - 1)
            exponents = (rows[:, None] // 3 + torch.arange(width // 32)) % 2 - 1
            smooth = torch.where(rows // 512 % 2 == 0, 0.5, 1.0)
            bias = (rows % 7 - 3).bfloat16()
            checkpoint = {
                "weight": weight.to(torch.float8_e4m3fn),
                "weight_dual_scale": coarse.unsqueeze(-1),
                "weight_scale": (127 + exponents).to(torch.uint8),
                "mul_scale": smooth,
                "bias": bias,
            }
            for name, tensor in checkpoint.items():
                param = proj.get_parameter(name)
                param.weight_loader(param, tensor)
            local = slice(rank * (width // tp), (rank + 1) * (width // tp))
            gain = (
                values
                * coarse[rows, columns // 512]
                * 2.0 ** exponents[rows, columns // 32]
            )
            gain = (gain * smooth[columns])[local].bfloat16().npu()

        # One 81-frame 480x832 video, VAE stride (4,8,8), DiT patches (1,2,2).
        tokens = 21 * 30 * 52
        pattern = torch.tensor([6, -3, -6, 3], dtype=torch.bfloat16, device="npu")
        templates = pattern[
            (torch.arange(4, device="npu")[:, None] + torch.arange(width, device="npu"))
            % 4
        ]
        x = templates[torch.arange(tokens, device="npu") % 4].unsqueeze(0)
        expected = x.index_select(-1, columns[local].npu()) * gain + bias[local].npu()
        proj = proj.to("npu")
        option = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT").decode()
        self.addCleanup(torch_npu.npu.set_option, {"ALLOW_INTERNAL_FORMAT": option})
        with (
            patch.object(data_move, "dtype_cast", wraps=data_move.dtype_cast) as pack,
            patch.object(
                quant,
                "dynamic_dual_level_mx_quant",
                wraps=quant.dynamic_dual_level_mx_quant,
            ) as quantize,
            patch.object(
                matmul, "dual_level_quant_matmul", wraps=matmul.dual_level_quant_matmul
            ) as gemm,
        ):
            self.assertEqual(process_model_weights_after_loading(proj), 1)
            actual, _ = proj(x)
        pack.assert_called_once()
        quantize.assert_called_once()
        gemm.assert_called_once()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
