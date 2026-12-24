"""CUDA forward-parity unit tests for online FP8 VLM vision encoders."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
from sglang.srt.environ import envs
from sglang.srt.layers import linear
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.vision import (
    VISION_ATTN_QKV_MAPPER,
    resolve_vision_quant_config,
)
from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
from sglang.srt.runtime_context import get_mm, get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _single_rank_group() -> SimpleNamespace:
    return SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
    )


class TestQwen3VLMoeVisionModelFp8Cuda(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.group = _single_rank_group()

    def tearDown(self):
        torch.set_default_dtype(self.old_dtype)
        super().tearDown()

    def _build_vision(
        self, vision_config: Qwen3VLVisionConfig, quant_config: Fp8Config | None
    ) -> Qwen3VLMoeVisionModel:
        vision_qcfg = resolve_vision_quant_config(
            quant_config,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
        )
        with (
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                tp_group=self.group,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=self.group,
                pp_size=1,
                pp_rank=0,
                pp_group=self.group,
            ),
            get_mm().override(mm_attention_backend="sdpa"),
            patch.object(linear, "_resolve_linear_group", return_value=self.group),
        ):
            return Qwen3VLMoeVisionModel(
                vision_config,
                quant_config=vision_qcfg,
                prefix="model.visual",
                use_data_parallel=False,
            )

    def _init_and_compare_forward(
        self, vision_config: Qwen3VLVisionConfig
    ) -> tuple[Qwen3VLMoeVisionModel, float]:
        torch.manual_seed(0)
        vit_bf16 = self._build_vision(vision_config, None).to("cuda").eval()
        with torch.no_grad():
            for name, param in vit_bf16.named_parameters():
                if name.endswith(".bias"):
                    param.zero_()
                elif "norm" in name:
                    param.fill_(1.0)
                else:
                    param.normal_(0.0, 0.02)

        vit_fp8 = (
            self._build_vision(
                vision_config,
                Fp8Config(
                    is_checkpoint_fp8_serialized=False, activation_scheme="dynamic"
                ),
            )
            .to("cuda")
            .eval()
        )
        vit_fp8.load_state_dict(vit_bf16.state_dict(), strict=True)
        for mod in vit_fp8.modules():
            if isinstance(mod, LinearBase) and mod.quant_method is not None:
                mod.quant_method.process_weights_after_loading(mod)

        grid = torch.tensor([[1, 4, 4]], dtype=torch.long, device="cuda")
        pv = torch.randn(16, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cuda")
        with (
            torch.inference_mode(),
            get_parallel().override(tp_size=1, tp_rank=0, tp_group=self.group),
            get_mm().override(mm_attention_backend="sdpa"),
        ):
            y_bf16 = vit_bf16(pv, grid_thw=grid)
            y_fp8 = vit_fp8(pv, grid_thw=grid)

        self.assertEqual(y_fp8.shape, y_bf16.shape)
        self.assertEqual(y_fp8.dtype, torch.bfloat16)
        cos = F.cosine_similarity(y_bf16.float(), y_fp8.float(), dim=-1).mean().item()
        return vit_fp8, cos

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA GPU")
    def test_cuda_online_fp8_vit_forward_matches_bf16(self):
        # 128/64-aligned dims exercise online FP8 across both native FP8 (SM89+)
        # and Marlin weight-only FP8 (SM80/A100)
        cfg = Qwen3VLVisionConfig(
            depth=2,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            out_hidden_size=128,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0],
        )
        vit_fp8, cos = self._init_and_compare_forward(cfg)
        for blk in vit_fp8.blocks:
            self.assertIsInstance(blk.attn.qkv_proj.quant_method, Fp8LinearMethod)
            self.assertIsInstance(blk.attn.proj.quant_method, Fp8LinearMethod)
            self.assertIsInstance(blk.mlp.linear_fc1.quant_method, Fp8LinearMethod)
            self.assertIsInstance(blk.mlp.linear_fc2.quant_method, Fp8LinearMethod)
        self.assertGreater(cos, 0.99)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA GPU")
    def test_cuda_marlin_online_fp8_vit_unaligned_mlp_forward(self):
        # Qwen3-VL / Qwen3.5 / Qwen3.6 real dims (hidden=1152, intermediate=4304):
        # under Marlin, attn linears repack cleanly while unaligned MLP stays BF16
        cfg = Qwen3VLVisionConfig(
            depth=1,
            hidden_size=1152,
            intermediate_size=4304,
            num_heads=16,
            out_hidden_size=2048,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        )
        with envs.SGLANG_FORCE_FP8_MARLIN.override(True):
            vit_fp8, cos = self._init_and_compare_forward(cfg)
        blk = vit_fp8.blocks[0]
        self.assertIsInstance(blk.attn.qkv_proj.quant_method, Fp8LinearMethod)
        self.assertIsInstance(blk.attn.proj.quant_method, Fp8LinearMethod)
        self.assertIsInstance(blk.mlp.linear_fc1.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(blk.mlp.linear_fc2.quant_method, UnquantizedLinearMethod)
        self.assertGreater(cos, 0.99)


if __name__ == "__main__":
    unittest.main()
