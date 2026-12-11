import unittest
from types import SimpleNamespace
from unittest.mock import patch, sentinel

import torch
from torch import nn

from sglang.srt.models import unlimited_ocr, unlimited_ocr_v2
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestUnlimitedOCRLanguageTowerInit(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(),
            vision_config=SimpleNamespace(),
            projector_config=SimpleNamespace(
                n_embed=4,
                projector_type="linear",
                input_dim=4,
                depth=1,
                mlp_ratio=1,
                downsample_ratio=1,
            ),
            tile_tag="2D",
            global_view_pos="head",
        )
        self.enterContext(patch.object(unlimited_ocr, "build_sam_vit_b"))
        clip = self.enterContext(patch.object(unlimited_ocr, "build_clip_l"))
        clip.return_value.dtype = torch.float32
        self.enterContext(patch.object(unlimited_ocr, "MlpProjector"))
        self.v1 = self.enterContext(
            patch.object(
                unlimited_ocr, "DeepseekForCausalLM", return_value=nn.Identity()
            )
        )
        self.v2 = self.enterContext(
            patch.object(
                unlimited_ocr_v2,
                "UnlimitedOCRV2LanguageModel",
                return_value=nn.Identity(),
            )
        )

    def check_tower(self, model_cls, expected, unused):
        model = model_cls(config=self.config, quant_config=sentinel.quant, prefix="ocr")
        unused.assert_not_called()
        expected.assert_called_once_with(
            config=self.config.text_config,
            quant_config=sentinel.quant,
            prefix="ocr.language",
        )
        self.assertIs(model.model, expected.return_value)

    def test_v1_builds_only_deepseek(self):
        self.check_tower(unlimited_ocr.UnlimitedOCRForCausalLM, self.v1, self.v2)

    def test_v2_builds_only_dash(self):
        self.config.sparse_attention_config = {"sparse_index_dim": 128}
        self.check_tower(unlimited_ocr_v2.UnlimitedOCRV2ForCausalLM, self.v2, self.v1)
        self.assertIs(
            self.config.text_config.sparse_attention_config,
            self.config.sparse_attention_config,
        )


if __name__ == "__main__":
    unittest.main()
