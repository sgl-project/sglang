"""DeepSeek-OCR vision encoders run in the dtype the server was started with.

The cookbook starts DeepSeek-OCR with `--dtype float16`. A dtype mismatch raises
inside the prefill forward, which takes the whole server down.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.deepseek_ocr import DeepseekVLV2Config
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.deepseek_ocr import DeepseekOCRForCausalLM
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestDeepseekOCRTileDtype(CustomTestCase):
    def test_tiled_page_encodes_under_float16(self):
        """`--dtype float16` used to fail on the first page large enough to tile."""
        config = DeepseekVLV2Config(
            tile_tag="2D",
            vision_config={"model_name": "deepencoderv2"},
            projector_config={
                "projector_type": "linear",
                "input_dim": 896,
                "n_embed": 1280,
            },
        )
        # Meta tensors run the real encoders' dtype checks without their weights.
        with (
            torch.device("meta"),
            set_default_torch_dtype(torch.float16),
            patch.object(
                DeepseekOCRForCausalLM,
                "_build_language_model",
                return_value=torch.nn.Identity(),
            ),
        ):
            model = DeepseekOCRForCausalLM(config=config)
        page = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(1, 3, 1024, 1024, device="meta"),
            model_specific_data={
                "images_crop": torch.zeros(1, 2, 3, 768, 768, device="meta"),
                "images_spatial_crop": torch.tensor([[[1, 2]]]),
                "has_local_crops": True,
            },
        )

        with torch.no_grad():
            features = model.get_image_feature([page])

        self.assertEqual(features.dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()
