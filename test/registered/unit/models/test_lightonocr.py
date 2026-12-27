"""LightOnOCR on pages of different sizes.

The processor keeps each page's aspect ratio, so an A4 scan and a Letter scan get
different widths. They still meet in one tensor twice: in the processor when one
request holds both, and in the encoder, which runs the pages of concurrent
requests in one call.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    PixtralImageProcessor,
    PixtralProcessor,
    PixtralVisionConfig,
    PreTrainedTokenizerFast,
)

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import lightonocr
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.lightonocr import LightOnOCRProcessor
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _build_model():
    config = SimpleNamespace(
        vision_config=PixtralVisionConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=16,
            patch_size=4,
            image_size=64,
        ),
        text_config=SimpleNamespace(hidden_size=32),
        spatial_merge_size=2,
    )
    with patch.object(lightonocr, "Qwen3ForCausalLM", return_value=torch.nn.Identity()):
        model = lightonocr.LightOnOCRForConditionalGeneration(config=config)
    torch.manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.2)
    # On a CUDA machine these layers would pick kernels that reject CPU tensors.
    for module in model.modules():
        if isinstance(module, BaseFusedOp):
            module._forward_method = module.forward_native
    return model.eval()


def _page(height, width):
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=torch.randn(1, 3, height, width),
        model_specific_data={"image_sizes": torch.tensor([[height, width]])},
    )


class TestLightOnOCRPageSizes(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", mm_attention_backend="sdpa"),
            role="test",
        )

    def test_pages_of_different_sizes_encode_as_if_alone(self):
        """Such a batch used to raise in the forward and take the server down."""
        model = _build_model()
        torch.manual_seed(1)
        # Taller, wider and smaller than each other, so both axes need padding.
        pages = [_page(48, 32), _page(32, 48), _page(16, 24)]

        with torch.inference_mode():
            alone = torch.cat([model.get_image_feature([page]) for page in pages])
            together = model.get_image_feature(pages)

        torch.testing.assert_close(together, alone)

    def test_one_request_accepts_pages_of_different_sizes(self):
        """The processor used to reject such a request while stacking its pages."""
        tokens = ["[UNK]", "<pad>", "<image>", "<break>", "<end>"]
        backend = Tokenizer(
            WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="[UNK]")
        )
        backend.pre_tokenizer = WhitespaceSplit()
        hf_processor = PixtralProcessor(
            # The checkpoint ships do_pad=null, unlike the class default.
            image_processor=PixtralImageProcessor(
                size={"longest_edge": 56}, patch_size=14, do_pad=None
            ),
            tokenizer=PreTrainedTokenizerFast(
                tokenizer_object=backend,
                unk_token="[UNK]",
                pad_token="<pad>",
                additional_special_tokens=tokens[2:],
            ),
            patch_size=14,
            spatial_merge_size=2,
            image_token="<image>",
            image_break_token="<break>",
            image_end_token="<end>",
        )
        config = SimpleNamespace(
            image_token_id=tokens.index("<image>"),
            spatial_merge_size=2,
            vision_config=SimpleNamespace(image_size=56, patch_size=14),
        )
        server_args = ServerArgs(model_path="dummy", mm_process_config={})
        reset_context()
        publish(server_args, role="tokenizer")
        processor = LightOnOCRProcessor(config, server_args, hf_processor, "auto")
        self.addCleanup(processor.shutdown)

        def pages(*sizes):
            output = asyncio.run(
                processor.process_mm_data_async(
                    image_data=[Image.effect_noise(size, 64) for size in sizes],
                    input_text=" ".join(["<image>"] * len(sizes)),
                    request_obj=SimpleNamespace(rid="rid-0"),
                )
            )
            return output.mm_items

        tall, wide = (28, 56), (56, 28)
        self.assertEqual(
            [tuple(item.feature.shape) for item in pages(tall, wide)],
            [tuple(pages(size)[0].feature.shape) for size in (tall, wide)],
        )


if __name__ == "__main__":
    unittest.main()
