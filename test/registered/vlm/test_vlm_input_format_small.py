"""Small (<20 GiB) VLM input-format E2E tests on 1-gpu-small (5090, 32 GiB).

Larger (>20 GiB) models live in test_vlm_input_format.py (1-gpu-large).
"""

import sys
import unittest
from io import BytesIO
from pathlib import Path

import requests
import torch
from PIL import Image
from transformers import (
    AutoModel,
    AutoProcessor,
    Gemma3ForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)

from sglang.srt.hf_transformers import _fix_added_tokens_encoding
from sglang.srt.parser.conversation import generate_chat_conv
from sglang.test.ci.ci_register import declare_models, register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.vlm_utils import IMAGE_MAN_IRONING_URL, IMAGE_SGL_LOGO_URL

_VLM_TEST_DIR = str(Path(__file__).resolve().parent)
if _VLM_TEST_DIR not in sys.path:
    sys.path.insert(0, _VLM_TEST_DIR)
from _vlm_input_format_utils import VLMInputTestBase  # noqa: E402

register_cuda_ci(est_time=240, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=240, stage="extra-a", runner_config="1-gpu-small-amd")
# Skip prefetching weights for the temporarily skipped MiniCPM-V test class.
declare_models(skip_models=["openbmb/MiniCPM-V-4"])


class TestQwenVLUnderstandsImage(VLMInputTestBase, CustomTestCase):
    model_path = "Qwen/Qwen2.5-VL-3B-Instruct"
    chat_template = "qwen2-vl"
    # Leave GPU headroom on 32 GiB runners for the test process's HF vision tower.
    mem_fraction_static = 0.65

    def test_appended_images_reuse_only_unchanged_prefix(self):
        def user_turn(prompt):
            return {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }

        first_turn = user_turn(
            "Name the main color in the latest image. Answer with one word."
        )
        first_prompt = self.processor.apply_chat_template(
            [first_turn], tokenize=False, add_generation_prompt=True
        )
        appended_prompt = self.processor.apply_chat_template(
            [
                first_turn,
                {"role": "assistant", "content": "Red."},
                user_turn("What color is the second image? Answer with one word."),
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        red = Image.new("RGB", (448, 448), "red")
        params = dict(temperature=0.0, max_new_tokens=8)
        before_media = self.processor.tokenizer.encode(first_prompt).index(
            self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        )
        for color in ("blue", "green"):
            with self.subTest(appended_color=color):
                images = [red, Image.new("RGB", (448, 448), color)]
                self.engine.flush_cache()
                cold = self.engine.generate(
                    prompt=appended_prompt, image_data=images, sampling_params=params
                )
                self.engine.flush_cache()
                first = self.engine.generate(
                    prompt=first_prompt, image_data=[red], sampling_params=params
                )
                warm = self.engine.generate(
                    prompt=appended_prompt, image_data=images, sampling_params=params
                )
                hot = self.engine.generate(
                    prompt=appended_prompt, image_data=images, sampling_params=params
                )
                self.assertIn("red", first["text"].lower())
                self.assertIn(color, cold["text"].lower())
                self.assertEqual(warm["text"], cold["text"])
                self.assertEqual(hot["text"], cold["text"])
                self.assertEqual(
                    warm["meta_info"]["prompt_tokens"],
                    cold["meta_info"]["prompt_tokens"],
                )
                # an appended image must not invalidate the first image's KV
                self.assertGreater(warm["meta_info"]["cached_tokens"], before_media)
                self.assertLess(
                    warm["meta_info"]["cached_tokens"],
                    cold["meta_info"]["prompt_tokens"],
                )

    def test_caller_hashes_do_not_reuse_different_image_kv(self):
        prompt = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Name the image's color in one word."},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        red = Image.new("RGB", (224, 224), "red")
        blue = Image.new("RGB", (224, 224), "blue")
        params = dict(temperature=0.0, max_new_tokens=16)
        # cover identical hints and distinct hints with the same legacy low bits
        for blue_hash in ("7", "40000007"):
            with self.subTest(blue_hash=blue_hash):
                self.engine.flush_cache()
                cold_blue = self.engine.generate(
                    prompt=prompt,
                    image_data=[blue],
                    mm_hashes=[blue_hash],
                    sampling_params=params,
                )
                self.engine.flush_cache()
                red_output = self.engine.generate(
                    prompt=prompt,
                    image_data=[red],
                    mm_hashes=["7"],
                    sampling_params=params,
                )
                warm_blue = self.engine.generate(
                    prompt=prompt,
                    image_data=[blue],
                    mm_hashes=[blue_hash],
                    sampling_params=params,
                )
                warm_red = self.engine.generate(
                    prompt=prompt,
                    image_data=[red],
                    mm_hashes=["7"],
                    sampling_params=params,
                )
                self.assertIn("red", red_output["text"].lower())
                self.assertIn("blue", cold_blue["text"].lower())
                self.assertEqual(warm_blue["text"], cold_blue["text"])
                self.assertEqual(warm_red["text"], red_output["text"])
                # different pictures can share the instruction, but no image KV
                before_media = self.processor.tokenizer.encode(prompt).index(
                    self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
                )
                self.assertLessEqual(
                    warm_blue["meta_info"]["cached_tokens"], before_media
                )
                self.assertGreater(warm_red["meta_info"]["cached_tokens"], before_media)

    @classmethod
    def _init_visual(cls):
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cls.model_path, torch_dtype=torch.bfloat16
        ).eval()
        # In transformers v5, .visual moved under .model
        visual = model.model.visual
        cls.visual_model = visual.to(cls.device)

        # In transformers v5, the visual encoder returns BaseModelOutputWithPooling;
        # pooler_output has the spatially-merged embeddings we need.
        def visual(processor_output):
            out = cls.visual_model(
                processor_output["pixel_values"], processor_output["image_grid_thw"]
            )
            return out.pooler_output if hasattr(out, "pooler_output") else out

        cls.visual = visual

    def _processor_output_image_data(self, processor_output):
        return dict(processor_output, format="processor_output")


class TestGemmaUnderstandsImage(VLMInputTestBase, CustomTestCase):
    model_path = "google/gemma-3-4b-it"
    chat_template = "gemma-it"
    mem_fraction_static = 0.65

    @classmethod
    def _init_visual(cls):
        model = Gemma3ForConditionalGeneration.from_pretrained(
            cls.model_path, torch_dtype=torch.bfloat16
        )
        base_model = model.model

        cls.vision_tower = base_model.vision_tower.eval().to(cls.device)

        if hasattr(base_model, "multi_modal_projector"):
            cls.mm_projector = base_model.multi_modal_projector.eval().to(cls.device)
        else:
            cls.mm_projector = model.multi_modal_projector.eval().to(cls.device)

        cls.visual = lambda processor_output: cls.mm_projector(
            cls.vision_tower(
                pixel_values=processor_output["pixel_values"]
            ).last_hidden_state
        )

    def _processor_output_image_data(self, processor_output):
        return dict(processor_output, format="processor_output")


class TestInternVLUnderstandsImage(VLMInputTestBase, CustomTestCase):
    model_path = "OpenGVLab/InternVL2-2B"
    chat_template = "internvl-2-5"
    mem_fraction_static = 0.65

    @classmethod
    def setUpClass(cls):
        assert cls.model_path is not None, "Set model_path in subclass"
        assert cls.chat_template is not None, "Set chat_template in subclass"
        cls.image_urls = [IMAGE_MAN_IRONING_URL, IMAGE_SGL_LOGO_URL]
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.main_image = []
        for image_url in cls.image_urls:
            response = requests.get(image_url)
            cls.main_image.append(Image.open(BytesIO(response.content)))

        # InternVL models (2, 3, 3.5) do not ship a standard HuggingFace
        # Processor; AutoProcessor.from_pretrained returns a bare tokenizer.
        # Use AutoTokenizer explicitly so the intent is clear.
        from transformers import AutoTokenizer

        cls.processor = AutoTokenizer.from_pretrained(
            cls.model_path, trust_remote_code=True
        )
        cls._init_visual_with_cleanup()
        cls._start_engine()

    @classmethod
    def _init_visual(cls):
        try:
            model = AutoModel.from_pretrained(
                cls.model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=False,
            )
        except (RuntimeError, AttributeError) as e:
            if isinstance(e, RuntimeError) and "meta" not in str(e):
                raise
            # Transformers v5 always uses meta tensors for init, which breaks
            # models calling .item() in __init__ (e.g. InternVL's drop_path_rate).
            # Transformers v5.5.3 may also raise AttributeError for remote-code
            # models missing new internal attributes (e.g. all_tied_weights_keys).
            # Fall back to from_config + manual weight loading.
            import gc
            import glob
            import os

            from huggingface_hub import snapshot_download
            from safetensors.torch import load_file
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(cls.model_path, trust_remote_code=True)
            with torch.device("cpu"):
                model = AutoModel.from_config(
                    config,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                )
            model_dir = snapshot_download(cls.model_path)
            for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
                shard = load_file(f)
                model.load_state_dict(shard, strict=False)
                del shard
            gc.collect()

        cls.vision_model = model.vision_model.eval().to(cls.device)
        cls.mlp1 = model.mlp1.eval().to(cls.device)

        config = model.config
        cls.internvl_config = config
        image_size = getattr(config, "force_image_size", None) or (
            config.vision_config.image_size
        )
        patch_size = config.vision_config.patch_size
        cls.num_image_token = int(
            (image_size // patch_size) ** 2 * (config.downsample_ratio**2)
        )
        cls.internvl_image_size = image_size
        cls.internvl_downsample_ratio = config.downsample_ratio
        cls.internvl_ps_version = config.ps_version
        cls.internvl_select_layer = config.select_layer

        del model

        def pixel_shuffle(x, scale_factor):
            n, w, h, c = x.size()
            x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
            x = x.permute(0, 2, 1, 3).contiguous()
            x = x.view(
                n,
                int(h * scale_factor),
                int(w * scale_factor),
                int(c / (scale_factor * scale_factor)),
            )
            if cls.internvl_ps_version != "v1":
                x = x.permute(0, 2, 1, 3).contiguous()
            return x

        def visual_func(processor_output):
            pixel_values = processor_output["pixel_values"].to(
                cls.device, dtype=torch.bfloat16
            )
            if cls.internvl_select_layer == -1:
                vit_embeds = cls.vision_model(
                    pixel_values=pixel_values,
                    output_hidden_states=False,
                    return_dict=True,
                ).last_hidden_state
            else:
                vit_embeds = cls.vision_model(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                    return_dict=True,
                ).hidden_states[cls.internvl_select_layer]
            vit_embeds = vit_embeds[:, 1:, :]

            h = w = int(vit_embeds.shape[1] ** 0.5)
            vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
            vit_embeds = pixel_shuffle(
                vit_embeds, scale_factor=cls.internvl_downsample_ratio
            )
            vit_embeds = vit_embeds.reshape(
                vit_embeds.shape[0], -1, vit_embeds.shape[-1]
            )
            vit_embeds = cls.mlp1(vit_embeds)
            return vit_embeds

        cls.visual = visual_func

    def get_processor_output(self, req=None):
        """Override to handle InternVL's custom preprocessing.

        Uses shared ``image_to_pixel_values`` from ``internvl_utils`` for
        image preprocessing (dynamic tiling + normalize) and expands
        ``<IMG_CONTEXT>`` placeholders into ``<img>`` + context tokens +
        ``</img>`` — mirroring the logic in
        ``InternVLProcessor.process_internlm2_mm_data_async``.
        """
        from sglang.srt.multimodal.internvl_utils import image_to_pixel_values
        from sglang.srt.multimodal.processors.internvl import InternVLProcessor

        if req is None:
            req = self.get_completion_request()
        conv = generate_chat_conv(req, template_name=self.chat_template)
        text = conv.get_prompt()

        # Preprocess images using the shared utility (dynamic tiling +
        # bicubic resize + ImageNet normalize), same pipeline as the engine.
        all_pixel_values = []
        num_patches_list = []
        for img in self.main_image:
            pv = image_to_pixel_values(
                img,
                input_size=self.internvl_image_size,
                max_num_tiles=InternVLProcessor.IMAGE_MAX_NUM,
                use_thumbnail=True,
            )
            all_pixel_values.append(pv)
            num_patches_list.append(pv.shape[0])

        pixel_values = torch.cat(all_pixel_values, dim=0).to(self.device)

        # Expand each <IMG_CONTEXT> placeholder into <img> + <IMG_CONTEXT>*N + </img>.
        # This mirrors InternVLProcessor.process_internlm2_mm_data_async.
        ph = "<<<__IMG_PH__>>>"
        expanded_text = text.replace(InternVLProcessor.IMG_CONTEXT, ph)
        for num_patches in num_patches_list:
            image_tokens = (
                InternVLProcessor.IMG_START
                + InternVLProcessor.IMG_CONTEXT * (self.num_image_token * num_patches)
                + InternVLProcessor.IMG_END
            )
            expanded_text = expanded_text.replace(ph, image_tokens, 1)
        # Remove any remaining placeholders (more placeholders than images)
        expanded_text = expanded_text.replace(ph, "")

        # Tokenize the expanded text
        input_ids = self.processor(expanded_text, return_tensors="pt")["input_ids"]

        return {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
        }, text

    def _processor_output_image_data(self, processor_output):
        return dict(processor_output, format="processor_output")


@unittest.skip("temporarily disabled: NaN in next_token_logits")
class TestMiniCPMVUnderstandsImage(VLMInputTestBase, CustomTestCase):
    model_path = "openbmb/MiniCPM-V-4"
    chat_template = "minicpmv"
    mem_fraction_static = 0.65

    @classmethod
    def setUpClass(cls):
        assert cls.model_path is not None, "Set model_path in subclass"
        assert cls.chat_template is not None, "Set chat_template in subclass"
        cls.image_urls = [IMAGE_MAN_IRONING_URL, IMAGE_SGL_LOGO_URL]
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.main_image = []
        for image_url in cls.image_urls:
            response = requests.get(image_url)
            cls.main_image.append(Image.open(BytesIO(response.content)))

        cls.processor = AutoProcessor.from_pretrained(
            cls.model_path, trust_remote_code=True
        )
        # In transformers v5.5.3, AutoTokenizer may return TokenizersBackend
        # which lacks model-specific attributes (e.g. im_start_id for MiniCPM-V).
        # Replace with sglang's tokenizer which handles this via declared-class
        # fallback, then fix added tokens encoding.
        from sglang.srt.hf_transformers import get_tokenizer

        cls.processor.tokenizer = get_tokenizer(cls.model_path, trust_remote_code=True)
        _fix_added_tokens_encoding(cls.processor.tokenizer)
        cls._init_visual_with_cleanup()
        cls._start_engine()

    @classmethod
    def _init_visual(cls):
        try:
            model = AutoModel.from_pretrained(
                cls.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
            )
        except (AttributeError, RuntimeError) as e:
            err = str(e)
            if "all_tied_weights_keys" not in err and "meta" not in err:
                raise
            # Transformers v5: remote model code may lack all_tied_weights_keys
            # or meta-tensor init may break .item() calls.  Fall back to
            # from_config + manual weight loading.
            import gc
            import glob
            import os

            from huggingface_hub import snapshot_download
            from safetensors.torch import load_file
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(cls.model_path, trust_remote_code=True)
            with torch.device("cpu"):
                model = AutoModel.from_config(
                    config,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                )
            model_dir = snapshot_download(cls.model_path)
            for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
                shard = load_file(f)
                model.load_state_dict(shard, strict=False)
                del shard
            gc.collect()

        cls.vpm_model = model.vpm.eval().to(cls.device)
        cls.resampler_model = model.resampler.eval().to(cls.device)
        del model

        def visual_func(processor_output):
            pixel_values = processor_output["pixel_values"]
            tgt_sizes = processor_output["tgt_sizes"]

            pixel_values_flat = []
            tgt_sizes_flat = []
            for pixel_b, tgt_b in zip(pixel_values, tgt_sizes):
                if isinstance(pixel_b, (list, tuple)):
                    for pixel_n, tgt_n in zip(pixel_b, tgt_b):
                        pixel_values_flat.append(pixel_n)
                        tgt_sizes_flat.append(tgt_n)
                else:
                    pixel_values_flat.append(pixel_b)
                    tgt_sizes_flat.append(tgt_b)

            tgt_sizes_tensor = torch.stack(tgt_sizes_flat, dim=0)
            device = cls.vpm_model.embeddings.position_embedding.weight.device
            dtype = cls.vpm_model.embeddings.position_embedding.weight.dtype

            all_pixel_values_lst = [
                i.flatten(end_dim=1).permute(1, 0) for i in pixel_values_flat
            ]
            max_patches = int(
                (tgt_sizes_tensor[:, 0] * tgt_sizes_tensor[:, 1]).max().item()
            )
            all_pixel_values = torch.nn.utils.rnn.pad_sequence(
                all_pixel_values_lst, batch_first=True, padding_value=0.0
            )
            B, L, _ = all_pixel_values.shape
            all_pixel_values = all_pixel_values.permute(0, 2, 1).reshape(B, 3, -1, L)
            patch_attn_mask = torch.zeros(
                (B, 1, max_patches), dtype=torch.bool, device=device
            )
            tgt_sizes_dev = tgt_sizes_tensor.to(device)
            mask_shapes = tgt_sizes_dev[:, 0] * tgt_sizes_dev[:, 1]
            patch_attn_mask[:, 0, :] = torch.arange(
                max_patches, device=device
            ).unsqueeze(0) < mask_shapes.unsqueeze(1)

            vision_output = cls.vpm_model(
                all_pixel_values.type(dtype),
                patch_attention_mask=patch_attn_mask,
                tgt_sizes=tgt_sizes_tensor,
            )
            vision_embedding = vision_output.last_hidden_state
            return cls.resampler_model(vision_embedding, tgt_sizes_tensor)

        cls.visual = visual_func

    def _processor_output_image_data(self, processor_output):
        return dict(processor_output, format="processor_output")


if __name__ == "__main__":
    unittest.main()
