"""CLIP's vision tower and embedding head against the Hugging Face reference.

HF applies post_layernorm only to the pooled CLS token: VLM adaptors read the
tower's per-token states un-normed, while CLIPModel norms just the CLS vector.
"""

import asyncio
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from PIL import Image
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader.loader import DefaultModelLoader, get_model_loader
from sglang.srt.models import clip
from sglang.srt.multimodal.processors.clip import ClipImageProcessor
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase
from transformers import (
    CLIPConfig,
    CLIPImageProcessor,
    CLIPProcessor,
    CLIPTokenizer,
    CLIPVisionConfig,
)
from transformers import CLIPModel as HFCLIPModel
from transformers import CLIPVisionModel as HFCLIPVisionModel
from transformers.models.auto.modeling_auto import AutoModel

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

VISION = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    image_size=28,
    patch_size=14,
)
TEXT = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    vocab_size=99,
    max_position_embeddings=16,
)


def _vision_names(state_dict):
    # transformers 5.x dropped the `vision_model.` wrapper on CLIPVisionModel.
    return [
        (name if name.startswith("vision_model.") else f"vision_model.{name}", w)
        for name, w in state_dict.items()
    ]


class TestClipAgainstHF(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.server_args = ServerArgs(
            model_path="dummy", device="cpu", tp_size=1, mm_process_config={}
        )
        publish(self.server_args, role="test")
        torch.manual_seed(0)
        self.pixels = torch.randn(2, 3, VISION["image_size"], VISION["image_size"])

    def test_huggingface_checkpoint_formats_are_scoped_to_clip(self):
        cfg = CLIPConfig(text_config=TEXT, vision_config=VISION, projection_dim=16)
        cfg.architectures = ["CLIPModel"]
        model_config = SimpleNamespace(quantization=None, hf_config=cfg)
        with TemporaryDirectory() as checkpoint:
            root = Path(checkpoint)
            hf = HFCLIPModel(cfg).eval()
            hf.save_pretrained(root)
            torch.save(hf.state_dict(), root / "custom.bin")
            torch.save({"other": torch.ones(1)}, root / "open_clip_pytorch_model.bin")
            (root / "open_clip_model.safetensors").hardlink_to(
                root / "model.safetensors"
            )
            original = DefaultModelLoader._prepare_weights
            clip.CLIPModel(cfg)
            for fmt, expected, safe in [
                ("auto", "model.safetensors", True),
                ("safetensors", "model.safetensors", True),
                ("pt", "custom.bin", False),
            ]:
                with self.subTest(fmt=fmt):
                    loader = get_model_loader(LoadConfig(load_format=fmt), model_config)
                    _, files, use_safe = loader._prepare_weights(checkpoint, None, True)
                    self.assertEqual([Path(f).name for f in files], [expected])
                    self.assertEqual(use_safe, safe)
            self.assertIs(DefaultModelLoader._prepare_weights, original)
            (root / "model.safetensors").unlink()
            loader = get_model_loader(LoadConfig(load_format="auto"), model_config)
            _, files, use_safe = loader._prepare_weights(checkpoint, None, True)
            self.assertEqual([Path(f).name for f in files], ["custom.bin"])
            self.assertFalse(use_safe)
            loader = get_model_loader(
                LoadConfig(load_format="safetensors"), model_config
            )
            with self.assertRaisesRegex(RuntimeError, "Cannot find"):
                loader._prepare_weights(checkpoint, None, True)

            (root / "custom.bin").rename(root / "custom.pt")
            loader = get_model_loader(LoadConfig(load_format="pt"), model_config)
            _, files, use_safe = loader._prepare_weights(checkpoint, None, True)
            self.assertEqual([Path(f).name for f in files], ["custom.pt"])
            self.assertFalse(use_safe)

            hf.save_pretrained(root, max_shard_size="32KB")
            index = json.loads((root / "model.safetensors.index.json").read_text())
            loader = get_model_loader(LoadConfig(load_format="auto"), model_config)
            _, files, use_safe = loader._prepare_weights(checkpoint, None, True)
            self.assertSetEqual(
                {Path(f).name for f in files}, set(index["weight_map"].values())
            )
            self.assertTrue(use_safe)

            cfg.architectures = ["CLIPVisionModel"]
            self.assertIs(
                type(get_model_loader(LoadConfig(load_format="auto"), model_config)),
                DefaultModelLoader,
            )

    def test_image_only_embeddings_use_the_pixels_without_a_template(self):
        processor = CLIPProcessor(
            tokenizer=CLIPTokenizer(
                vocab={"<|startoftext|>": 0, "<|endoftext|>": 1}, merges=[]
            ),
            image_processor=CLIPImageProcessor(
                size={"shortest_edge": 28}, crop_size={"height": 28, "width": 28}
            ),
        )
        processor_sgl = ClipImageProcessor(
            CLIPConfig(text_config=TEXT, vision_config=VISION),
            self.server_args,
            processor,
            "default",
            skip_mm_pool=True,
        )
        img = Image.new("RGB", (32, 32), "green")
        raw = io.BytesIO()
        img.save(raw, format="PNG")
        out = asyncio.run(
            processor_sgl.process_mm_data_async([raw.getvalue()], "padding")
        )
        self.assertEqual(len(out.mm_items), 1)
        torch.testing.assert_close(
            out.mm_items[0].feature,
            processor.image_processor(images=img, return_tensors="pt").pixel_values,
        )

    def test_interleaved_image_and_text_preserve_input_order(self):
        cfg = CLIPConfig(
            text_config={**TEXT, "eos_token_id": 98},
            vision_config=VISION,
            projection_dim=16,
        )
        hf = HFCLIPModel(cfg).eval()
        model = clip.CLIPModel(cfg).eval()
        model.load_weights(hf.state_dict().items())
        tokens = [torch.tensor([3, 4, 98]), torch.tensor([5, 6, 7, 98])]

        def image_input(i):
            return SimpleNamespace(
                mm_items=[SimpleNamespace(feature=self.pixels[i : i + 1])]
            )

        batch = SimpleNamespace(
            mm_inputs=[None, image_input(0), None, image_input(1)],
            extend_seq_lens_cpu=[3, 2, 4, 2],
            dimensions=None,
        )
        ids = torch.cat(
            [tokens[0], torch.tensor([0, 1]), tokens[1], torch.tensor([0, 1])]
        )
        positions = torch.cat([torch.arange(n) for n in batch.extend_seq_lens_cpu])
        with torch.no_grad():
            actual = model(ids, positions, batch).embeddings
            image_vec = torch.nn.functional.normalize(
                hf.visual_projection(hf.vision_model(self.pixels).pooler_output)
            )
            text_vec = [
                hf.text_projection(
                    torch.nn.functional.normalize(hf.text_model(t[None]).pooler_output)
                )[0]
                for t in tokens
            ]
        torch.testing.assert_close(
            actual, torch.stack([text_vec[0], image_vec[0], text_vec[1], image_vec[1]])
        )

    def test_tower_returns_the_raw_encoder_states_llava_reads(self):
        """The tower's plain forward must equal HF's un-normed last_hidden_state;
        LLaVA/Wan I2V reads it as the final layer, so post-norming it corrupted every token."""
        config = CLIPVisionConfig(**VISION)
        hf = HFCLIPVisionModel(config).eval()
        tower = clip.CLIPVisionModel(config).eval()
        tower.load_weights(_vision_names(hf.state_dict()))

        with torch.no_grad():
            ref = hf(pixel_values=self.pixels, output_hidden_states=True)
            last = tower(self.pixels)
            every_layer = tower(self.pixels, output_hidden_states=True)

        torch.testing.assert_close(last, ref.last_hidden_state)
        torch.testing.assert_close(every_layer.last_hidden_state, last)
        # llava-1.5 reads vision_feature_layer=-2.
        torch.testing.assert_close(every_layer.hidden_states[-2], ref.hidden_states[-2])

    def test_image_embedding_norms_only_the_pooled_cls_token(self):
        config = CLIPConfig(text_config=TEXT, vision_config=VISION, projection_dim=16)
        hf = HFCLIPModel(config).eval()
        model = clip.CLIPModel(config).eval()
        model.load_weights(hf.state_dict().items())
        forward_batch = SimpleNamespace(
            mm_inputs=[SimpleNamespace(mm_items=[SimpleNamespace(feature=self.pixels)])]
        )

        with torch.no_grad():
            embeddings = model(None, None, forward_batch).embeddings
            pooled = hf.vision_model(pixel_values=self.pixels).pooler_output
            ref = torch.nn.functional.normalize(hf.visual_projection(pooled), dim=-1)

        torch.testing.assert_close(embeddings, ref)

    def test_tower_is_registered_under_hf_architecture_name(self):
        """LLaVA resolves its tower by the HF architecture name for its config; a
        missing entry silently falls back to the text-only Transformers backend."""
        arch = AutoModel._model_mapping[CLIPVisionConfig].__name__
        entries = clip.EntryClass
        entries = entries if isinstance(entries, list) else [entries]
        registered = {cls.__name__: cls for cls in entries}
        self.assertIs(registered.get(arch), clip.CLIPVisionModel)


if __name__ == "__main__":
    unittest.main()
