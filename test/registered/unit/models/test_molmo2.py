"""CPU unit tests for Molmo2 config, processor, model loading, and attention masks."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.molmo2 import Molmo2Config
from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.molmo2 import Molmo2ForConditionalGeneration
from sglang.srt.multimodal.customized_mm_processor_utils import (
    _CUSTOMIZED_MM_PROCESSOR,
)
from sglang.srt.multimodal.molmo2 import (
    IMAGE_PROMPT,
    IMAGE_TOKENS,
    Molmo2HFProcessor,
    Molmo2NativeImageProcessor,
)
from sglang.srt.multimodal.processors.molmo2 import Molmo2SGLangProcessor
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StubTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def __init__(self):
        self._vocab = {tok: 100 + idx for idx, tok in enumerate(IMAGE_TOKENS)}
        self.chat_template = None

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._vocab[tokens]
        return [self._vocab[t] for t in tokens]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [10 + (ord(ch) % 20) for ch in text]


def _make_tiny_molmo2_config(*, norm_after: bool = False) -> Molmo2Config:
    return Molmo2Config(
        vit_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            image_default_input_size=(28, 28),
            image_patch_size=14,
            image_num_pos=4,
            float32_attention=True,
        ),
        adapter_config=dict(
            vit_layers=(-1, -3),
            pooling_attention_mask=True,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            float32_attention=True,
            intermediate_size=64,
            text_hidden_size=32,
        ),
        text_config=dict(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            additional_vocab_size=64,
            qkv_bias=False,
            num_hidden_layers=1,
            intermediate_size=64,
            max_position_embeddings=256,
            use_qk_norm=True,
            qk_norm_type="qwen3",
            norm_after=norm_after,
        ),
        image_start_token_id=102,
        low_res_image_start_token_id=103,
        image_end_token_id=105,
        image_low_res_id=107,
        image_patch_id=100,
        image_col_id=101,
    )


class TestMolmo2ConfigAndProcessor(CustomTestCase):
    def test_config_and_processor_registration(self):
        self.assertIs(_CONFIG_REGISTRY.get("molmo2"), Molmo2Config)
        self.assertIs(_CUSTOMIZED_MM_PROCESSOR.get("molmo2"), Molmo2HFProcessor)

        cfg = _make_tiny_molmo2_config(norm_after=True)
        self.assertEqual(cfg.image_num_patch, (2, 2))
        self.assertEqual(cfg.num_attention_heads, 4)
        self.assertEqual(cfg.num_key_value_heads, 2)
        self.assertTrue(cfg.get_text_config().norm_after)

    def test_native_image_processor_shapes_and_bounds(self):
        img_proc = Molmo2NativeImageProcessor(
            size={"height": 56, "width": 56},
            max_crops=4,
            overlap_margins=[1, 1],
            patch_size=14,
            pooling_size=[2, 2],
        )
        for size in ((120, 80), (1920, 400)):
            img = Image.new("RGB", size, color=(64, 128, 192))
            grid, crops, pooling = img_proc.process_single_image(img)
            resized_h, resized_w, hi_h, hi_w = grid.tolist()
            self.assertEqual(pooling.shape[0], resized_h * resized_w + hi_h * hi_w)
            self.assertEqual(pooling.shape[1], 4)
            total_patches = crops.shape[0] * crops.shape[1]
            self.assertGreaterEqual(int(pooling.min()), -1)
            self.assertLess(int(pooling.max()), total_patches)

    def test_sglang_processor_layout_and_multi_image_spans(self):
        cfg = _make_tiny_molmo2_config()
        img_proc = Molmo2NativeImageProcessor(
            size={"height": 56, "width": 56},
            max_crops=2,
            overlap_margins=[1, 1],
            patch_size=14,
            pooling_size=[2, 2],
        )
        hf_proc = Molmo2HFProcessor(_StubTokenizer(), img_proc)

        proc = Molmo2SGLangProcessor.__new__(Molmo2SGLangProcessor)
        proc._processor = hf_proc
        proc.IM_START_TOKEN_ID = cfg.image_start_token_id
        proc.IM_END_TOKEN_ID = cfg.image_end_token_id
        proc.IM_PATCH_TOKEN_ID = cfg.image_patch_id
        proc.LOW_RES_IM_START_TOKEN_ID = cfg.low_res_image_start_token_id
        proc.IM_COL_TOKEN_ID = cfg.image_col_id

        img1 = Image.new("RGB", (60, 60), color=(255, 0, 0))
        img2 = Image.new("RGB", (180, 50), color=(0, 255, 0))
        prompt = f"First {IMAGE_PROMPT} then {IMAGE_PROMPT} end"

        ids, mm_items = proc._preprocess_images_and_tokenize(prompt, [img1, img2])
        self.assertEqual(ids[0], hf_proc.get_bos_token_id())
        self.assertEqual(len(mm_items), 2)

        prev_end = 0
        for item in mm_items:
            self.assertEqual(len(item.offsets), 1)
            span_start, span_end = item.offsets[0]
            self.assertGreater(span_start, prev_end)
            self.assertEqual(ids[span_start], cfg.low_res_image_start_token_id)
            self.assertEqual(ids[span_end], cfg.image_end_token_id)
            self.assertEqual(
                ids[span_start : span_end + 1],
                item.image_tokens.tolist(),
            )
            num_patches = sum(
                1 for t in ids[span_start : span_end + 1] if t == cfg.image_patch_id
            )
            self.assertEqual(num_patches, item.image_token_pooling.shape[0])
            prev_end = span_end

        # Mismatched image placeholder count raises ValueError
        with self.assertRaises(ValueError):
            proc._preprocess_images_and_tokenize(
                f"Only one {IMAGE_PROMPT}", [img1, img2]
            )

    def test_video_input_raises_not_implemented(self):
        proc = Molmo2SGLangProcessor.__new__(Molmo2SGLangProcessor)
        with self.assertRaises(NotImplementedError):
            asyncio.run(
                proc.process_mm_data_async(
                    image_data=None,
                    input_text="Describe",
                    video_data=["clip.mp4"],
                )
            )


class TestMolmo2ModelAndMasks(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")

    def _build_tiny_model(self) -> Molmo2ForConditionalGeneration:
        cfg = _make_tiny_molmo2_config()
        pp_group = SimpleNamespace(
            is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
        )
        with get_parallel().override(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, pp_group=pp_group
        ):
            return Molmo2ForConditionalGeneration(cfg)

    def test_weight_loading_and_additive_image_injection(self):
        model = self._build_tiny_model()
        cfg = model.config

        # Construct synthetic checkpoint tensors covering every Molmo2 remapping rule
        q_dim = cfg.text_config.num_attention_heads * cfg.text_config.head_dim
        k_dim = cfg.text_config.num_key_value_heads * cfg.text_config.head_dim
        h_llm = cfg.text_config.hidden_size
        i_llm = cfg.text_config.intermediate_size
        v_hidden = cfg.vit_config.hidden_size
        pool_in = v_hidden * len(cfg.adapter_config.vit_layers)

        ckpt = {
            "model.transformer.wte.embedding": torch.full((64, h_llm), 1.0),
            "model.transformer.wte.new_embedding": torch.full((64, h_llm), 2.0),
            "lm_head.weight": torch.zeros((64, h_llm)),
            "model.transformer.ln_f.weight": torch.ones(h_llm),
            "model.transformer.blocks.0.attn_norm.weight": torch.ones(h_llm),
            "model.transformer.blocks.0.ff_norm.weight": torch.ones(h_llm),
            "model.transformer.blocks.0.self_attn.att_proj.weight": torch.randn(
                q_dim + 2 * k_dim, h_llm
            ),
            "model.transformer.blocks.0.self_attn.attn_out.weight": torch.randn(
                h_llm, q_dim
            ),
            "model.transformer.blocks.0.self_attn.q_norm.weight": torch.ones(
                cfg.text_config.head_dim
            ),
            "model.transformer.blocks.0.self_attn.k_norm.weight": torch.ones(
                cfg.text_config.head_dim
            ),
            "model.transformer.blocks.0.mlp.ff_proj.weight": torch.cat(
                [torch.full((i_llm, h_llm), 3.0), torch.full((i_llm, h_llm), 5.0)],
                dim=0,
            ),
            "model.transformer.blocks.0.mlp.ff_out.weight": torch.randn(h_llm, i_llm),
            "model.vision_backbone.image_vit.positional_embedding": torch.zeros(
                4, v_hidden
            ),
            "model.vision_backbone.image_vit.patch_embedding.weight": torch.randn(
                v_hidden, 14 * 14 * 3
            ),
            "model.vision_backbone.image_vit.patch_embedding.bias": torch.zeros(
                v_hidden
            ),
            "model.vision_backbone.image_pooling_2d.wq.weight": torch.randn(
                v_hidden, pool_in
            ),
            "model.vision_backbone.image_pooling_2d.wq.bias": torch.zeros(v_hidden),
            "model.vision_backbone.image_pooling_2d.wk.weight": torch.randn(
                v_hidden, pool_in
            ),
            "model.vision_backbone.image_pooling_2d.wk.bias": torch.zeros(v_hidden),
            "model.vision_backbone.image_pooling_2d.wv.weight": torch.randn(
                v_hidden, pool_in
            ),
            "model.vision_backbone.image_pooling_2d.wv.bias": torch.zeros(v_hidden),
            "model.vision_backbone.image_pooling_2d.wo.weight": torch.randn(
                v_hidden, v_hidden
            ),
            "model.vision_backbone.image_pooling_2d.wo.bias": torch.zeros(v_hidden),
            "model.vision_backbone.image_projector.w1.weight": torch.full(
                (cfg.adapter_config.intermediate_size, v_hidden), 7.0
            ),
            "model.vision_backbone.image_projector.w3.weight": torch.full(
                (cfg.adapter_config.intermediate_size, v_hidden), 9.0
            ),
            "model.vision_backbone.image_projector.w2.weight": torch.randn(
                h_llm, cfg.adapter_config.intermediate_size
            ),
        }
        # Only ViT blocks 0..3 needed; pruned layer 99 must be skipped without error
        for vit_idx in (0, 1, 2, 3, 99):
            p = f"model.vision_backbone.image_vit.transformer.resblocks.{vit_idx}"
            ckpt[f"{p}.attention_norm.weight"] = torch.ones(v_hidden)
            ckpt[f"{p}.attention_norm.bias"] = torch.zeros(v_hidden)
            ckpt[f"{p}.ffn_norm.weight"] = torch.ones(v_hidden)
            ckpt[f"{p}.ffn_norm.bias"] = torch.zeros(v_hidden)
            ckpt[f"{p}.attention.wq.weight"] = torch.randn(v_hidden, v_hidden)
            ckpt[f"{p}.attention.wq.bias"] = torch.zeros(v_hidden)
            ckpt[f"{p}.attention.wk.weight"] = torch.randn(v_hidden, v_hidden)
            ckpt[f"{p}.attention.wk.bias"] = torch.zeros(v_hidden)
            ckpt[f"{p}.attention.wv.weight"] = torch.randn(v_hidden, v_hidden)
            ckpt[f"{p}.attention.wv.bias"] = torch.zeros(v_hidden)
            ckpt[f"{p}.attention.wo.weight"] = torch.randn(v_hidden, v_hidden)
            ckpt[f"{p}.attention.wo.bias"] = torch.zeros(v_hidden)
            ckpt[f"{p}.feed_forward.w1.weight"] = torch.randn(
                cfg.vit_config.intermediate_size, v_hidden
            )
            ckpt[f"{p}.feed_forward.w1.bias"] = torch.zeros(
                cfg.vit_config.intermediate_size
            )
            ckpt[f"{p}.feed_forward.w2.weight"] = torch.randn(
                v_hidden, cfg.vit_config.intermediate_size
            )
            ckpt[f"{p}.feed_forward.w2.bias"] = torch.zeros(v_hidden)

        loaded = model.load_weights(ckpt.items())
        self.assertEqual(len(loaded), len(dict(model.named_parameters())))

        # Verify ff_proj [up, gate] -> [gate, up] swap
        gate_up = model.language_model.model.layers[0].mlp.gate_up_proj.weight
        self.assertTrue(torch.equal(gate_up[:i_llm], torch.full((i_llm, h_llm), 5.0)))
        self.assertTrue(torch.equal(gate_up[i_llm:], torch.full((i_llm, h_llm), 3.0)))

        # Verify additive wte + vision_features at patch positions only
        tokens = torch.tensor(
            [
                cfg.low_res_image_start_token_id,
                cfg.image_patch_id,
                cfg.image_col_id,
                cfg.image_end_token_id,
            ],
            dtype=torch.long,
        )
        fake_item = SimpleNamespace(
            feature=torch.randn(1, 4, 14 * 14 * 3),
            image_token_pooling=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            image_tokens=tokens,
        )
        with patch.object(
            model.vision_backbone,
            "forward",
            return_value=torch.full((1, h_llm), 11.0),
        ):
            out = model.get_image_feature([fake_item])
        # Structural tokens (id >= 64 -> wte=2.0) stay unchanged; im_patch gets 2.0 + 11.0
        self.assertTrue(torch.allclose(out[0], torch.full((h_llm,), 2.0)))
        self.assertTrue(torch.allclose(out[1], torch.full((h_llm,), 13.0)))
        self.assertTrue(torch.allclose(out[2], torch.full((h_llm,), 2.0)))
        self.assertTrue(torch.allclose(out[3], torch.full((h_llm,), 2.0)))

    def test_prepare_attn_masks_sets_bidirectional_flag_and_skips_cached(self):
        model = self._build_tiny_model()
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.forward_metadata = ForwardMetadata(
            attn_logits=None,
            attn_lse=None,
            max_extend_len=6,
            num_kv_splits=None,
            kv_indptr=None,
            kv_indices=None,
            qo_indptr=None,
            custom_mask=None,
            mask_indptr=None,
        )

        # Case 1: uncached image span [2..4] in 6-token extend
        mm_item = SimpleNamespace(is_image=lambda: True, offsets=[(2, 4)])
        mm_inputs = SimpleNamespace(mm_items=[mm_item])
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            mm_inputs=[mm_inputs],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[6],
        )
        with patch("sglang.srt.models.molmo2.get_attn_backend", return_value=backend):
            model.prepare_attn_masks(fb, torch.zeros(6, dtype=torch.long))

        self.assertTrue(backend.forward_metadata.custom_mask_bidirectional)
        mask = backend.forward_metadata.custom_mask.view(6, 6)
        self.assertTrue(bool(mask[2, 4]))  # upper-triangular within image span
        self.assertFalse(bool(mask[0, 2]))  # text before image stays causal

        # Case 2: image completely inside cached prefix -> no custom mask constructed
        backend.forward_metadata.custom_mask = None
        backend.forward_metadata.custom_mask_bidirectional = False
        fb_cached = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            mm_inputs=[mm_inputs],
            extend_prefix_lens_cpu=[5],
            extend_seq_lens_cpu=[2],
        )
        with patch("sglang.srt.models.molmo2.get_attn_backend", return_value=backend):
            model.prepare_attn_masks(fb_cached, torch.zeros(2, dtype=torch.long))
        self.assertIsNone(backend.forward_metadata.custom_mask)
        self.assertFalse(backend.forward_metadata.custom_mask_bidirectional)


if __name__ == "__main__":
    unittest.main()
