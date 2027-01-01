import unittest
from types import SimpleNamespace

import torch
from transformers import Qwen2AudioEncoderConfig, Qwen2Config
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig
from transformers.models.qwen2_audio.modeling_qwen2_audio import (
    Qwen2AudioForConditionalGeneration as HFQwen2AudioForConditionalGeneration,
)

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.req_types import MultimodalDataItem  # noqa: E402
from sglang.srt.models.qwen2_audio import (  # noqa: E402
    Qwen2AudioForConditionalGeneration,
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _audio_output_lengths(valid_frames: torch.Tensor) -> torch.Tensor:
    feat_lengths = (valid_frames - 1) // 2 + 1
    return (feat_lengths - 2) // 2 + 1


class TestQwen2AudioAttentionMask(CustomTestCase):
    def _build_models(self, attn_implementation: str = "sdpa"):
        audio_cfg = Qwen2AudioEncoderConfig(
            num_mel_bins=16,
            d_model=32,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=64,
            max_source_positions=1500,
        )
        audio_cfg._attn_implementation = attn_implementation
        text_cfg = Qwen2Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            vocab_size=128,
        )
        cfg = Qwen2AudioConfig(
            audio_config=audio_cfg,
            text_config=text_cfg,
            audio_token_index=10,
        )
        cfg._attn_implementation = attn_implementation

        torch.manual_seed(0)
        hf_model = HFQwen2AudioForConditionalGeneration(cfg).eval()
        sgl_model = Qwen2AudioForConditionalGeneration(cfg).eval()
        sgl_model.audio_tower.load_state_dict(hf_model.model.audio_tower.state_dict())
        sgl_model.multi_modal_projector.load_state_dict(
            hf_model.model.multi_modal_projector.state_dict()
        )
        return cfg, hf_model, sgl_model

    @staticmethod
    def _make_clip_item(
        valid_len: int,
        total_len: int,
        num_mel_bins: int,
        seed: int,
        pad_fill: float = 0.0,
        pad_offset: int = 0,
    ) -> MultimodalDataItem:
        gen = torch.Generator().manual_seed(seed)
        feat = torch.zeros((1, num_mel_bins, total_len), dtype=torch.float32)
        if pad_fill != 0.0:
            feat[:, :, valid_len + pad_offset :] = pad_fill
        feat[:, :, :valid_len] = torch.randn(
            (1, num_mel_bins, valid_len), generator=gen, dtype=torch.float32
        )
        mask = torch.zeros((1, total_len), dtype=torch.int32)
        mask[:, :valid_len] = 1
        out_lens = _audio_output_lengths(mask.sum(dim=-1))
        return MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=feat,
            model_specific_data={
                "feature_attention_mask": mask,
                "audio_feature_lens": out_lens,
            },
        )

    @torch.no_grad()
    def test_short_and_batched_clips_match_hf_masked_encoder(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                pp_size=1,
                pp_rank=0,
                pp_group=SimpleNamespace(
                    is_first_rank=True,
                    is_last_rank=True,
                    world_size=1,
                    rank_in_group=0,
                ),
            )
        )

        for attn_impl in ("eager", "sdpa"):
            with self.subTest(attn_implementation=attn_impl):
                cfg, hf_model, sgl_model = self._build_models(attn_impl)
                total_mel = 3000  # 2 * max_source_positions (1500)
                short_250 = self._make_clip_item(250, total_mel, 16, seed=11)
                short_500 = self._make_clip_item(500, total_mel, 16, seed=22)
                full_3000 = self._make_clip_item(3000, total_mel, 16, seed=33)

                # Sanity check: unmasked audio_tower leaks padded frames into valid tokens.
                unmasked = sgl_model.multi_modal_projector(
                    sgl_model.audio_tower(short_250.feature).last_hidden_state
                )[0, : int(short_250.audio_feature_lens[0].item())]
                sgl_short = sgl_model.get_audio_feature([short_250])
                self.assertGreater(
                    (sgl_short - unmasked).abs().max().item(),
                    1e-3,
                )

                # Padded-tail values past the 2-layer Conv1d boundary receptive field
                # must be completely masked out of self-attention.
                short_250_noisy_pad = self._make_clip_item(
                    250, total_mel, 16, seed=11, pad_fill=7.5, pad_offset=4
                )
                torch.testing.assert_close(
                    sgl_short,
                    sgl_model.get_audio_feature([short_250_noisy_pad]),
                    atol=1e-6,
                    rtol=1e-6,
                )

                # Batched mixed-length clips must match HuggingFace Qwen2AudioModel embeddings.
                items = [short_250, short_500, full_3000]
                sgl_batched = sgl_model.get_audio_feature(items)

                hf_features = torch.cat([it.feature for it in items], dim=0)
                hf_masks = torch.cat([it.feature_attention_mask for it in items], dim=0)
                total_audio_tokens = int(
                    sum(int(it.audio_feature_lens.sum().item()) for it in items)
                )
                input_ids = torch.full(
                    (1, total_audio_tokens + 2),
                    fill_value=1,
                    dtype=torch.long,
                )
                input_ids[0, 1 : 1 + total_audio_tokens] = cfg.audio_token_index

                captured = {}
                orig_lm_forward = hf_model.model.language_model.forward

                def capture_embeds(*args, **kwargs):
                    captured["inputs_embeds"] = kwargs["inputs_embeds"].detach().clone()
                    return orig_lm_forward(*args, **kwargs)

                hf_model.model.language_model.forward = capture_embeds
                hf_model(
                    input_ids=input_ids,
                    input_features=hf_features,
                    feature_attention_mask=hf_masks,
                )
                hf_audio_embeds = captured["inputs_embeds"][
                    0, 1 : 1 + total_audio_tokens
                ]
                torch.testing.assert_close(
                    sgl_batched,
                    hf_audio_embeds,
                    atol=1e-5,
                    rtol=1e-5,
                )


if __name__ == "__main__":
    unittest.main()
