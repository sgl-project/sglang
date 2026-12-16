"""Audio items of several requests are encoded in one ``get_audio_feature`` call.

Each case runs a tiny, randomly initialised audio encoder through the scheduler's
item splitting and chunked prefill embedding, and compares the batch with the
same clips encoded one request at a time.
"""

import unittest
from types import MethodType, SimpleNamespace

import torch
from torch import nn
from transformers import WhisperConfig

from sglang.srt.managers.mm_schedule import (
    _get_chunked_prefill_embedding,
    init_mm_embedding_cache,
)
from sglang.srt.managers.mm_utils import get_new_expanded_mm_items
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.minicpmo import (
    MiniCPMO,
    MiniCPMWhisperEncoder,
    MultiModalProjector,
)
from sglang.srt.models.phi4mm import Phi4MMForCausalLM
from sglang.srt.models.phi4mm_audio import AudioEmbedding
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

HIDDEN_SIZE = 32


def _request(feature, token_counts, **model_specific_data):
    """Build one request: ``(items, sequence length)``, with a text token around each clip."""
    offsets, position = [], 1
    for count in token_counts:
        offsets.append((position, position + count - 1))
        position += count + 1
    item = MultimodalDataItem(
        modality=Modality.AUDIO,
        feature=feature,
        offsets=offsets,
        model_specific_data=model_specific_data,
    )
    return get_new_expanded_mm_items([item]), position


def _embed(get_audio_feature, requests):
    """Embed ``requests`` in one prefill step, starting from an empty cache."""
    init_mm_embedding_cache(1 << 26)
    items, item_bounds, offsets = [], [0], []
    for request_items, _ in requests:
        items.extend(request_items)
        item_bounds.append(len(items))
        offsets.append([span for item in request_items for span in item.offsets])
    lengths = [length for _, length in requests]
    with torch.no_grad():
        embedding, _ = _get_chunked_prefill_embedding(
            get_audio_feature,
            items,
            item_bounds,
            [0] * len(requests),
            lengths,
            offsets,
            torch.zeros(sum(lengths), dtype=torch.long),
        )
    return embedding


class _AudioBatchingMixin:
    def assert_batch_matches_single(self, requests):
        singles = [_embed(self.get_audio_feature, [request()]) for request in requests]
        batch = _embed(self.get_audio_feature, [request() for request in requests])
        torch.testing.assert_close(batch, torch.cat(singles))

    def test_concurrent_requests(self):
        for lengths in ((300, 300), (300, 500), (500, 300, 420)):
            with self.subTest(lengths=lengths):
                clips = [self.clip(length) for length in lengths]
                self.assert_batch_matches_single(
                    [lambda clip=clip: self.request(clip) for clip in clips]
                )

    def test_multi_clip_request_batched_with_another(self):
        short, long, other = self.clip(300), self.clip(500), self.clip(420)
        self.assert_batch_matches_single(
            [lambda: self.request(short, long), lambda: self.request(other)]
        )

    def test_multi_clip_request_keeps_every_clip(self):
        short, long = self.clip(300), self.clip(500)
        embedding = _embed(self.get_audio_feature, [self.request(short, long)])
        short_tokens, long_tokens = self.token_count(300), self.token_count(500)
        self.assertEqual(embedding.shape, (short_tokens + long_tokens, HIDDEN_SIZE))
        # The longest clip has no padding, so it must match the clip sent alone.
        alone = _embed(self.get_audio_feature, [self.request(long)])
        torch.testing.assert_close(embedding[short_tokens:], alone)


class TestMiniCPMOAudioBatching(_AudioBatchingMixin, CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        config = WhisperConfig(
            d_model=64,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=96,
            num_mel_bins=80,
            max_source_positions=1500,
        )
        config._attn_implementation = "eager"
        model = SimpleNamespace(
            config=SimpleNamespace(audio_chunk_length=1.0, audio_pool_step=5),
            apm=MiniCPMWhisperEncoder(config).eval(),
            audio_projection_layer=MultiModalProjector(64, HIDDEN_SIZE).eval(),
            audio_avg_pooler=nn.AvgPool1d(5, stride=5),
            audio_encoder_layer=-1,
        )
        for name in (
            "_get_feat_extract_output_lengths",
            "get_audio_embedding",
            "get_audio_feature",
            "get_omni_embedding",
            "subsequent_chunk_mask",
        ):
            setattr(model, name, MethodType(getattr(MiniCPMO, name), model))
        self.get_audio_feature = model.get_audio_feature

    @staticmethod
    def clip(frames):
        return torch.randn(frames, 80)

    @staticmethod
    def token_count(frames):
        return ((frames - 1) // 2 + 1) // 5

    def request(self, *clips, token_counts=None):
        # The processor pads a request's clips together and reports one length tensor.
        frames = [len(clip) for clip in clips]
        feature = nn.utils.rnn.pad_sequence(clips, batch_first=True).transpose(1, 2)
        return _request(
            [feature],
            token_counts or [self.token_count(count) for count in frames],
            audio_feature_lens=[torch.tensor(frames)],
        )

    def test_long_clip_split_into_windows(self):
        """A clip over 30 s is several windows behind one placeholder run."""
        windows = [self.clip(3000), self.clip(1000)]
        tokens = self.token_count(4000)
        long = lambda: self.request(*windows, token_counts=[tokens])  # noqa: E731
        embedding = _embed(self.get_audio_feature, [long()])
        self.assertEqual(embedding.shape, (tokens, HIDDEN_SIZE))
        short = self.clip(300)
        self.assert_batch_matches_single([long, lambda: self.request(short)])


class TestPhi4MMAudioBatching(_AudioBatchingMixin, CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        encoder_config = dict(
            activation="swish",
            activation_checkpointing="",
            attention_dim=64,
            attention_heads=4,
            batch_norm=False,
            bias_in_glu=True,
            causal=True,
            chunk_size=-1,
            cnn_layer_norm=True,
            conv_activation="swish",
            conv_glu_type="swish",
            depthwise_multiplier=1,
            depthwise_seperable_out_channel=64,
            dropout_rate=0.0,
            encoder_embedding_config=dict(input_size=80),
            ext_pw_kernel_size=1,
            ext_pw_out_channel=64,
            input_layer="nemo_conv",
            input_size=80,
            kernel_size=3,
            left_chunk=18,
            linear_units=96,
            nemo_conv_settings=dict(conv_channels=64),
            num_blocks=2,
            relative_attention_bias_args=dict(t5_bias_max_distance=500, type="t5"),
            time_reduction=8,
        )
        embedding = AudioEmbedding(
            SimpleNamespace(
                hidden_size=HIDDEN_SIZE,
                vocab_size=100,
                audio_processor=dict(name="cascades", config=encoder_config),
            ),
            downsample_rate=1,
            projection_cls="mlp",
        ).eval()
        model = SimpleNamespace(embed_tokens_extend=embedding)
        self.get_audio_feature = MethodType(Phi4MMForCausalLM.get_audio_feature, model)

    @staticmethod
    def clip(frames):
        return torch.randn(frames, 80)

    @staticmethod
    def token_count(frames):
        return -(-frames // 8)

    def request(self, *clips):
        frames = torch.tensor([len(clip) for clip in clips])
        token_counts = [self.token_count(len(clip)) for clip in clips]
        data = {"audio_feature_lens": torch.tensor(token_counts)}
        if len(clips) > 1:  # The processor omits the mask for a single clip.
            data["audio_attention_mask"] = (
                torch.arange(int(frames.max()))[None] < frames[:, None]
            )
        feature = nn.utils.rnn.pad_sequence(clips, batch_first=True)
        return _request(feature, token_counts, **data)


if __name__ == "__main__":
    unittest.main()
