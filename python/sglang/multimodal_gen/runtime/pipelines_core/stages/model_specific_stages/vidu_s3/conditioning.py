# SPDX-License-Identifier: Apache-2.0

import soundfile as sf
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.cache.conditioning import (
    cached_encoder_call,
    cached_vae_call,
)
from sglang.multimodal_gen.runtime.distributed import get_replica_group
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)

from .audio import _build_avatar_audio
from .media import _image, _video


class _ViduS3SourceStage(PipelineStage):
    component_names = ()

    def __init__(self, modules):
        super().__init__()
        self.modules = modules

    @property
    def parallelism_type(self):
        return StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                self._component_stage_name(stage_name), name, start_at_stage_entry=False
            )
            for name in self.component_names
            if self.modules.get(name) is not None
        ]


class ViduS3TextEncodingStage(_ViduS3SourceStage):
    component_names = ("text_encoder",)

    def __init__(self, modules, fold):
        super().__init__(modules)
        self.fold = fold

    @property
    def parallelism_type(self):
        if self.fold:
            return StageParallelismType.REPLICATED
        return super().parallelism_type

    def forward(self, batch, server_args):
        segments = batch.extra.pop("vidu_caption_segments")
        prompts = [s.prompt for s in segments]
        encoder = self.modules["text_encoder"]

        def encode_prompts():
            with self.use_declared_component(
                component_name="text_encoder", module=encoder
            ):
                tokens = self.modules["tokenizer"](
                    prompts,
                    padding=len(prompts) > 1,
                    truncation=True,
                    max_length=4096,
                    return_tensors="pt",
                )
                device = encoder.get_input_embeddings().weight.device
                lengths = tokens.attention_mask.sum(1).tolist()
                mask = tokens.attention_mask
                hidden = encoder(**tokens.to(device)).last_hidden_state.cpu()
            return (
                [hidden[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)],
                [mask[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)],
            )

        batch.prompt_embeds, batch.prompt_attention_mask = cached_encoder_call(
            encoder,
            (tuple(prompts),),
            {},
            encode_prompts,
            group=get_replica_group() if self.fold else None,
            namespace=self,
        )
        self.finish_unused_declared_component(
            component_name="text_encoder", module=encoder
        )
        batch.extra["caption_intervals"] = [(s.start, s.end) for s in segments]
        return batch


class ViduS3AudioEncodingStage(_ViduS3SourceStage):
    component_names = ("audio_vae", "audio_encoder")

    def forward(self, batch, server_args):
        duration = (batch.num_frames - 1) / 24
        audio, sr = sf.read(batch.audio_path, always_2d=True, dtype="float32")
        wave = torch.from_numpy(audio.T.copy())[None]
        if sr != 48000:
            wave = F.interpolate(
                wave,
                size=round(wave.size(-1) * 48000 / sr),
                mode="linear",
                align_corners=False,
            )
        wave = wave.expand(-1, 2, -1) if wave.size(1) == 1 else wave[:, :2]
        samples = round(duration * 48000)
        if wave.size(-1) < samples:
            raise ValueError("Driving audio is shorter than requested Avatar video")
        wave = wave[..., :samples]
        with (
            self.use_declared_component(
                component_name="audio_vae", module=self.modules["audio_vae"]
            ),
            self.use_declared_component(
                component_name="audio_encoder", module=self.modules["audio_encoder"]
            ),
        ):
            audio_features = _build_avatar_audio(
                wave,
                duration,
                self.modules["audio_vae"],
                self.modules["audio_encoder"],
                torch.device("cpu"),
            )
        batch.extra["audio_ref"], batch.extra["speech_cond"] = audio_features.split(
            (64, 768), dim=1
        )
        batch.extra["soundtrack"] = F.pad(wave[0], (2000, 0))
        return batch


class ViduS3MediaStage(_ViduS3SourceStage):
    def forward(self, batch, server_args):
        size = None
        if batch.width is not None and batch.height is not None:
            size = (batch.width // 2, batch.height // 2)
        if batch.audio_path:
            path = (
                batch.image_path[0]
                if isinstance(batch.image_path, list)
                else batch.image_path
            )
            src = _image(path, size)
            h, w = src.shape[-2:]
            refs = [_image(path, (2 * w, 2 * h))]
            frames = batch.num_frames
        else:
            limit = (
                batch.num_frames
                if "num_frames" in batch.extra.get("explicit_fields", ())
                else None
            )
            path = batch.video_path
            if isinstance(path, list):
                path = path[0]
            src = _video(path, size, limit)
            frames = src.size(2)
            padded = max(9, frames) + (1 - max(9, frames)) % 4
            if padded != frames:
                src = torch.cat(
                    [src, src[:, :, -1:].expand(-1, -1, padded - frames, -1, -1)], dim=2
                )
            refs = [_image(path) for path in batch.reference_images]
        batch.extra.update(source=src, references=refs, valid_frames=frames)
        batch.height, batch.width = src.size(-2) * 2, src.size(-1) * 2
        return batch


class ViduS3VisualEncodingStage(PipelineStage):
    def __init__(self, vae, avatar):
        super().__init__()
        self.vae, self.avatar = vae, avatar

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                self._component_stage_name(stage_name),
                "vae",
                start_at_stage_entry=False,
            )
        ]

    def _encode(self, pixels, *, image):
        def compute():
            with self.use_declared_component(component_name="vae", module=self.vae):
                return self.vae.encode(pixels, image=image)

        return cached_vae_call(
            self.vae,
            "vidu_s3_encode",
            (pixels, image),
            compute,
            group=get_replica_group(),
        )

    def forward(self, batch, server_args):
        batch.latents = self._encode(batch.extra.pop("source"), image=self.avatar)
        batch.extra["reference_latents"] = [
            self._encode(ref, image=True) for ref in batch.extra.pop("references")
        ]
        self.finish_unused_declared_component(component_name="vae", module=self.vae)
        return batch
