# SPDX-License-Identifier: Apache-2.0

import os

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.cache.conditioning import (
    cached_encoder_call,
    cached_vae_call,
    conditioning_weights_epoch,
)
from sglang.multimodal_gen.runtime.distributed import get_replica_group
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)

from .audio import _AUDIO_SAMPLE_RATE, _build_avatar_audio, _read_avatar_waveform
from .media import _image, _video


def _cpu_encoder_slots() -> int:
    """CPU encoders that fit this worker's CPUs at its intra-op thread count.

    Source stages run on the main rank only, so the other ranks leave their
    CPUs idle meanwhile.
    """
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    return max(1, cpus // torch.get_num_threads())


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
        wave = _read_avatar_waveform(
            batch.audio_path, round(duration * _AUDIO_SAMPLE_RATE)
        )
        audio_vae = self.modules["audio_vae"]
        speech = self.modules["audio_encoder"]
        with (
            self.use_declared_component(component_name="audio_vae", module=audio_vae),
            self.use_declared_component(component_name="audio_encoder", module=speech),
        ):

            def encode():
                return _build_avatar_audio(
                    wave,
                    duration,
                    audio_vae,
                    speech,
                    torch.device("cpu"),
                    max_workers=_cpu_encoder_slots(),
                )

            # The consumed features depend on both encoders. The epoch also
            # invalidates speech-only weight updates for this DAC-owned entry.
            speech_weight = next(speech.parameters())
            audio_features = cached_encoder_call(
                audio_vae,
                (
                    wave,
                    duration,
                    torch.get_num_threads(),
                    speech_weight.dtype,
                    conditioning_weights_epoch(),
                ),
                {},
                encode,
                namespace=speech,
                cross_request=(
                    not speech.training
                    and server_args.explicit_residency_mode("audio_vae") is None
                    and server_args.explicit_residency_mode("audio_encoder") is None
                ),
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
            src, frames = _video(path, size, limit)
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

    def _encode(self, pixels, *, image, batch_tiles: bool = False):
        def compute():
            with self.use_declared_component(component_name="vae", module=self.vae):
                if hasattr(self.vae, "encode_feedback"):
                    return self.vae.encode(
                        pixels,
                        image=image,
                        use_cache=False,
                        batch_tiles=batch_tiles,
                    )
                return self.vae.encode(pixels, image=image)

        cache_inputs = (pixels, image)
        if pixels.is_contiguous(memory_format=torch.channels_last_3d):
            # Hash the interleaved RGB storage directly. Keep the encoder's
            # original strides in the key and pass its original view to the VAE.
            cache_inputs = (pixels.permute(0, 2, 3, 4, 1), pixels.stride(), image)
        if batch_tiles:
            cache_inputs = (*cache_inputs, True)
        return cached_vae_call(
            self.vae,
            "vidu_s3_encode",
            cache_inputs,
            compute,
            group=get_replica_group(),
        )

    def forward(self, batch, server_args):
        batch_tiles = quality_allows(batch.quality, "lossless")
        batch.latents = self._encode(
            batch.extra.pop("source"), image=self.avatar, batch_tiles=batch_tiles
        )
        batch.extra["reference_latents"] = [
            self._encode(ref, image=True, batch_tiles=batch_tiles)
            for ref in batch.extra.pop("references")
        ]
        self.finish_unused_declared_component(component_name="vae", module=self.vae)
        return batch
