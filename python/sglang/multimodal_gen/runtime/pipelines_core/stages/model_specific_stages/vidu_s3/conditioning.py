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
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_replica_group,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)

from .audio import _AUDIO_SAMPLE_RATE, _build_avatar_audio, _read_avatar_waveform
from .media import (
    _image,
    _portrait,
    _reference_image,
    _reference_video,
    _video,
    load_avatar_reference,
)
from .realtime import (
    VIDU_REALTIME_CHUNK_FRAMES,
    VIDU_REALTIME_PCM_CONDITION,
    ViduS3RealtimeState,
    audio_condition,
    pcm_waveform,
    silent_head,
)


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
        if getattr(batch, "session", None) is not None:
            return self._forward_realtime(batch, server_args)
        segments = batch.extra.pop("vidu_caption_segments")
        prompts = [s.prompt for s in segments]
        batch.prompt_embeds, batch.prompt_attention_mask = self._encode(prompts)
        batch.extra["caption_intervals"] = [(s.start, s.end) for s in segments]
        return batch

    def _forward_realtime(self, batch, server_args):
        # A live prompt holds until the client replaces it; encode only changes.
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        caption = batch.prompt
        if isinstance(caption, list):
            caption = caption[0]
        changed = caption != state.caption
        if changed:
            embeds, masks = self._encode([caption])
            state.caption, state.prompt_embeds, state.prompt_mask = (
                caption,
                embeds,
                masks,
            )
        batch.prompt_embeds, batch.prompt_attention_mask = (
            state.prompt_embeds,
            state.prompt_mask,
        )
        batch.extra["vidu_prompt_changed"] = changed
        batch.extra["caption_intervals"] = [(0.0, float("inf"))]
        return batch

    def _encode(self, prompts):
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

        result = cached_encoder_call(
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
        return result


class ViduS3AudioEncodingStage(_ViduS3SourceStage):
    component_names = ("audio_vae", "audio_encoder")

    @property
    def parallelism_type(self):
        # Every rank holds the audio encoders and computes the same features,
        # which avoids pickling the request to the other ranks each chunk.
        return StageParallelismType.REPLICATED

    def forward(self, batch, server_args):
        if getattr(batch, "session", None) is not None:
            return self._forward_realtime(batch)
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

    def _forward_realtime(self, batch):
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        pcm = batch.condition_inputs.get(VIDU_REALTIME_PCM_CONDITION)
        if not isinstance(pcm, (bytes, bytearray)):
            raise ValueError("Vidu S3 realtime chunks need 0.5 s of PCM audio")
        wave = pcm_waveform(bytes(pcm))
        dac, speech = self.modules["audio_vae"], self.modules["audio_encoder"]
        with (
            self.use_declared_component(component_name="audio_vae", module=dac),
            self.use_declared_component(component_name="audio_encoder", module=speech),
        ):
            if batch.block_idx == 0:
                # The session opens on the portrait with a silent head.
                silence = silent_head()
                head = audio_condition(dac, speech, silence, None)
                batch.extra["head_audio_ref"], batch.extra["head_speech_cond"] = head
                state.previous_wave = silence
            audio_ref, speech_cond = audio_condition(
                dac, speech, wave, state.previous_wave
            )
        state.previous_wave = wave
        batch.extra["audio_ref"], batch.extra["speech_cond"] = audio_ref, speech_cond
        return batch


class ViduS3MediaStage(_ViduS3SourceStage):
    @property
    def parallelism_type(self):
        # Decoding is deterministic CPU work. Each rank decodes its own copy
        # instead of receiving the float32 clip (~300 MB at 720p) pickled
        # over the CPU group, which took longer than the decode itself.
        return StageParallelismType.REPLICATED

    def forward(self, batch, server_args):
        if getattr(batch, "session", None) is not None:
            return self._forward_realtime(batch)
        size = None
        if batch.width is not None and batch.height is not None:
            size = (batch.width // 2, batch.height // 2)
        if batch.audio_path:
            path = (
                batch.image_path[0]
                if isinstance(batch.image_path, list)
                else batch.image_path
            )
            src, reference = _portrait(path, size)
            refs = [reference]
            paths = dict.fromkeys(
                path
                for _, images in batch.extra.get("avatar_reference_changes", ())
                for path in images
            )
            batch.extra["avatar_reference_pixels"] = {
                path: load_avatar_reference(path) for path in paths
            }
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
            if server_args.pipeline_config.reference_preprocessing:
                # The CPU resize took ~0.35 s of the ~0.75 s stage; the GPU one
                # rounds differently, so quality="exact" keeps the CPU resize. Pro
                # keeps it at every level: its MoE routing turns that rounding into
                # a different sample (25 dB on the Editing example, 35 dB on Mini).
                device = get_local_torch_device()
                src, frames = _reference_video(
                    path,
                    size,
                    limit,
                    source_size=batch.extra.get("vidu_source_size"),
                    device=(
                        device
                        if device.type == "cuda"
                        and quality_allows(batch.quality, "lossless")
                        and (server_args.model_variant or "").endswith("-mini")
                        else None
                    ),
                )
                refs = [_reference_image(path) for path in batch.reference_images]
            else:
                src, frames = _video(path, size, limit)
                refs = [_image(path) for path in batch.reference_images]
        batch.extra.update(source=src, references=refs, valid_frames=frames)
        batch.height, batch.width = src.size(-2) * 2, src.size(-1) * 2
        return batch

    def _forward_realtime(self, batch):
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        if batch.block_idx == 0:
            size = None
            if batch.width is not None and batch.height is not None:
                size = (batch.width // 2, batch.height // 2)
            path = batch.image_path
            if isinstance(path, list):
                path = path[0]
            src, reference = _portrait(path, size)
            h, w = src.shape[-2:]
            batch.extra.update(source=src, references=[reference])
            state.height, state.width = 2 * h, 2 * w
        batch.height, batch.width = state.height, state.width
        # The first window adds the portrait frame to the chunk's 12 frames.
        batch.extra["valid_frames"] = VIDU_REALTIME_CHUNK_FRAMES + (
            batch.block_idx == 0
        )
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
                return self.vae.encode(
                    pixels,
                    image=image,
                    use_cache=False,
                    batch_tiles=batch_tiles,
                )

        cache_inputs = (pixels, image, batch_tiles)
        if pixels.is_contiguous(memory_format=torch.channels_last_3d):
            # Hash the interleaved RGB storage directly. Keep the encoder's
            # original strides in the key and pass its original view to the VAE.
            cache_inputs = (
                pixels.permute(0, 2, 3, 4, 1),
                pixels.stride(),
                image,
                batch_tiles,
            )
        return cached_vae_call(
            self.vae,
            "vidu_s3_encode",
            cache_inputs,
            compute,
            group=get_replica_group(),
        )

    def forward(self, batch, server_args):
        if getattr(batch, "session", None) is not None and batch.block_idx != 0:
            batch.extra["reference_latents"] = []
            return batch
        batch_tiles = quality_allows(batch.quality, "lossless")
        batch.latents = self._encode(
            batch.extra.pop("source"), image=self.avatar, batch_tiles=batch_tiles
        )
        if self.avatar:
            batch.extra["avatar_reference_latents"] = {
                path: self._encode(pixels, image=True, batch_tiles=batch_tiles)
                for path, pixels in batch.extra.pop(
                    "avatar_reference_pixels", {}
                ).items()
            }
        batch.extra["reference_latents"] = [
            self._encode(ref, image=True, batch_tiles=batch_tiles)
            for ref in batch.extra.pop("references")
        ]
        self.finish_unused_declared_component(component_name="vae", module=self.vae)
        return batch
