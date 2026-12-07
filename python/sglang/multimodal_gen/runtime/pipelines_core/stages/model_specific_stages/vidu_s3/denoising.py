# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import torch

from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.distributed import get_replica_group
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.requests import (
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    ViduS3EditingBackboneRequest,
    ViduS3EditingRefinerRequest,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)

from .realtime import ViduS3RealtimeState, realtime_model_view


class ViduS3BackboneStage(PipelineStage):
    def __init__(self, model, avatar):
        super().__init__()
        self.model, self.avatar = model, avatar

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                self._component_stage_name(stage_name),
                "transformer",
                allow_prefetch=False,
                release_after_use=True,
            )
        ]

    def _forward_realtime(self, batch):
        # One live chunk: the first also prefills the portrait with a silent
        # head. The backbone keeps its caches until the session is released.
        extra = batch.extra
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        first = batch.block_idx == 0
        base = ViduS3AvatarBackboneRequest(
            resolution=(batch.height // 2, batch.width // 2), seed=seed
        )
        changed = extra.pop("vidu_prompt_changed", first)
        outputs = []
        with self.use_declared_component(
            component_name="transformer", module=self.model
        ):
            model = realtime_model_view(self.model)
            if first:
                model.reset()
                prefill = replace(
                    base,
                    mode="prefill",
                    cond_video_latent=batch.latents,
                    audio_ref=extra.pop("head_audio_ref"),
                    speech_cond=extra.pop("head_speech_cond"),
                    prompt=batch.prompt_embeds[0],
                    prompt_mask=batch.prompt_attention_mask[0],
                )
                with set_forward_context(0, None, batch, quality=batch.quality):
                    outputs.append(model.infer(prefill))
            supply = changed and not first
            decode = replace(
                base,
                audio_ref=extra["audio_ref"],
                speech_cond=extra.pop("speech_cond"),
                prompt=batch.prompt_embeds[0] if supply else None,
                prompt_mask=batch.prompt_attention_mask[0] if supply else None,
            )
            with set_forward_context(
                batch.block_idx + 1, None, batch, quality=batch.quality
            ):
                outputs.append(
                    model.infer(decode, on_step=lambda: self.check_cancelled(batch))
                )
        extra["windows"] = [torch.cat(outputs, dim=2)]
        return batch

    def forward(self, batch, server_args):
        if isinstance(self.model, torch.nn.Module):
            toggle_quality_fusions([self.model], batch.quality)
        if getattr(batch, "session", None) is not None and self.avatar:
            return self._forward_realtime(batch)
        extra = batch.extra
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        changes = iter(extra.pop("avatar_reference_changes", ()))
        change = next(changes, None)
        reference_latents = extra.pop("avatar_reference_latents", {})
        if self.avatar:
            duration = (extra["valid_frames"] - 1) / 24
            req = ViduS3AvatarBackboneRequest(
                resolution=(batch.height // 2, batch.width // 2),
                duration=duration,
                seed=seed,
                cond_video_latent=batch.latents,
                cache_references=True,
                audio_ref=extra["audio_ref"],
                speech_cond=extra.pop("speech_cond"),
            )
            chunks = 1 + round(duration * 2)
        else:
            req = ViduS3EditingBackboneRequest(
                source_latent=batch.latents,
                reference_latents=tuple(extra.pop("reference_latents"))
                or (batch.latents[:, :, :1],),
                seed=seed,
            )
            chunks = batch.latents.size(2)
        outputs = []
        intervals = extra["caption_intervals"]
        last = None
        idx = 0
        with self.use_declared_component(
            component_name="transformer", module=self.model
        ):
            self.model.reset()
            try:
                for i in range(chunks):
                    self.check_cancelled(batch)
                    t = max(0, i - 1) * 0.5 if self.avatar else 0
                    while idx + 1 < len(intervals) and intervals[idx + 1][0] <= t:
                        idx += 1
                    if not intervals[idx][0] <= t < intervals[idx][1]:
                        raise ValueError(f"Prompt timeline does not cover {t} seconds")
                    while change is not None and change[0] <= t:
                        req = replace(
                            req,
                            references=tuple(
                                reference_latents[path] for path in change[1]
                            ),
                        )
                        change = next(changes, None)
                    supply = not self.avatar or idx != last
                    r = replace(
                        req,
                        mode="decode" if i else "prefill",
                        prompt=batch.prompt_embeds[idx] if supply else None,
                        prompt_mask=batch.prompt_attention_mask[idx]
                        if supply
                        else None,
                    )
                    with set_forward_context(i, None, batch, quality=batch.quality):
                        outputs.append(
                            self.model.infer(
                                r, on_step=lambda: self.check_cancelled(batch)
                            )
                        )
                    last = idx
            finally:
                self.model.reset()
        extra["windows"] = (
            [torch.cat(outputs[:2], dim=2), *outputs[2:]] if self.avatar else outputs
        )
        return batch


class ViduS3RefineDecodeStage(PipelineStage):
    def __init__(self, model, vae, avatar):
        super().__init__()
        self.model, self.vae, self.avatar = model, vae, avatar

    def component_uses(self, server_args, stage_name=None):
        stage = self._component_stage_name(stage_name)
        return [
            ComponentUse(stage, "transformer_2", allow_prefetch=False),
            ComponentUse(stage, "vae"),
        ]

    def _forward_realtime(self, batch, marked_video):
        # Refine and decode one live window; the refiner and the causal VAE
        # decoder keep their state until the session is released.
        extra = batch.extra
        state = batch.session.get_or_create_state(ViduS3RealtimeState)
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        (window,) = extra.pop("windows")
        output_rank = get_replica_group().rank_in_group == 0
        with self.use_declared_component(
            component_name="transformer_2", module=self.model
        ):
            manager = self._component_residency_manager
            if manager is not None:
                manager.ensure_ready(
                    self._declared_component_use(component_name="vae"), module=self.vae
                )
            model = realtime_model_view(self.model)
            decoder = realtime_model_view(
                self.vae.fast_decoder
                if quality_allows(batch.quality, "lossless")
                else self.vae.decoder
            )
            if batch.block_idx == 0:
                model.reset()
                decoder.reset_causal_decode_state()
                state.reference_latent = extra.pop("reference_latents")[0].cpu()
                state.latent_start = 0
            req = ViduS3AvatarRefinerRequest(
                window,
                extra["audio_ref"],
                state.reference_latent.to(window.device),
                state.latent_start,
                seed,
            )
            with set_forward_context(
                batch.block_idx, None, batch, quality=batch.quality
            ):
                z = model.infer(req)
            frames = self.vae.decode_with_decoder(z, decoder)
            state.latent_start += window.size(2)
        batch.num_frames = frames.size(2)
        return OutputBatch(
            # The raw-frame transport converts to RGB24 on this device, so
            # only uint8 frames cross to the host.
            output=marked_video(frames) if output_rank else None,
            fps=24,
            metrics=batch.metrics,
        )

    def forward(self, batch, server_args):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
            EncodeWhileDecoding,
            output_rank_saved,
            output_rank_video_path,
        )

        from .presentation import marked_video

        if isinstance(self.model, torch.nn.Module):
            toggle_quality_fusions([self.model], batch.quality)
        if getattr(batch, "session", None) is not None and self.avatar:
            return self._forward_realtime(batch, marked_video)
        extra = batch.extra
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        windows = extra.pop("windows")
        reference = extra.pop("reference_latents")[0] if self.avatar else None
        output_rank = get_replica_group().rank_in_group == 0
        batch.num_frames = extra["valid_frames"]
        path = output_rank_video_path(batch, server_args, 1)
        audio = extra.get("soundtrack")
        writer = (
            EncodeWhileDecoding(
                path,
                batch,
                audio=audio,
                audio_sample_rate=48000 if self.avatar else None,
            )
            if path and output_rank
            else None
        )
        output = None
        replay_latents = []
        paths = None
        remaining = batch.num_frames
        fast_decode = quality_allows(batch.quality, "lossless")

        def emit_frames(frames, encoder):
            nonlocal output, remaining
            if not output_rank or not remaining:
                return
            run = marked_video(frames[:, :, :remaining])
            if encoder is not None:
                encoder(run)
            else:
                if output is None:
                    shape = (*run.shape[:2], batch.num_frames, *run.shape[3:])
                    output = torch.empty(shape, dtype=run.dtype, device="cpu")
                output.narrow(2, batch.num_frames - remaining, run.size(2)).copy_(run)
            remaining -= run.size(2)

        start = 0
        with self.use_declared_component(
            component_name="transformer_2", module=self.model
        ):
            manager = self._component_residency_manager
            if manager is not None:
                manager.ensure_ready(
                    self._declared_component_use(component_name="vae"), module=self.vae
                )
            self.model.reset()
            self.vae.reset_decode_state()
            try:
                for i, lr in enumerate(windows):
                    self.check_cancelled(batch)
                    if self.avatar:
                        a = 8 + 25 * i
                        req = ViduS3AvatarRefinerRequest(
                            lr,
                            extra["audio_ref"][..., a : a + 25],
                            reference,
                            start,
                            seed,
                        )
                    else:
                        req = ViduS3EditingRefinerRequest(lr, reference, start, seed)
                    with set_forward_context(i, None, batch, quality=batch.quality):
                        z = self.model.infer(req)
                    frames = self.vae.decode_chunk(z, fast=fast_decode)
                    if i + 1 < len(windows):
                        if hasattr(self.vae, "encode_feedback"):
                            reference = self.vae.encode_feedback(
                                frames[:, :, -1:],
                                batch_tiles=quality_allows(batch.quality, "lossless"),
                            )
                        else:
                            reference = self.vae.encode(frames[:, :, -1:], image=True)
                    if path:
                        replay_latents.append(z.cpu())
                    emit_frames(frames, writer)
                    start += lr.size(2)
                if writer is not None:
                    paths = writer.finish()
                if path and not output_rank_saved(paths is not None):
                    # All decode ranks replay the causal VAE if the MP4 encoder failed.
                    self.vae.reset_decode_state()
                    remaining = batch.num_frames
                    for latent in replay_latents:
                        self.check_cancelled(batch)
                        frames = self.vae.decode_chunk(
                            latent.to(windows[0].device), fast=fast_decode
                        )
                        emit_frames(frames, None)
            except BaseException:
                if writer is not None:
                    writer.abort()
                raise
            finally:
                self.vae.reset_decode_state()
                self.model.reset()
        return OutputBatch(
            output=output[:, :, : batch.num_frames - remaining]
            if output is not None
            else None,
            output_file_paths=paths,
            audio=extra["soundtrack"][None] if self.avatar else None,
            audio_sample_rate=48000 if self.avatar else None,
            fps=24,
            metrics=batch.metrics,
        )
