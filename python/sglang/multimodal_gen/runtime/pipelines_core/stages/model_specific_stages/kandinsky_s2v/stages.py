# Copied and adapted from: https://github.com/huggingface/diffusers
# (modular_pipelines/kandinsky_s2v)

# SPDX-License-Identifier: Apache-2.0
"""Stages of the Kandinsky S2V pipeline.

input validation -> speech + text conditioning -> reference frame -> chunk loop
(denoise every chunk, FramePack memory carried between them) -> decode, trim to
the speech, attach the speech track."""

from __future__ import annotations

import io

import msgspec
import numpy as np
import PIL.Image
import torch
from diffusers.utils.torch_utils import randn_tensor

from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_s2v import (
    KANDINSKY_S2V_AUDIO_SAMPLE_RATE,
)
from sglang.multimodal_gen.configs.sample.kandinsky_s2v import (
    KANDINSKY_S2V_DEFAULT_PROMPT,
)
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_replica_group,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import use_vae_fast_path
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import InputValidationStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky_s2v.helpers import (
    AUDIO_TOKEN_TOLERANCE,
    AUDIO_TOKENS_PER_SECOND,
    ROPE_SCALE_FACTOR,
    SYSTEM_PROMPT,
    align,
    audio_rope_pos,
    chunk_seconds,
    init_memory,
    memory_rope_pos,
    pad_waveform_with_silence,
    plan_num_chunks,
    resize_and_crop,
    roll_memory,
    select_resolution,
    split_audio_embeds,
    trim_speech_to_frames,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import resolve_precision
from sglang.multimodal_gen.runtime.utils.vision import (
    normalize,
    numpy_to_pt,
    pil_to_numpy,
)
from sglang.srt.multimodal.audio_from_video import decode_audio_container

logger = init_logger(__name__)

STATE_EXTRA_KEY = "kandinsky_s2v_state"


class KandinskyS2VState(msgspec.Struct):
    """Per-request state handed from stage to stage through ``Req.extra``."""

    prompt_embeds: torch.Tensor | None = None
    pooled_prompt_embeds: torch.Tensor | None = None
    audio_embeds: torch.Tensor | None = None
    num_chunks: int = 0
    track_seconds: float = 0.0
    speech: torch.Tensor | None = None  # [1, 1, L] at speech_sample_rate
    speech_sample_rate: int | None = None
    reference_latents: torch.Tensor | None = None  # (1, H, W, C)
    latent_chunks: list[torch.Tensor] | None = None


def _state(batch: Req) -> KandinskyS2VState:
    state = batch.extra.get(STATE_EXTRA_KEY)
    if state is None:
        state = KandinskyS2VState()
        batch.extra[STATE_EXTRA_KEY] = state
    return state


def _vae_fast_path(vae, batch: Req):
    # The fused GroupNorm+SiLU moves rounding without lowering precision, so it
    # belongs to "lossless"; "exact" keeps the eager chain Diffusers runs.
    return use_vae_fast_path(
        vae, quality_allows(batch.sampling_params.quality, "lossless")
    )


def _generator(batch: Req) -> torch.Generator | None:
    generator = batch.generator
    if isinstance(generator, list):
        generator = generator[0]
    return generator


class KandinskyS2VInputValidationStage(InputValidationStage):
    """The shared validation, with the resolution defaulting to the 512 bucket
    closest to the reference frame instead of the generic 720p."""

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        unset = batch.height is None and batch.width is None
        batch = super().forward(batch, server_args)
        if batch.audio_path is None:
            raise ValueError("Kandinsky S2V needs a speech track: pass audio_path.")
        if batch.prompt is None or (
            isinstance(batch.prompt, str) and not batch.prompt.strip()
        ):
            # The entrypoints turn an omitted prompt into " "; text conditioning
            # is not optional, so it means the reference prompt, as in Diffusers.
            logger.info("No prompt given; using the reference Kandinsky S2V prompt.")
            batch.prompt = KANDINSKY_S2V_DEFAULT_PROMPT
        if not isinstance(batch.prompt, str):
            raise ValueError("Kandinsky S2V takes one prompt per request.")
        image = batch.condition_image
        if isinstance(image, list):
            image = image[0]
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Kandinsky S2V needs a reference image: pass image_path.")
        batch.condition_image = image.convert("RGB")
        if unset:
            batch.height, batch.width = select_resolution(batch.condition_image)
        return batch


class KandinskyS2VConditioningStage(PipelineStage):
    """Plans the chunks the speech track needs, then encodes the prompt and the
    speech: Qwen2.5-Omni Thinker hidden states for the prompt, its audio-tower
    features for the speech, and a CLIP pooled embedding."""

    def __init__(self, text_encoder, tokenizer, text_encoder_2, tokenizer_2) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.text_encoder_2 = text_encoder_2
        self.tokenizer_2 = tokenizer_2

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(stage_name, "text_encoder"),
            ComponentUse(stage_name, "text_encoder_2"),
        ]

    @staticmethod
    def _slice_user_text(
        tokenizer, text_encoder, hidden_states, inputs
    ) -> torch.Tensor:
        """Keep only the hidden states of the user's own text span."""
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))
        seq_len = input_ids.shape[1]
        device = input_ids.device

        im_start_id = tokenizer.tokenizer.convert_tokens_to_ids("<|im_start|>")
        audio_start_token_id = text_encoder.config.audio_start_token_id
        user_role_len = len(
            tokenizer.tokenizer("user\n", add_special_tokens=False).input_ids
        )

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        last_im_start = (
            torch.where(input_ids == im_start_id, positions, -1).max(dim=1).values
        )
        start = (last_im_start + 1 + user_role_len).unsqueeze(1)
        end = (
            torch.where(input_ids == audio_start_token_id, positions, seq_len - 2)
            .min(dim=1)
            .values.unsqueeze(1)
        )
        mask = (positions >= start) & (positions < end) & (attention_mask == 1)
        return hidden_states[mask]

    def _encode_omni(
        self, text_encoder, prompt: str, audio: np.ndarray, audio_end: float, device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokenizer = self.tokenizer
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "audio",
                        "audio": audio,
                        "audio_start": 0.0,
                        "audio_end": audio_end,
                    },
                ],
            },
        ]
        chat_text = tokenizer.apply_chat_template(
            [conversation], add_generation_prompt=False, tokenize=False
        )
        # cut to the seconds the chunks cover
        audios = [audio[: int(KANDINSKY_S2V_AUDIO_SAMPLE_RATE * audio_end)]]
        inputs = tokenizer(
            text=chat_text,
            audio=audios,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        inputs = inputs.to(device).to(text_encoder.dtype)
        output = text_encoder(**inputs, output_hidden_states=True, return_dict=True)
        prompt_embeds = self._slice_user_text(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            hidden_states=output.hidden_states[-1],
            inputs=inputs,
        )
        audio_embeds = text_encoder.get_audio_features(
            inputs["input_features"], inputs["feature_attention_mask"]
        ).last_hidden_state
        return prompt_embeds, audio_embeds

    def _encode_clip(self, text_encoder_2, prompt: str, device) -> torch.Tensor:
        inputs = self.tokenizer_2(
            [prompt],
            max_length=77,
            truncation=True,
            add_special_tokens=True,
            padding="max_length",
            return_tensors="pt",
        ).to(device)
        return text_encoder_2(**inputs)["pooler_output"]

    def _plan_chunks(self, state: KandinskyS2VState, *, batch: Req) -> float:
        """Sets the chunk count and returns the seconds of speech the chunks cover."""
        num_latent_frames, fps = batch.num_latent_frames, batch.fps
        needed = plan_num_chunks(
            track_seconds=state.track_seconds,
            num_latent_frames=num_latent_frames,
            fps=fps,
        )
        num_chunks = batch.num_chunks
        if num_chunks is not None and num_chunks > needed:
            self.log_warning(
                "%d chunk(s) past the end of the speech track are generated and then "
                "trimmed; pass num_chunks=%d to save the time",
                num_chunks - needed,
                needed,
            )
        state.num_chunks = num_chunks if num_chunks is not None else needed
        target_seconds = state.num_chunks * chunk_seconds(
            num_latent_frames=num_latent_frames, fps=fps
        )

        # The speech encoder truncates its input; chunks past its limit would split
        # too few speech tokens and drift out of sync.
        extractor = self.tokenizer.feature_extractor
        max_seconds = extractor.n_samples / extractor.sampling_rate
        if target_seconds > max_seconds + 0.01:
            raise ValueError(
                f"{state.num_chunks} chunks need {target_seconds:g} s of speech, but the "
                f"speech encoder truncates at {max_seconds:g} s; trim the track or pass "
                "fewer num_chunks"
            )
        return target_seconds

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        state = _state(batch)
        device = get_local_torch_device()
        waveform = _load_speech(state, audio_path=batch.audio_path, fps=batch.fps)
        target_seconds = self._plan_chunks(state, batch=batch)

        with self.use_declared_component(
            component_name="text_encoder", module=self.text_encoder
        ) as text_encoder:
            state.prompt_embeds, state.audio_embeds = self._encode_omni(
                text_encoder=text_encoder,
                prompt=batch.prompt,
                audio=pad_waveform_with_silence(
                    waveform=waveform, target_duration=target_seconds
                ),
                audio_end=target_seconds,
                device=device,
            )
        # the DiT's text RoPE table ends there; the prompt is not truncated
        max_text_tokens = (
            server_args.pipeline_config.dit_config.arch_config.text_rope_max_pos
        )
        if state.prompt_embeds.shape[0] > max_text_tokens:
            raise ValueError(
                f"the prompt encodes to {state.prompt_embeds.shape[0]} tokens; "
                f"at most {max_text_tokens} are supported"
            )
        expected_tokens = round(target_seconds * AUDIO_TOKENS_PER_SECOND)
        if state.audio_embeds.shape[0] < expected_tokens * AUDIO_TOKEN_TOLERANCE:
            raise ValueError(
                f"the speech encoder returned {state.audio_embeds.shape[0]} tokens for "
                f"{target_seconds:.1f} s, expected about {expected_tokens}"
            )
        with self.use_declared_component(
            component_name="text_encoder_2", module=self.text_encoder_2
        ) as text_encoder_2:
            state.pooled_prompt_embeds = self._encode_clip(
                text_encoder_2=text_encoder_2, prompt=batch.prompt, device=device
            )
        return batch


def _load_speech(state: KandinskyS2VState, *, audio_path: str, fps: int) -> np.ndarray:
    """Decodes the track at the encoder's 16 kHz, which it returns, and at its own
    rate, which the output video carries."""
    # fetched once, so the rate and both decodes read the same bytes
    source = _fetch_speech(audio_path)
    waveform = decode_audio_container(
        source, target_sr=KANDINSKY_S2V_AUDIO_SAMPLE_RATE, mono=True
    )
    if waveform.shape[0] < KANDINSKY_S2V_AUDIO_SAMPLE_RATE // fps:
        raise ValueError("the speech track is shorter than one video frame")
    speech_rate = _native_sample_rate(source)
    speech = decode_audio_container(source, target_sr=speech_rate, mono=True)
    state.speech = torch.from_numpy(speech)[None, None]
    state.speech_sample_rate = speech_rate
    state.track_seconds = waveform.shape[0] / KANDINSKY_S2V_AUDIO_SAMPLE_RATE
    return waveform


def _fetch_speech(path: str) -> bytes | str:
    """A URL through the guarded media download; a local path as it is."""
    if path.startswith(("http://", "https://")):
        from sglang.srt.multimodal.media_io import (
            download_remote_media,
            media_url_timeout,
        )

        return download_remote_media(path, timeout=media_url_timeout(5))
    return path


def _native_sample_rate(source: bytes | str) -> int:
    import av

    if isinstance(source, bytes):
        # as decode_audio_container opens client bytes: no protocols beyond the data
        container = av.open(io.BytesIO(source), options={"protocol_whitelist": "data"})
    else:
        container = av.open(source)
    with container:
        if not container.streams.audio:
            raise ValueError("the speech track has no audio stream")
        return int(container.streams.audio[0].rate)


class KandinskyS2VReferenceEncodingStage(PipelineStage):
    """Encodes the reference frame, resized and center-cropped to the bucket,
    into a scaled channel-last latent. The posterior is sampled with the
    request generator, as every other draw is."""

    def __init__(self, vae) -> None:
        super().__init__()
        self.vae = vae

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        vae_dtype = resolve_precision(
            server_args, "vae", precision_attr="vae_precision"
        )
        return [ComponentUse(stage_name, "vae", target_dtype=vae_dtype)]

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        state = _state(batch)
        device = get_local_torch_device()
        height, width = int(batch.height), int(batch.width)
        cropped = resize_and_crop(
            image=batch.condition_image, height=height, width=width
        )
        image = normalize(numpy_to_pt(pil_to_numpy(cropped)))
        with self.use_declared_component(component_name="vae", module=self.vae) as vae:
            dtype = next(vae.parameters()).dtype
            image = image.to(device=device, dtype=dtype).unsqueeze(2)  # (1, 3, 1, H, W)
            with _vae_fast_path(vae=vae, batch=batch):
                posterior = vae.encode(image)
            latent = posterior.sample(_generator(batch)).permute(0, 2, 3, 4, 1)
            scaling_factor = (
                server_args.pipeline_config.vae_config.arch_config.scaling_factor
            )
        state.reference_latents = (latent * scaling_factor).squeeze(1)
        return batch


class KandinskyS2VDenoisingStage(PipelineStage):
    """Denoises the video chunk by chunk with the pi-Flow scheduler: every chunk
    starts from fresh noise, is conditioned on the reference frame, its own
    slice of the speech and the FramePack memory of the chunks before it, and
    hands its tail on as the next chunk's memory."""

    def __init__(self, transformer, scheduler) -> None:
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [ComponentUse(stage_name, "transformer", memory_intensive=True)]

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        state = _state(batch)
        device = get_local_torch_device()
        generator = _generator(batch)
        num_latent_frames = batch.num_latent_frames

        with self.use_declared_component(
            component_name="transformer", module=self.transformer
        ) as transformer:
            config = transformer.config
            dtype = next(
                p.dtype
                for name, p in transformer.named_parameters()
                if name.startswith("visual_transformer_blocks")
                and name.endswith("to_query.weight")
            )
            if num_latent_frames < sum(config.frame_buckets):
                raise ValueError(
                    f"num_latent_frames must be >= {sum(config.frame_buckets)}, the "
                    f"FramePack memory window, got {num_latent_frames}"
                )
            static = _static_inputs(
                state, config=config, num_frames=num_latent_frames, dtype=dtype
            )
            _, height, width, _ = static["reference_hidden_states"].shape
            audio_chunks = split_audio_embeds(
                audio_embeds=state.audio_embeds.to(dtype), chunks=state.num_chunks
            )
            # latents and memory stay fp32; only the forward runs in bf16
            memory = init_memory(
                config=config,
                height=height,
                width=width,
                dtype=torch.float32,
                device=device,
            )

            latent_chunks = []
            for k in range(state.num_chunks):
                self.check_cancelled(batch)
                chunk_audio = audio_chunks[k]
                latents = randn_tensor(
                    (num_latent_frames, height, width, config.in_visual_dim),
                    generator=generator,
                    device=device,
                    dtype=torch.float32,
                )
                inputs = dict(
                    static,
                    audio_hidden_states=chunk_audio,
                    memory_hidden_states=tuple(m.to(dtype) for m in reversed(memory)),
                    memory_rope_pos=tuple(
                        reversed(
                            memory_rope_pos(config=config, memory=memory, device=device)
                        )
                    ),
                    audio_rope_pos=audio_rope_pos(
                        num_audio_tokens=chunk_audio.shape[0],
                        duration=num_latent_frames,
                        device=device,
                    ),
                )
                latents = self._denoise_chunk(
                    transformer, latents, inputs=inputs, dtype=dtype, batch=batch
                )
                latent_chunks.append(latents)
                # not after the last chunk: nothing consumes that memory
                if k + 1 < state.num_chunks:
                    memory = roll_memory(config=config, latents=latents)
        state.latent_chunks = latent_chunks
        return batch

    def _denoise_chunk(
        self,
        transformer,
        latents: torch.Tensor,
        *,
        inputs: dict,
        dtype: torch.dtype,
        batch: Req,
    ) -> torch.Tensor:
        self.scheduler.set_timesteps(batch.num_inference_steps, device=latents.device)
        for step_index, t in enumerate(self.scheduler.timesteps):
            with set_forward_context(
                current_timestep=step_index,
                attn_metadata=None,
                forward_batch=batch,
            ):
                noise_pred = transformer(
                    hidden_states=latents.to(dtype),
                    timestep=t.expand(1).to(latents.dtype),
                    **inputs,
                )
            latents = self.scheduler.step(
                noise_pred.float(), t, latents, return_dict=False
            )[0]
        return latents


def _static_inputs(
    state: KandinskyS2VState, *, config, num_frames: int, dtype: torch.dtype
) -> dict:
    """The DiT inputs every chunk and step shares; the reference frame is cut to
    whole patches, which sets the latent grid."""
    patch_size = config.patch_size
    reference = state.reference_latents
    reference = reference[
        :,
        : align(size=reference.shape[1], multiple=patch_size[1]),
        : align(size=reference.shape[2], multiple=patch_size[2]),
    ]
    height, width = reference.shape[1], reference.shape[2]
    device = get_local_torch_device()
    prompt_embeds = state.prompt_embeds.to(dtype)
    return dict(
        encoder_hidden_states=prompt_embeds,
        pooled_projections=state.pooled_prompt_embeds.to(dtype),
        text_rope_pos=torch.arange(prompt_embeds.shape[0], device=device),
        reference_hidden_states=reference.to(device=device, dtype=dtype),
        visual_rope_pos=[
            torch.arange(num_frames, device=device),
            torch.arange(height // patch_size[1], device=device),
            torch.arange(width // patch_size[2], device=device),
        ],
        reference_rope_pos=[
            torch.full((1,), config.index_rope_ref_image, device=device),
            torch.arange(height // patch_size[1], device=device),
            torch.arange(width // patch_size[2], device=device),
        ],
        scale_factor=ROPE_SCALE_FACTOR,
    )


class KandinskyS2VDecodingStage(PipelineStage):
    """Decodes each chunk, joins the chunks, trims the video to the speech, and
    attaches the original speech track."""

    def __init__(self, vae) -> None:
        super().__init__()
        self.vae = vae

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DECODER

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        vae_dtype = resolve_precision(
            server_args, "vae", precision_attr="vae_precision"
        )
        return [
            ComponentUse(
                stage_name, "vae", target_dtype=vae_dtype, memory_intensive=True
            )
        ]

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        state = _state(batch)
        vae_config = server_args.pipeline_config.vae_config
        arch = vae_config.arch_config
        # Under TP and sequence parallelism every rank of the replica holds every
        # chunk's latents, and the decode of a chunk depends on that chunk alone:
        # rank r decodes chunks r, r + N, ..., then each chunk is broadcast from
        # its owner. The parallel tiled decode is itself collective, so then every
        # rank decodes every chunk.
        replica = get_replica_group()
        world, rank = replica.world_size, replica.rank_in_group
        if vae_config.use_parallel_tiling:
            world, rank = 1, 0
        owned = {}
        with self.use_declared_component(component_name="vae", module=self.vae) as vae:
            dtype = next(vae.parameters()).dtype
            for k, latents in enumerate(state.latent_chunks):
                if k % world != rank:
                    continue
                images = latents.reshape(1, *latents.shape)
                images = (images / arch.scaling_factor).permute(0, 4, 1, 2, 3)
                device_type = images.device.type
                # bf16 autocast, as the native pipeline decodes
                with (
                    _vae_fast_path(vae=vae, batch=batch),
                    torch.autocast(
                        device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"
                    ),
                ):
                    frames = vae.decode(images.to(dtype))
                owned[k] = frames.float().cpu()
        decoded = []
        # only after every rank has decoded its chunks, so no rank waits on another
        for k, latents in enumerate(state.latent_chunks):
            if world == 1:
                decoded.append(owned[k])
                continue
            if k in owned:
                frames = owned[k].to(latents.device)
            else:
                num_frames, height, width = latents.shape[:3]
                frames = torch.empty(
                    1,
                    arch.out_channels,
                    (num_frames - 1) * arch.temporal_compression_ratio + 1,
                    height * arch.spatial_compression_ratio,
                    width * arch.spatial_compression_ratio,
                    dtype=torch.float32,
                    device=latents.device,
                )
            decoded.append(replica.broadcast(frames, src=k % world).cpu())
        frames = torch.cat(decoded, dim=2)  # (1, C, T, H, W)
        frames = frames[
            :, :, : min(frames.shape[2], int(state.track_seconds * batch.fps))
        ]
        # the denormalize-and-round of Diffusers' VideoProcessor
        frames = (
            ((frames / 2 + 0.5).clamp(0, 1) * 255)
            .round()[0]
            .permute(1, 2, 3, 0)
            .to(torch.uint8)
            .numpy()
        )
        return OutputBatch(
            output=[frames],
            audio=trim_speech_to_frames(
                speech=state.speech,
                num_frames=frames.shape[0],
                fps=batch.fps,
                sample_rate=state.speech_sample_rate,
            ),
            audio_sample_rate=state.speech_sample_rate,
            metrics=batch.metrics,
        )
