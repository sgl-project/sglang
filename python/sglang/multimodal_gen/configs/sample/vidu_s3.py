# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.sample.sampling_params import (
    MediaFieldSpec,
    SamplingParams,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType


@dataclass
class ViduS3SamplingParams(SamplingParams):
    fps: int = 24
    num_frames: int = 49
    guidance_scale: float = 1.0
    adjust_frames: bool = False
    negative_prompt: str | None = None
    reference_images: list[str] = field(default_factory=list)
    # Avatar: [{"start": seconds, "images": [up to three paths]}, ...].
    reference_timeline: str | list[dict] | None = None

    @classmethod
    def request_extra_types(cls) -> tuple[type, ...]:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
            PromptSegment,
        )

        return (PromptSegment,)

    @classmethod
    def video_request_extra_fields(cls):
        return frozenset({"audio_path", "reference_images", "reference_timeline"})

    @classmethod
    def request_media_fields(cls) -> dict[str, MediaFieldSpec]:
        return {
            **super().request_media_fields(),
            "image_path": MediaFieldSpec(localize=True),
            "video_path": MediaFieldSpec(localize=True),
            "audio_path": MediaFieldSpec(localize=True),
            "reference_images": MediaFieldSpec(localize=True),
            "reference_timeline": MediaFieldSpec(
                keys=frozenset({"images"}), localize=True
            ),
        }

    @classmethod
    def lower_video_request_kwargs(cls, request, kwargs):
        # The generic video endpoint derives frames from a default four seconds.
        # Editing uses the whole source by default; Avatar counts its portrait.
        timeline = kwargs.get("reference_timeline")
        if timeline is not None and not isinstance(timeline, list):
            raise ValueError(
                "Pass the Avatar reference timeline as a JSON array in an HTTP request"
            )
        if request.fps is None:
            kwargs.pop("fps", None)
        if request.num_frames is None:
            if "seconds" in request.model_fields_set and request.seconds is not None:
                kwargs["num_frames"] = request.seconds * (request.fps or 24) + int(
                    bool(kwargs.get("audio_path"))
                )
            else:
                kwargs.pop("num_frames", None)
        return kwargs

    def prepare_video_request_for_queue(self, req):
        super().prepare_video_request_for_queue(req)
        from pathlib import Path

        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
            image_size,
            parse_prompt_timeline,
            probe_source,
        )

        avatar = self.task_type == ModelTaskType.S2V
        explicit = req.extra.get("explicit_fields", ())
        if avatar and "num_frames" not in explicit:
            # Without an explicit length, render the whole driving audio in the
            # half-second steps the Avatar timeline uses (at least one second),
            # counted on the rounded 48 kHz grid the duration check uses.
            import soundfile as sf

            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
                _AUDIO_SAMPLE_RATE,
            )

            try:
                info = sf.info(str(Path(self.audio_path).resolve(strict=True)))
            except (OSError, RuntimeError, TypeError) as exc:
                raise ValueError("Avatar requires a readable local audio file") from exc
            samples = round(info.frames * _AUDIO_SAMPLE_RATE / info.samplerate)
            half_seconds = samples // (_AUDIO_SAMPLE_RATE // 2)
            if half_seconds < 2:
                raise ValueError(
                    "Driving audio is shorter than one second, the Avatar minimum"
                )
            self.num_frames = half_seconds * 12 + 1
        duration = (self.num_frames - 1) / 24 if avatar else None
        segments = parse_prompt_timeline(req.prompt, duration)
        if not avatar and len(segments) != 1:
            raise ValueError("Editing requires one static prompt")
        if avatar:
            import soundfile as sf

            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
                _AUDIO_SAMPLE_RATE,
                require_avatar_audio_samples,
            )

            try:
                metadata = sf.info(str(Path(self.audio_path).resolve(strict=True)))
            except (OSError, RuntimeError) as exc:
                raise ValueError("Avatar requires a readable local audio file") from exc
            require_avatar_audio_samples(
                metadata.frames,
                metadata.samplerate,
                round(duration * _AUDIO_SAMPLE_RATE),
            )
        # Saved outputs provide their exact count during final validation. Only a
        # memory-only full-clip request needs a complete count before dispatch.
        probe_limit = 1 if self.save_output else None
        if "num_frames" in explicit:
            probe_limit = self.num_frames
        if avatar:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
                parse_avatar_reference_timeline,
            )

            timeline = self.reference_timeline
            if timeline is None:
                timeline = (
                    [{"start": 0, "images": list(self.reference_images)}]
                    if self.reference_images
                    else []
                )
            changes = parse_avatar_reference_timeline(timeline, duration)
            for path in dict.fromkeys(p for _, images in changes for p in images):
                image_size(path, "Avatar reference image")
            req.extra["avatar_reference_changes"] = changes
        else:
            for index, path in enumerate(self.reference_images, start=1):
                image_size(path, f"Editing reference image {index}")
        source_size = []
        (self.width, self.height), frames = probe_source(
            self.image_path if avatar else self.video_path,
            avatar=avatar,
            frame_limit=probe_limit,
            requested=(self.width, self.height) if self.width is not None else None,
            source_size=source_size,
        )
        if not avatar:
            req.extra["vidu_source_size"] = tuple(source_size)
        if not avatar and probe_limit is None:
            self.num_frames = frames
        req.extra["vidu_caption_segments"] = segments

    def prepare_synthetic_warmup_request_for_queue(self, req, server_args):
        """Give server warmup a short synthetic clip so it runs the real path.

        Vidu S3 cannot run without task media. Generate a two-second 720p
        source (or portrait and tone for Avatar) and admit it like a request.
        """
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        from sglang.multimodal_gen.runtime.postprocess.video.ffmpeg import (
            resolve_ffmpeg_exe,
        )

        root = Path(tempfile.mkdtemp(prefix="vidu_s3_warmup_"))
        ffmpeg = [resolve_ffmpeg_exe(), "-v", "error", "-y"]
        try:
            if self.task_type == ModelTaskType.S2V:
                portrait, audio = root / "portrait.png", root / "speech.wav"
                subprocess.run(
                    [
                        *ffmpeg,
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=720x1280",
                        "-frames:v",
                        "1",
                        str(portrait),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        *ffmpeg,
                        "-f",
                        "lavfi",
                        "-i",
                        "sine=frequency=220:sample_rate=48000:duration=2",
                        str(audio),
                    ],
                    check=True,
                )
                self.image_path, self.audio_path = str(portrait), str(audio)
                self.video_path, self.reference_images = None, []
                self.reference_timeline = None
                self.num_frames = 49
                req.prompt = "A person talks to the camera."
            else:
                source, reference = root / "source.mp4", root / "reference.png"
                subprocess.run(
                    [
                        *ffmpeg,
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=1280x720:rate=24:duration=2",
                        str(source),
                    ],
                    check=True,
                )
                subprocess.run(
                    [*ffmpeg, "-i", str(source), "-frames:v", "1", str(reference)],
                    check=True,
                )
                self.video_path, self.reference_images = str(source), [str(reference)]
                self.image_path, self.audio_path = None, None
                self.num_frames = 48
                req.prompt = "Change the colors of the moving shapes."
            self.width = self.height = None
            req.extra["explicit_fields"] = ["num_frames"]
            self.prepare_video_request_for_queue(req)
        except Exception:
            shutil.rmtree(root, ignore_errors=True)
            raise
        req.extra.setdefault("_warmup_temp_dirs", []).append(str(root))

    def validate_video_final_outputs(self, output_paths, req):
        import av

        with av.open(output_paths[0]) as container:
            video = container.streams.video[0]
            audio = container.streams.audio
            avatar = self.task_type == ModelTaskType.S2V
            if (video.width, video.height) != (
                self.width,
                self.height,
            ) or video.average_rate != 24:
                raise ValueError("Unexpected Vidu S3 output canvas or frame rate")
            if len(audio) != int(avatar) or (
                avatar and (audio[0].rate, audio[0].channels) != (48000, 2)
            ):
                raise ValueError("Unexpected Vidu S3 output audio streams")
            exact_duration = avatar or "num_frames" in req.extra.get(
                "explicit_fields", ()
            )
            if video.frames < 1 or (exact_duration and video.frames != self.num_frames):
                raise ValueError("Unexpected Vidu S3 output duration")
            if avatar:
                track = audio[0]
                # MP4 edit lists and AAC padding can round a track by one AAC frame.
                tolerance = 1024 / track.rate
                if track.duration is None or track.start_time is None:
                    raise ValueError(
                        "Missing Vidu S3 output audio duration or start time"
                    )
                audio_start = track.start_time * track.time_base
                audio_end = audio_start + track.duration * track.time_base
                video_start = (video.start_time or 0) * video.time_base
                if (
                    abs(audio_start - video_start) > tolerance
                    or abs(audio_end - video_start - video.frames / 24) > tolerance
                ):
                    raise ValueError(
                        "Unexpected Vidu S3 output audio duration or start time"
                    )
            if not exact_duration:
                self.num_frames = video.frames
            return {
                "size": f"{video.width}x{video.height}",
                "seconds": f"{video.frames / 24:g}",
            }

    def _adjust(self, server_args):
        config = server_args.pipeline_config
        if config.task_type == ModelTaskType.V2V and self.image_path:
            if self.reference_images:
                raise ValueError("Supply Editing references only once")
            self.reference_images = (
                [self.image_path]
                if isinstance(self.image_path, str)
                else list(self.image_path)
            )
            self.image_path = None
        steps = 3 if config.task_type == ModelTaskType.S2V else 2
        if (
            "num_inference_steps" in getattr(self, "_explicit_fields", ())
            and self.num_inference_steps != steps
        ):
            raise ValueError(f"This Vidu S3 variant uses {steps} denoising steps")
        self.num_inference_steps = steps
        super()._adjust(server_args)

    def _validate_with_pipeline_config(self, config):
        # Realtime Avatar chunks carry their driving audio as PCM instead of a
        # file; satisfy the generic audio-input check without a path.
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
            VIDU_REALTIME_PCM_CONDITION,
        )

        live = VIDU_REALTIME_PCM_CONDITION in (self.condition_inputs or {})
        if live and self.audio_path is None:
            self.audio_path = ""
            try:
                super()._validate_with_pipeline_config(config)
            finally:
                self.audio_path = None
        else:
            super()._validate_with_pipeline_config(config)
        if self.enable_frame_interpolation or self.enable_upscaling:
            raise ValueError(
                "Vidu S3 uses its built-in refiner and does not support "
                "--enable-frame-interpolation or --enable-upscaling"
            )
        if self.fps != 24 or self.guidance_scale != 1:
            raise ValueError("Vidu S3 requires 24 fps and guidance_scale=1")
        if self.num_outputs_per_prompt != 1 or (
            isinstance(self.seed, list) and len(self.seed) != 1
        ):
            raise ValueError("Vidu S3 produces one clip per request")
        if self.negative_prompt:
            raise ValueError("Vidu S3 distillation does not use a negative prompt")
        if (
            self.save_output
            and self.output_file_name
            and not self.output_file_name.endswith(".mp4")
        ):
            raise ValueError("Vidu S3 saves video and audio in an MP4 container")
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "Provide both output width and height, or let Vidu S3 infer the aspect ratio"
            )
        if self.width is not None and any(
            value <= 0 or value % 32 for value in (self.width, self.height)
        ):
            raise ValueError(
                "Vidu S3 output dimensions must be positive multiples of 32"
            )
        if config.task_type == ModelTaskType.V2V:
            if self.reference_timeline is not None:
                raise ValueError("A reference timeline requires Avatar")
            if isinstance(self.video_path, list) and len(self.video_path) != 1:
                raise ValueError("Editing takes one source video")
            if (
                not isinstance(self.reference_images, list)
                or len(self.reference_images) > 2
                or not all(
                    isinstance(ref, str) and ref for ref in self.reference_images
                )
            ):
                raise ValueError(
                    "Editing accepts up to two ordered reference image paths"
                )
        elif self.reference_images and self.reference_timeline is not None:
            raise ValueError(
                "Supply either reference_images or a reference_timeline for Avatar"
            )
        elif (
            (isinstance(self.image_path, list) and len(self.image_path) != 1)
            or self.video_path
            or self.num_frames < 25
            or (self.num_frames - 1) % 12
        ):
            raise ValueError(
                "Avatar requires portrait, audio and 1+12k frames (k >= 2)"
            )
