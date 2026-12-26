# SPDX-License-Identifier: Apache-2.0
"""Sampling params for Kandinsky S2V 1.0 (reference frame + speech -> video)."""

from dataclasses import dataclass
from typing import Any

from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_s2v import (
    KANDINSKY_S2V_BUCKETS,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

# The reference S2V prompt. Text conditioning is not optional: an empty prompt
# yields zero text tokens and the cross-attention has nothing to attend to.
KANDINSKY_S2V_DEFAULT_PROMPT = (
    "The video presents a stable medium close-up of a subject facing the camera directly. The subject "
    "exhibits natural, lifelike body dynamics: the head and shoulders move fluidly with the rhythm of "
    "speech. The lighting is even, maintaining a balanced natural exposure to clearly define facial "
    "features without washout. Throughout the sequence, the subject engages in continuous speech marked by "
    "precise, high-fidelity articulation. The lips move in a rhythmic, natural pattern: alternating "
    "between brief firm closures and relaxed openings. During these openings, the tips of the upper teeth "
    "are momentarily and realistically visible, exhibiting natural enamel texture. The upper lip lifts "
    "subtly over the teeth during enunciation, while the jaw performs minimal vertical oscillations "
    "synchronized with the speech cadence. Facial micro-expressions are active yet restrained; eyebrows "
    "rise and lower slightly with minute asymmetry. The eyes maintain a steady, engaged gaze forward, "
    "punctuated by smooth, deliberate blinks. "
)
# The speech features are 25 tokens per second, four per latent frame.
KANDINSKY_S2V_FPS = 25
# the temporal axis of the DiT's 3-D RoPE table
KANDINSKY_S2V_MAX_LATENT_FRAMES = 128


@dataclass
class KandinskyS2VDistilledSamplingParams(SamplingParams):
    """Defaults of the pi-Flow distilled checkpoints
    (``Kandinsky-S2V-1.0-{Lite,Pro}-distill-Diffusers``).

    The reference frame comes through the base ``image_path`` and the speech
    through ``audio_path``. The video is generated in chunks of
    ``num_latent_frames`` latent frames (32 -> 125 frames, 5 s at 25 fps), as many
    as cover the speech, and trimmed to the speech; ``num_frames`` is not a length
    control. Height and width default to the 512 bucket closest to the
    reference frame's aspect ratio.
    """

    prompt: str | list[str] | None = KANDINSKY_S2V_DEFAULT_PROMPT
    # An omitted prompt reaches the pipeline blank and becomes the reference one.
    prompt_optional = True
    # The distilled student has no unconditional branch.
    negative_prompt: str | None = None
    guidance_scale: float = 1.0
    num_inference_steps: int = 16

    # Bit-identical to Diffusers by default, for 2-5% of the time: the only
    # "lossless" fast path here is the VAE's fused GroupNorm+SiLU, and its
    # rounding shift in the reference latent grows through the FramePack
    # memory, to 36 dB PSNR by the third chunk on Pro.
    quality: str = "exact"

    fps: int = KANDINSKY_S2V_FPS
    num_frames: int = 125
    # The output length follows the speech track; the chunk planner owns it.
    adjust_frames: bool = False

    num_latent_frames: int = 32
    num_chunks: int | None = None

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return frozenset({"audio_path", "num_chunks"})

    @classmethod
    def lower_video_request_kwargs(
        cls, request: Any, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        extra = getattr(request, "model_extra", None) or {}
        for name in cls.video_request_extra_fields():
            if name in extra and extra[name] is not None:
                kwargs[name] = extra[name]
        # The video API fills in its generic 24 fps and fps * seconds frames;
        # this model's clock is fixed and its length follows the speech.
        if getattr(request, "fps", None) is None:
            kwargs["fps"] = KANDINSKY_S2V_FPS
        if getattr(request, "num_frames", None) is None:
            kwargs.pop("num_frames", None)
        return kwargs

    def expand_video_request_outputs_for_queue(self, req: Any) -> list[Any]:
        # Each chunk loop consumes one generator, just like offline generation.
        from sglang.multimodal_gen.runtime.pipelines_core.request_utils import (
            expand_request_outputs,
        )

        return expand_request_outputs(req)

    def project_video_queued_job_fields(self, req: Any) -> dict[str, str]:
        # The worker selects the bucket and trims the clip to the speech.
        fields = {"seconds": ""}
        if self.width is None:
            fields["size"] = ""
        return fields

    def validate_video_final_outputs(
        self, output_paths: list[str], req: Any
    ) -> dict[str, str]:
        import av

        with av.open(output_paths[0]) as container:
            video = container.streams.video[0]
            if (
                not container.streams.audio
                or video.average_rate != KANDINSKY_S2V_FPS
                or video.frames < 1
            ):
                raise ValueError(
                    "Expected a non-empty 25 fps Kandinsky S2V video with speech"
                )
            return {
                "size": f"{video.width}x{video.height}",
                "seconds": f"{video.frames / KANDINSKY_S2V_FPS:g}",
            }

    def _validate(self) -> None:
        super()._validate()
        if self.fps != KANDINSKY_S2V_FPS:
            # 25 speech tokens per second, four per latent frame of four frames
            raise ValueError(
                f"Kandinsky S2V runs at {KANDINSKY_S2V_FPS} fps, the clock its speech "
                f"features are aligned to; got fps={self.fps}"
            )
        if self.num_chunks is not None and (
            type(self.num_chunks) is not int or self.num_chunks < 1
        ):
            raise ValueError(
                f"num_chunks must be an integer >= 1, got {self.num_chunks}"
            )
        if (self.height is None) != (self.width is None):
            raise ValueError(
                "pass both height and width, or neither to pick the 512 bucket "
                "closest to the reference frame"
            )
        # the RoPE scale and the tables were built for these buckets alone
        if self.height is not None and (self.height, self.width) not in (
            KANDINSKY_S2V_BUCKETS
        ):
            raise ValueError(
                f"height x width must be one of {KANDINSKY_S2V_BUCKETS}, "
                f"got {self.height}x{self.width}"
            )

    def should_use_classifier_free_guidance(self) -> bool:
        # Even with a negative prompt and true_cfg_scale, PiFlow has one branch.
        return False

    def _validate_with_pipeline_config(self, pipeline_config) -> None:
        super()._validate_with_pipeline_config(pipeline_config)
        # a chunk must cover the FramePack memory window it hands to the next one
        memory_frames = sum(pipeline_config.dit_config.arch_config.frame_buckets)
        if not (
            memory_frames <= self.num_latent_frames <= KANDINSKY_S2V_MAX_LATENT_FRAMES
        ):
            raise ValueError(
                f"num_latent_frames must be in [{memory_frames}, "
                f"{KANDINSKY_S2V_MAX_LATENT_FRAMES}], got {self.num_latent_frames}"
            )
        if self.guidance_scale != 1.0:
            raise ValueError(
                f"guidance_scale={self.guidance_scale} is not supported by the distilled "
                "Kandinsky S2V checkpoints: guidance is distilled into the student; "
                "omit the field or set it to 1.0."
            )


__all__ = ["KANDINSKY_S2V_DEFAULT_PROMPT", "KandinskyS2VDistilledSamplingParams"]
