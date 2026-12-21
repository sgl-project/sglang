# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from functools import lru_cache

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Direct-encode text embeddings: {"positive":
#   {"hidden_states": Tensor[text_len, 5120] bf16 cpu, "text_len": int}}
MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY = "minimax_h3_text_embeddings"
# Direct keyframe encode: {"rows": Tensor[n_rows, 96] fp32 cpu,
#   "latent_h": int, "latent_w": int, "canvas_height": int,
#   "canvas_width": int, "keyframes": [...],
#   "semantic_frame_indices": [...], "pixel_frame_indices": [...]}
MINIMAX_H3_KEYFRAME_COND_ROWS_EXTRA_KEY = "minimax_h3_keyframe_cond_rows"
# Direct sigma schedules: {"video": [float], "audio": [float]}; image warmup
# also carries "full" for AdaLN preparation without extra denoising steps.
MINIMAX_H3_SIGMAS_EXTRA_KEY = "minimax_h3_sigmas"
# Full serving sigma schedules stashed during shortened video warmup so online
# AdaLN can prewarm the serving grid without extra denoising steps:
# {"video": [float], "audio": [float]}.
MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY = "minimax_h3_adaln_prewarm_sigmas"
# Direct denoise state: {"initial_video_rows", "initial_audio_rows",
#   "latent_t", "latent_h", "latent_w", "audio_t"}
MINIMAX_H3_DENOISE_STATE_EXTRA_KEY = "minimax_h3_denoise_state"
# DWD releases: the last step's pixel-head features of the generated video rows,
# then the frames the pixel head decodes from them (ImageNet-normalized
# [B, 3, F, H, W], as the video VAE's decode_base returns)
MINIMAX_H3_DWD_FEATURES_EXTRA_KEY = "minimax_h3_dwd_features"
MINIMAX_H3_DWD_PIXELS_EXTRA_KEY = "minimax_h3_dwd_pixels"
# ref2va direct reference encodes.
MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY = "minimax_h3_reference_image_rows"
MINIMAX_H3_REFERENCE_AUDIO_ROWS_EXTRA_KEY = "minimax_h3_reference_audio_rows"
MINIMAX_H3_REFERENCE_VIDEO_ROWS_EXTRA_KEY = "minimax_h3_reference_video_rows"
MINIMAX_H3_PREPARED_REFERENCE_VIDEO_EXTRA_KEY = "minimax_h3_prepared_reference_video"

MINIMAX_H3_SUPPORTED_FPS = 24
MINIMAX_H3_MIN_DURATION_SECONDS = 4.0
MINIMAX_H3_MAX_DURATION_SECONDS = 15.0

# The short edge every published MiniMax recipe and every reference output uses.
# The shape math itself is generic -- it scales the requested short edge by the
# aspect ratio, clamps to the pixel budget and rounds to the canvas multiple --
# so other values resolve to a valid canvas and generate. They are just not what
# the checkpoint was tuned and measured on.
MINIMAX_H3_RECOMMENDED_SHORT_EDGE = 768


@lru_cache(maxsize=None)
def warn_unverified_short_edge(short_edge: int) -> None:
    """Warn once per distinct value; requests repeat, the caveat does not."""
    logger.warning(
        "MiniMax H3 target.short_edge=%d is outside the verified configuration: "
        "%d is the only short edge MiniMax publishes recipes and reference "
        "outputs for. Smaller edges cost proportionally less memory and time; "
        "quality and prompt adherence at this size are not covered by any "
        "MiniMax or SGLang measurement.",
        short_edge,
        MINIMAX_H3_RECOMMENDED_SHORT_EDGE,
    )


# The distilled checkpoint has exactly one positive denoise branch.
MINIMAX_H3_DEFAULT_BRANCHES: tuple = ({"name": "cond_1"},)

# quality="high" Cache-DiT schedule audited on 4xH200 T2VA, as phases of
# (first step, end step, period): the last step of each period runs the DiT
# stack, the others reuse its residual, and steps outside the phases always run;
# measured SSIM 0.911 / PSNR 29.09 dB against quality="lossless", and reusing
# before step 15 changes the layout of the sample
MINIMAX_H3_HIGH_QUALITY_CACHE_DIT_PHASES: tuple[tuple[int, int, int], ...] = (
    (15, 25, 2),
    (25, 50, 8),
)

# Supported reference-image resize policies for Ref2VA. All modes preserve the
# source aspect ratio, avoid cropping, and independently round the resolved width
# and height to the nearest multiple of 32 after applying the scale factor.
#
# - ``match`` matches the reference-image pixel area to the target canvas without
#   upscaling a smaller reference:
#       scale = min(1, sqrt(target_area / reference_area))
#   This is the preprocessing policy used to train the ModelTC Ref2VA Turbo LoRA
#   and is therefore recommended for that checkpoint.
# - ``max`` only downsizes references whose short edge exceeds 2048 pixels:
#       scale = min(1, 2048 / reference_short_edge)
# - ``diffusers`` always scales the reference short edge to 2048 pixels, including
#   upscaling smaller inputs:
#       scale = 2048 / reference_short_edge
#
# - ``canvas`` scales the reference short edge to the target canvas short edge,
#   including by upscaling:
#       scale = min(canvas_width, canvas_height) / reference_short_edge
#   VDN-H3's Ref2VA-like mode encodes its references this way (768 px short
#   edge on its default 768x1344 canvas).
#
# See the following references for the policy definitions and training guidance:
# - https://docs.comfy.org/tutorials/video/minimax/minimax-h3#prompting-tips-3
# - https://github.com/ModelTC/Minimax-H3-Turbo#note-on-reference-image-resizing
MINIMAX_H3_REFERENCE_RESIZE_MODES: frozenset[str] = frozenset(
    {"match", "max", "diffusers", "canvas"}
)
MINIMAX_H3_DEFAULT_REFERENCE_RESIZE_MODE = "max"
