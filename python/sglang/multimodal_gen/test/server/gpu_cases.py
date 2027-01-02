import json
import shlex
from dataclasses import replace
from pathlib import Path

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.test.server.testcase_configs import (
    MODELOPT_FLUX2_FP8_TRANSFORMER,
    MODELOPT_FLUX2_KLEIN_4B_NVFP4_MODEL,
    MODELOPT_FLUX2_NVFP4_WEIGHTS,
    MODELOPT_HUNYUANVIDEO_FP8_TRANSFORMER,
    MODELOPT_NVFP4_B200_ENV_VARS,
    MODELOPT_QWEN_IMAGE_2512_NVFP4_MODEL,
    MODELOPT_QWEN_IMAGE_EDIT_FP8_TRANSFORMER,
    MODELOPT_QWEN_IMAGE_FP8_TRANSFORMER,
    MODELOPT_WAN22_FP8_MODEL,
    MODELOPT_WAN22_NVFP4_B200_ENV_VARS,
    MODELOPT_WAN22_NVFP4_MODEL,
    T2V_PROMPT,
    CONVROT_INT8_I2V_CI_sampling_params,
    COSMOS3_NANO_CI_sampling_params,
    DiffusionSamplingParams,
    DiffusionServerArgs,
    DiffusionTestCase,
    FLUX3_ACTION_CI_sampling_params,
    IDEOGRAM4_CI_sampling_params,
    JOY_ECHO_T2V_CI_sampling_params,
    LINGBOT_VIDEO_T2V_CI_sampling_params,
    LINGBOT_VIDEO_TI2V_CI_sampling_params,
    LONGLIVE2_I2V_CI_sampling_params,
    LONGLIVE2_T2V_CI_sampling_params,
    MINIMAX_H3_IMAGE_EDIT_sampling_params,
    MINIMAX_H3_IMAGE_T2I_sampling_params,
    MODELOPT_QWEN_IMAGE_2512_NVFP4_CI_sampling_params,
    MODELOPT_T2I_CI_sampling_params,
    MODELOPT_T2V_CI_sampling_params,
    MODELOPT_TI2I_CI_sampling_params,
    MULTI_FRAME_I2I_sampling_params,
    MULTI_IMAGE_TI2I_sampling_params,
    MULTI_IMAGE_TI2I_UPLOAD_sampling_params,
    PI05_ACTION_CI_sampling_params,
    REALTIME_MODEL_sampling_params,
    SANA_VIDEO_T2V_CI_sampling_params,
    SANA_WM_TI2V_CI_sampling_params,
    T2I_sampling_params,
    T2V_sampling_params,
    WAN_2_2_ANIMATE_2_14B_DISTILLED_sampling_params,
    WAN_2_2_ANIMATE_2_14B_sampling_params,
    _make_modelopt_ci_case,
    _with_default_num_gpus,
)
from sglang.multimodal_gen.test.test_utils import (
    DEFAULT_COSMOS3_NANO_MODEL_NAME_FOR_TEST,
    DEFAULT_FLUX_2_DEV_MODEL_NAME_FOR_TEST,
    DEFAULT_FLUX_2_KLEIN_4B_MODEL_NAME_FOR_TEST,
    DEFAULT_FLUX_2_KLEIN_BASE_4B_MODEL_NAME_FOR_TEST,
    DEFAULT_JOYAI_IMAGE_EDIT_MODEL_NAME_FOR_TEST,
    DEFAULT_MOVA_360P_MODEL_NAME_FOR_TEST,
    DEFAULT_QWEN_IMAGE_21_MODEL_NAME_FOR_TEST,
    DEFAULT_QWEN_IMAGE_EDIT_2509_MODEL_NAME_FOR_TEST,
    DEFAULT_QWEN_IMAGE_EDIT_2511_MODEL_NAME_FOR_TEST,
    DEFAULT_QWEN_IMAGE_EDIT_MODEL_NAME_FOR_TEST,
    DEFAULT_QWEN_IMAGE_LAYERED_MODEL_NAME_FOR_TEST,
    DEFAULT_QWEN_IMAGE_MODEL_NAME_FOR_TEST,
    DEFAULT_SANA_VIDEO_MODEL_NAME_FOR_TEST,
    DEFAULT_SANA_WM_STREAMING_MODEL_NAME_FOR_TEST,
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_1_I2V_14B_480P_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_1_I2V_14B_720P_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_1_T2V_14B_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_2_ANIMATE_2_14B_DISTILLED_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_2_ANIMATE_2_14B_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_2_I2V_A14B_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_2_T2V_A14B_MODEL_NAME_FOR_TEST,
    DEFAULT_WAN_2_2_TI2V_5B_MODEL_NAME_FOR_TEST,
)

_CACHE_DIT_CONFIG_DIR = Path(__file__).parent / "configs"

# Match both media grids, not their contents: equal grids bypass FlexAttention on Hopper.
_WAN_WARMUP_DIR = Path(__file__).resolve().parent / "fixtures" / "wan_animate"
_WAN_ANIMATE_WARMUP = [
    f"--warmup-resolutions {WAN_2_2_ANIMATE_2_14B_sampling_params.output_size}",
    shlex.join(
        [
            "--warmup-sampling-params",
            json.dumps(
                {
                    "image_path": str(_WAN_WARMUP_DIR / "reference.png"),
                    "video_path": str(_WAN_WARMUP_DIR / "driving.mp4"),
                    "clip_len": WAN_2_2_ANIMATE_2_14B_sampling_params.extras[
                        "clip_len"
                    ],
                    "enable_audio": False,
                }
            ),
        ]
    ),
]

# All test cases with clean default values
# To test different models, simply add more DiffusionCase entries
ONE_GPU_CASES: list[DiffusionTestCase] = [
    # === Text to Image (T2I) ===
    DiffusionTestCase(
        "qwen_image_t2i",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_MODEL_NAME_FOR_TEST,
        ),
    ),
    DiffusionTestCase(
        "qwen_image_t2i_cache_dit_enabled",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_MODEL_NAME_FOR_TEST,
            enable_cache_dit=True,
        ),
    ),
    DiffusionTestCase(
        "qwen_image_t2i_cache_dit_scm_config_diffusers_1gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_MODEL_NAME_FOR_TEST,
            extras=[
                "--backend",
                "diffusers",
                "--cache-dit-config",
                str(_CACHE_DIT_CONFIG_DIR / "cache_dit_scm_config.yaml"),
            ],
        ),
        replace(
            T2I_sampling_params,
            output_size="512x512",
            extras={"num_inference_steps": 8, "seed": 0},
        ),
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "pi05_action_http",
        DiffusionServerArgs(
            model_path="lerobot/pi05_base",
        ),
        PI05_ACTION_CI_sampling_params,
        run_perf_check=False,
        perf_warmup_requests=1,
        run_component_accuracy_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "flux3_action_http",
        DiffusionServerArgs(
            model_path="black-forest-labs/flux-3-action-droid",
        ),
        FLUX3_ACTION_CI_sampling_params,
        run_perf_check=False,
        perf_warmup_requests=1,
        # No Diffusers counterpart to compare components against.
        run_component_accuracy_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "flux_2_image_t2i",
        DiffusionServerArgs(model_path=DEFAULT_FLUX_2_DEV_MODEL_NAME_FOR_TEST),
        T2I_sampling_params,
    ),
    DiffusionTestCase(
        "flux_2_klein_image_t2i",
        DiffusionServerArgs(
            model_path=DEFAULT_FLUX_2_KLEIN_4B_MODEL_NAME_FOR_TEST,
        ),
        T2I_sampling_params,
    ),
    DiffusionTestCase(
        "flux_2_klein_base_image_t2i",
        DiffusionServerArgs(
            model_path=DEFAULT_FLUX_2_KLEIN_BASE_4B_MODEL_NAME_FOR_TEST,
        ),
        T2I_sampling_params,
        run_consistency_check=False,
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "zimage_image_t2i",
        DiffusionServerArgs(model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST),
    ),
    DiffusionTestCase(
        "zimage_image_t2i_fp8",
        DiffusionServerArgs(
            model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            extras=["--transformer-path MickJ/Z-Image-Turbo-fp8"],
        ),
    ),
    # Multi-LoRA test case for Z-Image-Turbo
    DiffusionTestCase(
        "zimage_image_t2i_multi_lora",
        DiffusionServerArgs(
            model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            lora_path="reverentelusarca/elusarca-anime-style-lora-z-image-turbo",
            second_lora_path="tarn59/pixel_art_style_lora_z_image_turbo",
        ),
        run_lora_basic_api_check=True,
        run_lora_dynamic_switch_check=True,
        run_multi_lora_api_check=True,
    ),
    DiffusionTestCase(
        "cosmos3_nano_t2i",
        DiffusionServerArgs(
            model_path=DEFAULT_COSMOS3_NANO_MODEL_NAME_FOR_TEST,
            modality="image",
            extras=[
                "--warmup-num-frames 1",
                "--component-residency transformer=resident",
            ],
        ),
        COSMOS3_NANO_CI_sampling_params,
        run_perf_check=False,
        run_consistency_check=True,
        run_component_accuracy_check=False,
    ),
    # === Text and Image to Image (TI2I) ===
    DiffusionTestCase(
        "qwen_image_edit_ti2i",
        DiffusionServerArgs(model_path=DEFAULT_QWEN_IMAGE_EDIT_MODEL_NAME_FOR_TEST),
    ),
    DiffusionTestCase(
        "qwen_image_edit_2509_ti2i",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_EDIT_2509_MODEL_NAME_FOR_TEST,
        ),
        MULTI_IMAGE_TI2I_sampling_params,
    ),
    DiffusionTestCase(
        "qwen_image_edit_2511_ti2i",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_EDIT_2511_MODEL_NAME_FOR_TEST,
        ),
    ),
    DiffusionTestCase(
        "qwen_image_layered_i2i",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_LAYERED_MODEL_NAME_FOR_TEST,
        ),
        MULTI_FRAME_I2I_sampling_params,
    ),
    DiffusionTestCase(
        "joyai_image_edit_ti2i",
        DiffusionServerArgs(model_path=DEFAULT_JOYAI_IMAGE_EDIT_MODEL_NAME_FOR_TEST),
        run_consistency_check=False,
        run_component_accuracy_check=False,
    ),
    # Upscaling (Real-ESRGAN 4×) for T2I
    DiffusionTestCase(
        "flux_2_image_t2i_upscaling_4x",
        DiffusionServerArgs(
            model_path="black-forest-labs/FLUX.2-dev",
        ),
        DiffusionSamplingParams(
            prompt="Doraemon is eating dorayaki",
            output_size="1024x1024",
            extras={"enable_upscaling": True, "upscaling_scale": 4},
        ),
    ),
    # === Text to Video (T2V) ===
    DiffusionTestCase(
        "wan2_1_t2v_1.3b",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
            modality="video",
        ),
    ),
    DiffusionTestCase(
        "sana_video_2b_t2v",
        DiffusionServerArgs(
            model_path=DEFAULT_SANA_VIDEO_MODEL_NAME_FOR_TEST,
            modality="video",
        ),
        SANA_VIDEO_T2V_CI_sampling_params,
        run_perf_check=False,
        run_consistency_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "cosmos3_nano_t2v",
        DiffusionServerArgs(
            model_path=DEFAULT_COSMOS3_NANO_MODEL_NAME_FOR_TEST,
            modality="video",
            # the latency baseline measures the warmed, resident transformer
            extras=["--component-residency transformer=resident"],
            env_vars={"SGLANG_DISABLE_COSMOS3_GUARDRAILS": "1"},
        ),
        DiffusionSamplingParams(
            prompt="A blue box slides across a clean warehouse floor.",
            output_size="832x480",
            seconds=1,
            num_frames=9,
            extras={
                "num_inference_steps": 4,
                "seed": 0,
                "max_sequence_length": 128,
                "flow_shift": 10.0,
                "use_guardrails": False,
                "use_duration_template": False,
                "use_resolution_template": False,
            },
        ),
        run_perf_check=False,
        run_consistency_check=True,
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "longlive2_t2v",
        DiffusionServerArgs(
            model_path="Rabinovich/LongLive-2.0-5B-Diffusers",
            modality="video",
        ),
        LONGLIVE2_T2V_CI_sampling_params,
        run_component_accuracy_check=False,
    ),
    # TeaCache acceleration test for Wan video model
    DiffusionTestCase(
        "wan2_1_t2v_1.3b_teacache_enabled",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
            extras={"enable_teacache": True},
        ),
    ),
    # The text encoder's resident set placed at load and never released. The
    # guard is TextEncodingStage: with the set on the device the stage is
    # compute only, and if the layers ever go back to being transferred per
    # request the stage regains that whole transfer, well past the
    # non_denoise_stage tolerance. load_peak_vram carries the placed set, so
    # it also pins that the placement happens at load, not on the first use.
    # The encoder is pinned layerwise: on an 80 GB card auto would keep the
    # whole 1.3B checkpoint resident.
    # No consistency check: the lifetime moves weights, not math, so the
    # output is the base case's and that case already guards it.
    DiffusionTestCase(
        "wan2_1_t2v_1.3b_encoder_permanent_residents",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
            extras=[
                "--component-residency text_encoder=layerwise-offload "
                "--layerwise-resident-layers text_encoder=0.8 "
                "--layerwise-residency-lifetime text_encoder=permanent",
            ],
        ),
        DiffusionSamplingParams(prompt=T2V_PROMPT),
        run_consistency_check=False,
    ),
    # Frame interpolation (2× / exp=1)
    # Uses the same 1.3B model already in the suite;
    DiffusionTestCase(
        "wan2_1_t2v_1.3b_frame_interp_2x",
        DiffusionServerArgs(
            model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
            extras={"enable_frame_interpolation": True, "frame_interpolation_exp": 1},
        ),
        disabled="reducing CI load; covered by wan2_1_t2v_1.3b_frame_interp_2x_upscaling_4x",
    ),
    # Upscaling (Real-ESRGAN 4×)
    # Uses the same 1.3B model already in the suite;
    DiffusionTestCase(
        "wan2_1_t2v_1.3b_upscaling_4x",
        DiffusionServerArgs(
            model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
            extras={"enable_upscaling": True, "upscaling_scale": 4},
        ),
        disabled="reducing CI load; covered by wan2_1_t2v_1.3b_frame_interp_2x_upscaling_4x",
    ),
    # Combined: Frame interpolation (2×) + Upscaling (4×)
    # Verifies that both post-processing steps compose correctly.
    DiffusionTestCase(
        "wan2_1_t2v_1.3b_frame_interp_2x_upscaling_4x",
        DiffusionServerArgs(
            model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
            extras={
                "enable_frame_interpolation": True,
                "frame_interpolation_exp": 1,
                "enable_upscaling": True,
                "upscaling_scale": 4,
            },
        ),
    ),
    # LoRA test case for single transformer + merge/unmerge API test
    # Note: Uses dynamic_lora_path instead of lora_path to test LayerwiseOffload + set_lora interaction
    # Server starts WITHOUT LoRA, then set_lora is called after startup (Wan models auto-enable layerwise offload)
    DiffusionTestCase(
        "wan2_1_t2v_1_3b_lora_1gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
            num_gpus=1,
            dynamic_lora_path="Cseti/Wan-LoRA-Arcane-Jinx-v1",
        ),
        DiffusionSamplingParams(
            prompt="csetiarcane Nfj1nx with blue hair, a woman walking in a cyberpunk city at night",
        ),
        run_lora_basic_api_check=True,
        run_lora_dynamic_load_check=True,
    ),
    # NOTE(mick): flaky
    # DiffusionTestCase(
    #     "hunyuan_video",
    #     DiffusionServerArgs(
    #         model_path="hunyuanvideo-community/HunyuanVideo",
    #     ),
    #     DiffusionSamplingParams(
    #         prompt=T2V_PROMPT,
    #     ),
    # ),
    DiffusionTestCase(
        "flux_2_ti2i",
        DiffusionServerArgs(model_path=DEFAULT_FLUX_2_DEV_MODEL_NAME_FOR_TEST),
    ),
    DiffusionTestCase(
        "flux_2_t2i_customized_vae_path",
        DiffusionServerArgs(
            model_path=DEFAULT_FLUX_2_DEV_MODEL_NAME_FOR_TEST,
            extras=[
                "--vae-path=fal/FLUX.2-Tiny-AutoEncoder",
                "--trust-remote-code",
            ],
        ),
        T2I_sampling_params,
        run_perf_check=False,
    ),
    DiffusionTestCase(
        "fast_hunyuan_video",
        DiffusionServerArgs(
            model_path="FastVideo/FastHunyuan-diffusers",
        ),
    ),
    # === Text and Image to Video (TI2V) ===
    DiffusionTestCase(
        "wan2_2_ti2v_5b",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_TI2V_5B_MODEL_NAME_FOR_TEST,
        ),
    ),
    DiffusionTestCase(
        "fastwan2_2_ti2v_5b",
        DiffusionServerArgs(
            model_path="FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        ),
    ),
    DiffusionTestCase(
        "sana_wm_ti2v",
        DiffusionServerArgs(
            model_path=DEFAULT_SANA_WM_STREAMING_MODEL_NAME_FOR_TEST,
            extras=["--warmup-resolutions 384x640"],
        ),
        SANA_WM_TI2V_CI_sampling_params,
        run_perf_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "longlive2_i2v",
        DiffusionServerArgs(
            model_path="Rabinovich/LongLive-2.0-5B-Diffusers",
            modality="video",
        ),
        LONGLIVE2_I2V_CI_sampling_params,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    # Reference image + driving video -> video. The DiT peaks at 76 GB resident,
    # so the 80 GB lane streams it layerwise; this also covers the uncond block-9 skip.
    DiffusionTestCase(
        "wan2_2_animate_2_14b_ref2v",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_ANIMATE_2_14B_MODEL_NAME_FOR_TEST,
            modality="video",
            dit_layerwise_offload=True,
            text_encoder_cpu_offload=True,
            extras=[
                "--layerwise-offload-components",
                "transformer",
                *_WAN_ANIMATE_WARMUP,
            ],
        ),
        WAN_2_2_ANIMATE_2_14B_sampling_params,
        # The DiT forward takes a per-clip conditioning container and runs forward_ref,
        # so the raw-component harness contract does not apply.
        run_perf_check=True,
        run_component_accuracy_check=False,
    ),
    # Distilled checkpoint on the same inputs and server layout: 10 steps at guidance
    # 1.0, so the denoiser runs the single-forward path (no unconditional batch).
    DiffusionTestCase(
        "wan2_2_animate_2_14b_distilled_ref2v",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_ANIMATE_2_14B_DISTILLED_MODEL_NAME_FOR_TEST,
            modality="video",
            dit_layerwise_offload=True,
            text_encoder_cpu_offload=True,
            extras=[
                "--layerwise-offload-components",
                "transformer",
                *_WAN_ANIMATE_WARMUP,
            ],
        ),
        WAN_2_2_ANIMATE_2_14B_DISTILLED_sampling_params,
        run_perf_check=True,
        run_component_accuracy_check=False,
    ),
    # flaky
    # === Helios T2V ===
    # DiffusionTestCase(
    #     "helios_base_t2v",
    #     DiffusionServerArgs(
    #         model_path="BestWishYsh/Helios-Base",
    #     ),
    #     DiffusionSamplingParams(
    #         prompt=T2V_PROMPT,
    #         output_size="640x384",
    #         num_frames=33,
    #     ),
    # ),
    # DiffusionTestCase(
    #     "helios_mid_t2v",
    #     DiffusionServerArgs(
    #         model_path="BestWishYsh/Helios-Mid",
    #     ),
    #     DiffusionSamplingParams(
    #         prompt=T2V_PROMPT,
    #         output_size="640x384",
    #         num_frames=33,
    #     ),
    # ),
    # DiffusionTestCase(
    #     "helios_distilled_t2v",
    #     DiffusionServerArgs(
    #         model_path="BestWishYsh/Helios-Distilled",
    #     ),
    #     DiffusionSamplingParams(
    #         prompt=T2V_PROMPT,
    #         output_size="640x384",
    #         num_frames=33,
    #     ),
    # ),
    DiffusionTestCase(
        "ltx_2_3_hq_pipeline",
        DiffusionServerArgs(
            model_path="Lightricks/LTX-2.3",
            extras=[
                "--pipeline-class-name LTX2TwoStageHQPipeline --ltx2-two-stage-device-mode original"
            ],
            env_vars={
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        ),
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "lingbot_video_moe_t2v",
        DiffusionServerArgs(
            model_path="robbyant/lingbot-video-moe-30b-a3b",
            modality="video",
            num_gpus=1,
            text_encoder_cpu_offload=True,
        ),
        LINGBOT_VIDEO_T2V_CI_sampling_params,
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "lingbot_video_moe_ti2v",
        DiffusionServerArgs(
            model_path="robbyant/lingbot-video-moe-30b-a3b",
            modality="video",
            num_gpus=1,
            text_encoder_cpu_offload=True,
            extras=[
                f"--warmup-resolutions {LINGBOT_VIDEO_TI2V_CI_sampling_params.output_size}"
            ],
        ),
        LINGBOT_VIDEO_TI2V_CI_sampling_params,
        min_input_first_frame_psnr=18.0,
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "abot_world_iris_offline",
        DiffusionServerArgs(
            model_path="acvlab/ABot-World-0-5-5B-Iris",
            modality="video",
            num_gpus=1,
            text_encoder_cpu_offload=True,
            # Iris has a fixed four-step schedule. AMD CI defaults to five steps.
            env_vars={"SGLANG_TEST_NUM_INFERENCE_STEPS": "4"},
        ),
        DiffusionSamplingParams(
            prompt="The hiker moves forward along the path, then steps to the right.",
            image_path="https://raw.githubusercontent.com/amap-cvlab/ABot-World/ad97aac0bf68ad3751e8927da2699f42fc5637b7/examples/first_frames/37ff0564314c12d4.png",
            output_size="384x256",
            num_frames=25,
            fps=12,
            extras={"action_sequence": ["W", "D"], "seed": 42},
        ),
        min_input_first_frame_psnr=18.0,
        run_perf_check=False,
        run_consistency_check=False,
        # Iris' native relative-RoPE DiT has no Diffusers component oracle.
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "lingbot_world_realtime_plastic_beach",
        DiffusionServerArgs(
            model_path="robbyant/lingbot-world-fast-diffusers",
            modality="video",
            num_gpus=1,
            extras=[
                "--pipeline-class-name LingBotWorldCausalDMDPipeline --warmup-mode off"
            ],
            text_encoder_cpu_offload=True,
            env_vars={
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        ),
        REALTIME_MODEL_sampling_params,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
]

_LLADA_IMAGE_SERVER_ARGS = DiffusionServerArgs(
    model_path="inclusionAI/LLaDA-Image",
    modality="image",
    num_gpus=1,
    tp_size=1,
    ulysses_degree=1,
    ring_degree=1,
    cfg_parallel=False,
    extras=[
        "--trust-remote-code",
        "--revision",
        "e4e2703f410f7ddb6ee8d6b09dac6a8ec5093039",
    ],
)
_LLADA_IMAGE_SAMPLING = {"num_inference_steps": 50, "guidance_scale": 5.0, "seed": 42}
if not current_platform.is_hip() and not current_platform.is_xpu():
    ONE_GPU_CASES += [
        DiffusionTestCase(
            "llada_image_bf16_t2i",
            _LLADA_IMAGE_SERVER_ARGS,
            DiffusionSamplingParams(
                prompt="A red fox sitting on a snowy hill",
                output_size="512x512",
                extras=_LLADA_IMAGE_SAMPLING,
            ),
            run_perf_check=False,
            run_consistency_check=False,
            run_component_accuracy_check=False,
        ),
        DiffusionTestCase(
            "llada_image_bf16_edit",
            _LLADA_IMAGE_SERVER_ARGS,
            DiffusionSamplingParams(
                prompt="Convert 2D style to 3D style",
                image_path="https://github.com/lm-sys/lm-sys.github.io/releases/download/test/TI2I_Qwen_Image_Edit_Input.jpg",
                output_size="512x512",
                extras=_LLADA_IMAGE_SAMPLING,
            ),
            run_perf_check=False,
            run_consistency_check=False,
            run_component_accuracy_check=False,
        ),
    ]

# Skip hunyuan3d on AMD: marching_cubes surface extraction produces invalid SDF on ROCm.
if not current_platform.is_hip():
    ONE_GPU_CASES.append(
        DiffusionTestCase(
            "hunyuan3d_shape_gen",
            DiffusionServerArgs(
                model_path="tencent/Hunyuan3D-2",
            ),
            run_consistency_check=False,
        ),
    )
# Skip turbowan on AMD: Triton requires 81920 shared memory, but AMD only has 65536.
if not current_platform.is_hip():
    ONE_GPU_CASES.append(
        DiffusionTestCase(
            "turbo_wan2_1_t2v_1.3b",
            DiffusionServerArgs(
                model_path="IPostYellow/TurboWan2.1-T2V-1.3B-Diffusers",
            ),
            T2V_sampling_params,
        ),
    )
# Dynamic LoRA at the default quality: the lossless-tier fusions (the fused
# linear-GELU epilogue among them) must keep the adapter's delta. GT-free: the
# output must match quality="exact" and differ from the adapter off. Skipped on
# AMD: the match/change thresholds are calibrated on NVIDIA only.
if not current_platform.is_hip():
    ONE_GPU_CASES.append(
        DiffusionTestCase(
            "wan2_1_t2v_1_3b_dynamic_lora_default_quality_1gpu",
            DiffusionServerArgs(
                model_path=DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
                lora_path="Cseti/Wan-LoRA-Arcane-Jinx-v1",
                extras=[
                    "--lora-weight-name",
                    "664463-csetiarcane-Nfj1nx-e15-e7-s5070-ipv.safetensors",
                    "--lora-merge-mode",
                    "dynamic",
                    # layerwise offload leaves placeholder weights, which keep
                    # the fused linear-GELU path unmounted
                    "--dit-layerwise-offload",
                    "false",
                ],
            ),
            DiffusionSamplingParams(
                prompt="csetiarcane Nfj1nx with blue hair, a woman walking in a cyberpunk city at night",
                output_size="480x272",
                num_frames=9,
                # CRF 0, so the frame comparisons measure the model, not the encoder
                extras={
                    "num_inference_steps": 8,
                    "seed": 42,
                    "output_compression": 100,
                },
            ),
            run_perf_check=False,
            perf_warmup_requests=1,
            run_consistency_check=False,
            reference_quality="exact",
            run_lora_effect_check=True,
        ),
    )
# Skip all ModelOpt tests on AMD: FP8 requires torch._scaled_mm (HIPBLAS_STATUS_NOT_SUPPORTED
# on ROCm), NVFP4 requires flashinfer or sgl_kernel FP4 kernels (CUDA-only).
# Run FP8 cases on the regular H100 1-GPU CI shard and keep only B200-only
# quantization coverage in the B200 suite.
if current_platform.is_hip():
    ONE_GPU_MODELOPT_FP8_CASES = []
    ONE_GPU_MODELOPT_NVFP4_CASES = []
    ONE_GPU_CONVROT_INT8_CASES = []
else:
    ONE_GPU_MODELOPT_FP8_CASES = [
        _make_modelopt_ci_case(
            "wan22_modelopt_fp8_t2v",
            model_path=MODELOPT_WAN22_FP8_MODEL,
            modality="video",
            sampling_params=MODELOPT_T2V_CI_sampling_params,
            extras=[],
            run_consistency_check=True,
        ),
        _make_modelopt_ci_case(
            "hunyuanvideo_modelopt_fp8_t2v",
            model_path="hunyuanvideo-community/HunyuanVideo",
            modality="video",
            sampling_params=MODELOPT_T2V_CI_sampling_params,
            extras=[
                "--transformer-path",
                MODELOPT_HUNYUANVIDEO_FP8_TRANSFORMER,
                "--text-encoder-cpu-offload",
                "--pin-cpu-memory",
            ],
        ),
        _make_modelopt_ci_case(
            "qwen_image_modelopt_fp8_t2i",
            model_path=DEFAULT_QWEN_IMAGE_MODEL_NAME_FOR_TEST,
            modality="image",
            sampling_params=MODELOPT_T2I_CI_sampling_params,
            extras=["--transformer-path", MODELOPT_QWEN_IMAGE_FP8_TRANSFORMER],
        ),
        _make_modelopt_ci_case(
            "qwen_image_edit_modelopt_fp8_ti2i",
            model_path=DEFAULT_QWEN_IMAGE_EDIT_2511_MODEL_NAME_FOR_TEST,
            modality="image",
            sampling_params=MODELOPT_TI2I_CI_sampling_params,
            extras=["--transformer-path", MODELOPT_QWEN_IMAGE_EDIT_FP8_TRANSFORMER],
            disabled="reducing CI load; runs no checks; FP8 path covered by qwen_image_modelopt_fp8_t2i",
        ),
    ]
    ONE_GPU_MODELOPT_NVFP4_CASES = [
        _make_modelopt_ci_case(
            "flux2_modelopt_nvfp4_t2i",
            model_path=DEFAULT_FLUX_2_DEV_MODEL_NAME_FOR_TEST,
            modality="image",
            sampling_params=MODELOPT_T2I_CI_sampling_params,
            extras=["--transformer-weights-path", MODELOPT_FLUX2_NVFP4_WEIGHTS],
            env_vars=MODELOPT_NVFP4_B200_ENV_VARS,
            run_consistency_check=True,
            run_perf_check=True,
        ),
        _make_modelopt_ci_case(
            "flux_2_klein_modelopt_nvfp4_t2i",
            model_path=MODELOPT_FLUX2_KLEIN_4B_NVFP4_MODEL,
            modality="image",
            sampling_params=T2I_sampling_params,
            extras=[],
            env_vars=MODELOPT_NVFP4_B200_ENV_VARS,
            run_consistency_check=True,
            run_perf_check=True,
            disabled="reducing CI load;",
        ),
        _make_modelopt_ci_case(
            "ideogram4_nvfp4_t2i",
            model_path="Comfy-Org/Ideogram-4",
            modality="image",
            sampling_params=IDEOGRAM4_CI_sampling_params,
            extras=[],
            env_vars=MODELOPT_NVFP4_B200_ENV_VARS,
            run_consistency_check=True,
            run_perf_check=True,
        ),
        _make_modelopt_ci_case(
            "qwen_image_2512_modelopt_nvfp4_t2i",
            model_path=MODELOPT_QWEN_IMAGE_2512_NVFP4_MODEL,
            modality="image",
            sampling_params=MODELOPT_QWEN_IMAGE_2512_NVFP4_CI_sampling_params,
            extras=[],
            env_vars=MODELOPT_NVFP4_B200_ENV_VARS,
            run_consistency_check=True,
            run_perf_check=True,
        ),
        _make_modelopt_ci_case(
            "wan22_modelopt_nvfp4_t2v",
            model_path=MODELOPT_WAN22_NVFP4_MODEL,
            modality="video",
            sampling_params=MODELOPT_T2V_CI_sampling_params,
            extras=[],
            env_vars=MODELOPT_WAN22_NVFP4_B200_ENV_VARS,
            run_consistency_check=True,
            run_perf_check=True,
        ),
    ]
    # ConvRot INT8 smoke case (Wan2.2 I2V); the first-frame check covers conditioning.
    ONE_GPU_CONVROT_INT8_CASES = [
        _make_modelopt_ci_case(
            "wan22_convrot_int8_i2v",
            model_path=DEFAULT_WAN_2_2_I2V_A14B_MODEL_NAME_FOR_TEST,
            modality="video",
            sampling_params=CONVROT_INT8_I2V_CI_sampling_params,
            extras=[
                "--quantization",
                "convrot_int8",
                "--quantization-ignored-layers",
                "proj_out",
            ],
            # Consistency: no golden file at the pinned ci-data-diffusion revision yet.
            run_consistency_check=False,
            min_input_first_frame_psnr=18.0,
            disabled="reducing CI load",
        ),
    ]

# Explicit entries (no comprehension) so the CI case parser can list them.
MINIMAX_H3_IMAGE_B200_CASES = [
    DiffusionTestCase(
        "minimax_h3_image_t2i",
        DiffusionServerArgs(
            model_path="MiniMaxAI/MiniMax-H3-Image",
            modality="image",
            extras=["--component-residency", "all=resident"],
        ),
        MINIMAX_H3_IMAGE_T2I_sampling_params,
        perf_warmup_requests=1,
        perf_repeat_requests=2,
        run_consistency_check=True,
        # The release provides a native SGLang reference, not a Diffusers pipeline.
        run_component_accuracy_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "minimax_h3_image_edit",
        DiffusionServerArgs(
            model_path="MiniMaxAI/MiniMax-H3-Image",
            modality="image",
            extras=["--component-residency", "all=resident"],
        ),
        MINIMAX_H3_IMAGE_EDIT_sampling_params,
        perf_warmup_requests=1,
        perf_repeat_requests=2,
        run_consistency_check=True,
        # The release provides a native SGLang reference, not a Diffusers pipeline.
        run_component_accuracy_check=False,
        run_t2v_input_reference_check=False,
    ),
]

ONE_GPU_B200_CASES = [
    *ONE_GPU_MODELOPT_NVFP4_CASES,
    DiffusionTestCase(
        "flux_2_klein_kv_ti2i",
        DiffusionServerArgs(model_path="black-forest-labs/FLUX.2-klein-9b-kv"),
        replace(
            MULTI_IMAGE_TI2I_UPLOAD_sampling_params,
            extras={
                "quality": "lossless",
                "num_inference_steps": 4,
                "guidance_scale": 1.0,
            },
        ),
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        reference_quality="exact",
    ),
    # Keep MINIMAX_H3_IMAGE_B200_CASES at the tail so _run_b200_servers loads
    # the two H3 checkpoints at opposite ends of the parallel lanes.
    *MINIMAX_H3_IMAGE_B200_CASES,
]

# Use assembled checkpoints on the runner data disk. The two sources have
# different load costs and need separate performance and audio/video references.
_MAGI2_BASE_SERVER = DiffusionServerArgs(
    model_path=str(Path(envs.SGLANG_DIFFUSION_CACHE_ROOT) / "MAGI-2-NVFP4"),
    modality="video",
    num_gpus=4,
    ulysses_degree=4,
    extras=[
        "--attention-backend fa",
        "--use-fsdp-inference false",
        "--warmup-mode off",
        "--component-residency all=component-offload text_encoder=layerwise-offload dit=resident",
    ],
    env_vars={
        "HF_HUB_OFFLINE": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "SGLANG_MAGI2_BASE_TIER": "nvfp4_cost",
        "SGLANG_DIFFUSION_SYNC_STAGE_PROFILING": "1",
    },
)
_MAGI2_BASE_T2VA = DiffusionSamplingParams(
    prompt="A ferry crosses a quiet harbor. Waves lap against the hull.",
    output_size="1280x720",
    seconds=2,
    num_frames=50,
    expect_audio_output=True,
    extras={
        "quality": "high",
        "enable_cache_dit": False,
        "guidance_scale": 1,
        "num_inference_steps": 16,
        "seed": 42,
    },
)

FOUR_GPU_B200_CASES = [
    DiffusionTestCase(
        "magi2_base_t2va_nvfp4_cost",
        _MAGI2_BASE_SERVER,
        _MAGI2_BASE_T2VA,
        perf_repeat_requests=2,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "magi2_base_t2va_bf16_cost",
        replace(
            _MAGI2_BASE_SERVER,
            model_path=str(Path(envs.SGLANG_DIFFUSION_CACHE_ROOT) / "MAGI-2"),
        ),
        _MAGI2_BASE_T2VA,
        perf_repeat_requests=2,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
]

MINIMAX_H3_FOUR_GPU_H100_CASES = [
    DiffusionTestCase(
        "minimax_h3_fl2va_first_frame_4gpu_h100",
        DiffusionServerArgs(
            model_path="MiniMaxAI/MiniMax-H3",
            modality="video",
            num_gpus=4,
            tp_size=2,
            ulysses_degree=2,
            extras=[
                "--model-variant",
                "fl2va",
                "--performance-mode",
                "speed",
                "--enable-torch-compile",
                "false",
            ],
        ),
        DiffusionSamplingParams(
            prompt=(
                "A static night view of a narrow London alley in soft rain, wet "
                "pavement reflecting a yellow streetlamp, the blue K. West sign "
                "glowing above a doorway, cardboard boxes near the wall, a pale "
                "parked car in the distance, and a slender glam-rock figure "
                "holding a guitar under the lamp; preserve the album-cover "
                "composition, brick storefronts, muted teal and amber colors, "
                "subtle rain shimmer only."
            ),
            output_size="1344x768",
            seconds=5,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={
                "task": "fl2va",
                "conditions": [
                    {
                        "type": "image",
                        "uri": (
                            "https://is1-ssl.mzstatic.com/image/thumb/Music114/v4/"
                            "5f/fa/56/5ffa56c2-ea1f-7a17-6bad-192ff9b6476d/"
                            "825646124206.jpg/600x600bb.jpg"
                        ),
                        "role": "keyframe",
                        "frame_index": 0,
                    }
                ],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 5.0,
                },
                "num_inference_steps": 2,
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
                "seed": 42,
            },
        ),
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "vdn_h3_t2va_4gpu_h100",
        DiffusionServerArgs(
            model_path="OpenVDN/vdn-minimax-h3",
            modality="video",
            num_gpus=4,
            extras=[
                "--attention-backend",
                "hybrid_window_attn_h3",
                "--enable-torch-compile",
                "false",
            ],
        ),
        DiffusionSamplingParams(
            prompt=(
                "A curious raccoon peers through a vibrant field of yellow "
                "sunflowers, its eyes wide with interest."
            ),
            output_size="1344x768",
            seconds=5,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={
                "task": "t2va",
                "conditions": [],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 5.0,
                },
                "num_inference_steps": 8,
                "seed": 42,
            },
        ),
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "fasth3_t2va_vsa_4gpu_h100",
        DiffusionServerArgs(
            model_path="FastVideo/FastVideo-FastH3-8-Step-V2",
            modality="video",
            num_gpus=4,
            extras=[
                "--component-attention-backends",
                "transformer=video_sparse_attn_h3",
                "--enable-torch-compile",
                "false",
            ],
        ),
        DiffusionSamplingParams(
            prompt=(
                "A curious raccoon peers through a vibrant field of yellow "
                "sunflowers, its eyes wide with interest."
            ),
            output_size="1344x768",
            seconds=5,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={
                "task": "t2va",
                "conditions": [],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 5.0,
                },
                "num_inference_steps": 8,
                "seed": 42,
            },
        ),
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
]


MAGI2_FOUR_GPU_H100_CASES = [
    DiffusionTestCase(
        "magi2_preview_t2va_ep4_4gpu_h100",
        DiffusionServerArgs(
            model_path="sand-ai/MAGI-2-preview",
            modality="video",
            num_gpus=4,
            ulysses_degree=4,
            extras=[
                # ep_size has no CLI flag; the file also skips loading the refiner.
                "--pipeline-config-path",
                str(_CACHE_DIT_CONFIG_DIR / "magi2_ep4_preview_only.json"),
                "--warmup-resolutions",
                "896x512",
                "--enable-torch-compile",
                "false",
            ],
            env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        ),
        DiffusionSamplingParams(
            prompt=(
                "A street musician plays an acoustic guitar under a stone archway "
                "at dusk, strumming a slow folk melody while pigeons settle nearby."
            ),
            output_size="896x512",
            seconds=10,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={"num_inference_steps": 2, "seed": 42},
        ),
        # Consistency: no golden file in sgl-project/ci-data-diffusion yet.
        run_consistency_check=False,
        # Component accuracy: FOUR_GPU_H100_CASES is not wired to any CI lane
        # (test_server_4_gpu_h100.py has no registered bridge), so this case
        # never runs component-accuracy in CI — a future lane addition can
        # enable it once the golden artifacts exist.
        run_component_accuracy_check=False,
        # Perf: run_perf_check=False keeps perf noise off until a stable
        # baseline on matching hardware is added to h100.json. The e2e and load
        # guards in _validate_and_record still run unconditionally.
        run_perf_check=False,
        # models-api: not disabled by design — left False until the two-stage
        # tier is covered by a separate case so this smoke run stays fast.
        run_models_api_check=False,
        # t2v_input_reference: TI2V task type, so the base check is a no-op.
        run_t2v_input_reference_check=False,
    ),
]

MAGI2_TWO_STAGE_FOUR_GPU_H100_CASES = [
    DiffusionTestCase(
        "magi2_two_stage_t2va_ep4_4gpu_h100",
        DiffusionServerArgs(
            model_path="sand-ai/MAGI-2-preview",
            modality="video",
            num_gpus=4,
            ulysses_degree=4,
            extras=[
                "--pipeline-config-path",
                str(_CACHE_DIT_CONFIG_DIR / "magi2_ep4_two_stage.json"),
                "--warmup-resolutions",
                "1920x1088",
                "--dit-layerwise-offload",
                "true",
                "--enable-torch-compile",
                "false",
            ],
            env_vars={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        ),
        DiffusionSamplingParams(
            prompt=(
                "A street musician plays an acoustic guitar under a stone archway "
                "at dusk, strumming a slow folk melody while pigeons settle nearby."
            ),
            output_size="1920x1088",
            seconds=10,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={
                "num_inference_steps": 2,
                "refiner_num_inference_steps": 1,
                "seed": 42,
            },
        ),
        # Consistency: no golden file in sgl-project/ci-data-diffusion yet.
        run_consistency_check=False,
        # Component accuracy: same lane constraint as the preview-only case.
        run_component_accuracy_check=False,
        # Perf: baseline measured on H100 × 4 with layerwise offload (117.5 s,
        # peak VRAM 61.7 GiB). run_perf_check=False until the lane is wired.
        run_perf_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
]

FOUR_GPU_H100_CASES = (
    MINIMAX_H3_FOUR_GPU_H100_CASES
    + MAGI2_FOUR_GPU_H100_CASES
    + MAGI2_TWO_STAGE_FOUR_GPU_H100_CASES
)

TWO_GPU_CASES = [
    DiffusionTestCase(
        "minimax_h3_t2va_2gpu_h100",
        DiffusionServerArgs(
            model_path="MiniMaxAI/MiniMax-H3",
            modality="video",
            tp_size=2,
            ulysses_degree=1,
            extras=[
                "--model-variant",
                "fl2va",
                "--performance-mode",
                "memory",
                "--layerwise-offload-components",
                "dit,text_encoder,vae",
                "--layerwise-resident-layers",
                "video_vae=36",
                "--dit-offload-prefetch-size",
                "1",
                "--dit-layerwise-resident-layers",
                "20",
                "--enable-torch-compile",
                "false",
            ],
        ),
        DiffusionSamplingParams(
            prompt=(
                "A static night view of a narrow London alley in soft rain, wet "
                "pavement reflecting a yellow streetlamp, the blue K. West sign "
                "glowing above a doorway, cardboard boxes near the wall, a pale "
                "parked car in the distance, and a slender glam-rock figure "
                "holding a guitar under the lamp, brick storefronts, muted teal "
                "and amber colors, subtle rain shimmer only."
            ),
            output_size="1344x768",
            seconds=4,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={
                "task": "t2va",
                "conditions": [],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 4.0,
                },
                "num_inference_steps": 8,
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
                "seed": 42,
            },
        ),
        run_perf_check=True,
        perf_repeat_requests=2,
        run_consistency_check=True,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "minimax_h3_ref2va_video_audio_2gpu_h100",
        DiffusionServerArgs(
            model_path="MiniMaxAI/MiniMax-H3",
            modality="video",
            tp_size=2,
            ulysses_degree=1,
            extras=[
                "--model-variant",
                "ref2va",
                "--revision",
                "42ed227ee7df40d41602854ae760620d6eb651fe",
                "--performance-mode",
                "memory",
                "--layerwise-offload-components",
                "dit,text_encoder",
                "--component-residency",
                "vae=resident",
                "--dit-offload-prefetch-size",
                "1",
                "--dit-layerwise-resident-layers",
                "20",
                "--enable-torch-compile",
                "false",
            ],
        ),
        DiffusionSamplingParams(
            prompt=(
                "Follow the motion and appearance of <Video 1> while moving the "
                "scene to a quiet moonlit room, and use <Audio 1> as the sound "
                "reference with coherent timing."
            ),
            output_size="1344x768",
            seconds=4,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={
                "task": "ref2va",
                "conditions": [
                    {
                        "type": "video_audio",
                        "uri": (
                            "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/"
                            "42ed227ee7df40d41602854ae760620d6eb651fe/assets/"
                            "ref2va.mp4"
                        ),
                        "role": "reference",
                    }
                ],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 4.0,
                },
                "num_inference_steps": 8,
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
                "seed": 42,
            },
        ),
        perf_repeat_requests=2,
        run_consistency_check=True,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "flux2_modelopt_fp8_tp2_t2i",
        DiffusionServerArgs(
            model_path=DEFAULT_FLUX_2_DEV_MODEL_NAME_FOR_TEST,
            modality="image",
            tp_size=2,
            extras=["--transformer-path", MODELOPT_FLUX2_FP8_TRANSFORMER],
        ),
        MODELOPT_T2I_CI_sampling_params,
        run_perf_check=False,
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "ideogram4_fp8_tp2_t2i",
        DiffusionServerArgs(
            model_path="ideogram-ai/ideogram-4-fp8",
            tp_size=2,
            extras=[
                "--attention-backend",
                "fa",
            ],
        ),
        IDEOGRAM4_CI_sampling_params,
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "wan2_2_i2v_a14b_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_I2V_A14B_MODEL_NAME_FOR_TEST,
        ),
    ),
    # GT = the 1-GPU frames renamed. With replicated encoders, serial VAE decode and the
    # VAE channels_last_3d layout the loader otherwise applies only for num_gpus == 1,
    # CFG-parallel output is bit-identical to the 1-GPU case, so both share one ground truth.
    DiffusionTestCase(
        "wan2_2_animate_2_14b_ref2v_cfg_parallel_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_ANIMATE_2_14B_MODEL_NAME_FOR_TEST,
            modality="video",
            cfg_parallel=True,
            # On 80 GB cards the resident DiT leaves no room for the full-shape warmup probe; stream it layerwise (bit-identical output).
            dit_layerwise_offload=True,
            text_encoder_cpu_offload=True,
            extras=[
                *_WAN_ANIMATE_WARMUP,
                "--layerwise-offload-components",
                "transformer",
                "--encoder-parallel",
                "replicate",
                "--vae-config.use-parallel-decode",
                "false",
            ],
            env_vars={"SGLANG_DIFFUSION_VAE_CHANNELS_LAST_3D": "1"},
        ),
        WAN_2_2_ANIMATE_2_14B_sampling_params,
        run_perf_check=True,
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "wan2_2_t2v_a14b_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_T2V_A14B_MODEL_NAME_FOR_TEST,
            extras=["--ulysses-degree=2"],
        ),
    ),
    # TeaCache bring-up test for Wan2.2 T2V A14B — verifies enable_teacache=True
    # doesn't crash. Perf check disabled because Wan2.2-specific TeaCache
    # coefficients are not yet calibrated (teacache_params=None, so no speedup).
    DiffusionTestCase(
        "wan2_2_t2v_a14b_teacache_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_T2V_A14B_MODEL_NAME_FOR_TEST,
            extras=["--ulysses-degree=2"],
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
            extras={"enable_teacache": True},
        ),
        run_perf_check=False,
        disabled="reducing CI load; TeaCache is a no-op on Wan2.2; same server as wan2_2_t2v_a14b_2gpu",
    ),
    # LoRA test case for transformer_2 support
    DiffusionTestCase(
        "wan2_2_t2v_a14b_lora_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_2_T2V_A14B_MODEL_NAME_FOR_TEST,
            lora_path="Cseti/wan2.2-14B-Arcane_Jinx-lora-v1",
            extras=[
                "--lora-weight-name",
                "985347-wan22_14B-low-Nfj1nx-e65.safetensors",
                "--lora-merge-mode",
                "dynamic",
            ],
        ),
        DiffusionSamplingParams(
            prompt="Nfj1nx with blue hair, a woman walking in a cyberpunk city at night",
        ),
        run_lora_basic_api_check=True,
    ),
    DiffusionTestCase(
        "wan2_1_t2v_14b_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_T2V_14B_MODEL_NAME_FOR_TEST,
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
            output_size="832x480",
        ),
    ),
    DiffusionTestCase(
        "joy_echo_t2v_2gpu",
        DiffusionServerArgs(
            model_path="jdopensource/JoyAI-Echo",
            extras=["--ulysses-degree=2"],
            env_vars={
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        ),
        JOY_ECHO_T2V_CI_sampling_params,
        run_perf_check=False,
        run_consistency_check=True,
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "wan2_1_t2v_1.3b_cfg_parallel",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
            cfg_parallel=True,
        ),
    ),
    DiffusionTestCase(
        "wan2_1_t2v_1_3b_cache_dit_sp_only_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_T2V_1_3B_MODEL_NAME_FOR_TEST,
            ulysses_degree=2,
            enable_cache_dit=True,
            env_vars={"SGLANG_CACHE_DIT_WARMUP": "2"},
        ),
        replace(
            T2V_sampling_params,
            output_size="832x480",
            num_frames=5,
            extras={"num_inference_steps": 8, "seed": 0},
        ),
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "fsdp-inference",
        DiffusionServerArgs(
            model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            extras=["--use-fsdp-inference"],
        ),
    ),
    DiffusionTestCase(
        "mova_360p_tp2",
        DiffusionServerArgs(
            model_path=DEFAULT_MOVA_360P_MODEL_NAME_FOR_TEST,
            tp_size=2,
            dit_layerwise_offload=True,
        ),
        run_perf_check=False,
    ),
    DiffusionTestCase(
        "ltx_2_two_stage_t2v",
        DiffusionServerArgs(
            model_path="Lightricks/LTX-2",
            cfg_parallel=True,
            extras=["--pipeline-class-name LTX2TwoStagePipeline"],
        ),
        T2V_sampling_params,
    ),
    DiffusionTestCase(
        "ltx_2_3_two_stage_ti2v_2gpus",
        DiffusionServerArgs(
            model_path="Lightricks/LTX-2.3",
            cfg_parallel=True,
            extras=[
                "--pipeline-class-name LTX2TwoStagePipeline --ltx2-two-stage-device-mode original",
            ],
        ),
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "wan2_1_i2v_14b_480P_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_I2V_14B_480P_MODEL_NAME_FOR_TEST,
            extras=["--ulysses-degree=2"],
        ),
        disabled="reducing CI load; same architecture as wan2_1_i2v_14b_720P_2gpu",
    ),
    DiffusionTestCase(
        "ltx_2.3_two_stage_t2v_2gpus",
        DiffusionServerArgs(
            model_path="Lightricks/LTX-2.3",
            cfg_parallel=True,
            extras=[
                "--pipeline-class-name LTX2TwoStagePipeline",
            ],
        ),
        DiffusionSamplingParams(prompt=T2V_PROMPT, extras={"seed": 42}),
        run_component_accuracy_check=False,
    ),
    # LTX-2.5's diffusion decoder
    DiffusionTestCase(
        "ltx_2_5_diffusion_decoder_2gpus",
        DiffusionServerArgs(
            model_path="Lightricks/LTX-2.5-Diffusers",
            modality="video",
            ulysses_degree=2,
            # Offload both the DiT and text encoder between stages to leave
            # decoder headroom on 80 GB GPUs.
            extras=[
                "--load-diffusion-decoder",
                "--warmup-resolutions 768x448",
                "--warmup-num-frames 49",
                """--warmup-sampling-params '{"use_diffusion_decoder":true}'""",
                "--component-residency "
                "transformer=component-offload,text_encoder=component-offload",
            ],
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
            output_size="768x448",
            num_frames=49,
            expect_audio_output=True,
            extras={"seed": 42, "use_diffusion_decoder": True},
        ),
        run_component_accuracy_check=False,
    ),
    # I2V LoRA test case
    DiffusionTestCase(
        "wan2_1_i2v_14b_lora_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_I2V_14B_720P_MODEL_NAME_FOR_TEST,
            lora_path="starsfriday/Wan2.1-Divine-Power-LoRA",
            extras=["--ulysses-degree=2"],
        ),
        run_lora_basic_api_check=True,
    ),
    DiffusionTestCase(
        "wan2_1_i2v_14b_720P_2gpu",
        DiffusionServerArgs(
            model_path=DEFAULT_WAN_2_1_I2V_14B_720P_MODEL_NAME_FOR_TEST,
            extras=["--ulysses-degree=2"],
        ),
    ),
    DiffusionTestCase(
        "qwen_image_t2i_2_gpus",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_MODEL_NAME_FOR_TEST,
            # test ring attn
            ulysses_degree=1,
            ring_degree=2,
        ),
    ),
    DiffusionTestCase(
        "qwen_image21_t2i_tp2",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_21_MODEL_NAME_FOR_TEST,
            tp_size=2,
            ulysses_degree=1,
            ring_degree=1,
        ),
        replace(
            T2I_sampling_params,
            output_size="1024x1024",
            output_format="png",
            extras={"num_inference_steps": 40, "guidance_scale": 1, "seed": 42},
        ),
        perf_repeat_requests=2,
        run_perf_check=False,
        run_component_accuracy_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "qwen_image_t2i_2_gpus_extra_high",
        DiffusionServerArgs(
            model_path=DEFAULT_QWEN_IMAGE_MODEL_NAME_FOR_TEST,
            # Cover the request-gated fused added-QKV path with the same ring setup.
            ulysses_degree=1,
            ring_degree=2,
        ),
        # Keeps the pre-rename spelling of "lossless" so the compatibility
        # alias is covered end to end; the case id is also a perf-baseline key.
        replace(T2I_sampling_params, extras={"quality": "extra-high"}),
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    ),
    DiffusionTestCase(
        "zimage_image_t2i_2_gpus",
        DiffusionServerArgs(
            model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
        ),
        # 85x48 image tokens pad to the 1024x1024 warmup's 4096 (2048 per rank)
        # over another grid, so RoPE tables kept from the warmup corrupt it
        lead_sampling_params=DiffusionSamplingParams(
            prompt=T2I_sampling_params.prompt,
            output_size="1360x768",
        ),
    ),
    DiffusionTestCase(
        "zimage_image_t2i_2_gpus_non_square",
        DiffusionServerArgs(
            model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
        ),
        DiffusionSamplingParams(
            prompt=T2I_sampling_params.prompt,
            output_size="1280x720",
        ),
        run_perf_check=False,
    ),
    DiffusionTestCase(
        "flux_2_image_t2i_2_gpus",
        DiffusionServerArgs(
            model_path=DEFAULT_FLUX_2_DEV_MODEL_NAME_FOR_TEST,
            tp_size=2,
        ),
        T2I_sampling_params,
    ),
    DiffusionTestCase(
        "flux3_image_t2i_2_gpus",
        DiffusionServerArgs(
            model_path="black-forest-labs/flux-3-image-klein",
            tp_size=2,
            extras=["--component-residency all=resident --attention-backend fa"],
        ),
        DiffusionSamplingParams(
            prompt="A red fox in snow",
            output_size="512x512",
            output_format="png",
            extras={"seed": 42},
        ),
        run_perf_check=False,
        run_consistency_check=False,
        run_component_accuracy_check=False,
    ),
    DiffusionTestCase(
        "ltx_2.3_one_stage_ti2v",
        DiffusionServerArgs(
            model_path="Lightricks/LTX-2.3",
            cfg_parallel=True,
        ),
        run_component_accuracy_check=False,
    ),
]

if not current_platform.is_hip():
    # Flux2 multi-image edit with cache-dit, regression test
    ONE_GPU_CASES.append(
        DiffusionTestCase(
            "flux_2_ti2i_multi_image_cache_dit",
            DiffusionServerArgs(
                model_path="black-forest-labs/FLUX.2-dev",
                enable_cache_dit=True,
            ),
            MULTI_IMAGE_TI2I_UPLOAD_sampling_params,
        )
    )

ONE_GPU_CASES += ONE_GPU_MODELOPT_FP8_CASES
ONE_GPU_CASES += ONE_GPU_CONVROT_INT8_CASES
TWO_GPU_CASES = _with_default_num_gpus(TWO_GPU_CASES, 2)


def _select_5090_canary_cases(case_ids: tuple[str, ...]) -> list[DiffusionTestCase]:
    cases_by_id = {case.id: case for case in ONE_GPU_CASES}
    missing = [case_id for case_id in case_ids if case_id not in cases_by_id]
    if missing:
        raise RuntimeError(f"Unknown 5090 diffusion canary case(s): {missing}")

    return [
        replace(
            cases_by_id[case_id],
            run_perf_check=True,
            run_consistency_check=True,
        )
        for case_id in case_ids
    ]


def _make_5090_h3_consumer_budget_case() -> DiffusionTestCase:
    """MiniMax-H3 on a pretend 12 GiB card with a pretend 32 GiB host.

    This is the cookbook's consumer recipe, and it guards the whole constrained
    placement stack at once: the deployment-size gate that keeps the VAE on its
    checkpoint mapping, per-layer pinning under a small budget, the courier
    thread that ships still-mapped layers, and the decode-scoped VAE residency
    that decodes inside the VRAM the denoise just vacated. The runner's real
    card and host are never short, so the pretend sizes are what route the run
    onto those paths: the allocator cap makes "fits 12 GiB" enforced rather
    than inferred, and the runtime peak baseline is that budget.
    """
    return DiffusionTestCase(
        "minimax_h3_t2va_consumer_budget_1gpu_5090",
        DiffusionServerArgs(
            model_path="MiniMaxAI/MiniMax-H3",
            modality="video",
            extras=[
                "--model-variant",
                "fl2va",
                "--revision",
                "42ed227ee7df40d41602854ae760620d6eb651fe",
                "--performance-mode",
                "memory",
                "--layerwise-offload-components",
                "dit,text_encoder,vae",
                "--layerwise-resident-layers",
                "video_vae=36",
            ],
            env_vars={
                "SGLANG_DIFFUSION_TEST_FORCE_HOST_AVAILABLE_GIB": "32",
                "SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB": "12",
                # the decode holds two thirds of the decoder against the 12 GiB
                # cap; without expandable segments, fragmentation tips the
                # last hundred MiB over
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        ),
        DiffusionSamplingParams(
            prompt=("A cat walking on a sunny beach, gentle waves, soft camera pan."),
            output_size="672x384",
            seconds=4,
            output_format="mp4",
            expect_audio_output=True,
            num_outputs_per_prompt=1,
            extras={
                "task": "t2va",
                "conditions": [],
                "target": {
                    "short_edge": 384,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 4.0,
                },
                "num_inference_steps": 8,
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
                "seed": 1101,
            },
        ),
        run_perf_check=True,
        perf_repeat_requests=2,
        run_consistency_check=True,
        run_component_accuracy_check=False,
        run_models_api_check=False,
        run_t2v_input_reference_check=False,
    )


ONE_GPU_5090_CANARY_CASE_IDS = (
    "zimage_image_t2i",
    "flux_2_klein_base_image_t2i",
    "wan2_1_t2v_1.3b",
)
if not current_platform.is_hip():
    ONE_GPU_5090_CANARY_CASE_IDS += ("turbo_wan2_1_t2v_1.3b",)

ONE_GPU_5090_CASES = _select_5090_canary_cases(ONE_GPU_5090_CANARY_CASE_IDS)
ONE_GPU_5090_CASES.append(_make_5090_h3_consumer_budget_case())


# Intel Arc Pro B60 has 24 GiB of XPU memory, so only sub-~5B-parameter
# checkpoints fit fully resident. Larger cases in ONE_GPU_CASES (FLUX.2-dev,
# Qwen-Image, Hunyuan3D, SANA-Video, image-edit families) OOM on
# 24 GiB, and the FP8/NVFP4 quant paths are CUDA-only.
ONE_GPU_XPU_CASE_IDS = (
    "zimage_image_t2i",
    "flux_2_klein_image_t2i",
    "flux_2_klein_base_image_t2i",
    "wan2_1_t2v_1.3b",
)


def _select_xpu_cases(case_ids: tuple[str, ...]) -> list[DiffusionTestCase]:
    cases_by_id = {case.id: case for case in ONE_GPU_CASES}
    missing = [case_id for case_id in case_ids if case_id not in cases_by_id]
    if missing:
        raise RuntimeError(f"Unknown XPU diffusion case(s): {missing}")
    return [cases_by_id[case_id] for case_id in case_ids]


# Consistency GT images are H100-generated; XPU output diverges at the
# pixel level (different attention kernels + fp reductions on Xe2) so
# SSIM/PSNR against the H100 golden always fails. test_server_1_gpu.py
# parametrizes directly from ONE_GPU_CASES, so mutate those entries in
# place -- overriding only via ONE_GPU_XPU_CASES would be ignored.
if current_platform.is_xpu():
    _xpu_ids = set(ONE_GPU_XPU_CASE_IDS)
    for _i, _case in enumerate(ONE_GPU_CASES):
        if _case.id in _xpu_ids and _case.run_consistency_check:
            ONE_GPU_CASES[_i] = replace(_case, run_consistency_check=False)

ONE_GPU_XPU_CASES = _select_xpu_cases(ONE_GPU_XPU_CASE_IDS)


# ROCm runs the shared suites (formerly all at the unit/ root), plus
# individually vetted tests from the remaining directories.
_SHARED_UNIT_DIRS = (
    ".",
    "attention",
    "disaggregation",
    "distributed",
    "loader",
    "memory",
    "vla",
)


_AMD_READY_NESTED_UNIT_TESTS = (
    "realtime/test_causal_denoising.py",
    "realtime/test_output_materialization.py",
    "realtime/test_realtime_consistency_harness.py",
    "realtime/test_realtime_control_signals.py",
    "realtime/test_realtime_output_transport.py",
    "realtime/test_realtime_vae.py",
    "sana_wm/test_streaming_cached.py",
    "sana_wm/test_streaming_stage.py",
    "sana_wm/test_streaming_vae.py",
    # Enabled with small test-harness stub fixes (see this PR's test edits).
    "progressive_resolution/test_progressive.py",
    "sana_wm/test_streaming_realtime_path.py",
    # Stub gap already fixed upstream; only needs enabling here.
    "realtime/test_lingbot_causal_denoising.py",
)


def _discover_unit_tests() -> list[str]:
    unit_dir = Path(__file__).resolve().parent.parent / "unit"
    if not unit_dir.is_dir():
        return []
    if not current_platform.is_hip():
        # pytest recurses into the directory: every unit test runs, nested
        # subdirs included, and new files need no registry edit.
        return ["../unit"]
    shared = [
        f"../unit/{f.relative_to(unit_dir)}"
        for suite in _SHARED_UNIT_DIRS
        for f in (unit_dir / suite).glob("test_*.py")
        if f.is_file()
    ]
    nested = [
        f"../unit/{rel}"
        for rel in _AMD_READY_NESTED_UNIT_TESTS
        if (unit_dir / rel).is_file()
    ]
    return sorted(shared + nested)


FILE_SUITES = {
    "unit": _discover_unit_tests(),
    "bcg-diffusion": ["../single_test_file/test_diffusion_bcg_zimage_turbo.py"],
    "component-accuracy": [
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py",
        "../single_test_file/component_accuracy/test_component_accuracy_2_gpu.py",
    ],
    "component-accuracy-1-gpu": [
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py",
    ],
    "component-accuracy-2-gpu": [
        "../single_test_file/component_accuracy/test_component_accuracy_2_gpu.py",
    ],
    "1-gpu-b200": [
        "test_server_b200.py",
    ],
    "4-gpu-h100": [
        "test_server_4_gpu_h100.py",
    ],
}

PARAMETRIZED_CASE_GROUPS = {
    "1-gpu": [
        ("test_server_1_gpu.py", ONE_GPU_CASES),
    ],
    "1-gpu-5090": [
        ("test_server_1_gpu_5090.py", ONE_GPU_5090_CASES),
    ],
    "1-gpu-xpu": [
        ("test_server_1_gpu.py", ONE_GPU_XPU_CASES),
    ],
    "2-gpu": [
        ("test_server_2_gpu.py", TWO_GPU_CASES),
    ],
}

STANDALONE_FILES = {
    "1-gpu": [
        "../single_test_file/test_lingbot_vla_v2.py",
        "../single_test_file/test_diffusion_bcg_zimage_turbo.py",
        "../single_test_file/test_ideogram4_nf4_http.py",
        # Schedule these separately. The dedicated suite still runs the full file.
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestComponentAccuracy1GPU::test_transformer_accuracy",
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestComponentAccuracy1GPU::test_encoder_accuracy",
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestComponentAccuracy1GPU::test_vae_accuracy",
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestVAEChannelsLast3DParity1GPU::test_vae_channels_last_3d_parity",
        "../single_test_file/test_generate_zimage_turbo_cli.py",
        "../single_test_file/test_update_weights_from_disk.py",
        "test_server_vidu_s3.py",
    ],
    "2-gpu": [
        "../single_test_file/component_accuracy/test_component_accuracy_2_gpu.py",
        "../single_test_file/test_disagg_server.py",
        "../single_test_file/test_ar_models.py",
        "../single_test_file/test_ipc_a2a_2_gpu.py",
        "../single_test_file/test_ipc_a2a_multi_gpu.py",
        "../single_test_file/test_usp_pipelined_attention_multi_gpu.py",
        "../single_test_file/test_encoder_fold_srt_linear_2_gpu.py",
        "../single_test_file/test_encoder_fold_srt_2_gpu.py",
        "../single_test_file/test_diffusion_bcg_tp2_zimage_turbo.py",
        "../single_test_file/test_dp_serving_2_gpu.py",
        "../single_test_file/test_pynccl_a2a_capture_2_gpu.py",
        "../single_test_file/test_usp_replicated_parity_2_gpu.py",
        "../single_test_file/test_cosmos3_action_sp_2_gpu.py",
        "../single_test_file/test_vdn_ulysses_exchange_2_gpu.py",
        "../unit/test_async_output_save.py",
        "../unit/test_qwen3_encoder_graph_cuda.py",
        "../unit/test_qwen3vl_srt_text.py",
        "../unit/test_qwen_image21_distributed.py",
        "../unit/test_text_encoding_cache.py",
    ],
}

# the CI planner reads the CUDA registry before platform-specific list replacements
CUDA_STANDALONE_FILES = STANDALONE_FILES.copy()

# BCG and the component reference suites previously ran in dedicated CUDA jobs.
if not current_platform.is_cuda():
    cuda_only_files = set(
        FILE_SUITES["bcg-diffusion"] + FILE_SUITES["component-accuracy"]
    )
    for suite in ("1-gpu", "2-gpu"):
        STANDALONE_FILES[suite] = [
            path
            for path in STANDALONE_FILES[suite]
            if path.partition("::")[0] not in cuda_only_files
        ]


# These files also contain single-rank tests covered by the unit suite.
# Keep each file as one partition item and one pytest process.
TWO_GPU_UNIT_NODES = {
    "../unit/test_async_output_save.py": [
        "test_finalize_materializes_pixels_on_nonzero_worker_device"
    ],
    "../unit/test_qwen3_encoder_graph_cuda.py": [
        "test_tensor_parallel_encoder_replays_bitwise_like_eager"
    ],
    "../unit/test_text_encoding_cache.py": [
        "test_fsdp_group_reuse_agrees_across_shards_and_expires"
    ],
}


# test_update_weights_from_disk fails deterministically on ROCm: the diffusion
# weight-update-from-disk reload path does not reconcile the diffusers
# checkpoint layout with the sglang transformer parameters (shape mismatch ->
# HTTP 400). Tracked in #31924. Skip it on ROCm until the reload path is
# fixed. Remove this block (keeping the STANDALONE_FILES / est-time entry
# above) to re-enable once #31924 lands.
if current_platform.is_hip():
    STANDALONE_FILES["1-gpu"] = [
        f
        for f in STANDALONE_FILES["1-gpu"]
        if f != "../single_test_file/test_update_weights_from_disk.py"
    ]
    # The 2-GPU unit/ cases are only validated on CUDA.
    STANDALONE_FILES["2-gpu"] = [
        f for f in STANDALONE_FILES["2-gpu"] if not f.startswith("../unit/")
    ]

# New standalone files may omit an estimate once to learn the real CI runtime.
# CI will use a fallback estimate for sharding, run the test, then print a
# measured value that must be copied into STANDALONE_FILE_EST_TIMES.
# scheduling estimates use full-process H100 CI medians, rounded up to 10s
STANDALONE_FILE_EST_TIMES = {
    "1-gpu": {
        "../single_test_file/test_lingbot_vla_v2.py": 320.0,  # Base 164s + RoboTwin 148s on SM90
        "../single_test_file/test_diffusion_bcg_zimage_turbo.py": 210.0,
        # H100 medians over 22 runs, including a pytest startup allowance per target
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestComponentAccuracy1GPU::test_transformer_accuracy": 420.0,
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestComponentAccuracy1GPU::test_encoder_accuracy": 280.0,
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestComponentAccuracy1GPU::test_vae_accuracy": 100.0,
        "../single_test_file/component_accuracy/test_component_accuracy_1_gpu.py::TestVAEChannelsLast3DParity1GPU::test_vae_channels_last_3d_parity": 30.0,
        "../single_test_file/test_generate_zimage_turbo_cli.py": 180.0,
        "../single_test_file/test_ideogram4_nf4_http.py": 80.0,
        "../single_test_file/test_update_weights_from_disk.py": 200.0,
        # H100 CI, cached weights: two servers, each with one warmup request
        "test_server_vidu_s3.py": 240.0,
    },
    "2-gpu": {
        "../single_test_file/component_accuracy/test_component_accuracy_2_gpu.py": 540.0,
        "../single_test_file/test_disagg_server.py": 780.0,
        "../single_test_file/test_ar_models.py": 120.0,
        # no model load; the cost is the one-time JIT build of the sync kernels
        "../single_test_file/test_ipc_a2a_2_gpu.py": 30.0,
        # 2 ranks here (4 ranks skip below four GPUs); ~50 s on H200 with warm JIT
        "../single_test_file/test_ipc_a2a_multi_gpu.py": 30.0,
        # 2 ranks here (4 ranks skip below four GPUs); ~45 s on B300 with warm JIT
        "../single_test_file/test_usp_pipelined_attention_multi_gpu.py": 40.0,
        "../single_test_file/test_encoder_fold_srt_linear_2_gpu.py": 30.0,
        "../single_test_file/test_encoder_fold_srt_2_gpu.py": 100.0,
        "../single_test_file/test_diffusion_bcg_tp2_zimage_turbo.py": 70.0,
        # zimage server startup dominates; six short requests after warmup
        "../single_test_file/test_dp_serving_2_gpu.py": 60.0,
        # one capture plus three replays on a 32K-element exchange
        "../single_test_file/test_pynccl_a2a_capture_2_gpu.py": 30.0,
        # two SDPA parity checks on 128+6 rows
        "../single_test_file/test_usp_replicated_parity_2_gpu.py": 30.0,
        # two spawned ranks on a tiny random-init transformer, no model load;
        # measured 48 s in CI
        "../single_test_file/test_cosmos3_action_sp_2_gpu.py": 60.0,
        # no model load; two small all-to-alls
        "../single_test_file/test_vdn_ulysses_exchange_2_gpu.py": 30.0,
        # the unit/ suite runs on one GPU; these files carry its 2-GPU cases
        "../unit/test_async_output_save.py": 20.0,
        # 2x B300: 63 s, two spawned TP2 cases
        "../unit/test_qwen3_encoder_graph_cuda.py": 70.0,
        # 4x B200: 6 s for the two spawned TP2 cases, plus process startup
        "../unit/test_qwen3vl_srt_text.py": 40.0,
        "../unit/test_qwen_image21_distributed.py": 40.0,
        # 2x GB300: 101 s, mostly the spawned DP/FSDP cases
        "../unit/test_text_encoding_cache.py": 120.0,
    },
}

# Backward-compatible suite view for scripts that still operate on file lists.
SUITES = {
    **FILE_SUITES,
    **{
        suite: [filename for filename, _ in case_groups]
        + STANDALONE_FILES.get(suite, [])
        for suite, case_groups in PARAMETRIZED_CASE_GROUPS.items()
    },
}

STRICT_SUITES = {"unit", "bcg-diffusion"}
COMPONENT_ACCURACY_SUITES = {
    "component-accuracy",
    "component-accuracy-1-gpu",
    "component-accuracy-2-gpu",
}
COMPONENT_ACCURACY_FILE_NUM_GPUS = {
    "test_component_accuracy_1_gpu.py": 1,
    "test_component_accuracy_2_gpu.py": 2,
}

DEFAULT_EST_TIME_SECONDS = 300.0
STARTUP_OVERHEAD_SECONDS = 120.0
DEFAULT_STANDALONE_EST_TIME_SECONDS = 300.0

_UPDATE_WEIGHTS_FROM_DISK_TEST_FILE = (
    "../single_test_file/test_update_weights_from_disk.py"
)
_UPDATE_WEIGHTS_MODEL_PAIR_ENV = "SGLANG_MMGEN_UPDATE_WEIGHTS_PAIR"
_UPDATE_WEIGHTS_MODEL_PAIR_IDS = ("FLUX.2-klein-base-4B",)
