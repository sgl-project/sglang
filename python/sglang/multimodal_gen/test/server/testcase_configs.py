"""
Configuration and data structures for diffusion performance tests.

Usage:

pytest python/sglang/multimodal_gen/test/server/test_server_1_gpu.py
# for a single testcase, look for the name of the testcase in ONE_GPU_CASES,
# ONE_GPU_MODELOPT_FP8_CASES, ONE_GPU_B200_CASES, or TWO_GPU_CASES
pytest python/sglang/multimodal_gen/test/server/test_server_1_gpu.py -k qwen_image_t2i


To add a new testcase:
1. add your testcase with case-id: `my_new_test_case_id` to `ONE_GPU_CASES`, `ONE_GPU_MODELOPT_FP8_CASES`, `ONE_GPU_B200_CASES`, or `TWO_GPU_CASES`
2. run `SGLANG_GEN_BASELINE=1 pytest -s python/sglang/multimodal_gen/test/server/ -k my_new_test_case_id`
3. insert or override the corresponding scenario in the platform JSON under `perf_baselines/`


"""

from __future__ import annotations

import json
import os
import shlex
import statistics
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from sglang.multimodal_gen.configs.sample.sampling_params import normalize_quality
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.registry import (
    get_model_info,
    get_pipeline_config_classes,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import DEFAULT_FPS
from sglang.multimodal_gen.runtime.observability.perf_logger import RequestPerfRecord
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.warmup.server import (
    MINIMUM_PICTURE_BASE64_FOR_WARMUP,
)
from sglang.multimodal_gen.test.test_utils import (
    SGL_TEST_FILES_CI_DATA_REPO,
    SGL_TEST_FILES_CI_DATA_REVISION,
)
from sglang.srt.environ import envs


@dataclass
class ToleranceConfig:
    """Tolerance ratios for performance validation."""

    e2e: float
    denoise_stage: float
    non_denoise_stage: float
    denoise_step: float
    denoise_agg: float
    load_peak_vram: float = 0.01
    runtime_peak_vram: float = 0.02
    host_anon: float = 0.02
    load: float | None = None
    profile_name: str = "pr_test"

    @classmethod
    def load_profile(cls, all_tolerances: dict, profile_name: str) -> ToleranceConfig:
        """Load a specific tolerance profile from a dictionary of profiles."""
        tol_data = all_tolerances.get(profile_name, all_tolerances.get("pr_test", {}))
        actual_profile = profile_name if profile_name in all_tolerances else "pr_test"

        if not tol_data:
            raise ValueError(
                f"No tolerance profile found for '{profile_name}' and no default 'pr_test' profile exists."
            )

        return cls(
            profile_name=actual_profile,
            e2e=float(os.getenv("SGLANG_E2E_TOLERANCE", tol_data["e2e"])),
            denoise_stage=float(
                os.getenv("SGLANG_STAGE_TIME_TOLERANCE", tol_data["denoise_stage"])
            ),
            non_denoise_stage=float(
                os.getenv(
                    "SGLANG_NON_DENOISE_STAGE_TIME_TOLERANCE",
                    tol_data["non_denoise_stage"],
                )
            ),
            denoise_step=float(
                os.getenv("SGLANG_DENOISE_STEP_TOLERANCE", tol_data["denoise_step"])
            ),
            denoise_agg=float(
                os.getenv("SGLANG_DENOISE_AGG_TOLERANCE", tol_data["denoise_agg"])
            ),
            load_peak_vram=float(
                os.getenv(
                    "SGLANG_LOAD_PEAK_VRAM_TOLERANCE",
                    tol_data.get("load_peak_vram", 0.01),
                )
            ),
            runtime_peak_vram=float(
                os.getenv(
                    "SGLANG_RUNTIME_PEAK_VRAM_TOLERANCE",
                    tol_data.get("runtime_peak_vram", 0.02),
                )
            ),
            host_anon=float(tol_data.get("host_anon", 0.02)),
            load=float(tol_data["load"]) if "load" in tol_data else None,
        )


@dataclass
class ScenarioConfig:
    """Expected performance metrics for a test scenario."""

    stages_ms: dict[str, float]
    denoise_step_ms: dict[int, float]
    expected_e2e_ms: float
    expected_avg_denoise_ms: float
    expected_median_denoise_ms: float
    estimated_full_test_time_s: float | None = None
    expected_load_ms: float | None = None
    load_peak_vram_mb: float | None = None
    runtime_peak_vram_mb: float | None = None
    # Peak of the warmup calibration probe (the default workload's full shape
    # under the load-safe placement); None skips the check until a baseline exists.
    warmup_peak_vram_mb: float | None = None
    # Allocated peaks; when present they are the enforced VRAM figure and the
    # reserved peaks above are reported only (reserved tracks pool history).
    load_peak_allocated_mb: float | None = None
    runtime_peak_allocated_mb: float | None = None
    # Anonymous-host budget caps; None skips the check (older baselines).
    load_peak_host_anon_mb: float | None = None
    runtime_peak_host_anon_mb: float | None = None
    # sampled process memory includes dependency/allocator overhead as well as weights
    host_anon_tolerance: float | None = None
    # Per-case override for the wall-clock tolerances (e2e, denoise and stage
    # timings) when a case's runtime is dominated by shared-runner host I/O
    # rather than by the code under test. VRAM guards keep the profile
    # tolerance -- they are what such a case actually protects.
    timing_tolerance: float | None = None
    # auto-placement can trade resident weights for faster requests on this GPU
    min_free_vram_mb: dict[str, float] | None = None

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> ScenarioConfig:
        def optional_float(name: str) -> float | None:
            value = cfg.get(name)
            return float(value) if value is not None else None

        floors = cfg.get("min_free_vram_mb")
        if isinstance(floors, (int, float)):
            floors = dict.fromkeys(("load", "warmup", "serving"), float(floors))
        return cls(
            stages_ms=cfg["stages_ms"],
            denoise_step_ms={int(k): v for k, v in cfg["denoise_step_ms"].items()},
            expected_e2e_ms=float(cfg["expected_e2e_ms"]),
            expected_avg_denoise_ms=float(cfg["expected_avg_denoise_ms"]),
            expected_median_denoise_ms=float(cfg["expected_median_denoise_ms"]),
            estimated_full_test_time_s=optional_float("estimated_full_test_time_s"),
            expected_load_ms=optional_float("expected_load_ms"),
            load_peak_vram_mb=optional_float("load_peak_vram_mb"),
            runtime_peak_vram_mb=optional_float("runtime_peak_vram_mb"),
            warmup_peak_vram_mb=optional_float("warmup_peak_vram_mb"),
            load_peak_allocated_mb=optional_float("load_peak_allocated_mb"),
            runtime_peak_allocated_mb=optional_float("runtime_peak_allocated_mb"),
            load_peak_host_anon_mb=optional_float("load_peak_host_anon_mb"),
            runtime_peak_host_anon_mb=optional_float("runtime_peak_host_anon_mb"),
            host_anon_tolerance=optional_float("host_anon_tolerance"),
            timing_tolerance=optional_float("timing_tolerance"),
            min_free_vram_mb=floors,
        )


@dataclass
class BaselineConfig:
    """Full baseline configuration."""

    scenarios: dict[str, ScenarioConfig]
    step_fractions: Sequence[float]
    tolerances: ToleranceConfig
    runner_prefix: str | None = None

    @classmethod
    def load(cls, path: Path) -> BaselineConfig:
        """Load baseline configuration from JSON file."""
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        # runner pools with the same gpu can have different host-side latency
        runner_name = os.environ.get("RUNNER_NAME", "")
        runner_prefix = None
        for prefix, overrides in data.get("runner_overrides", {}).items():
            if runner_name.startswith(prefix):
                for name, metrics in overrides.items():
                    scenario = data["scenarios"][name]
                    for key, value in metrics.items():
                        # merge per-stage/per-step maps so unlisted entries keep their guard
                        if isinstance(value, dict):
                            scenario[key] = {**scenario[key], **value}
                        else:
                            scenario[key] = value
                runner_prefix = prefix
                break

        # Get tolerance profile, defaulting to 'pr_test'
        profile_name = "pr_test"
        tolerances = ToleranceConfig.load_profile(
            data.get("tolerances", {}), profile_name
        )

        scenarios = {
            name: ScenarioConfig.from_dict(cfg)
            for name, cfg in data["scenarios"].items()
            if set(cfg) != {"estimated_full_test_time_s"}
        }

        return cls(
            scenarios=scenarios,
            step_fractions=tuple(data["sampling"]["step_fractions"]),
            tolerances=tolerances,
            runner_prefix=runner_prefix,
        )

    def update(self, path: Path):
        """Load baseline configuration from JSON file."""
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        self.scenarios.update(
            {
                name: ScenarioConfig.from_dict(cfg)
                for name, cfg in data["scenarios"].items()
                if set(cfg) != {"estimated_full_test_time_s"}
            }
        )
        return self


@dataclass
class DiffusionServerArgs:
    """Configuration for a single model/scenario test case."""

    model_path: str  # HF repo or local path
    modality: str | None = None  # auto-inferred: "image", "video", "3d", or "action"

    custom_validator: str | None = None  # auto-derived unless explicitly overridden
    # resources
    num_gpus: int = 1
    tp_size: int | None = None
    ulysses_degree: int | None = None
    ring_degree: int | None = None
    cfg_parallel: bool | None = None
    # LoRA
    lora_path: str | None = (
        None  # LoRA adapter path (HF repo or local path, loaded at startup)
    )
    dynamic_lora_path: str | None = (
        None  # LoRA path for dynamic loading test (loaded via set_lora after startup)
    )
    second_lora_path: str | None = (
        None  # Second LoRA adapter path for multi-LoRA testing
    )

    dit_layerwise_offload: bool = False
    dit_offload_prefetch_size: int | float | None = None
    enable_cache_dit: bool = False
    text_encoder_cpu_offload: bool = False

    extras: list[str] = field(default_factory=lambda: [])
    env_vars: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.modality is None:
            self.modality = _infer_modality_from_model_path(self.model_path)

        if self.custom_validator is not None:
            return

        if self.modality == "image":
            self.custom_validator = "image"
        elif self.modality == "video":
            self.custom_validator = "video"
        elif self.modality == "3d":
            self.custom_validator = "mesh"
        elif self.modality == "action":
            self.custom_validator = "action"


@lru_cache(maxsize=None)
def _infer_modality_from_model_path(model_path: str) -> str:
    model_info = get_model_info(model_path)
    if model_info is None:
        raise ValueError(f"Could not resolve model info for {model_path!r}")

    task_type = model_info.pipeline_config_cls.task_type
    if task_type == ModelTaskType.I2M:
        return "3d"
    if task_type.is_action_gen():
        return "action"
    if task_type.is_image_gen():
        return "image"
    return "video"


@dataclass(frozen=True)
class DiffusionSamplingParams:
    """Configuration for a single model/scenario test case."""

    output_size: str = ""

    # inputs and conditioning
    prompt: str | None = None  # text prompt for generation
    image_path: Path | str | list[Path | str] | None = None  # local paths or URLs

    # duration
    seconds: int = 1  # for video: duration in seconds
    num_frames: int | None = None  # for video: number of frames
    fps: int | None = None  # for video: frames per second

    # URL direct test flag - if True, don't pre-download URL images
    direct_url_test: bool = False

    # output format
    output_format: str | None = None  # "png", "jpeg", "mp4", etc.
    expect_audio_output: bool = False

    num_outputs_per_prompt: int = 1

    # Realtime video consistency harness. When set, server tests use
    # /v1/realtime_video/generate and fold streamed chunks back into mp4 bytes.
    realtime_num_chunks: int | None = None
    realtime_events: list[dict[str, Any]] = field(default_factory=list)
    realtime_perf_thresholds: dict[str, float] = field(default_factory=dict)
    realtime_perf_ignore_initial_chunks: int = 0
    # None keeps the lossless/raw transport used by GT-backed consistency checks.
    realtime_output_format: str | None = None

    # Additional request-level parameters (e.g. enable_teacache, enable_upscaling, …)
    # merged directly into the OpenAI extra_body dict.
    extras: dict = field(default_factory=dict)
    expect_rgba_layers: bool = False


@dataclass(frozen=True)
class DiffusionTestCase:
    """Configuration for a single model/scenario test case."""

    id: str  # pytest test id and scenario name
    server_args: DiffusionServerArgs
    sampling_params: DiffusionSamplingParams | None = None
    run_perf_check: bool = True
    # Validate every repetition against the same baseline and GT.
    perf_repeat_requests: int = 1
    perf_warmup_requests: int = 0
    run_consistency_check: bool = True
    # Sent first after the server warmup and checked against its own golden: the
    # request that inherits whatever state the warmup leaves behind.
    lead_sampling_params: DiffusionSamplingParams | None = None
    run_component_accuracy_check: bool = True
    run_models_api_check: bool = True
    expected_model_id: str | None = None
    run_t2v_input_reference_check: bool = True
    min_input_first_frame_psnr: float | None = None
    run_lora_basic_api_check: bool = False
    run_lora_dynamic_load_check: bool = False
    run_lora_dynamic_switch_check: bool = False
    run_multi_lora_api_check: bool = False
    # Cached MiniMax goldens require its implicit-quality cache mode.
    pin_consistency_quality: bool = True
    # GT-free checks against other requests to the same server, same seed: the
    # output must match the request at this quality level ...
    reference_quality: str | None = None
    # ... and must change once the server's LoRA adapter is deactivated
    run_lora_effect_check: bool = False
    # Reason the case is skipped in CI test runs; None runs it.
    disabled: str | None = None

    def lead_case(self) -> DiffusionTestCase:
        """The lead request as a case named "<id>_lead" (its golden's name)."""
        return replace(
            self,
            id=f"{self.id}_lead",
            sampling_params=self.lead_sampling_params,
            lead_sampling_params=None,
        )

    def __post_init__(self) -> None:
        if self.perf_repeat_requests < 1:
            raise ValueError(f"{self.id}: perf_repeat_requests must be positive")
        if self.perf_warmup_requests < 0:
            raise ValueError(f"{self.id}: perf_warmup_requests must be non-negative")
        if self.sampling_params is None:
            object.__setattr__(
                self,
                "sampling_params",
                get_default_sampling_params_for_server_args(self.server_args),
            )
        if (
            self.perf_warmup_requests
            and self.sampling_params.realtime_num_chunks is not None
        ):
            raise ValueError(f"{self.id}: request warmup requires non-realtime metrics")

        # A consistency golden records one path, and these were recorded on the
        # reference one, so the case asks for it by name instead of inheriting
        # whichever level is the server default. Without this the check would
        # answer two questions at once -- "did the code regress" and "how far
        # is the default level from the goldens" -- and spend its whole budget
        # on the second: the default's own drift already sits at SSIM 0.91
        # against goldens whose threshold is 0.92. A case that names a level
        # keeps it; refreshing the goldens onto the default level is what
        # removes the pin.
        # Replaces rather than mutates: several cases share one module-level
        # sampling-params instance.
        cache_dit_requested = self.sampling_params.extras.get("enable_cache_dit")
        if cache_dit_requested is None:
            cache_dit_requested = self.server_args.enable_cache_dit or (
                self.server_args.env_vars.get("SGLANG_CACHE_DIT_ENABLED", "").lower()
                == "true"
            )
        # Cached goldens require the cached path; an explicit exact tier disables
        # MiniMax-H3's environment-selected Cache-DiT configuration.
        if (
            self.run_consistency_check
            and "quality" not in self.sampling_params.extras
            and (self.pin_consistency_quality or not cache_dit_requested)
        ):
            object.__setattr__(
                self,
                "sampling_params",
                replace(
                    self.sampling_params,
                    extras={**self.sampling_params.extras, "quality": "exact"},
                ),
            )
        # Warmup must run the request's level: a request below the server default
        # unmounts the fusions warmup mounted, so its timed run is the first pass
        # over an unwarmed path.
        request_quality = self.sampling_params.extras.get("quality")
        if request_quality is not None:
            object.__setattr__(
                self,
                "server_args",
                replace(
                    self.server_args,
                    extras=_with_warmup_quality(
                        self.server_args.extras, normalize_quality(request_quality)
                    ),
                ),
            )

        has_startup_lora = self.server_args.lora_path is not None
        has_dynamic_lora = self.server_args.dynamic_lora_path is not None
        has_second_lora = self.server_args.second_lora_path is not None

        if self.run_lora_basic_api_check and not (has_startup_lora or has_dynamic_lora):
            raise ValueError(
                f"{self.id}: run_lora_basic_api_check requires lora_path or dynamic_lora_path"
            )

        if self.run_lora_dynamic_load_check and not has_dynamic_lora:
            raise ValueError(
                f"{self.id}: run_lora_dynamic_load_check requires dynamic_lora_path"
            )

        if self.run_lora_dynamic_switch_check and not has_second_lora:
            raise ValueError(
                f"{self.id}: run_lora_dynamic_switch_check requires second_lora_path"
            )

        if self.run_multi_lora_api_check and not (has_startup_lora and has_second_lora):
            raise ValueError(
                f"{self.id}: run_multi_lora_api_check requires lora_path and second_lora_path"
            )

        if self.run_lora_effect_check and not (has_startup_lora or has_dynamic_lora):
            raise ValueError(
                f"{self.id}: run_lora_effect_check requires lora_path or dynamic_lora_path"
            )


# per-key-frame bounds in 0-255 levels: lossless-tier drift is ~1 level, a
# full-strength LoRA moves tens; the 4x gap keeps a dropped delta out of "match"
OUTPUT_MATCH_MAX_MEAN_ABS_DIFF = 3.0
OUTPUT_MATCH_MIN_PSNR = 30.0
OUTPUT_CHANGE_MIN_MEAN_ABS_DIFF = 12.0

_REALTIME_MODEL_COMMON_EXTRAS = {
    "seed": 42,
    "num_inference_steps": 4,
    "guidance_scale": 1.0,
}

REALTIME_MODEL_sampling_params = DiffusionSamplingParams(
    prompt=(
        "A slow aerial orbit around a pastel floating island hotel in the open "
        "ocean, hazy sunlight, turquoise water, toy-like architectural detail, "
        "clean horizon, cinematic but playful."
    ),
    image_path=(
        "https://is1-ssl.mzstatic.com/image/thumb/Music/v4/b8/f9/b9/"
        "b8f9b9f8-a609-bde2-0302-349436ffc508/825646291038.jpg/600x600bb.jpg"
    ),
    output_size="832x480",
    num_frames=9,
    fps=16,
    realtime_num_chunks=4,
    realtime_perf_thresholds={
        "p95_chunk_total_ms": 5000.0,
        "p95_scheduler_forward_ms": 4500.0,
        "p95_ws_payload_mb": 16.0,
    },
    realtime_perf_ignore_initial_chunks=2,
    extras={
        **_REALTIME_MODEL_COMMON_EXTRAS,
        "realtime_causal_sink_size": 9,
        "realtime_causal_kv_cache_num_frames": 18,
        "condition_inputs": {
            "camera_actions": [
                ["w"],
                ["w"],
                ["w"],
                ["w"],
                ["w"],
                ["w"],
                [],
                [],
                [],
                [],
                [],
                [],
            ]
        },
    },
)


PI05_ACTION_CI_sampling_params = DiffusionSamplingParams(
    prompt="pick up the blue block",
    extras={
        "action_horizon": 50,
        "action_dim": 32,
        "state_dim": 14,
        "image_size": 64,
        "num_inference_steps": 2,
        "seed": 0,
        "enable_prefix_cache": False,
        "enable_cuda_graph": True,
        "action_max_abs_diff_threshold": 0.05,
        "action_mean_abs_diff_threshold": 0.005,
    },
)


# DROID policy: three fixed-name 360x640 cameras, 8-dim state and actions,
# the package recipe (4 steps, CFG on video). Noise comes from the seed.
FLUX3_ACTION_CI_sampling_params = DiffusionSamplingParams(
    prompt="put the marker in the cup",
    extras={
        "action_horizon": 32,
        "action_dim": 8,
        "state_dim": 8,
        "image_height": 360,
        "image_width": 640,
        "camera_order": ("wrist", "left", "right"),
        "num_inference_steps": 4,
        "seed": 0,
        "enable_prefix_cache": False,
        # Same path is bit-exact across runs and GPUs. Kernel swaps move actions
        # by up to max 0.064 / mean 0.020 (eager QK-norm+RoPE in every block).
        "action_max_abs_diff_threshold": 0.2,
        "action_mean_abs_diff_threshold": 0.05,
    },
)


# Praxis-1 first call of an episode: one frame per view and one pose8 row per arm, so
# the server returns 21 command rows. The video guidance is the checkpoint default.
PRAXIS_DROID_CI_sampling_params = DiffusionSamplingParams(
    prompt="Put the red block in the bowl.",
    extras={
        "action_horizon": 21,
        "action_dim": 13,
        "state_dim": 8,
        "image_height": 234,
        "image_width": 416,
        "camera_order": ("exterior", "wrist"),
        "observation_rows": 1,
        "state_row": [0.4, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 0.0],
        "seed": 0,
    },
)

PRAXIS_YAM_CI_sampling_params = DiffusionSamplingParams(
    prompt="Pick up the pen from the center of the table, then place the pen in the bag",
    extras={
        "action_horizon": 21,
        "action_dim": 26,
        "state_dim": 16,
        "image_height": 260,
        "image_width": 416,
        "camera_order": ("exterior", "wrist_left", "wrist_right"),
        "observation_rows": 1,
        "state_row": [0.4, 0.2, 0.35, 1.0, 0.0, 0.0, 0.0, 0.0] * 2,
        "seed": 0,
    },
)


def sample_step_indices(
    step_map: dict[int, float], fractions: Sequence[float]
) -> list[int]:
    if not step_map:
        return []
    max_idx = max(step_map.keys())
    indices = set()
    for fraction in fractions:
        idx = min(max_idx, max(0, int(round(fraction * max_idx))))
        if idx in step_map:
            indices.add(idx)
    return sorted(indices)


@dataclass
class PerformanceSummary:
    """Summary of performance of a request, built from RequestPerfRecord"""

    e2e_ms: float
    avg_denoise_ms: float
    median_denoise_ms: float
    # { "stage_1": time_1, "stage_2": time_2 }
    stage_metrics: dict[str, float]
    step_metrics: list[float]
    sampled_steps: dict[int, float]
    all_denoise_steps: dict[int, float]
    load_peak_vram_mb: float = 0.0
    runtime_peak_vram_mb: float = 0.0
    warmup_peak_vram_mb: float = 0.0
    load_peak_allocated_mb: float = 0.0
    runtime_peak_allocated_mb: float = 0.0
    load_peak_host_anon_mb: float = 0.0
    runtime_peak_host_anon_mb: float = 0.0
    frames_per_second: float | None = None
    total_frames: int | None = None
    avg_frame_time_ms: float | None = None
    denoising_stages: set[str] = field(default_factory=set)
    load_time_ms: float | None = None
    min_free_vram_by_gpu_mb: dict[str, list[float]] = field(default_factory=dict)

    @property
    def min_free_vram_mb(self) -> dict[str, float]:
        return {
            phase: min(samples)
            for phase, samples in self.min_free_vram_by_gpu_mb.items()
        }

    @staticmethod
    def from_req_perf_record(
        record: RequestPerfRecord, step_fractions: Sequence[float]
    ):
        """Collect all performance metrics into a summary without validation."""
        e2e_ms = record.total_duration_ms

        step_durations = record.steps
        avg_denoise = 0.0
        median_denoise = 0.0
        if step_durations:
            avg_denoise = sum(step_durations) / len(step_durations)
            median_denoise = statistics.median(step_durations)

        per_step = {index: s for index, s in enumerate(step_durations)}
        sample_indices = sample_step_indices(per_step, step_fractions)
        sampled_steps = {idx: per_step[idx] for idx in sample_indices}

        # convert from list to dict
        stage_metrics = {}
        denoising_stages = set()
        for item in record.stages:
            if isinstance(item, dict) and "name" in item:
                val = item.get("execution_time_ms", 0.0)
                stage_metrics[item["name"]] = val
                if item.get("is_denoising", item["name"] == "DenoisingStage"):
                    denoising_stages.add(item["name"])

        load_peak_vram_mb = float(
            record.memory_snapshots.get("load_peak", {}).get("peak_reserved_mb", 0.0)
        )
        runtime_peak_vram_mb = float(
            record.memory_snapshots.get("runtime_peak", {}).get("peak_reserved_mb", 0.0)
        )
        warmup_peak_vram_mb = float(
            record.memory_snapshots.get("warmup_peak", {}).get("peak_reserved_mb", 0.0)
        )
        load_peak_allocated_mb = float(
            record.memory_snapshots.get("load_peak", {}).get("peak_allocated_mb", 0.0)
        )
        runtime_peak_allocated_mb = float(
            record.memory_snapshots.get("runtime_peak", {}).get(
                "peak_allocated_mb", 0.0
            )
        )
        load_peak_host_anon_mb = float(
            record.memory_snapshots.get("load_peak", {}).get("peak_host_anon_mb", 0.0)
        )
        runtime_peak_host_anon_mb = float(
            record.memory_snapshots.get("runtime_peak", {}).get(
                "peak_host_anon_mb", 0.0
            )
        )

        return PerformanceSummary(
            e2e_ms=e2e_ms,
            avg_denoise_ms=avg_denoise,
            median_denoise_ms=median_denoise,
            stage_metrics=stage_metrics,
            step_metrics=step_durations,
            sampled_steps=sampled_steps,
            all_denoise_steps=per_step,
            denoising_stages=denoising_stages,
            load_peak_vram_mb=load_peak_vram_mb,
            runtime_peak_vram_mb=runtime_peak_vram_mb,
            warmup_peak_vram_mb=warmup_peak_vram_mb,
            load_peak_allocated_mb=load_peak_allocated_mb,
            runtime_peak_allocated_mb=runtime_peak_allocated_mb,
            load_peak_host_anon_mb=load_peak_host_anon_mb,
            runtime_peak_host_anon_mb=runtime_peak_host_anon_mb,
        )


T2I_sampling_params = DiffusionSamplingParams(
    prompt="Doraemon is eating dorayaki",
    output_size="1024x1024",
)

IDEOGRAM4_CI_TEXT_PROMPT = "A cat sitting on a bench"

IDEOGRAM4_CI_PROMPT = json.dumps(
    {
        "high_level_description": IDEOGRAM4_CI_TEXT_PROMPT,
        "style_description": {
            "aesthetics": "warm, peaceful, vibrant",
            "lighting": "bright afternoon sunlight, long soft shadows",
            "photo": "shallow depth of field, eye-level, 85mm lens",
            "medium": "photograph",
            "color_palette": [
                "#F5C542",
                "#87CEEB",
                "#4A4A4A",
                "#FFFFFF",
                "#2E8B57",
            ],
        },
        "compositional_deconstruction": {
            "background": (
                "A sunlit garden path with green hedges and a wooden bench. "
                "Dappled light filters through overhead trees."
            ),
            "elements": [
                {
                    "type": "obj",
                    "bbox": [260, 260, 760, 780],
                    "desc": (
                        "A small tabby cat sitting calmly on a wooden bench, "
                        "looking toward the camera."
                    ),
                },
                {
                    "type": "obj",
                    "bbox": [180, 580, 840, 840],
                    "desc": (
                        "A weathered wooden garden bench with soft sunlight "
                        "falling across the seat."
                    ),
                },
            ],
        },
    },
    separators=(",", ":"),
    ensure_ascii=False,
)

COSMOS3_NANO_CI_sampling_params = DiffusionSamplingParams(
    prompt="A red cube on a white table, product photo.",
    output_size="832x480",
    output_format="png",
    extras={
        "num_inference_steps": 35,
        "seed": 0,
        "max_sequence_length": 128,
        # Exercise the default lossless serving path (ragged batched CFG matches
        # the golden at >46 dB PSNR / >0.9999 SSIM).
        "quality": "lossless",
        "extra_args": {
            "guardrails": False,
            "use_resolution_template": False,
        },
    },
)

IDEOGRAM4_CI_sampling_params = replace(
    T2I_sampling_params,
    prompt=IDEOGRAM4_CI_PROMPT,
    output_size="1024x1024",
    output_format="png",
    extras={"preset": "V4_QUALITY_48", "seed": 0},
)

MODELOPT_T2I_CI_sampling_params = DiffusionSamplingParams(
    prompt="Doraemon is eating dorayaki",
    output_size="768x768",
    extras={"num_inference_steps": 12, "seed": 0},
)

MODELOPT_QWEN_IMAGE_2512_NVFP4_CI_sampling_params = replace(
    MODELOPT_T2I_CI_sampling_params,
    extras={"num_inference_steps": 50, "seed": 0},
)

# CI prefetches the input; standalone runs retain the release URL fallback.
TI2I_QWEN_IMAGE_EDIT_INPUT = (
    envs.SGLANG_TEST_TI2I_INPUT_IMAGE.get()
    or "https://github.com/lm-sys/lm-sys.github.io/releases/download/test/TI2I_Qwen_Image_Edit_Input.jpg"
)

MODELOPT_TI2I_CI_sampling_params = DiffusionSamplingParams(
    prompt="Convert 2D style to 3D style",
    image_path=TI2I_QWEN_IMAGE_EDIT_INPUT,
    output_size="512x512",
    extras={"num_inference_steps": 8, "seed": 0},
)

TI2I_sampling_params = DiffusionSamplingParams(
    prompt="Convert 2D style to 3D style",
    image_path=TI2I_QWEN_IMAGE_EDIT_INPUT,
)

MINIMAX_H3_IMAGE_T2I_sampling_params = DiffusionSamplingParams(
    prompt="A quiet London street after rain, warm shop lights reflected on the pavement, detailed photograph",
    output_size="2048x2048",
    output_format="png",
    extras={"num_inference_steps": 6, "seed": 42, "generator_device": "cpu"},
)

MINIMAX_H3_IMAGE_EDIT_sampling_params = replace(
    MINIMAX_H3_IMAGE_T2I_sampling_params,
    prompt="Keep the composition of <Picture 1> and convert it to a watercolor painting.",
    image_path=TI2I_QWEN_IMAGE_EDIT_INPUT,
)

MULTI_IMAGE_TI2I_sampling_params = DiffusionSamplingParams(
    prompt="The magician bear is on the left, the alchemist bear is on the right, facing each other in the central park square.",
    image_path=[
        "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/edit2509/edit2509_1.jpg",
        "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/edit2509/edit2509_2.jpg",
    ],
    direct_url_test=True,
)
MULTI_IMAGE_TI2I_UPLOAD_sampling_params = DiffusionSamplingParams(
    prompt="The magician bear is on the left, the alchemist bear is on the right, facing each other in the central park square.",
    image_path=[
        "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/edit2509/edit2509_1.jpg",
        "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/edit2509/edit2509_2.jpg",
    ],
)
MULTI_FRAME_I2I_sampling_params = DiffusionSamplingParams(
    prompt="a high quality, cute halloween themed illustration, consistent style and lighting",
    image_path=[
        "https://raw.githubusercontent.com/QwenLM/Qwen-Image-Layered/main/assets/test_images/4.png"
    ],
    num_frames=4,
    direct_url_test=True,
    output_format="png",
    expect_rgba_layers=True,
)

T2V_PROMPT = "A curious raccoon"

T2V_sampling_params = DiffusionSamplingParams(
    prompt=T2V_PROMPT,
)

SANA_VIDEO_T2V_CI_sampling_params = DiffusionSamplingParams(
    prompt="A curious raccoon walks through a sunlit forest. motion score: 30.",
    output_size="832x480",
    num_frames=17,
    fps=16,
    extras={"num_inference_steps": 8, "guidance_scale": 6.0, "seed": 42},
)

JOY_ECHO_T2V_CI_sampling_params = DiffusionSamplingParams(
    prompt=T2V_PROMPT,
    output_size="640x384",
    num_frames=33,
    extras={
        "num_inference_steps": 8,
        "seed": 42,
        "enable_memory_bank": False,
    },
)

MODELOPT_T2V_CI_sampling_params = DiffusionSamplingParams(
    prompt=T2V_PROMPT,
    output_size="640x384",
    seconds=5,
    num_frames=17,
    extras={"num_inference_steps": 12, "seed": 0},
)

LINGBOT_VIDEO_T2V_CI_PROMPT = json.dumps(
    {
        "comprehensive_description": {
            "scene_content_description": (
                "A small silver robot arm on a white table slowly reaches "
                "toward a red cube. The background is a plain, softly lit "
                "laboratory wall."
            ),
            "camera_movement_description": (
                "The camera is static at eye level, medium shot, with the "
                "robot arm centered and in sharp focus."
            ),
        },
        "camera_info": {
            "color": "Neutral",
            "frame_size": "Medium",
            "shot_type_angle": "Eye level",
            "lens_size": "Medium",
            "composition": "Center",
            "lighting": "Soft light",
            "lighting_type": "Artificial light",
        },
        "world_knowledge": [],
        "prominent_elements": [
            {
                "name": "robot arm",
                "description": "A small silver robot arm with a two-finger gripper.",
                "actions": [
                    {
                        "timestamp": "[0.0s - 1.0s]",
                        "action": "reaches toward the red cube",
                    }
                ],
                "location": "center of the frame",
                "relative_size": "dominant",
                "shape_and_color": "articulated silver metal arm",
                "texture": "brushed metal",
                "appearance_details": "two-finger gripper, visible joints",
                "relationship": "reaching toward the red cube on the table",
                "orientation": "upright, base on the table",
                "pose": "reaching",
                "expression": "",
                "clothing": "",
                "gender": "",
                "skin_tone_and_texture": "",
            }
        ],
    },
    separators=(",", ":"),
)

LINGBOT_VIDEO_T2V_CI_sampling_params = DiffusionSamplingParams(
    prompt=LINGBOT_VIDEO_T2V_CI_PROMPT,
    output_size="384x640",
    num_frames=17,
    fps=16,
    extras={"num_inference_steps": 12, "seed": 0},
)

TI2V_sampling_params = DiffusionSamplingParams(
    prompt="The man in the picture slowly turns his head, his expression enigmatic and otherworldly. The camera performs a slow, cinematic dolly out, focusing on his face. Moody lighting, neon signs glowing in the background, shallow depth of field.",
    image_path="https://is1-ssl.mzstatic.com/image/thumb/Music114/v4/5f/fa/56/5ffa56c2-ea1f-7a17-6bad-192ff9b6476d/825646124206.jpg/600x600bb.jpg",
    direct_url_test=True,
)

# Wan I2V keeps the input image's aspect ratio inside the pixel budget: the square CI image
# at the 640x384 budget of the T2V smoke comes back as 496x496.
CONVROT_INT8_I2V_CI_sampling_params = DiffusionSamplingParams(
    prompt=TI2V_sampling_params.prompt,
    image_path=TI2V_sampling_params.image_path,
    direct_url_test=True,
    output_size="496x496",
    num_frames=17,
    # "exact" is the level the H100 baselines were measured at.
    extras={"num_inference_steps": 12, "seed": 0, "quality": "exact"},
)

SANA_WM_TI2V_CI_sampling_params = DiffusionSamplingParams(
    prompt=TI2V_sampling_params.prompt,
    image_path=TI2V_sampling_params.image_path,
    direct_url_test=True,
    output_size="384x640",
    num_frames=17,
    extras={"num_inference_steps": 12, "seed": 0, "guidance_scale": 4.5},
)

LINGBOT_VIDEO_TI2V_CI_sampling_params = replace(
    LINGBOT_VIDEO_T2V_CI_sampling_params,
    image_path="https://raw.githubusercontent.com/Robbyant/lingbot-video/dd5c231e793406c6a8893e9e4307008a9c2adfe4/assets/cases/ti2v/example_4/first_frame.png",
    output_size="320x192",
    direct_url_test=True,
)

LONGLIVE2_T2V_CI_sampling_params = replace(
    REALTIME_MODEL_sampling_params,
    image_path=None,
    num_frames=61,
    realtime_num_chunks=None,
    realtime_events=[],
    realtime_perf_thresholds={},
    realtime_perf_ignore_initial_chunks=0,
    extras=dict(_REALTIME_MODEL_COMMON_EXTRAS),
)

LONGLIVE2_I2V_CI_sampling_params = replace(
    REALTIME_MODEL_sampling_params,
    output_size="960x928",
    num_frames=61,
    realtime_num_chunks=None,
    realtime_events=[],
    realtime_perf_thresholds={},
    realtime_perf_ignore_initial_chunks=0,
    extras=dict(_REALTIME_MODEL_COMMON_EXTRAS),
)

# Wan-Animate-2 inputs; they ship in the same ci-data-diffusion commit as the GT,
# so the pinned revision must point at a commit that carries them.
_WAN_2_2_ANIMATE_2_CI_INPUT_BASE = (
    "https://raw.githubusercontent.com/"
    f"{SGL_TEST_FILES_CI_DATA_REPO}/{SGL_TEST_FILES_CI_DATA_REVISION}/"
    "diffusion-ci/inputs/wan_animate_2"
)
WAN_2_2_ANIMATE_2_14B_sampling_params = DiffusionSamplingParams(
    prompt=(
        "Character appearance description: a smiling young woman with shoulder-length "
        "dark hair, a mustard-yellow knit sweater, blue jeans and white sneakers. "
        "Background description: a plain light-gray studio backdrop."
    ),
    image_path=f"{_WAN_2_2_ANIMATE_2_CI_INPUT_BASE}/reference_short.jpg",
    # The model reads `size` as an area budget and emits the 16-aligned canvas fitted to
    # the reference aspect; 576x1024 (9:16, like the image) maps onto itself.
    output_size="576x1024",
    fps=16,
    output_format="mp4",
    # 24 driving frames at 16 fps pad to one 29-frame clip (get_padding_len),
    # so the request denoises a single clip; output length follows the driving video.
    extras={
        "video_url": f"{_WAN_2_2_ANIMATE_2_CI_INPUT_BASE}/driving_video_short.mp4",
        "clip_len": 37,
        "num_inference_steps": 8,
        "seed": 42,
    },
)

# Distilled checkpoint: guidance is folded into the weights, so the request runs the
# model's 10-step, guidance-1.0 recipe over the same inputs, canvas and clip length.
WAN_2_2_ANIMATE_2_14B_DISTILLED_sampling_params = replace(
    WAN_2_2_ANIMATE_2_14B_sampling_params,
    extras={
        **WAN_2_2_ANIMATE_2_14B_sampling_params.extras,
        "num_inference_steps": 10,
        "guidance_scale": 1.0,
    },
)

HUNYUAN3D_SHAPE_sampling_params = DiffusionSamplingParams(
    prompt="",
    image_path="https://raw.githubusercontent.com/sgl-project/sgl-test-files/main/diffusion-ci/consistency_gt/1-gpu/hunyuan3d_2_0/hunyuan3d.png",
)


def _with_warmup_quality(extras: Sequence[str], quality: str) -> list[str]:
    """Return ``extras`` with ``quality`` in ``--warmup-sampling-params``.

    Merges into an existing JSON object and keeps a quality the case set itself.
    """
    option = "--warmup-sampling-params"

    def with_quality(raw: str) -> str:
        params = json.loads(raw)
        params.setdefault("quality", quality)
        return json.dumps(params)

    merged: list[str] = []
    found = False
    for item in extras:
        tokens = shlex.split(item)
        changed = False
        for index, token in enumerate(tokens):
            if token.startswith(f"{option}="):
                tokens[index] = f"{option}={with_quality(token[len(option) + 1 :])}"
                changed = True
            elif token == option and index + 1 < len(tokens):
                tokens[index + 1] = with_quality(tokens[index + 1])
                changed = True
        merged.append(shlex.join(tokens) if changed else item)
        found = found or changed
    if not found:
        merged.append(f"{option} {shlex.quote(json.dumps({'quality': quality}))}")
    return merged


def _get_extra_arg_value(extras: Sequence[str], option_name: str) -> str | None:
    tokens: list[str] = []
    for item in extras:
        tokens.extend(shlex.split(item))

    option_prefix = f"{option_name}="
    for index, token in enumerate(tokens):
        if token.startswith(option_prefix):
            return token[len(option_prefix) :]
        if token == option_name and index + 1 < len(tokens):
            return tokens[index + 1]
    return None


def _get_config_classes_for_server_args(
    server_args: DiffusionServerArgs,
) -> tuple[type, type]:
    pipeline_class_name = _get_extra_arg_value(
        server_args.extras, "--pipeline-class-name"
    )
    if pipeline_class_name:
        config_classes = get_pipeline_config_classes(pipeline_class_name)
        if config_classes is not None:
            return config_classes

    model_info = get_model_info(server_args.model_path)
    if model_info is None:
        raise ValueError(f"Could not resolve model info for {server_args.model_path!r}")
    return model_info.pipeline_config_cls, model_info.sampling_param_cls


def get_model_task_type_for_server_args(
    server_args: DiffusionServerArgs,
) -> ModelTaskType:
    pipeline_config_cls, _ = _get_config_classes_for_server_args(server_args)
    return pipeline_config_cls.task_type


def supports_auto_residency_for_server_args(
    server_args: DiffusionServerArgs,
) -> bool:
    pipeline_config_cls, _ = _get_config_classes_for_server_args(server_args)
    return pipeline_config_cls.supports_auto_residency


def get_sampling_param_field_names_for_server_args(
    server_args: DiffusionServerArgs,
) -> frozenset[str]:
    _, sampling_param_cls = _get_config_classes_for_server_args(server_args)
    return frozenset(item.name for item in fields(sampling_param_cls))


def case_warmup_sampling_params(case: DiffusionTestCase) -> dict[str, Any]:
    """Representative workload passed to startup residency calibration."""
    sampling = case.sampling_params
    if sampling is None:
        return {}
    sampling_field_names = get_sampling_param_field_names_for_server_args(
        case.server_args
    )
    overrides = {
        name: value
        for name, value in sampling.extras.items()
        if name in sampling_field_names
    }
    if sampling.output_size:
        width, height = sampling.output_size.lower().split("x", 1)
        overrides.update(width=int(width), height=int(height))
    if "num_frames" in sampling_field_names:
        if sampling.num_frames is not None:
            overrides["num_frames"] = sampling.num_frames
        elif case.server_args.modality == "image":
            # Omni pipelines can expose a video-oriented model default even when
            # this case calls /v1/images, whose implicit temporal extent is one.
            overrides["num_frames"] = 1
        elif case.server_args.modality == "video":
            # /v1/videos resolves an omitted num_frames from seconds * fps.
            overrides["num_frames"] = sampling.seconds * (sampling.fps or DEFAULT_FPS)
    if sampling.fps is not None and "fps" in sampling_field_names:
        overrides["fps"] = sampling.fps
    if (
        sampling.num_outputs_per_prompt > 1
        and "num_outputs_per_prompt" in sampling_field_names
    ):
        overrides["num_outputs_per_prompt"] = sampling.num_outputs_per_prompt
    if (
        isinstance(sampling.image_path, (list, tuple))
        and "image_path" in sampling_field_names
    ):
        # Explicit paths bypass the server's synthetic image. Preserve the
        # reference count without reading user inputs during calibration.
        overrides["image_path"] = [MINIMUM_PICTURE_BASE64_FOR_WARMUP] * len(
            sampling.image_path
        )
    return overrides


def inject_case_warmup_sampling_params(extra_args: str, case: DiffusionTestCase) -> str:
    if not supports_auto_residency_for_server_args(case.server_args):
        return extra_args
    warmup_params = case_warmup_sampling_params(case)
    if not warmup_params:
        return extra_args
    tokens = shlex.split(extra_args)
    option = "--warmup-sampling-params"
    remaining: list[str] = []
    existing: dict[str, Any] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        name, separator, value = token.partition("=")
        if name == option:
            if not separator:
                index += 1
                value = tokens[index]
            existing.update(json.loads(value))
        else:
            remaining.append(token)
        index += 1
    # quality is also injected by the shared testcase defaults;
    # it must not suppress the actual request's calibration shape
    if set(existing) <= {"quality"}:
        existing = warmup_params | existing
    remaining.extend([option, json.dumps(existing, separators=(",", ":"))])
    return shlex.join(remaining)


def get_default_sampling_params_for_model_task(
    task_type: ModelTaskType,
) -> DiffusionSamplingParams:
    if task_type == ModelTaskType.T2I:
        return T2I_sampling_params
    if task_type in (ModelTaskType.I2I, ModelTaskType.TI2I):
        return TI2I_sampling_params
    if task_type == ModelTaskType.T2V:
        return T2V_sampling_params
    if task_type in (ModelTaskType.I2V, ModelTaskType.TI2V):
        return TI2V_sampling_params
    if task_type == ModelTaskType.I2M:
        return HUNYUAN3D_SHAPE_sampling_params
    if task_type.is_action_gen():
        return PI05_ACTION_CI_sampling_params
    raise ValueError(f"No default sampling params for model task {task_type!r}")


def get_default_sampling_params_for_server_args(
    server_args: DiffusionServerArgs,
) -> DiffusionSamplingParams:
    task_type = get_model_task_type_for_server_args(server_args)
    return get_default_sampling_params_for_model_task(task_type)


MODELOPT_FLUX2_FP8_TRANSFORMER = "lmsys/flux2-dev-modelopt-fp8-sglang-transformer"
MODELOPT_WAN22_FP8_MODEL = "nvidia/Wan2.2-T2V-A14B-Diffusers-FP8"
MODELOPT_HUNYUANVIDEO_FP8_TRANSFORMER = (
    "lmsys/hunyuanvideo-modelopt-fp8-sglang-transformer"
)
MODELOPT_QWEN_IMAGE_FP8_TRANSFORMER = "lmsys/qwen-image-modelopt-fp8-sglang-transformer"
MODELOPT_QWEN_IMAGE_EDIT_FP8_TRANSFORMER = (
    "lmsys/qwen-image-edit-modelopt-fp8-sglang-transformer"
)
MODELOPT_FLUX2_NVFP4_WEIGHTS = "black-forest-labs/FLUX.2-dev-NVFP4"
MODELOPT_FLUX2_KLEIN_4B_NVFP4_MODEL = "black-forest-labs/FLUX.2-klein-4b-nvfp4"
MODELOPT_QWEN_IMAGE_2512_NVFP4_MODEL = "lmsys/qwen-image-2512-modelopt-nvfp4-sglang"
MODELOPT_WAN22_NVFP4_MODEL = "nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4"
MODELOPT_NVFP4_B200_ENV_VARS = {}
MODELOPT_WAN22_NVFP4_B200_ENV_VARS = {}

PERF_BASELINE_PLATFORM_ENV = "SGLANG_DIFFUSION_PERF_BASELINE_PLATFORM"
PERF_BASELINE_DIR = Path(__file__).with_name("perf_baselines")
PERF_BASELINE_FILE_BY_PLATFORM = {
    "h100": "h100.json",
    "b200": "b200.json",
    "5090": "5090.json",
    "xpu_b60": "xpu_b60.json",
    "xpu_b70": "xpu_b70.json",
}
PERF_BASELINE_PLATFORM_ALIASES = {
    "sm90": "h100",
    "hopper": "h100",
    "h100": "h100",
    "sm100": "b200",
    "blackwell": "b200",
    "b200": "b200",
    "sm120": "5090",
    "rtx5090": "5090",
    "5090": "5090",
    "xpu": "xpu_b60",
    "bmg": "xpu_b60",
    "b60": "xpu_b60",
    "xpub60": "xpu_b60",
    "b70": "xpu_b70",
    "xpub70": "xpu_b70",
}


def _normalize_perf_baseline_platform(platform: str) -> str:
    normalized = platform.strip().lower().replace("_", "-")
    normalized = normalized.replace("-", "")
    if normalized not in PERF_BASELINE_PLATFORM_ALIASES:
        valid = ", ".join(sorted(PERF_BASELINE_FILE_BY_PLATFORM))
        raise ValueError(
            f"Invalid diffusion perf baseline platform {platform!r}. "
            f"Expected one of: {valid}"
        )
    return PERF_BASELINE_PLATFORM_ALIASES[normalized]


def _xpu_perf_baseline_platform(device_name: str, total_bytes: int) -> str:
    # CI pools mix Arc Pro B60 (24 GiB) and B70 (32 GiB) under one runner label;
    # memory is the fallback when the driver reports a generic device name.
    name = device_name.upper()
    if "B70" in name or ("B60" not in name and total_bytes > 28 * 1024**3):
        return "xpu_b70"
    return "xpu_b60"


def get_perf_baseline_platform() -> str:
    override = os.getenv(PERF_BASELINE_PLATFORM_ENV)
    if override:
        return _normalize_perf_baseline_platform(override)
    if current_platform.is_xpu():
        return _xpu_perf_baseline_platform(
            current_platform.get_device_name(),
            current_platform.get_device_total_memory(),
        )
    if current_platform.is_sm120():
        return "5090"
    if current_platform.is_blackwell():
        return "b200"
    return "h100"


def get_perf_baseline_path(platform: str | None = None) -> Path:
    baseline_platform = (
        _normalize_perf_baseline_platform(platform)
        if platform is not None
        else get_perf_baseline_platform()
    )
    return PERF_BASELINE_DIR / PERF_BASELINE_FILE_BY_PLATFORM[baseline_platform]


def get_perf_baseline_update_path() -> Path:
    if current_platform.is_npu():
        return Path(__file__).parent / "ascend" / "perf_baselines_npu.json"
    if current_platform.is_musa():
        return Path(__file__).parent / "musa" / "perf_baselines_musa.json"
    return get_perf_baseline_path()


def _make_modelopt_ci_case(
    case_id: str,
    *,
    model_path: str,
    modality: str,
    sampling_params: DiffusionSamplingParams,
    extras: list[str],
    env_vars: dict[str, str] | None = None,
    run_consistency_check: bool = False,
    run_perf_check: bool = False,
    min_input_first_frame_psnr: float | None = None,
    disabled: str | None = None,
) -> DiffusionTestCase:
    return DiffusionTestCase(
        case_id,
        DiffusionServerArgs(
            model_path=model_path,
            modality=modality,
            extras=extras,
            env_vars=env_vars or {},
        ),
        sampling_params,
        run_perf_check=run_perf_check,
        run_consistency_check=run_consistency_check,
        run_component_accuracy_check=False,
        min_input_first_frame_psnr=min_input_first_frame_psnr,
        disabled=disabled,
    )


def _with_default_num_gpus(
    cases: list[DiffusionTestCase], num_gpus: int
) -> list[DiffusionTestCase]:
    return [
        replace(case, server_args=replace(case.server_args, num_gpus=num_gpus))
        for case in cases
    ]


# Load global configuration
BASELINE_CONFIG = (
    BaselineConfig.load(get_perf_baseline_path())
    .update(Path(__file__).parent / "ascend" / "perf_baselines_npu.json")
    .update(Path(__file__).parent / "musa" / "perf_baselines_musa.json")
)
