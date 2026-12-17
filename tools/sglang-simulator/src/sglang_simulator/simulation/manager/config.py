import json
import os
from pathlib import Path
from typing import Optional

from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.simulation.types import PlatformConfig, SchedulerConfig
from sglang_simulator.spec import AcceleratorInfo, DataType, ModelInfo
from sglang_simulator.time_predictor import InferTimePredictor
from sglang_simulator.utils import get_logger

logger = get_logger()


def _ais_path(key: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"predictor.{key} requires a non-empty path string")
    path = Path(os.path.expandvars(value)).expanduser()
    if key == "database_path":
        # The legacy search leaves missing paths relative. Anchor those below.
        path = Path(ConfigManager.resolve_config_relative_path(str(path)) or path)
    if not path.is_absolute():
        path = Path(Envs.config_path()).resolve().parent / path
    return str(path)


class ConfigManager:
    """Centralized configuration manager with caching."""

    _model_info: Optional[ModelInfo] = None
    _platform_config: Optional[PlatformConfig] = None
    _scheduler_config: Optional[SchedulerConfig] = None
    _raw_config: Optional[dict] = None
    _ignore_cpu_overhead: Optional[bool] = None

    @classmethod
    def load_config(cls) -> None:
        with open(Envs.config_path()) as f:
            config = json.load(f)
        for section in ("scheduler", "predictor"):
            if config.get(section) is None:
                config[section] = {}
            elif not isinstance(config[section], dict):
                raise ValueError(f"{section} must be a JSON object")
        scheduler = config["scheduler"]
        native_sizes = (
            "tp_size",
            "ep_size",
            "dp_size",
            "attn_dp_size",
            "pp_size",
            "attn_cp_size",
            "cp_size",
            "dcp_size",
            "moe_dp_size",
        )
        legacy = [name for name in native_sizes if name in scheduler]
        if legacy:
            options = dict.fromkeys(
                "--attn-cp-size" if name == "cp_size" else "--" + name.replace("_", "-")
                for name in legacy
            )
            message = (
                f"Remove {', '.join('scheduler.' + name for name in legacy)} from "
                f"the simulator config. Use native SGLang arguments "
                f"{', '.join(options)} or the corresponding ServerArgs fields."
            )
            logger.error(message)
            raise ValueError(message)
        if cls._raw_config is not None:
            cls.reset_config_cache()
        cls._raw_config = config

    @classmethod
    def _get_raw_config(cls) -> dict:
        if cls._raw_config is None:
            cls.load_config()
        return cls._raw_config

    @classmethod
    def get_output_length_policy(cls, seed: int):
        from sglang_simulator.simulation.output_length import OutputLengthPolicy

        return OutputLengthPolicy(cls._get_raw_config().get("output_length"), seed)

    @classmethod
    def get_correct_drafts_distribution(cls, seed: int):
        from sglang_simulator.simulation.draft import CorrectDraftsDistribution

        histogram = cls._get_raw_config().get("spec_correct_drafts_histogram")
        return CorrectDraftsDistribution(histogram, seed)

    @classmethod
    def resolve_config_relative_path(cls, path: str | None) -> str | None:
        """Search the working directory first, then the config directory and its parents."""
        if not path or Path(path).is_absolute():
            return path

        cwd_candidate = Path(path)
        if cwd_candidate.exists():
            return str(cwd_candidate.resolve())

        config_path = Path(Envs.config_path()).resolve()
        for parent in config_path.parents:
            candidate = parent / path
            if candidate.exists():
                return str(candidate)

        # Keep the original value so predictor-specific errors remain clear.
        return path

    @classmethod
    def reset_config_cache(cls):
        cls._raw_config = None
        cls._model_info = None
        cls._platform_config = None
        cls._scheduler_config = None
        cls._ignore_cpu_overhead = None

    @classmethod
    def set_model_info(cls, model: ModelInfo):
        cls._model_info = model

    @classmethod
    def get_model_info(cls) -> ModelInfo | None:
        return cls._model_info

    @classmethod
    def get_accelerator_info(cls) -> AcceleratorInfo:
        config = cls._get_raw_config()
        platform_config = config.get("platform", {})
        acc_info = platform_config.get("accelerator", {})
        hw = AcceleratorInfo.find_by_hw_name(acc_info.get("name"))
        if hw is None:
            logger.debug(
                f"Failed to initialize device info with {acc_info.get('name')}. All available devices are: {AcceleratorInfo.list_all_hws().keys()}"
            )
            hw = AcceleratorInfo(
                name=acc_info.get("name"),
                vendor=acc_info.get("vendor"),
                hbm_bandwidth_gb=acc_info.get("hbm_bandwidth_gb"),
                hbm_capacity_gb=acc_info.get("hbm_capacity_gb"),
                inter_node_bandwidth_gb=acc_info.get("inter_node_bandwidth_gb"),
                intra_node_bandwidth_gb=acc_info.get("intra_node_bandwidth_gb"),
                tflops=acc_info.get("tflops"),
            )
        else:
            logger.info(f"Device info initialized: {hw}")
        return hw

    @classmethod
    def get_platform_config(cls) -> PlatformConfig:
        if cls._platform_config is None:
            hw = cls.get_accelerator_info()
            config = cls._get_raw_config()
            platform_config = config.get("platform", {})
            cls._platform_config = PlatformConfig(
                device=hw,
                disk_read_bandwidth_gb=platform_config.get("disk_read_bandwidth_gb"),
                disk_write_bandwidth_gb=platform_config.get("disk_write_bandwidth_gb"),
                memory_read_bandwidth_gb=platform_config.get(
                    "memory_read_bandwidth_gb"
                ),
                memory_write_bandwidth_gb=platform_config.get(
                    "memory_write_bandwidth_gb"
                ),
                num_device_per_node=platform_config.get("num_device_per_node"),
            )

            logger.info(
                f"Platform configuration initialized successfully. {cls._platform_config}"
            )

        return cls._platform_config

    @classmethod
    def set_scheduler_config(cls, config: SchedulerConfig):
        external_config = cls._get_raw_config().get("scheduler", {})
        for field_name in [
            "backend_name",
            "backend_version",
            "moe_quant_mode_override",
            "fmha_quant_mode_override",
            "comm_quant_mode_override",
        ]:
            field_value = external_config.get(field_name)
            if field_value is not None:
                setattr(config, field_name, field_value)

        for field_name in ["data_type", "kv_cache_data_type"]:
            field_value = external_config.get(field_name)
            if field_value is not None:
                setattr(config, field_name, DataType(field_value))

        cls._scheduler_config = config

    @classmethod
    def get_scheduler_config(cls):
        return cls._scheduler_config

    @classmethod
    def get_kv_transfer_config(cls) -> dict:
        config = dict(cls._get_raw_config().get("kv_transfer_config", {}))
        profiles = config.get("network_profiles")
        if isinstance(profiles, str):
            config["network_profiles"] = cls.resolve_config_relative_path(
                os.path.expandvars(os.path.expanduser(profiles))
            )
        return config

    @staticmethod
    def select_ml_database_path(
        predictor_config: dict, disaggregation_mode: Optional[str] = None
    ) -> Optional[str]:
        if disaggregation_mode == "prefill" and predictor_config.get(
            "prefill_database_path"
        ):
            return predictor_config["prefill_database_path"]
        return predictor_config.get("database_path")

    @classmethod
    def ignore_cpu_overhead(cls) -> bool:
        """Whether host CPU time between iterations stays off the simulated clock.

        Only OFFLINE mode supports it: BLOCKING times forwards on the wall clock.
        """
        if cls._ignore_cpu_overhead is None:
            scheduler = cls._get_raw_config().get("scheduler", {})
            ignore = bool(scheduler.get("ignore_cpu_overhead", False))
            if ignore and Envs.simulation_mode() != "OFFLINE":
                raise ValueError(
                    "scheduler.ignore_cpu_overhead requires OFFLINE simulation mode"
                )
            cls._ignore_cpu_overhead = ignore
        return cls._ignore_cpu_overhead

    @classmethod
    def get_inference_time_predictor(
        cls,
        model: ModelInfo,
        hw: AcceleratorInfo,
        sched_config: SchedulerConfig,
        disaggregation_mode: Optional[str] = None,
    ) -> InferTimePredictor:
        # Reject unsupported clock accounting before constructing a predictor.
        cls.ignore_cpu_overhead()
        config = cls._get_raw_config()
        predictor_config = config.get("predictor", {})
        pp_kwargs = {}
        for key in ("pp_comm_ms", "decode_pp_comm_ms", "stage_weights"):
            if predictor_config.get(key) is not None:
                pp_kwargs[key] = predictor_config[key]
        raw_stage_paths = (
            predictor_config.get("prefill_stage_database_paths")
            if disaggregation_mode == "prefill"
            and predictor_config.get("prefill_stage_database_paths") is not None
            else (
                predictor_config.get("decode_stage_database_paths")
                if disaggregation_mode == "decode"
                and predictor_config.get("decode_stage_database_paths") is not None
                else predictor_config.get("stage_database_paths")
            )
        )
        resolved_stage_paths = (
            [cls.resolve_config_relative_path(path) for path in raw_stage_paths]
            if raw_stage_paths is not None
            else None
        )

        if predictor_config.get("name") == "aisimulate":
            from sglang_simulator.time_predictor.aisimulate import (
                AISimulateTimePredictor,
            )

            database_mode = predictor_config.get("database_mode", "SILICON")
            prefill_scale_factor = predictor_config.get("prefill_scale_factor", 1)
            decode_scale_factor = predictor_config.get("decode_scale_factor", 1)
            prefill_min_latency = predictor_config.get("prefill_min_latency", 0)
            workload_distribution = predictor_config.get("workload_distribution")
            enable_oom_check = predictor_config.get("enable_oom_check", False)
            estimation_mode = predictor_config.get("estimation_mode", "op_level")
            estimator_config = predictor_config.get("estimator_config")
            systems_paths = predictor_config.get("systems_paths")
            if systems_paths is not None:
                if not isinstance(systems_paths, list):
                    raise ValueError("systems_paths must be an array of directories")
                systems_paths = [_ais_path("systems_paths", p) for p in systems_paths]
            database_path = predictor_config.get("database_path")
            tune_observations = predictor_config.get("tune_observations")
            worker_type = predictor_config.get("worker_type", "aggregated")

            return AISimulateTimePredictor(
                model,
                hw=hw,
                config=sched_config,
                database_path=_ais_path("database_path", database_path)
                if database_path is not None
                else None,
                database_mode=database_mode,
                estimation_mode=estimation_mode,
                estimator_config=estimator_config,
                systems_paths=systems_paths,
                tune_observations=_ais_path("tune_observations", tune_observations)
                if tune_observations is not None
                else None,
                worker_type=worker_type,
                attention_backend=predictor_config.get("attention_backend"),
                prefill_scale_factor=prefill_scale_factor,
                decode_scale_factor=decode_scale_factor,
                prefill_min_latency=prefill_min_latency,
                workload_distribution=workload_distribution,
                enable_oom_check=enable_oom_check,
                **pp_kwargs,
            )
        elif predictor_config.get("name") == "ml":
            from sglang_simulator.time_predictor.ml import MLTimePredictor

            database_path = cls.select_ml_database_path(
                predictor_config, disaggregation_mode
            )
            return MLTimePredictor(
                model,
                hw=hw,
                config=sched_config,
                database_path=cls.resolve_config_relative_path(database_path),
                latency_scale=predictor_config.get("latency_scale", 1.0),
                prefill_scale_factor=predictor_config.get("prefill_scale_factor", 1.0),
                decode_scale_factor=predictor_config.get("decode_scale_factor", 1.0),
                decode_latency_scale=predictor_config.get("decode_latency_scale"),
                extend_step_overhead_ms=predictor_config.get(
                    "extend_step_overhead_ms", 0.0
                ),
                decode_step_overhead_ms=predictor_config.get(
                    "decode_step_overhead_ms", 0.0
                ),
                stage_database_paths=resolved_stage_paths,
                **pp_kwargs,
            )
        elif predictor_config.get("name") == "replay":
            from sglang_simulator.time_predictor.replay import ReplayTimePredictor

            return ReplayTimePredictor(
                model,
                hw=hw,
                config=sched_config,
                database_path=cls.resolve_config_relative_path(
                    predictor_config.get("database_path")
                ),
                miss_fallback_seconds=predictor_config.get(
                    "miss_fallback_seconds", 0.0
                ),
                miss_strategy=predictor_config.get("miss_strategy", "zero"),
                miss_knn_k=predictor_config.get("miss_knn_k", 3),
                latency_scale=predictor_config.get("latency_scale", 1.0),
                decode_latency_scale=predictor_config.get("decode_latency_scale"),
                extend_step_overhead_ms=predictor_config.get(
                    "extend_step_overhead_ms", 0.0
                ),
                decode_step_overhead_ms=predictor_config.get(
                    "decode_step_overhead_ms", 0.0
                ),
                stage_database_paths=resolved_stage_paths,
                **pp_kwargs,
            )
        elif predictor_config.get("name") == "linear":
            from sglang_simulator.time_predictor.linear import LinearTimePredictor

            return LinearTimePredictor(
                model,
                hw=hw,
                config=sched_config,
                base_ms=predictor_config.get("base_ms", 10.0),
                per_token_ms=predictor_config.get("per_token_ms", 0.0),
            )
        else:
            name = predictor_config.get("name")
            if name == "aiconfigurator":
                raise ValueError(
                    "The 'aiconfigurator' predictor was renamed 'aisimulate'. "
                    "Update the 'predictor.name' field in the simulator "
                    "configuration to 'aisimulate', and pair it with an "
                    "AISimulate database backend_version (the examples use "
                    "'0.5.10')."
                )
            raise ValueError(
                f"Unknown predictor name: {name}. Supported: aisimulate, ml, replay, linear"
            )
