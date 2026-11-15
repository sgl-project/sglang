import json
import os
from pathlib import Path
from typing import Optional

from sglang_simulator.simulation.manager.env import Envs
from sglang_simulator.simulation.manager.state import StateManager
from sglang_simulator.simulation.types import PlatformConfig, SchedulerConfig
from sglang_simulator.simulation.utils import (
    calc_kv_cache_cell_elems,
    calc_kv_cache_per_layer_elems,
)
from sglang_simulator.spec import AcceleratorInfo, DataType, ModelInfo
from sglang_simulator.time_predictor import InferTimePredictor
from sglang_simulator.utils import get_logger

logger = get_logger()


class ConfigManager:
    """Centralized configuration manager with caching."""

    _model_info: Optional[ModelInfo] = None
    _platform_config: Optional[PlatformConfig] = None
    _scheduler_config: Optional[SchedulerConfig] = None
    _raw_config: Optional[dict] = None
    _ignore_cpu_overhead: Optional[bool] = None
    _measured_kv_cache_bytes_per_token: Optional[float] = None

    @classmethod
    def _get_raw_config(cls) -> dict:
        if cls._raw_config is None:
            with open(Envs.config_path()) as f:
                cls._raw_config = json.load(f)
        return cls._raw_config

    @classmethod
    def resolve_config_relative_path(cls, path: str | None) -> str | None:
        """Resolve predictor assets without depending on the process cwd."""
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
        cls._measured_kv_cache_bytes_per_token = None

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
        # The configuration from the external config file has higher priority.
        external_config = cls._get_raw_config().get("scheduler", {})
        for field_name in [
            "tp_size",
            "dp_size",
            "ep_size",
            "pp_size",
            "cp_size",
            "cp_style",
            "backend_name",
            "backend_version",
            "kv_bytes_per_token_per_gpu",
            "hicache_ratio",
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
    def set_measured_kv_cache_bytes_per_token(cls, bytes_per_token: float):
        """Override the config-derived size with a modelled rank's measured bytes."""
        cls._measured_kv_cache_bytes_per_token = bytes_per_token

    @classmethod
    def get_kv_cache_bytes(cls) -> float:
        if cls._measured_kv_cache_bytes_per_token is not None:
            return cls._measured_kv_cache_bytes_per_token
        model = cls._model_info
        scheduler_config = cls._scheduler_config
        return (
            calc_kv_cache_cell_elems(
                model, scheduler_config.tp_size, scheduler_config.pp_size
            )
            * scheduler_config.kv_cache_data_type.bytes
        )

    @classmethod
    def get_kv_cache_bytes_per_layer(cls) -> float:
        model = cls._model_info
        scheduler_config = cls._scheduler_config
        if cls._measured_kv_cache_bytes_per_token is not None:
            layers = model.num_hidden_layers // scheduler_config.pp_size
            return cls._measured_kv_cache_bytes_per_token / max(layers, 1)
        return (
            calc_kv_cache_per_layer_elems(
                model, scheduler_config.tp_size, scheduler_config.pp_size
            )
            * scheduler_config.kv_cache_data_type.bytes
        )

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

    @classmethod
    def _parse_server_args(cls, server_args: dict, backend: str) -> SchedulerConfig:
        if backend == "sglang":
            return SchedulerConfig(
                tp_size=server_args.get("tp_size", 1),
                ep_size=server_args.get("ep_size", 1),
                dp_size=server_args.get("dp_size", 1),
                pp_size=server_args.get("pp_size", 1),
                cp_size=server_args.get("attn_cp_size", 1),
                cp_style=server_args.get("cp_style", "none"),
                mem_fraction_static=server_args.get("mem_fraction_static"),
                backend_name="sglang",
            )
        else:
            raise RuntimeError(f"Unsupported backend[{backend}] server args parser.")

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
        energy_config = cls._get_raw_config().get("predictor", {}).get("energy")
        if energy_config is None:
            return cls._get_time_predictor(
                model=model,
                hw=hw,
                sched_config=sched_config,
                disaggregation_mode=disaggregation_mode,
            )
        if (
            not isinstance(energy_config, dict)
            or set(energy_config) != {"calibration_path"}
            or not isinstance(energy_config["calibration_path"], str)
        ):
            raise ValueError('predictor.energy must be {"calibration_path": "<path>"}')

        from sglang_simulator.time_predictor.energy import (
            EnergyCalibration,
            EnergyPredictor,
        )

        calibration = EnergyCalibration.from_file(
            cls.resolve_config_relative_path(energy_config["calibration_path"])
        )
        return EnergyPredictor(
            inner=cls._get_time_predictor(
                model=model,
                hw=hw,
                sched_config=sched_config,
                disaggregation_mode=disaggregation_mode,
            ),
            calibration=calibration,
            clock=StateManager.get_global_clock,
        )

    @classmethod
    def _get_time_predictor(
        cls,
        model: ModelInfo,
        hw: AcceleratorInfo,
        sched_config: SchedulerConfig,
        disaggregation_mode: Optional[str],
    ) -> InferTimePredictor:
        config = cls._get_raw_config()
        predictor_config = config.get("predictor", {})
        if predictor_config.get("name") == "aisimulate":
            from sglang_simulator.time_predictor.aisimulate import (
                AISimulateTimePredictor,
            )

            database_mode = predictor_config.get("database_mode", "SILICON")
            prefill_scale_factor = predictor_config.get("prefill_scale_factor", 1)
            decode_scale_factor = predictor_config.get("decode_scale_factor", 1)
            prefill_min_latency = predictor_config.get("prefill_min_latency", 0)
            workload_distribution = predictor_config.get(
                "workload_distribution", "balanced"
            )
            enable_oom_check = predictor_config.get("enable_oom_check", False)

            return AISimulateTimePredictor(
                model,
                hw=hw,
                config=sched_config,
                database_path=cls.resolve_config_relative_path(
                    predictor_config.get("database_path")
                ),
                database_mode=database_mode,
                prefill_scale_factor=prefill_scale_factor,
                decode_scale_factor=decode_scale_factor,
                prefill_min_latency=prefill_min_latency,
                workload_distribution=workload_distribution,
                enable_oom_check=enable_oom_check,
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
                f"Unknown predictor name: {name}. Supported: aisimulate, ml, replay"
            )
