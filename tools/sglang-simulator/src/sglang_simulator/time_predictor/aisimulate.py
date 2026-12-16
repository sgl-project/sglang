import json
import os
from functools import lru_cache
from pathlib import Path

try:
    try:
        from aisimulate.sdk import models
    except ModuleNotFoundError as exc:
        if exc.name not in {"aisimulate", "aisimulate.sdk"}:
            raise
        from aisim_core.sdk import models
        from aisim_core.sdk.common import (
            CommQuantMode,
            DatabaseMode,
            FMHAQuantMode,
            GEMMQuantMode,
            KVCacheQuantMode,
            MoEQuantMode,
        )
        from aisim_core.sdk.config import ModelConfig
        from aisim_core.sdk.perf_database import get_systems_paths
        from aisim_core.sdk.rust_engine_step import RustForwardPassPerfModel
    else:
        from aisimulate.sdk.common import (
            CommQuantMode,
            DatabaseMode,
            FMHAQuantMode,
            GEMMQuantMode,
            KVCacheQuantMode,
            MoEQuantMode,
        )
        from aisimulate.sdk.config import ModelConfig
        from aisimulate.sdk.perf_database import get_systems_paths
        from aisimulate_core.sdk import RustForwardPassPerfModel
except ModuleNotFoundError as exc:
    if exc.name not in {
        "aisimulate_core",
        "aisimulate_core.sdk",
        "aisim_core",
        "aisim_core.sdk",
    }:
        raise
    raise ModuleNotFoundError(
        "Install the AISimulate SDK with: "
        "pip install -e 'tools/sglang-simulator[aisimulate]'. "
        "For Replay or ML without automatic KV-cache memory estimation, "
        "set --max-total-tokens explicitly."
    ) from exc

from sglang_simulator.simulation.sglang.batch_snapshot import batch_to_fpm_metrics
from sglang_simulator.simulation.types import (
    SchedulerConfig,
)
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.data_type import DataType
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.time_predictor.base import (
    InferTimePredictor,
    ScheduleBatch,
    stage_layer_weight,
)
from sglang_simulator.utils import get_logger

# Map the common data types to AISimulate data types.
MAP_DTYPE_TO_GEMMQuantMode = {
    DataType.FP16: GEMMQuantMode.bfloat16,
    DataType.BF16: GEMMQuantMode.bfloat16,
    DataType.FP8: GEMMQuantMode.fp8_block,
    DataType.INT8: GEMMQuantMode.int8_wo,
    DataType.FP4: GEMMQuantMode.nvfp4,
    DataType.INT4: GEMMQuantMode.int4_wo,
    DataType.FP16_TENSOR: GEMMQuantMode.bfloat16,
    DataType.BF16_TENSOR: GEMMQuantMode.bfloat16,
    DataType.FP8_TENSOR: GEMMQuantMode.fp8,
    DataType.INT8_TENSOR: GEMMQuantMode.int8_wo,
    DataType.FP4_TENSOR: GEMMQuantMode.nvfp4,
    DataType.INT4_TENSOR: GEMMQuantMode.int4_wo,
}

MAP_DTYPE_TO_KVCacheQuantMode = {
    DataType.FP16: KVCacheQuantMode.bfloat16,
    DataType.BF16: KVCacheQuantMode.bfloat16,
    DataType.FP8: KVCacheQuantMode.fp8,
    DataType.INT8: KVCacheQuantMode.int8,
}

MAP_DTYPE_TO_FMHAQuantMode = {
    DataType.FP16: FMHAQuantMode.bfloat16,
    DataType.BF16: FMHAQuantMode.bfloat16,
    DataType.FP8: FMHAQuantMode.fp8,
}

MAP_DTYPE_TO_MoEQuantMode = {
    DataType.FP16: MoEQuantMode.bfloat16,
    DataType.BF16: MoEQuantMode.bfloat16,
    DataType.FP8: MoEQuantMode.fp8_block,
    DataType.INT8: MoEQuantMode.fp8,
    DataType.FP4: MoEQuantMode.nvfp4,
    DataType.INT4: MoEQuantMode.int4_wo,
}

MAP_DTYPE_TO_CommQuantMode = {
    DataType.FP16: CommQuantMode.half,
    DataType.BF16: CommQuantMode.half,
    DataType.FP8: CommQuantMode.fp8,
    DataType.INT8: CommQuantMode.int8,
}


logger = get_logger("sgl_simulator")


def _resolve_comm_quant_mode(sched_config: SchedulerConfig) -> CommQuantMode:
    if sched_config.comm_quant_mode_override:
        return getattr(CommQuantMode, sched_config.comm_quant_mode_override)

    if sched_config.data_type is None:
        return CommQuantMode.half

    try:
        return MAP_DTYPE_TO_CommQuantMode[sched_config.data_type]
    except KeyError:
        raise ValueError(
            "AISimulate has no communication quantization mapping for "
            f"model data type {sched_config.data_type.value}. Set "
            "comm_quant_mode_override explicitly to half, int8, or fp8."
        ) from None


def get_quant_modes(config: SchedulerConfig, *, native: bool = False) -> dict:
    """One deployment mapping for memory sizing and forward-pass prediction.

    The memory-sizing caller retains the permissive historical defaults; the
    predictor refuses the FP16->BF16 / INT8-MoE->FP8 approximations instead of
    silently estimating the wrong deployment.
    """
    dtype, kv = config.data_type, config.kv_cache_data_type
    if native:
        kv = kv or dtype
        if dtype is None or kv is None:
            raise ValueError("AISimulate needs resolved model and KV dtypes")
        if dtype.name.startswith("FP16") or kv.name.startswith("FP16"):
            raise ValueError(
                "The AIS SDK has no faithful FP16 quantization mode; this "
                "bridge refuses instead of silently approximating FP16 as "
                "BF16 the way the old static path did"
            )
        if dtype.name.startswith("INT8") and not config.moe_quant_mode_override:
            raise ValueError(
                "This bridge does not infer an INT8 deployment's MoE recipe: "
                "declare moe_quant_mode_override explicitly. Declaring it "
                "does not guarantee an estimate — KV/FMHA mappings and the "
                "systems profile must still match the deployment"
            )
        # Tensor-level cache/attention representations use the same SDK modes.
        kv = DataType[kv.name.removesuffix("_TENSOR")]
    specs = (
        ("gemm", dtype, MAP_DTYPE_TO_GEMMQuantMode, GEMMQuantMode, None),
        (
            "moe",
            dtype,
            MAP_DTYPE_TO_MoEQuantMode,
            MoEQuantMode,
            config.moe_quant_mode_override,
        ),
        ("kvcache", kv, MAP_DTYPE_TO_KVCacheQuantMode, KVCacheQuantMode, None),
        (
            "fmha",
            kv,
            MAP_DTYPE_TO_FMHAQuantMode,
            FMHAQuantMode,
            config.fmha_quant_mode_override,
        ),
    )
    result = {}
    for name, value, mapping, enum, override in specs:
        if native and not override and value not in mapping:
            raise ValueError(f"No faithful {name} mapping for {value}")
        result[name + "_quant_mode"] = (
            getattr(enum, override) if override else mapping.get(value, enum.bfloat16)
        )
    result["comm_quant_mode"] = _resolve_comm_quant_mode(config)
    return result


def get_perf_model(
    sched_config: SchedulerConfig,
    model: ModelInfo,
    workload_distribution: str = "balanced",
) -> models.BaseModel:
    """Op-level model used for memory/weight estimation, not latency."""
    model_config = ModelConfig(
        pp_size=sched_config.pp_size,
        tp_size=sched_config.attn_tp_size,
        moe_tp_size=sched_config.moe_tp_size,
        moe_ep_size=sched_config.ep_size,
        attention_dp_size=sched_config.attn_dp_size,
        cp_size=sched_config.cp_size,
        dcp_size=sched_config.dcp_size if sched_config.dcp_size > 1 else None,
        nextn=sched_config.num_proposed_drafts,
        **get_quant_modes(sched_config),
        workload_distribution=workload_distribution,
    )

    logger.info(f"Model config for AISimulate: {model_config}")

    return models.get_model(
        model_path=model.model_path,
        model_config=model_config,
        backend_name=sched_config.backend_name,
    )


# Retain the static path's lower bound for applying the correction.
_IMBALANCE_MIN_RATIO = 0.4


def _prefill_imbalance_ratio(scheduled_requests: dict) -> float:
    """Only the first n rows of batch_to_fpm_metrics are prefill work."""
    n = scheduled_requests["num_prefill_requests"]
    if n <= 1:
        return 1.0
    total_new = scheduled_requests["sum_prefill_tokens"]
    if not total_new:
        return 1.0
    total_past = scheduled_requests["sum_prefill_kv_tokens"]
    extends = scheduled_requests["extend_lengths"]
    pasts = scheduled_requests["past_kv_lengths"]
    num = sum(extends[i] * (2 * pasts[i] + extends[i]) for i in range(n))
    return num / (total_new * (2 * total_past + total_new) / n)


class AISimulateTimePredictor(InferTimePredictor):
    """Latency predictor on the SDK's ForwardPass estimator for every mode."""

    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        database_path: str | None = None,
        database_mode: DatabaseMode | str = DatabaseMode.SILICON,
        prefill_scale_factor: float = 1,
        decode_scale_factor: float = 1,
        prefill_min_latency: float = 0,
        workload_distribution: str | None = None,
        enable_oom_check: bool = False,
        *,
        estimation_mode: str = "op_level",
        estimator_config: dict | None = None,
        systems_paths: list[str] | None = None,
        tune_observations: str | None = None,
        worker_type: str = "aggregated",
        attention_backend: str | None = None,
        **kwargs,
    ):
        super().__init__(model, hw, config, **kwargs)
        if workload_distribution is not None:
            raise ValueError(
                "workload_distribution cannot be set on the AIS ForwardPass estimator"
            )

        self.prefill_scale_factor = prefill_scale_factor
        self.decode_scale_factor = decode_scale_factor
        # Millisecond floor on the (scaled) prefill estimate, matching the
        # historical static path's units.
        self.prefill_min_latency = prefill_min_latency
        if enable_oom_check:
            raise ValueError(
                "enable_oom_check=True has no ForwardPass equivalent: this "
                "adapter neither runs the old InferenceSession memory "
                "summaries nor propagates an OOM state. Device memory is "
                "sized separately via get_perf_model; pass False or omit it."
            )
        if database_path is not None:
            if systems_paths is not None:
                raise ValueError(
                    "Set either database_path (legacy single systems root, "
                    "mapped to systems_paths=[path]) or systems_paths, not both"
                )
            systems_paths = [database_path]

        if estimator_config is None:
            estimator_config = {}
        if not isinstance(estimator_config, dict):
            raise ValueError("estimator_config must be a JSON object or omitted")
        # The SDK enables correction implicitly; this predictor stays
        # uncorrected unless correction.enabled is set explicitly. Explicit
        # values — including null or a non-dict — are left for the SDK to
        # reject rather than masked as false.
        if "correction" not in estimator_config:
            estimator_config = {**estimator_config, "correction": {"enabled": False}}
        else:
            correction = estimator_config["correction"]
            if isinstance(correction, dict) and "enabled" not in correction:
                estimator_config = {
                    **estimator_config,
                    "correction": {**correction, "enabled": False},
                }

        if systems_paths is None:
            roots = os.environ.get("AISIM_SYSTEMS_PATH") or os.environ.get(
                "AICONFIGURATOR_SYSTEMS_PATH"
            )
            systems_paths = (
                [p for p in roots.split(os.pathsep) if p]
                if roots
                else list(get_systems_paths())
            )
        fpm_config = dict(
            model=model.model_path,
            system=hw.name,
            backend=config.backend_name,
            backend_version=config.backend_version,
            worker_type=worker_type,
            nextn=config.num_proposed_drafts,
            estimation_mode=estimation_mode,
            database_mode=database_mode.name
            if isinstance(database_mode, DatabaseMode)
            else str(database_mode).upper(),
            systems_paths=systems_paths,
            estimator_config=estimator_config,
            fallback_policy="deny",
            tp=config.attn_tp_size,
            pp=config.pp_size,
            attention_dp=config.attn_dp_size,
            moe_tp_size=config.moe_tp_size,
            moe_ep_size=config.ep_size,
            **{k: v.name for k, v in get_quant_modes(config, native=True).items()},
        )
        if config.cp_size > 1:
            fpm_config["cp_size"] = config.cp_size
        if config.dcp_size > 1:
            fpm_config["dcp"] = config.dcp_size
        if attention_backend:
            fpm_config["attention_backend"] = attention_backend
        self._fpm = RustForwardPassPerfModel.best_available(fpm_config)
        try:
            if tune_observations is not None:
                self._fpm.tune_with_fpms(
                    json.loads(Path(tune_observations).read_text())
                )
            diagnostics = self._fpm.diagnostics()
            provenance = diagnostics["provenance"]
            self._fpm_mode = provenance["selected_estimation_mode"]
            estimator = provenance["config"].get("estimator_config") or {}
            self._correction_enabled = (estimator.get("correction") or {}).get(
                "enabled"
            ) is True
            # A stage and its hop query the same static shape. Only cache the
            # last shape on this engine, never a mutable batch or fitted latency.
            self._static_phase = lru_cache(maxsize=1)(
                self._fpm.static_phase_diagnostics
            )
        except Exception:
            self._fpm.close()
            raise
        logger.info("AISimulate: %s", diagnostics)

    def close(self) -> None:
        if self._fpm is not None:
            del self._static_phase
            self._fpm.close()
            self._fpm = None

    def get_metrics(self) -> dict:
        return self._fpm.diagnostics()

    def get_stage_metrics(self, pp_rank: int) -> dict:
        # The diagnostics describe the whole model. Don't forward them with
        # every microbatch. PP0 reads them at the end of the profile.
        return {}

    def _context_attention_delta_ms(
        self, scheduled_requests: dict, ratio: float
    ) -> float:
        """Return the legacy delta at the SDK's pure or mixed attention shape.

        Pure prefill uses separate integer means. Mixed attention uses ceil(E/q)
        requests with q=max(E//n, 1). Only ordinary context_attention is adjusted."""
        n = int(scheduled_requests.get("num_prefill_requests", 0) or 0)
        total_new = int(scheduled_requests.get("sum_prefill_tokens", 0) or 0)
        total_past = int(scheduled_requests.get("sum_prefill_kv_tokens", 0) or 0)
        if n <= 0:
            return 0.0
        if int(scheduled_requests.get("num_decode_requests", 0) or 0):
            per_req_new = max(total_new // n, 1)
            attention_bs = max((total_new + per_req_new - 1) // per_req_new, 1)
            scale = max((per_req_new + total_new - 1) // max(total_new, 1), 1)
        else:
            per_req_new = total_new // n
            attention_bs, scale = n, 1
        per_req_past = total_past // n
        entries = self._static_phase(
            batch_size=attention_bs,
            context_length=per_req_new + per_req_past,
            prefix=per_req_past,
            prefill=True,
        )
        attention_ms = sum(
            entry.get("latency_ms") or 0.0
            for entry in entries
            if entry["name"] == "context_attention"
        )
        return (ratio - 1.0) * attention_ms / scale if attention_ms else 0.0

    def _estimate_ms(self, metrics) -> float:
        latency = self._fpm.estimate_forward_pass_time_ms(metrics)
        if latency is None:
            raise RuntimeError(
                "AISimulate has no ready estimate for this workload; provide matching calibration observations"
            )
        return latency

    def _forward_ms(self, batch: ScheduleBatch) -> float:
        metrics = batch_to_fpm_metrics(batch)
        latency = self._estimate_ms(metrics)
        # SDK correction and local imbalance adjustment are mutually
        # exclusive, even when the SDK is untuned or its factor is 1.
        if self._fpm_mode == "op_level" and not self._correction_enabled:
            scheduled = metrics["scheduled_requests"]
            ratio = _prefill_imbalance_ratio(scheduled)
            if ratio != 1.0 and ratio >= _IMBALANCE_MIN_RATIO:
                latency += self._context_attention_delta_ms(scheduled, ratio)
        return latency

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        if batch.is_empty():
            return 0.0
        pp_size = self.config.pp_size
        if pp_size > 1:
            compute = self._pp_compute_seconds(batch)
            hop = self.predict_pp_comm_time(batch, 0, 1, pp_size)
            return compute + (pp_size - 1) * hop
        return self._scaled_seconds(self._forward_ms(batch), batch.is_decode())

    def predict_infer_latency_dict(self, batch: ScheduleBatch) -> dict:
        """Per-operator op-level debug evidence in milliseconds.

        Reuses the same ForwardPass estimator via static_phase_diagnostics:
        no second estimator, no InferenceSession. The values are the SDK's
        raw static evidence at its internal even shape (floored per-request
        averages — the shape the estimate itself uses), before learned
        correction and before the imbalance delta and post-processing.
        Pure extend/decode snapshots only; mixed steps have no honest
        per-op decomposition and are rejected.
        """
        if 0 < batch.num_ctx_requests < batch.batch_size:
            raise ValueError(
                "Per-operator latency requires a pure extend or decode snapshot"
            )
        if batch.batch_size < 1:
            raise ValueError("Per-operator latency requires a non-empty snapshot")
        size = batch.batch_size
        total_new = sum(r.extend_length for r in batch.reqs)
        total_past = sum(r.past_kv_length for r in batch.reqs)
        if batch.is_prefill():
            per_req_past = total_past // size
            entries = self._static_phase(
                batch_size=size,
                context_length=total_new // size + per_req_past,
                prefix=per_req_past,
                prefill=True,
            )
        else:
            # The SDK evaluates one decode step at context_length + 1; the
            # snapshot's prior KV already excludes the current query token.
            entries = self._static_phase(
                batch_size=size,
                context_length=total_past // size,
                prefill=False,
            )
        # The SDK list can repeat an operator name (e.g. per layer); the
        # debug dict keeps one entry per name, summing its latency_ms.
        ops: dict = {}
        for entry in entries:
            ops[entry["name"]] = ops.get(entry["name"], 0.0) + entry["latency_ms"]
        return ops

    def predict_step(self, batches: tuple[ScheduleBatch, ...]) -> float:
        if len(batches) <= 1:
            return super().predict_step(batches)
        active = [batch for batch in batches if not batch.is_empty()]
        if not active:
            return 0.0
        # Preserve empty lanes. The SDK estimates the synchronized step once.
        latency = self._estimate_ms([batch_to_fpm_metrics(batch) for batch in batches])
        return self._scaled_seconds(latency, all(batch.is_decode() for batch in active))

    def predict_stage_step(self, batches, *, pp_rank=0, pp_size=1):
        if pp_size <= 1 or len(batches) <= 1:
            return super().predict_stage_step(batches, pp_rank=pp_rank, pp_size=pp_size)
        weight = stage_layer_weight(
            getattr(self.model, "num_hidden_layers", None),
            pp_rank,
            pp_size,
            stage_weights=self._stage_weights,
        )
        return self.predict_step(batches) * weight

    def _embedded_p2p_ms(self, batch):
        # A whole-forward fit or a mixed step has no independent hop breakdown.
        if (
            self._fpm_mode != "op_level"
            or self._correction_enabled
            or self.config.attn_dp_size > 1
            or 0 < batch.num_ctx_requests < batch.batch_size
        ):
            return 0.0
        ops = self.predict_infer_latency_dict(batch)
        return sum(value for name, value in ops.items() if "p2p" in name.lower())

    def _pp_compute_seconds(self, batch: ScheduleBatch) -> float:
        # Strip embedded communication before scaling and flooring compute.
        compute_ms = max(self._forward_ms(batch) - self._embedded_p2p_ms(batch), 0.0)
        return self._scaled_seconds(compute_ms, batch.is_decode())

    def predict_stage_time(self, batch, pp_rank=0, pp_size=1):
        if pp_size <= 1 or batch.is_empty():
            return super().predict_stage_time(batch, pp_rank, pp_size)
        weight = stage_layer_weight(
            getattr(self.model, "num_hidden_layers", None),
            pp_rank,
            pp_size,
            stage_weights=self._stage_weights,
        )
        return self._pp_compute_seconds(batch) * weight

    def predict_pp_comm_time(self, batch, src_stage, dst_stage, pp_size=1):
        if pp_size <= 1 or batch.is_empty():
            return 0.0
        if self._pp_comm_s is not None or (
            batch.is_decode() and self._decode_pp_comm_s is not None
        ):
            return super().predict_pp_comm_time(batch, src_stage, dst_stage, pp_size)
        scale = (
            self.decode_scale_factor if batch.is_decode() else self.prefill_scale_factor
        )
        return self._embedded_p2p_ms(batch) * scale / (1000 * (pp_size - 1))

    def _scaled_seconds(self, infer_time: float, is_decode: bool) -> float:
        infer_time *= (
            self.decode_scale_factor if is_decode else self.prefill_scale_factor
        )
        if not is_decode and infer_time > 0:
            infer_time = max(infer_time, self.prefill_min_latency)
        return infer_time / 1e3
