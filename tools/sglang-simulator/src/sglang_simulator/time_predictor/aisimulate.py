from functools import cached_property
from typing import Optional

import numpy as np

try:
    from aisimulate.sdk import models
    from aisimulate.sdk.backends.factory import get_backend
    from aisimulate.sdk.common import (
        CommQuantMode,
        DatabaseMode,
        FMHAQuantMode,
        GEMMQuantMode,
        KVCacheQuantMode,
        MoEQuantMode,
    )
    from aisimulate.sdk.config import ModelConfig, RuntimeConfig
    from aisimulate.sdk.inference_session import InferenceSession
    from aisimulate.sdk.perf_database import get_database, get_systems_paths
    from aisimulate.sdk.rust_engine_step import RustForwardPassPerfModel
except ModuleNotFoundError as exc:
    if exc.name not in {"aisimulate", "aisimulate.sdk"}:
        raise
    raise ModuleNotFoundError(
        "Install the AISimulate SDK with: "
        "pip install -e 'tools/sglang-simulator[aisimulate]'. "
    ) from exc

from sglang_simulator.simulation.types import (
    SchedulerConfig,
)
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.data_type import DataType
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.time_predictor.base import (
    InferTimePredictor,
    ScheduleBatch,
    ScheduleRequest,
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


def get_perf_model(
    sched_config: SchedulerConfig,
    model: ModelInfo,
    workload_distribution: str = "balanced",
) -> models.BaseModel:
    model_config = ModelConfig(
        nextn=sched_config.num_proposed_drafts,
        pp_size=sched_config.pp_size,
        tp_size=sched_config.attn_tp_size,
        moe_tp_size=sched_config.moe_tp_size,
        moe_ep_size=sched_config.ep_size,
        attention_dp_size=sched_config.attn_dp_size,
        cp_size=sched_config.cp_size,
        gemm_quant_mode=MAP_DTYPE_TO_GEMMQuantMode.get(
            sched_config.data_type, GEMMQuantMode.bfloat16
        ),
        moe_quant_mode=(
            getattr(MoEQuantMode, sched_config.moe_quant_mode_override)
            if sched_config.moe_quant_mode_override
            else MAP_DTYPE_TO_MoEQuantMode.get(
                sched_config.data_type, MoEQuantMode.bfloat16
            )
        ),
        kvcache_quant_mode=MAP_DTYPE_TO_KVCacheQuantMode.get(
            sched_config.kv_cache_data_type, KVCacheQuantMode.bfloat16
        ),
        fmha_quant_mode=(
            getattr(FMHAQuantMode, sched_config.fmha_quant_mode_override)
            if sched_config.fmha_quant_mode_override
            else MAP_DTYPE_TO_FMHAQuantMode.get(
                sched_config.kv_cache_data_type, FMHAQuantMode.bfloat16
            )
        ),
        comm_quant_mode=_resolve_comm_quant_mode(sched_config),
        workload_distribution=workload_distribution,
    )

    logger.info(f"Model config for AISimulate: {model_config}")

    return models.get_model(
        model_path=model.model_path,
        model_config=model_config,
        backend_name=sched_config.backend_name,
    )


class AISimulateTimePredictor(InferTimePredictor):
    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        database_path: Optional[str] = None,
        database_mode: DatabaseMode | str = DatabaseMode.SILICON,
        prefill_scale_factor: float = 1,
        decode_scale_factor: float = 1,
        prefill_min_latency: float = 0,
        workload_distribution: str | None = None,
        enable_oom_check: bool = False,
        **kwargs,
    ):
        super().__init__(model, hw, config, **kwargs)

        if config.attn_dp_size > 1 and workload_distribution is not None:
            raise ValueError(
                "AISimulate's attention-DP forward-pass estimator does not support "
                "workload_distribution. Omit it to use the SDK's native distribution."
            )

        self.prefill_scale_factor = prefill_scale_factor
        self.decode_scale_factor = decode_scale_factor
        self.prefill_min_latency = prefill_min_latency
        if isinstance(database_mode, str):
            database_mode = self._get_database_mode(database_mode)

        self._database_mode = database_mode
        self._systems_paths = (
            (database_path,)
            if database_path is not None
            else tuple(get_systems_paths())
        )
        database = get_database(
            system=hw.name,
            backend=config.backend_name,
            version=config.backend_version,
            systems_paths=list(self._systems_paths),
        )

        if database is None:
            raise ValueError("Failed to initialize the database.")

        database.set_default_database_mode(database_mode)
        logger.info(f"AISimulate database mode: {database_mode}")

        self._session = InferenceSession(
            model=get_perf_model(
                config,
                model,
                "balanced" if workload_distribution is None else workload_distribution,
            ),
            backend=get_backend(self.config.backend_name),
            database=database,
        )

        self.enable_oom_check = enable_oom_check
        self._is_oom = False

    def _get_database_mode(self, mode: str) -> DatabaseMode:
        return {
            "SILICON": DatabaseMode.SILICON,
            "HYBRID": DatabaseMode.HYBRID,
            "EMPIRICAL": DatabaseMode.EMPIRICAL,
            "SOL": DatabaseMode.SOL,
            "SOL_FULL": DatabaseMode.SOL_FULL,
        }.get(mode.upper(), DatabaseMode.SILICON)

    def ctx_attn_flops_ratio_with_avg(self, reqs: list[ScheduleRequest]) -> float:
        if len(reqs) == 1:
            return 1.0
        mean_past = np.mean([req.past_kv_length for req in reqs])
        mean_input = np.mean([req.extend_length for req in reqs])
        avg_flops = (mean_past + mean_past + mean_input) * mean_input / 2 * len(reqs)

        actual_flops = 0
        for req in reqs:
            actual_flops += (
                (req.past_kv_length + req.past_kv_length + req.extend_length)
                * req.extend_length
                / 2
            )

        return actual_flops / avg_flops

    def predict_infer_latency_dict(self, batch: ScheduleBatch) -> dict:
        # Returns latency details for debugging operators.
        if batch.is_decode():
            # Decode: output sequence length (osl) = 2, input sequence length (isl) = mean(past_kv_length)
            isl = int(np.mean([req.past_kv_length for req in batch.reqs]))
            runtime_config = RuntimeConfig(batch_size=batch.batch_size, isl=isl, osl=2)
            if self.enable_oom_check:
                summary = self._session.run_static(runtime_config, mode="static_gen")
                latency_dict = summary.get_generation_latency_dict()
            else:
                # faster path
                results = self._session._backend._run_static_breakdown(
                    self._session._model,
                    self._session._database,
                    runtime_config,
                    mode="static_gen",
                )
                latency_dict = results[2]
        else:
            # Prefill: output sequence length (osl) = 1, input sequence length (isl) = mean(past_kv + input), prefix = mean(past_kv)
            mean_past = np.mean([req.past_kv_length for req in batch.reqs])
            mean_input = np.mean([req.extend_length for req in batch.reqs])
            isl = int(mean_past + mean_input)
            prefix = int(mean_past)
            runtime_config = RuntimeConfig(
                batch_size=batch.batch_size, isl=isl, prefix=prefix, osl=1
            )

            seq_imbalance_correction_scale = self.ctx_attn_flops_ratio_with_avg(
                batch.reqs
            )
            if seq_imbalance_correction_scale >= 0.4:
                runtime_config = RuntimeConfig(
                    batch_size=batch.batch_size,
                    isl=isl,
                    prefix=prefix,
                    osl=1,
                    seq_imbalance_correction_scale=seq_imbalance_correction_scale,
                )
            else:
                runtime_config = RuntimeConfig(
                    batch_size=batch.batch_size, isl=isl, prefix=prefix, osl=1
                )

            if self.enable_oom_check:
                summary = self._session.run_static(runtime_config, mode="static_ctx")
                latency_dict = summary.get_context_latency_dict()
            else:
                # faster path
                results = self._session._backend._run_static_breakdown(
                    self._session._model,
                    self._session._database,
                    runtime_config,
                    mode="static_ctx",
                )
                latency_dict = results[0]
        return latency_dict

    @cached_property
    def _attn_dp_perf_model(self):
        topology = self._session._model.config
        return RustForwardPassPerfModel.best_available(
            dict(
                model=self.model.model_path,
                system=self.hw.name,
                backend=self.config.backend_name,
                backend_version=self.config.backend_version,
                worker_type="aggregated",
                nextn=self.config.num_proposed_drafts,
                estimation_mode="op_level",
                database_mode=self._database_mode.name,
                systems_paths=self._systems_paths,
                tp=topology.tp_size,
                pp=topology.pp_size,
                cp_size=topology.cp_size,
                attention_dp=topology.attention_dp_size,
                moe_tp_size=topology.moe_tp_size,
                moe_ep_size=topology.moe_ep_size,
                gemm_quant_mode=topology.gemm_quant_mode.name,
                moe_quant_mode=topology.moe_quant_mode.name,
                fmha_quant_mode=topology.fmha_quant_mode.name,
                kvcache_quant_mode=topology.kvcache_quant_mode.name,
                comm_quant_mode=topology.comm_quant_mode.name,
            )
        )

    @staticmethod
    def _build_rank_input(batch: ScheduleBatch) -> dict:
        # SGLang schedules prefill rows first, followed by decode rows.
        extend = [req.extend_length for req in batch.reqs]
        past = [req.past_kv_length for req in batch.reqs]
        n = batch.num_ctx_requests
        return {
            "scheduled_requests": {
                "num_prefill_requests": n,
                "sum_prefill_tokens": sum(extend[:n]),
                "sum_prefill_kv_tokens": sum(past[:n]),
                "num_decode_requests": len(past) - n,
                # SGLang FPM uses the decode sequence length including the new token.
                "sum_decode_kv_tokens": sum(past[n:]) + sum(extend[n:]),
                "extend_lengths": extend,
                "past_kv_lengths": past,
            }
        }

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        infer_time = sum(self.predict_infer_latency_dict(batch).values())
        return self._scaled_seconds(infer_time, batch.is_decode())

    def _split_compute_and_p2p(self, batch: ScheduleBatch) -> tuple[float, float]:
        breakdown = self.predict_infer_latency_dict(batch)
        p2p_ms = sum(v for k, v in breakdown.items() if "p2p" in k.lower())
        compute_ms = sum(breakdown.values()) - p2p_ms
        return compute_ms, p2p_ms

    def predict_stage_time(
        self, batch: ScheduleBatch, pp_rank: int = 0, pp_size: int = 1
    ) -> float:
        if pp_size <= 1:
            return self.predict_infer_time(batch)
        if batch.is_empty():
            return 0.0
        compute_ms, _ = self._split_compute_and_p2p(batch)
        weight = stage_layer_weight(
            getattr(self.model, "num_hidden_layers", None),
            pp_rank,
            pp_size,
            stage_weights=self._stage_weights,
        )
        return self._scaled_seconds(compute_ms, batch.is_decode()) * weight

    def predict_pp_comm_time(
        self,
        batch: ScheduleBatch,
        src_stage: int,
        dst_stage: int,
        pp_size: int = 1,
    ) -> float:
        if pp_size <= 1 or batch.is_empty():
            return 0.0
        override = super().predict_pp_comm_time(
            batch, src_stage=src_stage, dst_stage=dst_stage, pp_size=pp_size
        )
        if (
            override > 0.0
            or self._pp_comm_s is not None
            or self._decode_pp_comm_s is not None
        ):
            return override
        _, p2p_ms = self._split_compute_and_p2p(batch)
        if p2p_ms <= 0.0:
            return 0.0
        scale = (
            self.decode_scale_factor if batch.is_decode() else self.prefill_scale_factor
        )
        return (p2p_ms * scale) / (pp_size - 1) / 1e3

    def predict_step(self, batches: tuple[ScheduleBatch, ...]) -> float:
        if len(batches) <= 1:
            return super().predict_step(batches)
        if not any(batch.reqs for batch in batches):
            return 0.0
        infer_time = self._attn_dp_perf_model.estimate_forward_pass_time_ms(
            [self._build_rank_input(batch) for batch in batches]
        )
        if infer_time is None:
            raise ValueError(
                "AISimulate returned no forward-pass latency for this DP step"
            )
        is_decode = all(batch.is_decode() for batch in batches if batch.reqs)
        return self._scaled_seconds(infer_time, is_decode)

    def _scaled_seconds(self, infer_time: float, is_decode: bool) -> float:
        if self._is_oom:
            logger.warning("Out of memory detected during estimation.")
            infer_time = -infer_time
        if is_decode:
            infer_time *= self.decode_scale_factor
        else:
            infer_time *= self.prefill_scale_factor

        if not is_decode:
            infer_time = (
                max(infer_time, self.prefill_min_latency)
                if infer_time > 0
                else infer_time
            )

        return infer_time / 1e3
