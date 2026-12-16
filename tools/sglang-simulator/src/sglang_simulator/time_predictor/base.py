import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.utils import get_logger

logger = get_logger("sgl_simulator")


def stage_layer_weight(
    num_hidden_layers: Optional[int],
    pp_rank: int,
    pp_size: int,
    stage_weights: Optional[list[float]] = None,
) -> float:
    """Return the fraction of full-model compute attributed to ``pp_rank``.

    Uses explicit ``stage_weights`` when configured; otherwise matches SGLang's
    native ``get_pp_indices`` (honoring ``SGLANG_PP_LAYER_PARTITION`` and placing
    remainder layers on the last ``remainder`` stages), and falls back to
    ``1 / pp_size`` when layer count is unknown.
    """
    if pp_size <= 1:
        return 1.0
    if not 0 <= pp_rank < pp_size:
        raise ValueError(f"Invalid pp_rank={pp_rank} for pp_size={pp_size}")
    if stage_weights is not None:
        if len(stage_weights) != pp_size:
            raise ValueError(
                f"stage_weights length {len(stage_weights)} != pp_size {pp_size}"
            )
        weights = [float(w) for w in stage_weights]
        if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(f"Invalid stage_weights: {stage_weights}")
        return weights[pp_rank] / sum(weights)
    if num_hidden_layers and num_hidden_layers > 0:
        partition_list_str = os.getenv("SGLANG_PP_LAYER_PARTITION", None)
        if partition_list_str is not None:
            try:
                partitions = [int(layer) for layer in partition_list_str.split(",")]
            except ValueError as err:
                raise ValueError(
                    f"Invalid partition string: {partition_list_str}"
                ) from err
            if len(partitions) != pp_size:
                raise ValueError(f"{len(partitions)=} does not match {pp_size=}.")
            if sum(partitions) != num_hidden_layers:
                raise ValueError(
                    f"{sum(partitions)=} does not match {num_hidden_layers=}."
                )
            return partitions[pp_rank] / num_hidden_layers
        layers_per_stage = num_hidden_layers // pp_size
        remainder = num_hidden_layers % pp_size
        stage_layers = layers_per_stage + (1 if pp_rank >= pp_size - remainder else 0)
        return stage_layers / num_hidden_layers
    return 1.0 / pp_size


@dataclass
class ScheduleRequest:
    extend_length: int = 0
    past_kv_length: int = 0


@dataclass
class ScheduleBatch:
    reqs: list[ScheduleRequest] = field(default_factory=list)
    # A cached or chunked prefill can have exactly one query token.
    prefill: bool | None = None

    prefill_count: int | None = None

    def __repr__(self) -> str:
        return f"batch_size={len(self.reqs)},reqs={[(req.extend_length, req.past_kv_length) for req in self.reqs]}"

    def __eq__(self, batch: "ScheduleBatch"):
        if not isinstance(batch, ScheduleBatch):
            return NotImplemented
        if self.batch_size != batch.batch_size:
            return False

        req1, req2 = [], []
        for idx in range(self.batch_size):
            req1.append((self.reqs[idx].extend_length, self.reqs[idx].past_kv_length))
            req2.append((batch.reqs[idx].extend_length, batch.reqs[idx].past_kv_length))

        return sorted(req1) == sorted(req2)

    def request_info(self) -> list[list[int, int]]:
        # The request information organized in the format `(input_len, past_kv_len)`
        return [[req.extend_length, req.past_kv_length] for req in self.reqs]

    @property
    def num_context_tokens(self) -> int:
        return sum(req.extend_length for req in self.reqs)

    @property
    def total_past_kv_length(self) -> int:
        return sum(req.past_kv_length for req in self.reqs)

    @property
    def batch_size(self) -> int:
        return len(self.reqs)

    def is_empty(self) -> bool:
        return len(self.reqs) == 0

    @property
    def forward_mode(self) -> str:
        """Phase of the prepared predictor inputs recorded for this step."""
        if not self.reqs:
            return "idle"
        if self.num_ctx_requests == 0:
            return "decode"
        if self.num_ctx_requests == self.batch_size:
            return "extend"
        return "mixed"

    def is_prefill(self) -> bool:
        return not self.is_decode()

    def is_decode(self) -> bool:
        if self.prefill_count is not None:
            return self.prefill_count == 0
        if self.prefill is not None:
            return not self.prefill
        for req in self.reqs:
            if req.extend_length > 1:
                return False
        return True

    @property
    def num_ctx_requests(self) -> int:
        if self.prefill_count is not None:
            return self.prefill_count
        return self.batch_size if self.is_prefill() else 0

    @property
    def num_gen_requests(self) -> int:
        return self.batch_size - self.num_ctx_requests


class InferTimePredictor(ABC):
    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        *args,
        pp_comm_ms: Optional[float] = None,
        decode_pp_comm_ms: Optional[float] = None,
        stage_weights: Optional[list[float]] = None,
        **kwargs,
    ):
        self.model: ModelInfo = model
        self.hw: AcceleratorInfo = hw
        self.config: SchedulerConfig = config
        if pp_comm_ms is not None:
            pp_comm_ms_f = float(pp_comm_ms)
            if not math.isfinite(pp_comm_ms_f) or pp_comm_ms_f < 0:
                raise ValueError(f"Invalid pp_comm_ms: {pp_comm_ms}")
            self._pp_comm_s: Optional[float] = pp_comm_ms_f / 1e3
        else:
            self._pp_comm_s = None
        if decode_pp_comm_ms is not None:
            decode_pp_comm_ms_f = float(decode_pp_comm_ms)
            if not math.isfinite(decode_pp_comm_ms_f) or decode_pp_comm_ms_f < 0:
                raise ValueError(f"Invalid decode_pp_comm_ms: {decode_pp_comm_ms}")
            self._decode_pp_comm_s: Optional[float] = decode_pp_comm_ms_f / 1e3
        else:
            self._decode_pp_comm_s = None
        if stage_weights is not None:
            stage_layer_weight(
                getattr(model, "num_hidden_layers", None),
                0,
                max(int(getattr(config, "pp_size", 1) or 1), 1),
                stage_weights=stage_weights,
            )
            self._stage_weights: Optional[list[float]] = [
                float(w) for w in stage_weights
            ]
        else:
            self._stage_weights = None

    @abstractmethod
    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        # Return the inference time in seconds. Return a negative value if an exception occurs (e.g., out of memory).
        pass

    def predict_step(self, batches: tuple[ScheduleBatch, ...]) -> float:
        """Predict one forward from local batches in attention-DP rank order."""
        duration = 0.0
        for batch in batches:
            if not batch.is_empty():
                local = float(self.predict_infer_time(batch))
                if not math.isfinite(local) or local < 0:
                    raise ValueError(f"Invalid predicted latency {local} for {batch}")
                duration = max(duration, local)
        return duration

    def predict_stage_time(
        self, batch: ScheduleBatch, pp_rank: int = 0, pp_size: int = 1
    ) -> float:
        """Predict forward latency in seconds for one pipeline stage."""
        if pp_size <= 1:
            return self.predict_infer_time(batch)
        if batch.is_empty():
            return 0.0
        full_time = float(self.predict_infer_time(batch))
        weight = stage_layer_weight(
            getattr(self.model, "num_hidden_layers", None),
            pp_rank,
            pp_size,
            stage_weights=self._stage_weights,
        )
        return full_time * weight

    def predict_stage_step(
        self,
        batches: tuple[ScheduleBatch, ...],
        *,
        pp_rank: int = 0,
        pp_size: int = 1,
    ) -> float:
        """Predict one pipeline stage across attention-DP rank batches."""
        if pp_size <= 1:
            return self.predict_step(batches)
        if len(batches) == 1:
            return self.predict_stage_time(batches[0], pp_rank=pp_rank, pp_size=pp_size)
        duration = 0.0
        for batch in batches:
            if not batch.is_empty():
                local = float(
                    self.predict_stage_time(batch, pp_rank=pp_rank, pp_size=pp_size)
                )
                if not math.isfinite(local) or local < 0:
                    raise ValueError(f"Invalid stage latency {local} for {batch}")
                duration = max(duration, local)
        return duration

    def predict_pp_comm_time(
        self,
        batch: ScheduleBatch,
        src_stage: int,
        dst_stage: int,
        pp_size: int = 1,
    ) -> float:
        """Predict inter-stage P2P activation transfer latency in seconds."""
        if pp_size <= 1 or batch.is_empty():
            return 0.0
        if batch.is_decode() and self._decode_pp_comm_s is not None:
            return self._decode_pp_comm_s
        return self._pp_comm_s if self._pp_comm_s is not None else 0.0

    def get_metrics(self) -> dict:
        """Return predictor-specific metrics for the current profile interval."""
        return {}

    def get_stage_metrics(self, pp_rank: int) -> dict:
        """Return predictor metrics attributed to a single PP stage."""
        del pp_rank
        return self.get_metrics()

    def reset_metrics(self) -> None:
        """Reset predictor-specific metrics after a profile flush."""
        return None
