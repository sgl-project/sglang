"""Linear step-time prediction for simulator debugging."""

import math

from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.time_predictor.base import InferTimePredictor, ScheduleBatch


class LinearTimePredictor(InferTimePredictor):
    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        *,
        base_ms: float = 10.0,
        per_token_ms: float = 0.0,
        pp_comm_ms: float | None = None,
        decode_pp_comm_ms: float | None = None,
        stage_weights: list[float] | None = None,
    ):
        super().__init__(
            model,
            hw,
            config,
            pp_comm_ms=pp_comm_ms,
            decode_pp_comm_ms=decode_pp_comm_ms,
            stage_weights=stage_weights,
        )
        for name, value in (("base_ms", base_ms), ("per_token_ms", per_token_ms)):
            try:
                valid = (
                    type(value) in (int, float) and math.isfinite(value) and value >= 0
                )
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"{name} must be a finite nonnegative number")
        self.base_s = base_ms / 1000
        self.per_token_s = per_token_ms / 1000

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        if batch.is_empty():
            return 0.0
        return self.base_s + self.per_token_s * batch.num_context_tokens
