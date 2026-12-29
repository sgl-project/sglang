from sglang_simulator.time_predictor.afd import AFDTimePredictor
from sglang_simulator.time_predictor.base import (
    InferTimePredictor,
    ScheduleBatch,
    ScheduleRequest,
)
from sglang_simulator.time_predictor.ml import MLTimePredictor
from sglang_simulator.time_predictor.replay import ReplayTimePredictor

__all__ = (
    "ScheduleRequest",
    "ScheduleBatch",
    "InferTimePredictor",
    "AFDTimePredictor",
    "AISimulateTimePredictor",
    "MLTimePredictor",
    "ReplayTimePredictor",
)


def __getattr__(name):
    if name == "AISimulateTimePredictor":
        from sglang_simulator.time_predictor.aisimulate import (
            AISimulateTimePredictor,
        )

        return AISimulateTimePredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
