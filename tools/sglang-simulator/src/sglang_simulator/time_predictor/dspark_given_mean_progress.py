"""Speculative-decoding progress from a given mean accepted length.

The mean is workload information that the configuration gives, not a prediction of
acceptance. It specifies neither a distribution nor correlations between requests, so
this law uses the two whole numbers around the mean and one draw per decode event.
"""

import hashlib
from fractions import Fraction

from sglang_simulator.simulation.sglang.dspark import DSparkProgress
from sglang_simulator.time_predictor.dspark_golden_progress import (
    SourceGoldenDSparkProgress,
    _canonical,
    _require,
)


class GivenMeanDSparkProgress(SourceGoldenDSparkProgress):
    """Every request of a decode event commits the same number of tokens.

    The number is the whole number below ``mean_acceptance``, or the one above it with
    the probability that keeps the mean. The mean and ``model_seed`` seed the draws, so
    one configuration always draws the same progress.
    """

    def __init__(self, source_policy, *, model_seed, mean_acceptance):
        super().__init__(source_policy, model_seed=model_seed)
        _require(
            type(mean_acceptance) in (int, float) and 1 <= mean_acceptance <= 6,
            "mean_acceptance must be a number from 1 to 6",
        )
        # The decimal the configuration wrote, as an exact fraction.
        self.mean = Fraction(str(mean_acceptance))
        self.lower = self.mean.numerator // self.mean.denominator
        self.upper_probability = self.mean - self.lower
        self.identity = {
            "law": "given_mean_acceptance",
            "algorithm": "sha256_event_adjacent_integers_shared_draw_v1",
            "model_seed": model_seed,
            "mean_acceptance": str(self.mean),
        }
        self.model_ref = (
            "sha256:" + hashlib.sha256(_canonical(self.identity).encode()).hexdigest()
        )

    def predict_progress(self, step):
        self._validate_step(step)
        event = {"model_ref": self.model_ref, "forward_id": step.forward_id}
        draw = int.from_bytes(
            hashlib.sha256(_canonical(event).encode()).digest(), "big"
        )
        committed = self.lower + (Fraction(draw, 2**256) < self.upper_probability)
        return DSparkProgress(
            step.forward_id,
            tuple((request.rid, committed) for request in step.requests),
            self.model_ref,
        ).validate_for(step)
