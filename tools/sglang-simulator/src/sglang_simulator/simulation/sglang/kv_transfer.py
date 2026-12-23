"""KV transfer time per wave: ``alpha + bytes / bandwidth`` plus a sampled excursion.

The coefficients come from explicit ``kv_transfer_config`` keys, or from a named
profile in the ``network_profiles`` JSON file; explicit keys override a profile.
"""

import hashlib
import json
import math
import random
from bisect import bisect_right


def load_network_profiles(source) -> dict:
    """Profiles by name, from a JSON file path or an inline mapping."""
    if source is None:
        return {}
    if isinstance(source, dict):
        profiles = source
    else:
        with open(source, encoding="utf-8") as f:
            profiles = json.load(f)
    if not isinstance(profiles, dict) or not all(
        isinstance(profile, dict) for profile in profiles.values()
    ):
        raise ValueError(
            "kv_transfer_config.network_profiles must map each network name to "
            "a profile object."
        )
    return profiles


def resolve_transfer_config(config: dict) -> dict:
    network = config.get("network")
    if network is None:
        return config
    profiles = load_network_profiles(config.get("network_profiles"))
    if network not in profiles:
        available = ", ".join(sorted(profiles)) or "none, set network_profiles"
        raise ValueError(
            f"Unknown kv_transfer_config.network {network!r}. Available: {available}."
        )
    return {**profiles[network], **config}


def _cumulative(pmf: dict) -> list:
    """Turn {value: probability} into a sorted, normalised CDF."""
    items = sorted((float(value), float(prob)) for value, prob in pmf.items())
    total = sum(prob for _, prob in items)
    if (
        not math.isfinite(total)
        or total <= 0
        or any(
            not math.isfinite(value) or value < 0 or prob < 0 for value, prob in items
        )
    ):
        raise ValueError(
            "excursion magnitude_s must have finite non-negative values and weights with a positive finite sum"
        )
    cdf, running = [], 0.0
    for value, prob in items:
        running += prob / total
        cdf.append((value, running))
    return cdf


class _ExcursionBand:
    def __init__(self, config: dict):
        if "probability" not in config or "magnitude_s" not in config:
            raise ValueError(
                "Each kv_transfer_config.excursion band needs a `probability` "
                "and a `magnitude_s` distribution."
            )
        self.max_bytes = float(config.get("max_bytes", float("inf")))
        if math.isnan(self.max_bytes) or self.max_bytes <= 0:
            raise ValueError("Excursion max_bytes must be positive")
        self.probability = float(config["probability"])
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("Excursion probability must be between 0 and 1")
        self.cdf = _cumulative(config["magnitude_s"])


class _ExcursionModel:
    """Delay above the alpha-beta line, drawn per size band.

    Each request draws from its own stream seeded by ``(seed, req_id)``, so a run
    is reproducible regardless of the order waves are scheduled in.
    """

    def __init__(self, config: dict, seed: int):
        if not config.get("bands"):
            raise ValueError(
                "kv_transfer_config.excursion needs a non-empty `bands` list."
            )
        self.bands = sorted(
            (_ExcursionBand(band) for band in config["bands"]),
            key=lambda band: band.max_bytes,
        )
        self.seed = seed
        self._req_rngs: dict[str, random.Random] = {}
        # Fitted distributions are dominated by first waves; this scales later
        # waves to their measured mean.
        self.later_wave_exc_scale = float(config.get("later_wave_exc_scale", 1.0))
        if (
            not math.isfinite(self.later_wave_exc_scale)
            or self.later_wave_exc_scale < 0
        ):
            raise ValueError("later_wave_exc_scale must be finite and non-negative")
        if any(
            not math.isfinite(band.cdf[-1][0] * self.later_wave_exc_scale)
            for band in self.bands
        ):
            raise ValueError("later_wave_exc_scale overflows the excursion magnitude_s")

    def sample(self, nbytes: int, req_id: str, wave_index: int) -> float:
        rng = self._req_rngs.get(req_id)
        if rng is None:
            digest = hashlib.sha256(f"{self.seed}:{req_id}".encode()).digest()
            rng = self._req_rngs[req_id] = random.Random(
                int.from_bytes(digest[:8], "big")
            )
        band = next((b for b in self.bands if nbytes < b.max_bytes), self.bands[-1])
        if rng.random() >= band.probability:
            return 0.0
        draw = rng.random()
        magnitude = next(
            (value for value, cumulative in band.cdf if draw <= cumulative),
            band.cdf[-1][0],
        )
        if wave_index > 0:
            magnitude *= self.later_wave_exc_scale
        return magnitude


class HandoffProfile:
    """Minimum post-Prefill delay by largest KV send, in tokens and seconds."""

    def __init__(self, points):
        self.tokens = []
        self.seconds = []
        if not isinstance(points, (list, tuple)):
            raise TypeError("handoff_by_tokens must be a list of pairs")
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Expected a [tokens, seconds] handoff point")
            tokens, seconds = point
            if (
                type(tokens) not in (float, int)
                or type(seconds) not in (float, int)
                or not math.isfinite(tokens)
                or not math.isfinite(seconds)
                or tokens < 0
                or seconds < 0
                or (self.tokens and tokens <= self.tokens[-1])
                or (self.seconds and seconds < self.seconds[-1])
            ):
                raise ValueError(
                    "handoff_by_tokens requires finite, increasing token counts "
                    "and nondecreasing nonnegative seconds"
                )
            self.tokens.append(tokens)
            self.seconds.append(seconds)
        if len(self.tokens) < 2 or self.tokens[0] != 0 or self.seconds[0] != 0:
            raise ValueError(
                "handoff_by_tokens needs at least two points starting at [0, 0]"
            )

    def delay(self, tokens: int) -> float:
        i = bisect_right(self.tokens, tokens)
        if i == len(self.tokens):
            return self.seconds[-1]
        if not i:
            return 0.0
        fraction = (tokens - self.tokens[i - 1]) / (self.tokens[i] - self.tokens[i - 1])
        return self.seconds[i - 1] + fraction * (self.seconds[i] - self.seconds[i - 1])


class KVTransferEstimator:
    """Per-wave service time ``alpha + bytes / bandwidth`` and excursion."""

    def __init__(self, config: dict, accelerator_bandwidth: float | None = None):
        config = resolve_transfer_config(config)
        points = config.get("handoff_by_tokens")
        self.handoff = HandoffProfile(points) if points is not None else None
        self.network = config.get("network")
        self.alpha = float(config.get("alpha_us", 0.0)) * 1e-6
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha_us must be finite and non-negative")
        if config.get("bandwidth_gbps") is not None:
            self.bandwidth = float(config["bandwidth_gbps"]) * 1e9
            self.bandwidth_source = "config"
        elif accelerator_bandwidth is not None:
            # A nominal link speed, not an achieved KV transfer rate.
            self.bandwidth = float(accelerator_bandwidth)
            self.bandwidth_source = "accelerator"
        else:
            raise ValueError(
                "KV transfer bandwidth is not configured: set "
                "kv_transfer_config.bandwidth_gbps or name a `network`."
            )
        if not math.isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("KV transfer bandwidth must be finite and positive")
        excursion = config.get("excursion")
        self.excursion = (
            _ExcursionModel(excursion, seed=int(config.get("seed", 0)))
            if excursion
            else None
        )

    def est_service_dur(self, nbytes: int) -> float:
        return self.alpha + nbytes / self.bandwidth

    def est_excursion(self, nbytes: int, req_id: str, wave_index: int) -> float:
        if self.excursion is None:
            return 0.0
        return self.excursion.sample(nbytes, req_id, wave_index)

    def finish_request(self, req_id: str) -> None:
        if self.excursion is not None:
            self.excursion._req_rngs.pop(req_id, None)

    def describe(self) -> str:
        name = f"[{self.network}]" if self.network else ""
        excursion = (
            f" + excursion({len(self.excursion.bands)} band(s))"
            if self.excursion
            else ""
        )
        return (
            f"alpha_beta{name}(alpha={self.alpha * 1e6:.1f}us, "
            f"bandwidth={self.bandwidth / 1e9:.3f} GB/s from "
            f"{self.bandwidth_source}){excursion}"
        )
