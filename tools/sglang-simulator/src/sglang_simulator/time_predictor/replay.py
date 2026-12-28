"""Oracle lookup predictor — replays real GPU iter_latency from a pre-built table.

Replay is a diagnostic predictor for separating latency-prediction error from
scheduler, cache, and simulator behavior. A replay table maps a JSON-encoded,
sorted list of ``[extend_input_length, prefix_length]`` pairs to measured
iteration latency in seconds.

Example simulator configuration:
    "predictor": {
        "name": "replay",
        "database_path": "/path/to/replay_table.json",
        "miss_strategy": "knn",       # "zero" (legacy) or "knn" (interpolated)
        "miss_knn_k": 3,              # KNN k for "knn" strategy
        "miss_fallback_seconds": 0.0  # used only when strategy=="zero"
    }
"""

import json
import math
import os
from typing import Optional

from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.time_predictor.base import InferTimePredictor, ScheduleBatch
from sglang_simulator.utils import get_logger

logger = get_logger("sgl_simulator")


def _decode_key(key: str):
    """Parse a sorted-tuple lookup key back to list of (extend, past) pairs."""
    return [tuple(pair) for pair in json.loads(key)]


def _shape_feat(extends, pasts):
    """3-D feature for KNN: (batch_size, sum_extend, sum_past)."""
    return (len(extends), sum(extends), sum(pasts))


class ReplayTimePredictor(InferTimePredictor):
    """Oracle lookup predictor: returns real GPU iter_latency for matching batch compositions."""

    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        database_path: Optional[str] = None,
        miss_fallback_seconds: float = 0.0,
        miss_strategy: str = "zero",
        miss_knn_k: int = 3,
        latency_scale: float = 1.0,
        decode_latency_scale: Optional[float] = None,
        extend_step_overhead_ms: float = 0.0,
        decode_step_overhead_ms: float = 0.0,
        stage_database_paths: Optional[list[str]] = None,
        **kwargs,
    ):
        super().__init__(model, hw, config, **kwargs)
        if miss_strategy not in ("zero", "knn"):
            raise ValueError(
                f"miss_strategy must be 'zero' or 'knn', got {miss_strategy!r}"
            )
        self._miss_strategy = miss_strategy
        self._miss_fallback = float(miss_fallback_seconds)
        self._miss_knn_k = int(miss_knn_k)
        self._latency_scale = float(latency_scale)
        self._decode_latency_scale = (
            float(decode_latency_scale)
            if decode_latency_scale is not None
            else self._latency_scale
        )
        self._extend_overhead_s = float(extend_step_overhead_ms) / 1e3
        self._decode_overhead_s = float(decode_step_overhead_ms) / 1e3
        self._hits = 0
        self._misses = 0
        self._fallback_database_path: Optional[str] = None
        self._stage_predictors: Optional[list[ReplayTimePredictor]] = None

        if stage_database_paths is not None:
            pp_size = int(getattr(config, "pp_size", 1) or 1)
            if len(stage_database_paths) != pp_size:
                raise ValueError(
                    f"ReplayTimePredictor stage_database_paths length "
                    f"{len(stage_database_paths)} != pp_size {pp_size}"
                )
            self._stage_predictors = [
                ReplayTimePredictor(
                    model,
                    hw=hw,
                    config=config,
                    database_path=path,
                    miss_fallback_seconds=miss_fallback_seconds,
                    miss_strategy=miss_strategy,
                    miss_knn_k=miss_knn_k,
                    latency_scale=latency_scale,
                    decode_latency_scale=decode_latency_scale,
                    extend_step_overhead_ms=extend_step_overhead_ms,
                    decode_step_overhead_ms=decode_step_overhead_ms,
                )
                for path in stage_database_paths
            ]
            self._table = None
            self._knn_feats = None
            self._fallback_database_path = database_path
            return

        if not database_path or not os.path.exists(database_path):
            raise FileNotFoundError(
                f"ReplayTimePredictor database_path not found: {database_path}"
            )
        with open(database_path) as f:
            self._table = json.load(f)

        if self._miss_strategy == "knn":
            self._prep_knn_index()
            logger.info(
                "ReplayTimePredictor loaded %d unique compositions from %s "
                "(miss_strategy=knn, k=%d)",
                len(self._table),
                database_path,
                self._miss_knn_k,
            )
        else:
            self._knn_feats = None
            logger.info(
                "ReplayTimePredictor loaded %d unique compositions from %s "
                "(miss_strategy=zero, fallback=%.4fs)",
                len(self._table),
                database_path,
                self._miss_fallback,
            )

    def _prep_knn_index(self):
        """Build mode-partitioned z-scored KNN indices for decode vs extend steps."""
        self._knn_indices = {}
        buckets = {"all": [], "decode": [], "extend": []}
        for key, lat in self._table.items():
            extends_pasts = _decode_key(key)
            extends = [e for e, _ in extends_pasts]
            pasts = [p for _, p in extends_pasts]
            feat = _shape_feat(extends, pasts)
            lat_f = float(lat)
            buckets["all"].append((feat, lat_f))
            if all(e <= 1 for e in extends):
                buckets["decode"].append((feat, lat_f))
            else:
                buckets["extend"].append((feat, lat_f))

        for mode_name, entries in buckets.items():
            if not entries:
                continue
            feats = [f for f, _ in entries]
            lats = [lat for _, lat in entries]
            n = len(feats)
            means = [sum(f[d] for f in feats) / n for d in range(3)]
            var = [sum((f[d] - means[d]) ** 2 for f in feats) / n for d in range(3)]
            stds = [math.sqrt(v) if v > 1e-12 else 1.0 for v in var]
            self._knn_indices[mode_name] = (feats, lats, means, stds)

        self._knn_feats = (
            self._knn_indices["all"][0] if "all" in self._knn_indices else []
        )

    def _knn_predict(self, query_feat, is_decode: bool):
        """k nearest neighbors over z-scored 3-D shape feature within matching mode."""
        mode_key = "decode" if is_decode else "extend"
        index = self._knn_indices.get(mode_key) or self._knn_indices.get("all")
        if index is None:
            return self._miss_fallback
        feats, lats, means, stds = index
        qz = tuple((query_feat[d] - means[d]) / stds[d] for d in range(3))
        dists = []
        for i, f in enumerate(feats):
            fz = (
                (f[0] - means[0]) / stds[0],
                (f[1] - means[1]) / stds[1],
                (f[2] - means[2]) / stds[2],
            )
            d2 = (fz[0] - qz[0]) ** 2 + (fz[1] - qz[1]) ** 2 + (fz[2] - qz[2]) ** 2
            dists.append((d2, i))
        dists.sort(key=lambda t: t[0])
        k = min(self._miss_knn_k, len(dists))
        return sum(lats[i] for _, i in dists[:k]) / k

    def _apply_calibration(self, raw_s: float, is_decode: bool) -> float:
        if is_decode:
            return max(
                0.0, raw_s * self._decode_latency_scale + self._decode_overhead_s
            )
        return max(0.0, raw_s * self._latency_scale + self._extend_overhead_s)

    def _ensure_fallback_table_loaded(self) -> None:
        if self._table is not None or not self._fallback_database_path:
            return
        if not os.path.exists(self._fallback_database_path):
            raise FileNotFoundError(
                f"ReplayTimePredictor database_path not found: {self._fallback_database_path}"
            )
        with open(self._fallback_database_path) as f:
            self._table = json.load(f)
        if self._miss_strategy == "knn":
            self._prep_knn_index()

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        if batch.is_empty():
            return 0.0
        if self._table is None and self._fallback_database_path:
            self._ensure_fallback_table_loaded()
        if self._table is None and self._stage_predictors is not None:
            return sum(p.predict_infer_time(batch) for p in self._stage_predictors)
        is_decode = batch.is_decode()
        extends = [req.extend_length for req in batch.reqs]
        pasts = [req.past_kv_length for req in batch.reqs]
        key = json.dumps(
            sorted([req.extend_length, req.past_kv_length] for req in batch.reqs)
        )
        v = self._table.get(key)
        if v is None:
            self._misses += 1
            if self._miss_strategy == "knn":
                raw_s = self._knn_predict(_shape_feat(extends, pasts), is_decode)
                return self._apply_calibration(raw_s, is_decode)
            return self._miss_fallback
        self._hits += 1
        return self._apply_calibration(float(v), is_decode)

    def predict_stage_time(
        self, batch: ScheduleBatch, pp_rank: int = 0, pp_size: int = 1
    ) -> float:
        if batch.is_empty():
            return 0.0
        if self._stage_predictors is not None:
            if not 0 <= pp_rank < len(self._stage_predictors):
                raise ValueError(
                    f"Invalid pp_rank={pp_rank} for {len(self._stage_predictors)} stage tables"
                )
            return self._stage_predictors[pp_rank].predict_infer_time(batch)
        return super().predict_stage_time(batch, pp_rank=pp_rank, pp_size=pp_size)

    def get_stage_metrics(self, pp_rank: int) -> dict:
        if self._stage_predictors is not None:
            if not 0 <= pp_rank < len(self._stage_predictors):
                raise ValueError(
                    f"Invalid pp_rank={pp_rank} for {len(self._stage_predictors)} stage tables"
                )
            return self._stage_predictors[pp_rank].get_metrics()
        return self.get_metrics()

    def get_metrics(self) -> dict:
        stage_metrics = None
        if self._stage_predictors is not None:
            stage_hits = sum(p._hits for p in self._stage_predictors)
            stage_misses = sum(p._misses for p in self._stage_predictors)
            hits = self._hits + stage_hits
            misses = self._misses + stage_misses
            if stage_hits + stage_misses > 0:
                stage_metrics = [p.get_metrics() for p in self._stage_predictors]
        else:
            hits = self._hits
            misses = self._misses
        total = hits + misses
        result = {
            "replay_exact_match_steps": hits,
            "replay_miss_steps": misses,
            "replay_zero_fallback_steps": (
                misses if self._miss_strategy == "zero" else 0
            ),
            "replay_knn_fallback_steps": (
                misses if self._miss_strategy == "knn" else 0
            ),
            "replay_fallback_rate": misses / total if total else 0.0,
        }
        if stage_metrics is not None:
            result["replay_stage_metrics"] = stage_metrics
        return result

    def reset_metrics(self) -> None:
        self._hits = 0
        self._misses = 0
        if self._stage_predictors is not None:
            for predictor in self._stage_predictors:
                predictor.reset_metrics()
