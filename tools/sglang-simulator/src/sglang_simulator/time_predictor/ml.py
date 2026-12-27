"""ML-trained per-iter latency predictor.

Loads a joblib pickle of a sklearn-compatible regressor and predicts forward latency
from batch composition features. Train one with `sglang-simulator-train`.
A bundle can include a separate `decode_model` for the decode feature,
with `model` continuing to cover the other batches.

Two independent choices pick the regressor:

- By instance role, which bundle file is loaded. A PD prefill instance
  (``disaggregation_mode=prefill``) loads ``prefill_database_path`` when it is
  set; every other instance loads ``database_path``.
- By batch phase, which regressor inside the bundle runs. A bundle holds
  ordered ``features`` and either one ``model`` or separate ``prefill`` and
  ``decode`` regressors. A decode batch (including multi-token verification) uses
  ``decode`` and is scaled by ``decode_scale_factor``; every other batch,
  including a mixed one, uses ``prefill`` and ``prefill_scale_factor``. Both
  are also scaled by ``latency_scale``.

sim_config.json usage:
    "predictor": {
        "name": "ml",
        "database_path": "/path/to/latency_model.pkl",
        "prefill_database_path": "/path/to/prefill_model.pkl"
    }
"""

import os
from contextlib import nullcontext
from typing import Optional

import joblib

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover - optional runtime speedup
    _threadpool_limits = None

from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec.accelerator import AcceleratorInfo
from sglang_simulator.spec.model import ModelInfo
from sglang_simulator.time_predictor.base import InferTimePredictor, ScheduleBatch
from sglang_simulator.time_predictor.ml_features import (
    ML_FEATURE_NAMES,
    STEP_FEATURE_NAMES,
    SUPPORTED_ML_FEATURE_SCHEMAS,
    extract_ml_features_for_schema,
    extract_step_features,
)
from sglang_simulator.utils import get_logger

logger = get_logger("sgl_simulator")


def _load_ml_bundle(database_path: str):
    resolved = os.path.expandvars(os.path.expanduser(database_path))
    if not resolved or not os.path.exists(resolved):
        raise FileNotFoundError(
            f"MLTimePredictor database_path not found: {resolved}. "
            "Train one with `sglang-simulator-train` first."
        )
    bundle = joblib.load(resolved)
    if not isinstance(bundle, dict) or "features" not in bundle:
        raise ValueError(
            "MLTimePredictor requires a joblib bundle containing ordered "
            "'features' metadata"
        )
    if "prefill" in bundle and "decode" in bundle:
        prefill_model = bundle["prefill"]
        decode_model = bundle["decode"]
    elif "model" in bundle:
        prefill_model = decode_model = bundle["model"]
    else:
        raise ValueError(
            "MLTimePredictor bundle must contain 'model' or both 'prefill' and 'decode'"
        )
    if "decode_model" in bundle:
        decode_model = bundle["decode_model"]
    saved_features = tuple(bundle["features"])
    uses_step_features = saved_features == STEP_FEATURE_NAMES
    if not uses_step_features and saved_features not in SUPPORTED_ML_FEATURE_SCHEMAS:
        raise ValueError(
            "MLTimePredictor feature contract mismatch: "
            f"saved={list(saved_features)}. Retrain or export with the ordered "
            "batch or synchronized-step feature schema."
        )
    for regressor in (prefill_model, decode_model):
        if not callable(getattr(regressor, "predict", None)):
            raise TypeError(
                "MLTimePredictor model must expose a callable predict() method"
            )
    return (
        (prefill_model, decode_model),
        saved_features,
        uses_step_features,
        saved_features.index("is_decode"),
        resolved,
    )


class MLTimePredictor(InferTimePredictor):
    """Predict forward latency using the batch or synchronized-step representation."""

    # Feature order is shared by training and inference, regardless of regressor.
    FEATURE_NAMES = list(ML_FEATURE_NAMES)

    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        database_path: Optional[str] = None,
        latency_scale: float = 1.0,
        prefill_scale_factor: float = 1.0,
        decode_scale_factor: float = 1.0,
        decode_latency_scale: Optional[float] = None,
        extend_step_overhead_ms: float = 0.0,
        decode_step_overhead_ms: float = 0.0,
        stage_database_paths: Optional[list[str]] = None,
        **kwargs,
    ):
        super().__init__(model, hw, config, **kwargs)
        # Prefill and decode are corrected separately: one global scale would
        # trade accuracy on one phase for the other.
        self._prefill_scale = float(latency_scale) * float(prefill_scale_factor)
        decode_base = (
            float(decode_latency_scale)
            if decode_latency_scale is not None
            else float(latency_scale)
        )
        self._decode_scale = decode_base * float(decode_scale_factor)
        self._extend_overhead_s = float(extend_step_overhead_ms) / 1e3
        self._decode_overhead_s = float(decode_step_overhead_ms) / 1e3
        self._bundle: Optional[tuple] = None
        self._fallback_database_path: Optional[str] = None
        self._stage_bundles: Optional[list[tuple]] = None

        if stage_database_paths is not None:
            pp_size = int(getattr(config, "pp_size", 1) or 1)
            if len(stage_database_paths) != pp_size:
                raise ValueError(
                    f"MLTimePredictor stage_database_paths length "
                    f"{len(stage_database_paths)} != pp_size {pp_size}"
                )
            self._stage_bundles = []
            for stage_idx, stage_path in enumerate(stage_database_paths):
                loaded = _load_ml_bundle(stage_path)
                self._stage_bundles.append(loaded[:4])
                logger.info(
                    "MLTimePredictor stage %d loaded from %s (prefill=%s, decode=%s, "
                    "n_features=%d, prefill_scale=%.4f, decode_scale=%.4f)",
                    stage_idx,
                    loaded[4],
                    type(loaded[0][0]).__name__,
                    type(loaded[0][1]).__name__,
                    len(loaded[1]),
                    self._prefill_scale,
                    self._decode_scale,
                )
            self._fallback_database_path = database_path
        else:
            if not database_path:
                raise ValueError(
                    "MLTimePredictor requires database_path or stage_database_paths"
                )
            loaded = _load_ml_bundle(database_path)
            self._bundle = loaded[:4]
            logger.info(
                "MLTimePredictor loaded from %s (prefill=%s, decode=%s, n_features=%d, "
                "prefill_scale=%.4f, decode_scale=%.4f)",
                loaded[4],
                type(loaded[0][0]).__name__,
                type(loaded[0][1]).__name__,
                len(loaded[1]),
                self._prefill_scale,
                self._decode_scale,
            )

    def _predict_bundle_features(
        self, bundle_state: tuple, features: list[float], is_decode: bool
    ) -> float:
        (prefill_model, decode_model), _, grouped, _ = bundle_state
        regressor = decode_model if is_decode else prefill_model
        # Histogram trees incur an OpenMP barrier on many-core hosts. The
        # DP regressor uses serial trees, so skip scanning thread pools per step.
        limit_ctx = (
            _threadpool_limits(limits=1)
            if _threadpool_limits is not None and not grouped
            else nullcontext()
        )
        with limit_ctx:
            pred = float(regressor.predict([features])[0])
        if is_decode:
            return max(0.0, pred * self._decode_scale + self._decode_overhead_s)
        return max(0.0, pred * self._prefill_scale + self._extend_overhead_s)

    def _predict_bundle_batch(self, bundle_state: tuple, batch: ScheduleBatch) -> float:
        if batch.is_empty():
            return 0.0
        _, feature_schema, uses_step_features, is_decode_idx = bundle_state
        if uses_step_features:
            return self._predict_bundle_step(bundle_state, (batch,))
        exts = [req.extend_length for req in batch.reqs]
        pasts = [req.past_kv_length for req in batch.reqs]
        feats = extract_ml_features_for_schema(
            exts,
            pasts,
            feature_schema,
            prefill=batch.prefill,
            prefill_count=batch.prefill_count,
        )
        return self._predict_bundle_features(
            bundle_state, feats, bool(feats[is_decode_idx])
        )

    def _predict_bundle_step(
        self, bundle_state: tuple, batches: tuple[ScheduleBatch, ...]
    ) -> float:
        (prefill, decode), _, uses_step_features, _ = bundle_state
        if not uses_step_features:
            duration = 0.0
            for batch in batches:
                if not batch.is_empty():
                    duration = max(
                        duration, self._predict_bundle_batch(bundle_state, batch)
                    )
            return duration
        if not any(batch.reqs for batch in batches):
            return 0.0
        is_decode = all(batch.is_decode() for batch in batches if batch.reqs)
        model = decode if is_decode else prefill
        features = extract_step_features(
            [
                (
                    [req.extend_length for req in batch.reqs],
                    [req.past_kv_length for req in batch.reqs],
                )
                for batch in batches
            ],
            is_decode=is_decode,
            cuda_graph_bs=getattr(model, "cuda_graph_bs", ()),
        )
        return self._predict_bundle_features(bundle_state, features, is_decode)

    def _ensure_fallback_bundle(self) -> Optional[tuple]:
        if self._bundle is None and self._fallback_database_path:
            self._bundle = _load_ml_bundle(self._fallback_database_path)[:4]
        return self._bundle

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        if batch.is_empty():
            return 0.0
        bundle = self._ensure_fallback_bundle()
        if bundle is not None:
            return self._predict_bundle_batch(bundle, batch)
        assert self._stage_bundles is not None
        return sum(self._predict_bundle_batch(b, batch) for b in self._stage_bundles)

    def predict_step(self, batches: tuple[ScheduleBatch, ...]) -> float:
        bundle = self._ensure_fallback_bundle()
        if bundle is not None:
            return self._predict_bundle_step(bundle, batches)
        assert self._stage_bundles is not None
        return sum(self._predict_bundle_step(b, batches) for b in self._stage_bundles)

    def predict_stage_time(
        self, batch: ScheduleBatch, pp_rank: int = 0, pp_size: int = 1
    ) -> float:
        if batch.is_empty():
            return 0.0
        if self._stage_bundles is not None:
            if not 0 <= pp_rank < len(self._stage_bundles):
                raise ValueError(
                    f"Invalid pp_rank={pp_rank} for {len(self._stage_bundles)} stage models"
                )
            return self._predict_bundle_batch(self._stage_bundles[pp_rank], batch)
        return super().predict_stage_time(batch, pp_rank=pp_rank, pp_size=pp_size)

    def predict_stage_step(
        self,
        batches: tuple[ScheduleBatch, ...],
        *,
        pp_rank: int = 0,
        pp_size: int = 1,
    ) -> float:
        if self._stage_bundles is not None:
            if not 0 <= pp_rank < len(self._stage_bundles):
                raise ValueError(
                    f"Invalid pp_rank={pp_rank} for {len(self._stage_bundles)} stage models"
                )
            return self._predict_bundle_step(self._stage_bundles[pp_rank], batches)
        return super().predict_stage_step(batches, pp_rank=pp_rank, pp_size=pp_size)
