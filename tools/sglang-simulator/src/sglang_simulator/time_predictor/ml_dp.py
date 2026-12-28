"""Phase-specific regressors for synchronized attention-DP steps."""

import numpy as np


class DPStepRegressor:
    """Fit a nonnegative work trend and learn the remaining step costs."""

    _DECODE_TREND_VERSION = 2

    def __init__(self, *, decode, cuda_graph_bs=()):
        self.decode = decode
        self.cuda_graph_bs = tuple(cuda_graph_bs)
        self._trend_version = self._DECODE_TREND_VERSION

    def _work(self, features):
        total, peak, attn, peak_attn, _, decode = np.asarray(features, dtype=float).T
        if np.any(decode != self.decode):
            phase = "decode" if self.decode else "prefill"
            raise ValueError(
                f"DP {phase} regressor received a step from the other phase"
            )
        if self.decode:
            # Mean prefix per request and maximum total KV on any one rank.
            attn = attn / total
        return np.column_stack((total, peak, attn, peak_attn))

    def _is_legacy_decode_trend(self) -> bool:
        if not self.decode:
            return False
        if getattr(self, "_trend_version", 1) < self._DECODE_TREND_VERSION:
            return True
        coef = getattr(self, "coef", None)
        return coef is not None and len(coef) == 2

    def _trend_features(self, work):
        if self.decode:
            if self._is_legacy_decode_trend():
                # Legacy 2-coef models used clamped (attn, peak_attn) only.
                return np.minimum(work[:, 2:], self.kv_max)
            # Sublinear batch terms (log1p(total), log1p(peak)) capture MoE/GEMM
            # scaling above the calibration batch size without exploding, while
            # unclamped peak_attn captures linear per-rank KV-read scaling.
            mean_kv_cap = (
                self.kv_max[0]
                if np.ndim(self.kv_max) > 0
                else float(self.kv_max)
            )
            return np.column_stack(
                (
                    np.ones(len(work)),
                    np.log1p(work[:, 0]),
                    np.log1p(work[:, 1]),
                    np.minimum(work[:, 2], mean_kv_cap),
                    work[:, 3],
                )
            )
        # Allow a different slope above half the largest observed local chunk.
        return np.column_stack(
            (np.ones(len(work)), work, np.maximum(work[:, 1] - self.knee, 0))
        )

    def _fit_trend(self, work, latency):
        from scipy.optimize import least_squares

        self._trend_version = self._DECODE_TREND_VERSION
        if self.decode:
            self.kv_max = work[:, 2:].max(axis=0)
        else:
            self.knee = work[:, 1].max() / 2
        design = self._trend_features(work)
        # Tokens and attention work have very different magnitudes. Normalize
        # the target too so the soft-L1 transition is 1% of the median step.
        scale = design.max(axis=0).clip(min=1)
        design_norm = design / scale
        median = float(np.median(latency))
        target = latency / median
        if self.decode:
            varying = np.ptp(design[:, 1:], axis=0) > 0
            # Mild regularization on non-intercept slopes keeps collinear batch
            # and KV features stable while allowing genuine scaling to extrapolate.
            reg = np.zeros((4, 5))
            reg[:, 1:] = np.eye(4) * 0.05
            design_fit = np.vstack((design_norm, reg))
            target_fit = np.append(target, np.zeros(4))
            x0 = np.array([1.0, 0.05, 0.05, 0.01, 0.01])
        else:
            design_fit = design_norm
            target_fit = target
            x0 = np.full(design.shape[1], 0.1)
        result = least_squares(
            lambda coef: design_fit @ coef - target_fit,
            x0=x0,
            jac=lambda coef: design_fit.copy(),
            bounds=(0, np.inf),
            loss="soft_l1",
            f_scale=0.01,
        )
        if not result.success:
            raise ValueError(f"DP trend fit failed: {result.message}")
        self.coef = result.x * median / scale
        if self.decode:
            self.coef[1:][~varying] = 0

    def fit(self, features, latency, seed):
        from sklearn.ensemble import GradientBoostingRegressor

        work = self._work(features)
        self._fit_trend(work, latency)
        residual = latency - self._trend_features(work) @ self.coef
        # Keep discrete Decode costs (e.g. CUDA-graph padding jumps) on top of
        # the smooth nonnegative batch + KV trend.
        self.tree = GradientBoostingRegressor(
            loss="absolute_error",
            n_estimators=80 if self.decode else 40,
            max_depth=3,
            min_samples_leaf=min(10, max(1, len(work) // 20)) if self.decode else 1,
            random_state=seed,
        ).fit(work[:, :2] if self.decode else work, residual)
        return self

    def predict(self, features):
        work = self._work(features)
        prediction = self.tree.predict(work[:, :2] if self.decode else work)
        prediction += self._trend_features(work) @ self.coef
        return np.maximum(prediction, 0.0)
