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
            # Slopes from short prompts can overestimate long-context costs.
            kv = np.minimum(work[:, 2:], self.kv_max)
            if self._is_legacy_decode_trend():
                # Legacy 2-coef models used clamped (attn, peak_attn) only.
                return kv
            # Sublinear batch terms (log1p(total), log1p(peak)) capture MoE/GEMM
            # scaling above the calibration batch size without exploding, while
            # clamped KV terms preserve within-group long-context bounds.
            return np.column_stack(
                (
                    np.ones(len(work)),
                    np.log1p(work[:, 0]),
                    np.log1p(work[:, 1]),
                    kv,
                )
            )
        # Allow a different slope above half the largest observed local chunk.
        return np.column_stack(
            (np.ones(len(work)), work, np.maximum(work[:, 1] - self.knee, 0))
        )

    @staticmethod
    def _center_decode_in_place(counts, design, target):
        # Compare lengths only within the same (total, peak) request counts.
        # Otherwise graph transitions and rank imbalance bias the KV slopes.
        order = np.lexsort(counts.T)
        boundaries = np.flatnonzero(np.any(np.diff(counts[order], axis=0), axis=1))
        for group in np.split(order, boundaries + 1):
            design[group] -= np.median(design[group], axis=0)
            target[group] -= np.median(target[group])

    def _fit_trend(self, work, latency):
        from scipy.optimize import least_squares

        self._trend_version = self._DECODE_TREND_VERSION
        median = float(np.median(latency))
        if self.decode:
            self.kv_max = work[:, 2:].max(axis=0)
            # Step 1: isolate KV slopes strictly within identical (total, peak)
            # groups so discrete batch transitions cannot leak into KV slopes.
            kv_design = np.minimum(work[:, 2:], self.kv_max)
            kv_scale = kv_design.max(axis=0).clip(min=1)
            kv_norm = kv_design / kv_scale
            kv_target = latency / median
            self._center_decode_in_place(work[:, :2], kv_norm, kv_target)
            kv_varying = kv_norm.any(axis=0)
            # Shrink slopes toward zero when prefixes vary by only a few
            # tokens. Each normalized slope gets one soft-L1 penalty term.
            kv_size = kv_norm.shape[1]
            kv_fit_design = np.vstack((kv_norm, np.eye(kv_size)))
            kv_fit_target = np.append(kv_target, np.zeros(kv_size))
            kv_result = least_squares(
                lambda coef: kv_fit_design @ coef - kv_fit_target,
                x0=np.full(kv_size, 0.1),
                jac=lambda coef: kv_fit_design.copy(),
                bounds=(0, np.inf),
                loss="soft_l1",
                f_scale=0.01,
            )
            if not kv_result.success:
                raise ValueError(f"DP KV trend fit failed: {kv_result.message}")
            kv_coef = kv_result.x * median / kv_scale
            kv_coef[~kv_varying] = 0.0

            # Step 2: fit sublinear batch scaling on KV-detrended latency so
            # extrapolation above the calibration batch size stays bounded.
            detrended = latency - kv_design @ kv_coef
            batch_design = np.column_stack(
                (np.ones(len(work)), np.log1p(work[:, 0]), np.log1p(work[:, 1]))
            )
            batch_scale = batch_design.max(axis=0).clip(min=1)
            batch_norm = batch_design / batch_scale
            batch_varying = np.ptp(batch_design[:, 1:], axis=0) > 0
            reg = np.zeros((2, 3))
            reg[:, 1:] = np.eye(2) * 0.05
            batch_fit_design = np.vstack((batch_norm, reg))
            batch_fit_target = np.append(detrended / median, np.zeros(2))
            batch_result = least_squares(
                lambda coef: batch_fit_design @ coef - batch_fit_target,
                x0=np.array([1.0, 0.05, 0.05]),
                jac=lambda coef: batch_fit_design.copy(),
                bounds=(0, np.inf),
                loss="soft_l1",
                f_scale=0.01,
            )
            if not batch_result.success:
                raise ValueError(f"DP batch trend fit failed: {batch_result.message}")
            batch_coef = batch_result.x * median / batch_scale
            batch_coef[1:][~batch_varying] = 0.0
            self.coef = np.concatenate((batch_coef, kv_coef))
            return

        self.knee = work[:, 1].max() / 2
        design = self._trend_features(work)
        # Tokens and attention work have very different magnitudes. Normalize
        # the target too so the soft-L1 transition is 1% of the median step.
        scale = design.max(axis=0).clip(min=1)
        design_norm = design / scale
        target = latency / median
        result = least_squares(
            lambda coef: design_norm @ coef - target,
            x0=np.full(design.shape[1], 0.1),
            jac=lambda coef: design_norm.copy(),
            bounds=(0, np.inf),
            loss="soft_l1",
            f_scale=0.01,
        )
        if not result.success:
            raise ValueError(f"DP trend fit failed: {result.message}")
        self.coef = result.x * median / scale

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
