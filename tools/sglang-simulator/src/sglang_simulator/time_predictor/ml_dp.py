"""Phase-specific regressors for synchronized attention-DP steps."""

import numpy as np


class DPStepRegressor:
    """Fit a nonnegative work trend and learn the remaining step costs."""

    def __init__(self, *, decode, cuda_graph_bs=()):
        self.decode = decode
        self.cuda_graph_bs = tuple(cuda_graph_bs)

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

    def _trend_features(self, work):
        if self.decode:
            # Slopes from short prompts can overestimate long-context costs.
            return np.minimum(work[:, 2:], self.kv_max)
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

        if self.decode:
            self.kv_max = work[:, 2:].max(axis=0)
        else:
            self.knee = work[:, 1].max() / 2
        design = self._trend_features(work)
        # Tokens and attention work have very different magnitudes. Normalize
        # the target too so the soft-L1 transition is 1% of the median step.
        scale = design.max(axis=0).clip(min=1)
        design /= scale
        median = np.median(latency)
        target = latency / median
        if self.decode:
            self._center_decode_in_place(work[:, :2], design, target)
            varying = design.any(axis=0)
            # Shrink slopes toward zero when prefixes vary by only a few
            # tokens. Each normalized slope gets one soft-L1 penalty term.
            size = design.shape[1]
            design = np.vstack((design, np.eye(size)))
            target = np.append(target, np.zeros(size))
        result = least_squares(
            lambda coef: design @ coef - target,
            x0=np.full(design.shape[1], 0.1),
            jac=lambda coef: design.copy(),
            bounds=(0, np.inf),
            loss="soft_l1",
            f_scale=0.01,
        )
        if not result.success:
            raise ValueError(f"DP trend fit failed: {result.message}")
        self.coef = result.x * median / scale
        if self.decode:
            self.coef[~varying] = 0

    def fit(self, features, latency, seed):
        from sklearn.ensemble import GradientBoostingRegressor

        work = self._work(features)
        self._fit_trend(work, latency)
        residual = latency - self._trend_features(work) @ self.coef
        # Keep discrete Decode costs independent of the continuous KV trend.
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
