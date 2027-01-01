"""NPU accuracy test mixin.

Wraps :class:`~sglang.test.kits.eval_accuracy_kit.GSM8KMixin` with:

* 1% accuracy tolerance (threshold * 0.99)
* Automatic retry (up to 3 attempts)

Delegates to ``super().test_gsm8k()`` so community-side changes to eval
setup, backend selection, or parameters are inherited automatically.

Usage::

    from sglang.test.ascend.npu_eval_accuracy_kit import NPUGSM8KMixin

    class TestFoo(CustomTestCase, NPUGSM8KMixin):
        gsm8k_accuracy_thres = 0.6
"""

import math
import os
from pathlib import Path

import requests

from sglang.test.kits.eval_accuracy_kit import GSM8KMixin

_NPU_ACCURACY_TOLERANCE = 0.99
_NPU_MAX_ACCURACY_ATTEMPTS = 3

# The PR pipeline (pr-test-npu.yml) runs on both `pull_request` and a daily
# `schedule`, so match the workflow file instead of the event name. Every other
# caller (nightly, full test, version bump, release cut) still gets the full run.
_is_pr_pipeline = "pr-test-npu.yml" in os.environ.get("GITHUB_WORKFLOW_REF", "")

# sgl_eval downloads benchmarks (MMLU data.tar included) with its own httpx
# client: it ignores HF_ENDPOINT, prints nothing and never retries, so a blocked
# mirror looks like a hang. CI prefetches the archive instead; the shim below
# re-checks the pinned digest and feeds prepare the local file.
_SGL_EVAL_ARCHIVE_DIR_ENV = "SGLANG_EVAL_ARCHIVE_DIR"
_SGL_EVAL_ARCHIVE_DIR_DEFAULT = Path.home() / ".cache" / "sgl_eval" / "archives"


def honor_local_sgl_eval_archive():
    """Point sgl_eval's archive-backed prepare at a prefetched local copy."""
    archive_dir = Path(
        os.environ.get(_SGL_EVAL_ARCHIVE_DIR_ENV) or _SGL_EVAL_ARCHIVE_DIR_DEFAULT
    )
    if not archive_dir.is_dir():
        return
    try:
        from sgl_eval.evals import _loader
    except ImportError:
        return
    original = getattr(_loader, "_save_data_from_verified_archive", None)
    file_sha256 = getattr(_loader, "_file_sha256", None)
    if (
        original is None
        or file_sha256 is None
        or getattr(original, "_sglang_local_archive_shim", False)
    ):
        return

    def _save_data_from_verified_archive(
        mod, save_args, save_kwargs, archive_url, archive_sha256, work_dir
    ):
        local = archive_dir / archive_url.rsplit("/", 1)[-1]
        expected = (archive_sha256 or "").lower()
        if not (
            expected
            and hasattr(mod, "URL")
            and local.is_file()
            and file_sha256(local) == expected
        ):
            return original(
                mod, save_args, save_kwargs, archive_url, archive_sha256, work_dir
            )
        # save_data() writes <work_dir>/<archive name>; the prefetched copy
        # lives elsewhere, so urlretrieve() cannot truncate its own source.
        original_url = mod.URL
        try:
            mod.URL = local.as_uri()
            mod.save_data(*save_args, **save_kwargs)
        finally:
            mod.URL = original_url

    _save_data_from_verified_archive._sglang_local_archive_shim = True
    _loader._save_data_from_verified_archive = _save_data_from_verified_archive


# Applied on import, so no per-case wiring is needed; a no-op without the dir.
honor_local_sgl_eval_archive()


def run_npu_pr_smoke(base_url):
    """Send a single inference request for PR pipeline smoke test."""
    response = requests.post(
        f"{base_url}/generate",
        json={
            "text": "The capital of France is",
            "sampling_params": {"temperature": 0, "max_new_tokens": 32},
        },
    )
    assert response.status_code == 200
    assert "Paris" in response.text


class NPUGSM8KMixin(GSM8KMixin):
    """NPU GSM8K accuracy mixin — 1% tolerance + bounded retries.

    ``gsm8k_backend`` selects the harness:

    * ``"run_eval"`` (default) / ``"sgl_eval"``: delegated to the parent.
    * ``"evalscope"``: the NPU historical baseline harness (4-shot chat,
      temperature 1.0). Use it to keep thresholds calibrated against the
      legacy evalscope numbers (e.g. Moonlight bf16 tp2 = 0.837).
    """

    # Retry cap for the accuracy check. Classes whose GSM8K pass is expensive
    # (e.g. a full 1319-example evalscope run takes ~32 min) override this to
    # keep the whole file inside its per-file CI timeout.
    gsm8k_max_attempts: int = _NPU_MAX_ACCURACY_ATTEMPTS

    # evalscope request concurrency; 64 matches the harness the 0.83
    # Moonlight baseline was calibrated with.
    gsm8k_eval_batch_size = 64

    def _test_gsm8k_evalscope(self, threshold):
        from urllib.parse import urlparse

        from sglang.test.ascend.e2e.test_npu_accuracy_utils import run_evalscope

        parsed = urlparse(self.base_url)
        # Match the historical evalscope baseline sampling: temperature 1.0
        # with a generous token budget (gsm8k_max_tokens defaults to None).
        generation_config = {
            "temperature": (
                self.gsm8k_temperature if self.gsm8k_temperature is not None else 1.0
            ),
            "max_tokens": self.gsm8k_max_tokens if self.gsm8k_max_tokens else 7168,
        }
        limit = (
            self.gsm8k_num_examples if self.gsm8k_num_examples is not None else 100000
        )
        best = 0.0
        for attempt in range(self.gsm8k_max_attempts):
            metrics = run_evalscope(
                host=parsed.hostname,
                port=parsed.port,
                model=os.path.basename(self.model),
                datasets=["gsm8k"],
                limit=limit,
                eval_batch_size=self.gsm8k_eval_batch_size,
                generation_config=generation_config,
                # Keep the default dataset_dir: on the read-only modelscope mount
                # evalscope reuses the prebuilt split cache instead of rebuilding it.
            )
            best = max(best, float(metrics.get("accuracy", 0.0)))
            if best >= threshold:
                print(f"gsm8k evalscope score={best:.4f} >= {threshold:.4f}")
                return
            if attempt < self.gsm8k_max_attempts - 1:
                print(
                    f"[{type(self).__name__}] evalscope GSM8K attempt "
                    f"{attempt + 1}/{self.gsm8k_max_attempts} failed "
                    f"(best={best:.4f} < {threshold:.4f}), retrying..."
                )
        raise AssertionError(
            f"GSM8K evalscope accuracy {best} below threshold {threshold} "
            f"after {self.gsm8k_max_attempts} attempts"
        )

    def _resolve_relaxed_threshold(self) -> float:
        """Return the GSM8K threshold with the NPU 1% tolerance applied.

        ``gsm8k_score_threshold`` wins; the legacy ``gsm8k_accuracy_thres``
        alias is used when it is unset (NaN). The relaxed value is cached, so
        re-entering the test cannot compound the tolerance, and it is written
        back to both attributes because the parent mixin reads it from there.
        """
        cached = getattr(self, "_npu_relaxed_threshold", None)
        if cached is not None:
            return cached

        threshold = self.gsm8k_score_threshold
        if math.isnan(threshold):  # canonical knob unset -> legacy alias
            threshold = self.gsm8k_accuracy_thres
        relaxed = threshold * _NPU_ACCURACY_TOLERANCE

        self.gsm8k_score_threshold = relaxed
        self.gsm8k_accuracy_thres = relaxed
        self._npu_relaxed_threshold = relaxed
        return relaxed

    def test_gsm8k(self):
        if _is_pr_pipeline:
            run_npu_pr_smoke(self.base_url)
            return

        relaxed = self._resolve_relaxed_threshold()

        if self.gsm8k_backend == "evalscope":
            self._test_gsm8k_evalscope(relaxed)
            return

        for attempt in range(self.gsm8k_max_attempts):
            try:
                super().test_gsm8k()
                return
            except AssertionError:
                if attempt == self.gsm8k_max_attempts - 1:
                    raise
                print(
                    f"[{type(self).__name__}] GSM8K attempt "
                    f"{attempt + 1}/{self.gsm8k_max_attempts} failed, "
                    f"retrying..."
                )
