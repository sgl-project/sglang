"""NGRAM on the Ascend NPU backend rejects pool families with no post-verify mover.

The configurator guard rejects NGRAM+NPU startup for pool families that
cannot move accepted draft slots: the MiniMax-sparse pool has no move at
all, and hybrid SWA / hybrid linear (Mamba) / compressed-KV are
unvalidated for that move. The plain MHA and MLA pools ship movers (MLA's
landed with the upstream NGRAM support), so both are allowed.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch


from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache import kv_cache_configurator as kcc  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _cfg(**flags):
    cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    cfg.use_mla_backend = flags.get("use_mla_backend", False)
    cfg.is_hybrid_swa = flags.get("is_hybrid_swa", False)
    cfg.mambaish_config = flags.get("mambaish_config", None)
    cfg.model_config = SimpleNamespace(hf_config=SimpleNamespace())
    return cfg


class TestNgramNpuKvPoolGuard(CustomTestCase):
    """Pool-family flags are mocked directly (is_minimax_sparse /
    uses_compressed_kv_attention read real model-config fields), so each
    rejection path is exercised deterministically."""

    def _validate(self, cfg, *, attention_backend="ascend", algo=SpeculativeAlgorithm.NGRAM,
                  minimax=False, compressed=False):
        with (
            patch.object(
                kcc, "get_spec", return_value=SimpleNamespace(speculative_algorithm=algo)
            ),
            patch.object(
                kcc,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(attention_backend=attention_backend)
                ),
            ),
            patch.object(kcc, "is_minimax_sparse", return_value=minimax),
            patch.object(kcc, "uses_compressed_kv_attention", return_value=compressed),
        ):
            cfg._validate_ngram_npu_kv_pool()

    def test_mla_pool_is_allowed(self):
        self._validate(_cfg(use_mla_backend=True))

    def test_hybrid_swa_pool_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plain MHA"):
            self._validate(_cfg(is_hybrid_swa=True))

    def test_minimax_sparse_pool_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plain MHA"):
            self._validate(_cfg(minimax=True))

    def test_hybrid_linear_mamba_pool_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plain MHA"):
            self._validate(_cfg(mambaish_config=SimpleNamespace()))

    def test_compressed_kv_pool_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plain MHA"):
            self._validate(_cfg(compressed=True))

    def test_plain_mha_passes(self):
        self._validate(_cfg())

    def test_no_speculative_algorithm_passes(self):
        self._validate(_cfg(use_mla_backend=True), algo=None)

    def test_non_ngram_algo_is_not_affected(self):
        self._validate(_cfg(use_mla_backend=True), algo=SpeculativeAlgorithm.EAGLE)

    def test_non_npu_backend_is_not_affected(self):
        self._validate(_cfg(use_mla_backend=True), attention_backend="fa3")


if __name__ == "__main__":
    unittest.main()
