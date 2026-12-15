"""NGRAM on the Ascend NPU backend is limited to the plain MHA KV pool.

Two guards live here: the configurator rejects NGRAM+NPU for every
non-plain-MHA pool family at startup (the NPU MLA pool has no KV mover;
sparse has none at all; hybrid SWA / hybrid linear / compressed-KV are
unvalidated), and the NPU MHA pool's post-verify ``move_kv_cache`` is
exercised on CPU the same way reviewers verified the missing MLA mover.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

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

    def test_mla_pool_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plain MHA"):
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


class TestNpuMhaMoveKvCache(CustomTestCase):
    def test_move_kv_cache_on_cpu(self):
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMHATokenToKVPool,
        )

        pool = NPUMHATokenToKVPool(
            size=256,
            page_size=1,
            dtype=torch.float32,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        # Distinct content per (layer, slot) so any mis-move is visible.
        for lid in range(pool.layer_num):
            for name, tag in (("k", 1000), ("v", 2000)):
                buf = pool.get_key_buffer(lid) if name == "k" else pool.get_value_buffer(lid)
                flat = buf.view(buf.shape[0], -1)
                flat.copy_(
                    torch.arange(flat.numel(), dtype=torch.float32).reshape(
                        flat.shape[0], -1
                    )
                    + tag * lid
                )

        def slot(lid, idx):
            k = pool.get_key_buffer(lid).view(-1, pool.head_num, pool.head_dim)
            v = pool.get_value_buffer(lid).view(-1, pool.head_num, pool.v_head_dim)
            return k[idx].clone(), v[idx].clone()

        # Identity copy (src == tgt, the single-branch NGRAM shape) is a no-op.
        before = slot(0, 128)
        pool.move_kv_cache(torch.tensor([128]), torch.tensor([128]))
        self.assertEqual(before[0], slot(0, 128)[0])
        self.assertEqual(before[1], slot(0, 128)[1])

        # Relocation moves every layer's k and v together.
        src, tgt = 10, 200
        want = [slot(lid, src) for lid in range(pool.layer_num)]
        pool.move_kv_cache(torch.tensor([tgt]), torch.tensor([src]))
        for lid in range(pool.layer_num):
            got = slot(lid, tgt)
            self.assertTrue(torch.equal(got[0], want[lid][0]))
            self.assertTrue(torch.equal(got[1], want[lid][1]))


if __name__ == "__main__":
    unittest.main()
