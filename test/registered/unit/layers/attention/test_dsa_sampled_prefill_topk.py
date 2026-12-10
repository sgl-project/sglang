"""DSA ragged prefill top-k by a sampled-threshold kernel: which kernel a layer runs, when HALOps pays
off, and how each kernel's output reaches the top-k buffer."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
    halops_indexer_topk_unsupported_reason,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer, halops_prefill_topk
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    FLASHINDEXER_TOPK_HEADS,
    Indexer,
    SampledPrefillTopk,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _indexer(cls=Indexer, n_heads=64, index_topk=2048):
    indexer = object.__new__(cls)
    indexer.n_heads, indexer.head_dim, indexer.index_topk = n_heads, 128, index_topk
    indexer.num_init_tokens = indexer.num_local_tokens = 0
    indexer.linear_gate, indexer.sm_count = None, 148
    return indexer


class TestChooseSampledPrefillTopk(CustomTestCase):
    def setUp(self):
        self.halops = mock.Mock(return_value=True)
        for name, value in (
            ("_is_cuda", True),
            ("is_fp8_indexer_supported", lambda: True),
            ("warm_up_halops_prefill_topk", self.halops),
        ):
            self.enterContext(mock.patch.object(dsa_indexer, name, value))
        self.enterContext(envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.override(True))
        self.enterContext(envs.SGLANG_DSA_FUSE_TOPK.override(True))

    def test_litetopk_keeps_its_configs_and_never_loads_halops(self):
        for n_heads in (32, 64):
            for index_topk in (512, 1024, 2048):
                indexer = _indexer(n_heads=n_heads, index_topk=index_topk)
                self.assertIs(
                    indexer._choose_sampled_prefill_topk(),
                    SampledPrefillTopk.LITE_TOPK,
                )
        self.halops.assert_not_called()

    def test_halops_takes_flashindexer_heads_and_mxfp4(self):
        gated = _indexer()
        gated.linear_gate = object()  # any gate: FlashIndexer is on
        for indexer, qkv_dtype, num_heads in (
            (gated, "fp8", FLASHINDEXER_TOPK_HEADS),
            (_indexer(Fp4Indexer), "mxfp4", 64),
        ):
            self.assertIs(
                indexer._choose_sampled_prefill_topk(), SampledPrefillTopk.HALOPS
            )
            self.assertEqual(
                self.halops.call_args.kwargs,
                dict(
                    qkv_dtype=qkv_dtype,
                    num_heads=num_heads,
                    head_dim=128,
                    topk=2048,
                    num_sms=148,
                ),
            )
        self.halops.return_value = False
        self.assertIsNone(gated._choose_sampled_prefill_topk())

    def test_switches_and_forced_tokens_keep_the_dense_path(self):
        local_tokens = _indexer()
        local_tokens.num_local_tokens = 4
        cases = (
            (envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK, _indexer()),
            (envs.SGLANG_DSA_FUSE_TOPK, _indexer()),
            (None, local_tokens),
        )
        for switch, indexer in cases:
            with self.subTest(switch=switch):
                if switch is None:
                    self.assertIsNone(indexer._choose_sampled_prefill_topk())
                    continue
                with switch.override(False):
                    self.assertIsNone(indexer._choose_sampled_prefill_topk())
        self.halops.assert_not_called()


class TestWarmUpHalopsPrefillTopk(CustomTestCase):
    CONFIG = dict(qkv_dtype="fp8", num_heads=8, head_dim=128, topk=2048, num_sms=148)

    def setUp(self):
        halops_prefill_topk.warm_up_halops_prefill_topk.cache_clear()
        self.addCleanup(halops_prefill_topk.warm_up_halops_prefill_topk.cache_clear)
        self.reason = self.enterContext(
            mock.patch.object(
                halops_prefill_topk,
                "halops_indexer_topk_unsupported_reason",
                return_value=None,
            )
        )
        self.warmup = self.enterContext(
            mock.patch.object(halops_prefill_topk, "warmup_halops_indexer_topk")
        )

    def test_warms_each_config_once(self):
        warm_up = halops_prefill_topk.warm_up_halops_prefill_topk
        self.assertTrue(warm_up(**self.CONFIG))
        self.assertTrue(warm_up(**self.CONFIG))
        self.assertTrue(warm_up(**{**self.CONFIG, "qkv_dtype": "mxfp4"}))
        self.assertEqual(self.warmup.call_count, 2)

    def test_a_failed_warmup_falls_back_without_retrying(self):
        self.warmup.side_effect = RuntimeError("no kernel for this config")
        warm_up = halops_prefill_topk.warm_up_halops_prefill_topk
        self.assertFalse(warm_up(**self.CONFIG))
        self.assertFalse(warm_up(**self.CONFIG))
        self.assertEqual(self.warmup.call_count, 1)

    def test_an_unsupported_config_is_never_warmed(self):
        self.reason.return_value = "needs SM100"
        self.assertFalse(halops_prefill_topk.warm_up_halops_prefill_topk(**self.CONFIG))
        self.warmup.assert_not_called()


class TestHalopsLoadsLazily(CustomTestCase):
    def test_off_sm100_halops_is_not_imported(self):
        # This host has no SM100 GPU.
        reason = halops_indexer_topk_unsupported_reason(8, 128, 2048, qkv_dtype="fp8")
        self.assertEqual(reason, "needs SM100")
        self.assertNotIn("halops", sys.modules)


class TestHalopsPrefillTopkPaysOff(CustomTestCase):
    def setUp(self):
        for name, value in (
            ("halops_indexer_topk_candidate_capacity", lambda topk: 4096),
            ("halops_indexer_topk_workspace_bytes", mock.Mock(return_value=1)),
        ):
            self.enterContext(mock.patch.object(halops_prefill_topk, name, value))

    def _pays_off(self, qkv_dtype, rows, kv_len, num_heads=8):
        return halops_prefill_topk.halops_prefill_topk_pays_off(
            qkv_dtype=qkv_dtype,
            num_heads=num_heads,
            topk=2048,
            num_rows=rows,
            num_kv_rows=kv_len,
            seq_lens_cpu=torch.tensor([kv_len]),
            extend_lens_cpu=[rows],
            cp_size=1,
            cp_rank=0,
        )

    def test_row_floors_follow_the_measured_configs(self):
        # 2048 rows over 128K keys: enough for MXFP4, the untuned default, not FP8.
        self.assertFalse(self._pays_off("fp8", 2048, 131072))
        self.assertTrue(self._pays_off("fp8", 4096, 131072))
        self.assertTrue(self._pays_off("mxfp4", 2048, 131072))
        self.assertTrue(self._pays_off("fp8", 2048, 131072, num_heads=64))
        self.assertFalse(self._pays_off("mxfp4", 128, 131072))

    def test_short_rows_and_a_large_workspace_keep_the_dense_path(self):
        # Rows must see 8 candidate capacities of keys.
        self.assertFalse(self._pays_off("mxfp4", 4096, 8 * 4096 - 1))
        halops_prefill_topk.halops_indexer_topk_workspace_bytes.return_value = None
        self.assertFalse(self._pays_off("mxfp4", 4096, 131072))
        halops_prefill_topk.halops_indexer_topk_workspace_bytes.return_value = (
            4096 * 131072 * 4
        )
        self.assertFalse(self._pays_off("mxfp4", 4096, 131072))

    def test_work_estimate_handles_packed_requests_and_cp(self):
        for cp_size, cp_rank, rows, expected in (
            (1, 0, 5, (34, 38)),
            (2, 0, 3, (22, 24)),
            (2, 1, 2, (12, 14)),
            (1, 0, 4, None),
        ):
            with self.subTest(cp_size=cp_size, cp_rank=cp_rank, rows=rows):
                self.assertEqual(
                    halops_prefill_topk._estimate_ragged_work(
                        torch.tensor([10, 4]),
                        [3, 2],
                        rows,
                        cp_size=cp_size,
                        cp_rank=cp_rank,
                    ),
                    expected,
                )


class TestRunSampledPrefillTopk(CustomTestCase):
    """Both kernels write the rows they are given, with their slice of the RAGGED offsets;
    PAGED output goes through the page table after either."""

    ROWS, ROW_LO = 3, 2

    def _run(self, kernel, method):
        indexer = _indexer()
        indexer.sampled_prefill_topk = kernel
        offsets = torch.arange(8, dtype=torch.int32) * 100
        metadata = SimpleNamespace(
            topk_transform_method=method,
            attn_metadata=SimpleNamespace(
                topk_indices_offset=(
                    offsets if method == TopkTransformMethod.RAGGED else None
                ),
                page_size=64,
            ),
            get_page_table_64=lambda: "page_table",
            get_token_to_batch_idx=lambda: torch.arange(8),
        )
        q, weights = torch.zeros(self.ROWS, 64, 128), torch.zeros(self.ROWS, 64)
        kv = (torch.zeros(16, 128), torch.zeros(16))
        ks = ke = torch.zeros(self.ROWS, dtype=torch.int32)
        out = torch.empty(self.ROWS, 2048, dtype=torch.int32)
        lite, halops, paged = mock.Mock(), mock.Mock(), mock.Mock()
        with (
            mock.patch.object(dsa_indexer, "fp8_indexer_topk", lite),
            mock.patch.object(dsa_indexer, "halops_fp8_indexer_topk", halops),
            mock.patch.object(dsa_indexer, "topk_page_table_transform_", paged),
        ):
            indexer._run_sampled_prefill_topk(
                q, weights, kv, ks, ke, metadata, out, row_lo=self.ROW_LO
            )
        ran = lite if kernel is SampledPrefillTopk.LITE_TOPK else halops
        (lite if ran is halops else halops).assert_not_called()
        self.assertIs(ran.call_args.kwargs["out"], out)
        return ran.call_args.kwargs["out_offsets"], paged

    def test_ragged_offsets_are_sliced_to_the_rows(self):
        for kernel in SampledPrefillTopk:
            with self.subTest(kernel=kernel):
                offsets, paged = self._run(kernel, TopkTransformMethod.RAGGED)
                torch.testing.assert_close(
                    offsets, torch.tensor([200, 300, 400], dtype=torch.int32)
                )
                paged.assert_not_called()

    def test_paged_maps_through_the_page_table(self):
        for kernel in SampledPrefillTopk:
            with self.subTest(kernel=kernel):
                offsets, paged = self._run(kernel, TopkTransformMethod.PAGED)
                self.assertIsNone(offsets)
                rows = paged.call_args.args[2]
                torch.testing.assert_close(rows, torch.arange(2, 5))

    def test_fp4_indexer_quantizes_q_and_views_the_mxfp4_keys(self):
        indexer = _indexer(Fp4Indexer)
        q_fp4 = torch.zeros(self.ROWS, 64, 64, dtype=torch.uint8)
        q_sf = torch.zeros(self.ROWS, 64, dtype=torch.int32)
        indexer._quantize_fp4 = mock.Mock(return_value=(q_fp4, q_sf))
        q = torch.zeros(self.ROWS, 64, 128, dtype=torch.bfloat16)
        k = torch.zeros(16, 64, dtype=torch.float8_e4m3fn)
        k_sf = torch.zeros(16, dtype=torch.float32)
        halops = mock.Mock()
        with mock.patch.object(
            sys.modules[Fp4Indexer.__module__], "halops_fp4_indexer_topk", halops
        ):
            indexer._halops_prefill_topk(
                q, None, (k, k_sf), None, None, out_offsets=None, out=None
            )
        indexer._quantize_fp4.assert_called_once_with(q)
        args = halops.call_args.args
        self.assertIs(args[0], q_fp4)
        self.assertIs(args[1], q_sf)
        self.assertEqual((args[3].dtype, args[4].dtype), (torch.uint8, torch.int32))
        self.assertEqual(args[3].data_ptr(), k.data_ptr())


if __name__ == "__main__":
    unittest.main()
