import unittest
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    FLASHINDEXER_TOPK_HEADS,
    Indexer,
    SampledPrefillTopk,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LITE_TOPK, HALOPS = SampledPrefillTopk.LITE_TOPK, SampledPrefillTopk.HALOPS


def _indexer(cls=Indexer, n_heads=64, gated=False):
    indexer = object.__new__(cls)
    indexer.n_heads, indexer.head_dim, indexer.index_topk = n_heads, 128, 2048
    indexer.num_init_tokens = indexer.num_local_tokens = 0
    indexer.linear_gate = object() if gated else None
    indexer.sm_count = 148
    return indexer


def _halops_config(qkv_dtype, num_heads):
    return dict(
        qkv_dtype=qkv_dtype, num_heads=num_heads, head_dim=128, topk=2048, num_sms=148
    )


class TestChooseSampledPrefillTopk(CustomTestCase):
    def test_choice_per_layer(self):
        flash = _halops_config("fp8", FLASHINDEXER_TOPK_HEADS)
        fp4 = _halops_config("mxfp4", 64)
        # (layer, env on, HALOps serves the config, choice, config HALOps was asked)
        cases = (
            (_indexer(), False, True, None, None),
            (_indexer(gated=True), False, True, None, None),
            (_indexer(Fp4Indexer), False, True, None, None),
            (_indexer(n_heads=32), True, True, LITE_TOPK, None),
            (_indexer(n_heads=64), True, True, LITE_TOPK, None),
            (_indexer(gated=True), True, True, HALOPS, flash),
            (_indexer(Fp4Indexer), True, True, HALOPS, fp4),
            (_indexer(gated=True), True, False, None, flash),
        )
        for indexer, env_on, halops_serves, expected, asked in cases:
            halops = mock.Mock(return_value=halops_serves)
            with (
                self.subTest(layer=type(indexer).__name__, env_on=env_on),
                mock.patch.multiple(
                    dsa_indexer,
                    _is_cuda=True,
                    is_fp8_indexer_supported=lambda: True,
                    warmup_halops_prefill_topk=halops,
                ),
                envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.override(env_on),
                envs.SGLANG_DSA_FUSE_TOPK.override(True),
            ):
                self.assertIs(indexer._choose_sampled_prefill_topk(), expected)
                if asked is None:
                    halops.assert_not_called()
                else:
                    self.assertEqual(halops.call_args.kwargs, asked)


if __name__ == "__main__":
    unittest.main()
