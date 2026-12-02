"""SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS sets the DSA indexer's prefill TP row split
(Indexer.tp_split_min_rows) for any model: unset keeps it off, an integer of at least
1 enables it for extends of at least that many rows, and 0 or less is rejected."""

import unittest

from sglang.srt.environ import envs
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _indexer():
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

    return Indexer(
        hidden_size=256,
        index_n_heads=4,
        index_head_dim=128,
        rope_head_dim=0,  # no rotary embedding: nothing here needs a GPU
        index_topk=64,
        q_lora_rank=128,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        layer_id=0,
        scale_fmt="ue8m0",
    )


class TestDSAIndexerTpSplitEnv(CustomTestCase):
    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_unset_keeps_the_split_off(self):
        with envs.SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS.override(None):
            envs.SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS.clear()
            self.assertIsNone(_indexer().tp_split_min_rows)

    def test_a_value_enables_the_split(self):
        with envs.SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS.override(64):
            self.assertEqual(_indexer().tp_split_min_rows, 64)

    def test_zero_and_negative_values_raise(self):
        for value in (0, -1):
            with envs.SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS.override(value):
                with self.assertRaisesRegex(ValueError, "must be at least 1"):
                    _indexer()

    def test_a_non_integer_value_raises(self):
        with envs.SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS.override("many"):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_DSA_INDEXER_TP_SPLIT_MIN_ROWS"
            ):
                _indexer()


if __name__ == "__main__":
    unittest.main()
