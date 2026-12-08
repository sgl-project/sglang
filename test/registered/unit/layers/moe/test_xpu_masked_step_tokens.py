"""Step-token bound of the Intel XPU masked expert GEMM under TP and DP attention."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.ep_moe.layer import _xpu_masked_step_tokens  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

EP_SIZE, CAPACITY = 4, 512


def _step(local, dp_global, attn_dp_size=EP_SIZE):
    return _xpu_masked_step_tokens(
        num_local_tokens=local,
        ep_size=EP_SIZE,
        capacity=CAPACITY,
        dp_global_num_tokens=dp_global,
        attn_dp_size=attn_dp_size,
    )


class TestXpuMaskedStepTokens(CustomTestCase):
    def test_tp_attention_counts_every_rank_as_this_one(self):
        self.assertEqual(_step(6, None, attn_dp_size=1), 24)
        self.assertEqual(_step(0, None, attn_dp_size=1), 0)

    def test_idle_dp_rank_counts_the_rows_its_peers_send(self):
        # The local count is 0, but the peers' tokens still reach this rank.
        self.assertEqual(_step(0, [0, 7, 0, 3]), 10)

    def test_uneven_dp_ranks_never_undercount(self):
        global_num_tokens = [1, 9, 4, 2]
        for local in global_num_tokens:
            with self.subTest(local=local):
                self.assertEqual(_step(local, global_num_tokens), 16)
                self.assertGreaterEqual(_step(local, global_num_tokens), local)

    def test_all_dp_ranks_idle_dispatch_nothing(self):
        self.assertEqual(_step(0, [0, 0, 0, 0]), 0)

    def test_only_local_count_published_falls_back_to_capacity(self):
        # Without the MLP gather the batch carries only this rank's count.
        self.assertEqual(_step(6, [6]), CAPACITY)
        self.assertEqual(_step(0, [0]), CAPACITY)


if __name__ == "__main__":
    unittest.main()
