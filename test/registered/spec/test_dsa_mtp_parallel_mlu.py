"""Check DSA speculation with TP, expert parallelism and attention DP."""

import unittest

import sglang as sgl
from sglang.srt.utils.network import get_free_port_below_ephemeral
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.mlu import dsa_mtp as dsa
from sglang.test.mlu.graph_replay import DECODE_MODES, record_graph_replays
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=360, suite="extra-test-2-mlu")


class TestMLUDSAParallelMTP(CustomTestCase):
    def test_glm_mtp_attention_dp(self):
        # Odd batches leave different active row counts on the two DP ranks.
        prompts = [[i % 128 for i in range(n)] for n in (63, 65, 2047)]
        params = dict(temperature=0, max_new_tokens=10, ignore_eos=True)
        with dsa.engine_args(tp_size=2, ep_size=2, attn_dp_size=2) as common:
            # DP attention binds several adjacent TCP ports per engine.
            baseline = dsa.generate_baseline(
                prompts,
                params,
                **common,
                port=get_free_port_below_ephemeral(22000, 24999),
            )
            with (
                record_graph_replays(include_rank=True) as log,
                sgl.Engine(
                    **common,
                    **dsa.speculative_args(steps=5),
                    port=get_free_port_below_ephemeral(26000, 28999),
                    cuda_graph_bs_decode=[1, 2, 4],
                ) as engine,
            ):
                # Exercise both a padded rank and a fully idle rank.
                for n in (len(prompts), 1):
                    dsa.check_speculative_outputs(
                        self, engine, prompts[:n], params, baseline[:n]
                    )
                    self._check_rank_replays(log, idle=n == 1)

    def _check_rank_replays(self, log, *, idle):
        # Each call consumes only the replays since the previous generation.
        rows = [line.split() for line in log.read().splitlines()]
        for mode in DECODE_MODES:
            sizes = [[], []]
            for rank, phase, bs, _ in rows:
                if phase == mode:
                    sizes[int(rank)].append(int(bs))
            # Pair the same replay on both ranks, regardless of log write order.
            self.assertEqual(len(sizes[0]), len(sizes[1]), (mode, rows))
            rounds = set(zip(*sizes))
            if idle:
                # The same rank must stay idle throughout this generation.
                self.assertEqual(len(rounds), 1, (mode, rows))
            expected = [0, 1] if idle else [1, 2]
            self.assertIn(expected, [sorted(pair) for pair in rounds], (mode, rows))


if __name__ == "__main__":
    unittest.main()
