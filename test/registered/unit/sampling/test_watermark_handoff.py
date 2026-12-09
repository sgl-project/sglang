import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.fields.exec_ import ExecFeatures
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.sampling.watermarking import runtime
from sglang.srt.sampling.watermarking.config import WatermarkRequestConfig
from sglang.srt.sampling.watermarking.gumbel import adapter as gumbel
from sglang.srt.sampling.watermarking.synthid import adapter as synthid
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def request(slot, tokens):
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=slot),
        bootstrap_host="peer",
        origin_input_ids=array("q", [4, 3, 2, 1]),
        output_ids=array("q", tokens),
        sampling_params=SimpleNamespace(top_k=4, watermark=None),
    )


def engine(method, **settings):
    defaults = (
        {"watermark_key": "a"}
        if method == "gumbel"
        else {"watermark_keys": [1, 2, 3, 4]}
    )
    features = ExecFeatures(
        enable_watermark=True,
        watermark_default_enabled=True,
        watermark_algorithm=method,
        **(defaults | settings),
    )
    adapter = gumbel if method == "gumbel" else synthid
    with patch.object(synthid, "get_parallel", return_value=SimpleNamespace(tp_size=1)):
        wm = adapter.make_engine(
            features,
            max_num_reqs=3,
            max_contexts_per_req=12,
            vocab_size=16,
            device="cpu",
        )
    return wm, patch.object(
        runtime, "get_exec", return_value=SimpleNamespace(features=features)
    )


class TestWatermarkHandoff(CustomTestCase):
    def test_effective_policy(self):
        def policy(method, **settings):
            wm, ctx = engine(method, **settings)
            with ctx:
                return runtime.pd_watermark_policy(wm)

        self.assertIsNone(runtime.pd_watermark_policy(None))
        self.assertEqual(policy("gumbel"), policy("gumbel", watermark_key="0x0A"))
        self.assertNotEqual(policy("gumbel"), policy("gumbel", watermark_key="b"))
        self.assertNotEqual(
            policy("gumbel"), policy("gumbel", watermark_context_window=8)
        )
        self.assertNotEqual(
            policy("synthid"), policy("synthid", watermark_keys=[2, 1, 3, 4])
        )
        self.assertNotEqual(
            policy("synthid"), policy("synthid", watermark_enforce_all=True)
        )
        self.assertNotEqual(policy("gumbel"), policy("synthid"))

    def test_synthid_committed_replay_matches_uninterrupted_state(self):
        tokens = [1, 2, 3, 2, 1, 2, 3, 0, 7]
        for skip in (True, False):
            wm, ctx = engine(
                "synthid",
                watermark_skip_first_ngram_calls=skip,
                watermark_context_history_size=3,
            )
            state = wm.watermark.state
            with ctx:
                for n, token in enumerate(tokens, 1):
                    state.commit(torch.tensor([0]), torch.tensor([token]))
                    # Simulate a reused slot belonging to a different previous request.
                    state.seed(torch.tensor([1]), [[9, 8, 7, 6]])
                    runtime.seed_pd_watermark(wm, [request(1, tokens[:n])])
                    for field in (
                        state.context,
                        state.context_history,
                        state.history_cursor,
                        state.num_calls,
                    ):
                        torch.testing.assert_close(field[0], field[1])

    def test_gumbel_replays_seen_contexts_and_skips_fake_prefill(self):
        wm, ctx = engine(
            "gumbel", watermark_context_window=2, watermark_max_probability=0.9
        )
        req = request(0, [7, 8, 7, 8])
        expected = [
            gumbel._as_signed_int32(gumbel.hash_context(window))
            for window in ([2, 1], [1, 7], [7, 8], [8, 7])
        ]
        state = wm.state
        with ctx:
            for host, history in (
                ("peer", expected),
                (FAKE_BOOTSTRAP_HOST, expected[1:]),
            ):
                req.bootstrap_host = host
                runtime.seed_pd_watermark(wm, [req])
                self.assertEqual(state.num_watermarked_contexts[0].item(), len(history))
                self.assertEqual(
                    state.watermarked_context_hashes[0, : len(history)].tolist(),
                    history,
                )
                self.assertEqual(
                    state.contexts_tail(torch.tensor([0]))[0].tolist(), [[7, 8]]
                )

    def test_mixed_optout_and_greedy_rows_keep_their_slots(self):
        for method in ("gumbel", "synthid"):
            wm, ctx = engine(method)
            reqs = [request(i, [5]) for i in range(3)]
            reqs[1].sampling_params.watermark = WatermarkRequestConfig(enabled=False)
            reqs[2].sampling_params.top_k = 1
            field = (
                wm.state.num_watermarked_contexts
                if method == "gumbel"
                else wm.watermark.state.num_calls
            )
            field.fill_(7)
            with ctx:
                runtime.seed_pd_watermark(wm, reqs)
            self.assertEqual(field[:3].tolist(), [1, 7, 7])


if __name__ == "__main__":
    unittest.main()
