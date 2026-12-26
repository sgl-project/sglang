"""
Usage:
python3 -m unittest test_pp_spec.TestPPSpecConsistency.test_pp_matches_non_pp
"""

import os
import unittest
from types import SimpleNamespace

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_DFLASH,
    DEFAULT_DRAFT_MODEL_EAGLE,
    DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TARGET_MODEL_DFLASH,
    DEFAULT_TARGET_MODEL_EAGLE,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    try_cached_model,
)

register_cuda_ci(est_time=780, stage="extra-b", runner_config="4-gpu-h100")

# topk=1 chains and a topk=2 tree: the relayed topology is constant for the
# former and data-dependent for the latter, so both shapes are covered.
SPEC_SHAPES = {
    "chain": ("2", "1", "3"),  # num_steps, eagle_topk, num_draft_tokens
    "tree": ("2", "2", "4"),
}


class TestPPSpecConsistency(CustomTestCase):
    """PP x speculative decoding must match plain speculative decoding.

    Every PP stage rebuilds the verify tree from state relayed by the last
    stage, so a mis-sized proxy buffer or a mis-rebuilt tree shows up as an
    accuracy drop or as speculation that never gets accepted -- not as a
    crash. Pin both.
    """

    model = DEFAULT_TARGET_MODEL_EAGLE
    max_tokens = 512
    env = {}
    # Extra server arguments of the pipeline-parallel run.
    pp_args = []

    def _spec_args(self, shape: str):
        num_steps, topk, num_draft_tokens = SPEC_SHAPES[shape]
        return [
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-draft-model-path",
            DEFAULT_DRAFT_MODEL_EAGLE,
            "--speculative-num-steps",
            num_steps,
            "--speculative-eagle-topk",
            topk,
            "--speculative-num-draft-tokens",
            num_draft_tokens,
        ]

    def _run(self, pp_size: int, shape: str):
        other_args = self._spec_args(shape) + ["--mem-fraction-static", "0.7"]
        if pp_size > 1:
            other_args += ["--pp-size", str(pp_size), "--disable-overlap-schedule"]
            other_args += self.pp_args

        process = popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env={**os.environ, **self.env, "SGLANG_ENABLE_PP_SPEC": "1"},
        )
        try:
            metrics = run_eval(
                SimpleNamespace(
                    base_url=DEFAULT_URL_FOR_TEST,
                    model=self.model,
                    eval_name="gsm8k",
                    api="completion",
                    max_tokens=self.max_tokens,
                    num_examples=256,
                    num_threads=32,
                )
            )
            server_info = requests.get(f"{DEFAULT_URL_FOR_TEST}/get_server_info")
            accept_length = server_info.json()["internal_states"][0][
                "avg_spec_accept_length"
            ]
        finally:
            kill_process_tree(process.pid)
        return metrics["score"], accept_length

    def _assert_matches(self, shape: str):
        base_score, base_accept = self._run(pp_size=1, shape=shape)
        pp_score, pp_accept = self._run(pp_size=2, shape=shape)
        print(
            f"[PP spec {shape}] no-PP: score={base_score:.4f} accept={base_accept:.2f}"
            f" | PP2: score={pp_score:.4f} accept={pp_accept:.2f}"
        )

        self.assertGreaterEqual(
            pp_score,
            base_score - 0.02,
            msg=(
                f"PP+spec accuracy dropped more than 2% against plain spec. "
                f"no-PP: {base_score:.2%}, PP2: {pp_score:.2%}"
            ),
        )
        # A relay that loses the drafted tree still produces correct output --
        # the bonus token is force-accepted and the rest is rejected -- so
        # accuracy alone cannot tell drafting from a no-op. Acceptance can.
        self.assertGreaterEqual(
            pp_accept,
            base_accept - 0.2,
            msg=(
                f"PP+spec accept length collapsed against plain spec. "
                f"no-PP: {base_accept:.2f}, PP2: {pp_accept:.2f}"
            ),
        )

    def test_pp_matches_non_pp(self):
        self._assert_matches("chain")

    def test_pp_matches_non_pp_tree(self):
        self._assert_matches("tree")


class TestPPSpecHybridConsistency(TestPPSpecConsistency):
    """Hybrid GDN target with its own MTP head: every non-last stage must commit
    the accepted recurrent state, or accuracy drops while acceptance looks normal."""

    model = try_cached_model(DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST)
    max_tokens = 2048

    def _spec_args(self, shape: str):
        return [
            "--trust-remote-code",
            "--language-only",
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--mamba-radix-cache-strategy",
            "extra_buffer",
            "--mamba-track-interval",
            "128",
            "--reasoning-parser",
            "qwen3",
        ]

    def test_pp_matches_non_pp_tree(self):
        self.skipTest("MTP drafts a chain")


class TestPPSpecDFlashConsistency(TestPPSpecConsistency):
    """DFLASH block draft: the draft conditions on hidden states captured on
    every stage, and the last stage drafts the next round's block ahead."""

    model = DEFAULT_TARGET_MODEL_DFLASH
    # The DFlash draft derives a shorter context than the target.
    env = {"SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1"}

    def _spec_args(self, shape: str):
        return [
            "--trust-remote-code",
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            DEFAULT_DRAFT_MODEL_DFLASH,
        ]

    def test_pp_matches_non_pp_tree(self):
        self.skipTest("DFLASH drafts a block")

    def test_pp_matches_non_pp_with_async_batches(self):
        # Rounds overlap in the pipeline, so a round's result outlives the
        # buffers the last stage verified and drafted it in.
        self.pp_args = ["--pp-async-batch-depth", "4"]
        self._assert_matches("chain")


class TestPPSpecGate(CustomTestCase):
    """The gate is off by default, and the combinations the relay cannot
    reproduce identically on every stage are rejected rather than silently
    mis-rebuilt."""

    def _server_args(self, **overrides):
        from sglang.srt.server_args import ServerArgs
        from sglang.test.mock_model.utils import MOCK_MODEL_PATH

        # Argument validation only reads the config, so the small mock model
        # keeps these cases off the GPU entirely.
        args = dict(
            model_path=MOCK_MODEL_PATH,
            pp_size=2,
            disable_overlap_schedule=True,
            speculative_algorithm="EAGLE",
            speculative_draft_model_path=MOCK_MODEL_PATH,
            speculative_num_steps=2,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=3,
        )
        args.update(overrides)
        server_args = ServerArgs(**args)
        # check_server_args reads resolution-filled fields (served_model_name,
        # chunked_prefill_size); the bare constructor leaves them None.
        server_args.resolve_once()
        return server_args

    def test_gate_off_keeps_the_ban(self):
        os.environ.pop("SGLANG_ENABLE_PP_SPEC", None)
        with self.assertRaises(AssertionError):
            self._server_args().check_server_args()

    def test_gate_on_rejects_unsupported_combinations(self):
        os.environ["SGLANG_ENABLE_PP_SPEC"] = "1"
        try:
            self._server_args().check_server_args()
            # DP attention partitions the batch per DP rank, so the stages
            # would no longer rebuild the same verify tree.
            with self.assertRaises(AssertionError):
                self._server_args(tp_size=2, attn_dp_size=2).check_server_args()
            # Adaptive spec changes num_draft_tokens at runtime, which the
            # relay slices results with.
            with self.assertRaises(AssertionError):
                self._server_args(
                    speculative_adaptive=True, speculative_num_steps=3
                ).check_server_args()
            # The relay carries an EAGLE-shaped tree; other algorithms would
            # be mis-rebuilt on the non-last stages.
            with self.assertRaises(AssertionError):
                self._server_args(
                    speculative_algorithm="NGRAM", speculative_draft_model_path=None
                ).check_server_args()
            # DFLASH rides the same relay with its block.
            self._server_args(
                speculative_algorithm="DFLASH",
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None,
            ).check_server_args()
            # PD prefill needs the RelayPayload draft fields the gated flow
            # does not carry.
            with self.assertRaises(AssertionError):
                self._server_args(disaggregation_mode="prefill").check_server_args()
        finally:
            os.environ.pop("SGLANG_ENABLE_PP_SPEC", None)


if __name__ == "__main__":
    unittest.main()
