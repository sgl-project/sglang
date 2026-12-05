import math
import random
import unittest

import requests

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=180, stage="base-b", runner_config="1-gpu-small")

MODEL = "Qwen/Qwen3.5-0.8B"
WIDTH = 64


class TestHybridBeamSearch(CustomTestCase):
    def _generate(self, length, width, n):
        rng = random.Random(0)
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "input_ids": [rng.randrange(100, 10000) for _ in range(1024)],
                "sampling_params": {
                    "beam_width": width,
                    "max_new_tokens": length,
                    "ignore_eos": True,
                    "n": n,
                },
            },
            timeout=60,
        )
        self.assertEqual(response.status_code, 200, response.text)
        beams = response.json()["meta_info"]["beam_results"]
        result = [
            (tuple(beam["output_ids"]), beam["meta_info"]["sequence_score"])
            for beam in beams
        ]
        self.assertEqual(len(result), n)
        self.assertEqual(len({ids for ids, _ in result}), n)
        self.assertTrue(
            all(len(ids) == length and math.isfinite(s) for ids, s in result)
        )
        return result

    def _run(self, cases, *, shared=True, replay=False, slots=80):
        with (
            envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.override(shared),
            envs.SGLANG_ENABLE_BEAM_STATE_REPLAY.override(replay),
        ):
            process = popen_launch_server(
                MODEL,
                DEFAULT_URL_FOR_TEST,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[
                    "--skip-tokenizer-init",
                    "--context-length=2048",
                    "--max-total-tokens=4096",
                    "--max-running-requests=80",
                    f"--max-mamba-cache-size={slots}",
                    "--dtype=bfloat16",
                    "--mamba-ssm-dtype=bfloat16",
                    "--attention-backend=flashinfer",
                    "--linear-attn-decode-backend=triton",
                    "--page-size=1",
                    "--disable-radix-cache",
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
                    "--skip-server-warmup",
                ],
            )
        try:
            return [self._generate(*case) for case in cases]
        finally:
            terminate_and_kill_process_tree(process)

    def test_shared_attention_and_replay_match_references(self):
        # Ten tokens cross two folds; at width 80 there is no arena headroom.
        cases = [(2, WIDTH, WIDTH), (5, WIDTH, WIDTH), (10, WIDTH, 1), (10, 80, 80)]
        [ordinary] = self._run(cases[:1], shared=False)
        dense = self._run(cases)
        self.assertEqual(self._run(cases, replay=True), dense)
        # Two identical requests cannot fit without freeing the packed slots.
        self.assertEqual(
            self._run(cases[1:2] * 2, replay=True, slots=16), dense[1:2] * 2
        )
        self.assertAlmostEqual(
            dict(dense[0])[ordinary[0][0]], dense[0][0][1], delta=1e-2
        )
        overlap = {ids for ids, _ in ordinary} & {ids for ids, _ in dense[0]}
        self.assertGreaterEqual(len(overlap) / WIDTH, 0.9)


if __name__ == "__main__":
    unittest.main()
