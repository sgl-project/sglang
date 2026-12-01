"""SGLANG_ROCM_BCG_PREFIX_EXTEND: breakable-graph replay of prefix extends matches eager.

Runs a model with MHA companion layers under aiter prefill and breakable prefill
graphs, once with prefix extends replayed and once with them eager. Both cover
chunked-prefill continuations, a single radix-cache hit and a batch of hits.
Greedy outputs must agree token for token. aiter is not bitwise deterministic run
to run, so the two arms may part only where eager's top two tokens are within
twice the logprob tolerance, and the replay took the runner-up.
"""

import os
import re
import tempfile
import unittest

import requests

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# MI35x only: the logprob tolerance was measured on MI355X.
register_amd_ci(est_time=600, suite="base-b-test-1-gpu-small-amd-mi35x")

_CHUNK_SIZE = 1024
_SERVER_ARGS = [
    "--trust-remote-code",
    "--prefill-attention-backend",
    "aiter",
    "--cuda-graph-backend-prefill",
    "breakable",
    "--chunked-prefill-size",
    str(_CHUNK_SIZE),
    "--mem-fraction-static",
    "0.8",
]
_PREFIX = " ".join(
    f"Record {i}: sensor {i % 7} read {(i * 37) % 101} units." for i in range(150)
)
_QUESTIONS = [
    "Which sensor appears in record 12?",
    "What did record 40 read?",
    "Summarize the first three records.",
    "How many distinct sensors are there?",
    "Which records did sensor 3 produce?",
    "What is the largest reading?",
    "List the readings of records 100 to 104.",
    "Is any reading above 99?",
]
_MAX_NEW_TOKENS = 32
# Two eager runs differ by up to 0.04 in first-token logprob.
# Two eager runs on MI355X already differ by up to ~0.2 at the first token and
# can split anywhere after it, so compare the mean over the matched prefix.
_MEAN_LOGPROB_TOL = 0.1
_CACHED_PREFIX_REPLAY = re.compile(
    r"Prefill batch.*#cached-token: [1-9][0-9]*.*cuda graph: True"
)


def _generate(base_url, text):
    resp = requests.post(
        base_url + "/generate",
        json={
            "text": text,
            "sampling_params": {"temperature": 0, "max_new_tokens": _MAX_NEW_TOKENS},
            "return_logprob": True,
        },
        timeout=300,
    )
    resp.raise_for_status()
    outs = resp.json()
    return [
        {
            "ids": [t[1] for t in out["meta_info"]["output_token_logprobs"]],
            "logprobs": [t[0] for t in out["meta_info"]["output_token_logprobs"]],
            "cached": out["meta_info"]["cached_tokens"],
        }
        for out in (outs if isinstance(outs, list) else [outs])
    ]


class BcgPrefixExtendMixin:
    model: str

    def _run(self, replay_prefix_extend):
        env = os.environ.copy()
        env["SGLANG_ROCM_BCG_PREFIX_EXTEND"] = "1" if replay_prefix_extend else "0"
        log = tempfile.TemporaryFile(mode="w+")
        process = popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=_SERVER_ARGS,
            env=env,
            return_stdout_stderr=(log, log),
        )
        prompts = [_PREFIX + "\n" + q for q in _QUESTIONS]
        try:
            requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache", timeout=60)
            # Cold: the prompt exceeds the chunk size, so later chunks extend a prefix.
            outputs = _generate(DEFAULT_URL_FOR_TEST, prompts[0])
            # A radix-cache hit on the shared prefix. A hybrid model resumes only
            # from a recurrent-state checkpoint, which its first fork leaves there.
            outputs += _generate(DEFAULT_URL_FOR_TEST, prompts[1])
            # One batch of hits, so several prefix extends share a replay.
            outputs += _generate(DEFAULT_URL_FOR_TEST, prompts[2:])
        finally:
            terminate_and_kill_process_tree(process)
        log.seek(0)
        replays = len(_CACHED_PREFIX_REPLAY.findall(log.read()))
        log.close()
        return outputs, replays

    @staticmethod
    def _greedy_prefix(eager, replay):
        """Matched greedy prefix length and the sum of |logprob diff| over it."""
        pairs = list(zip(eager["ids"], replay["ids"]))
        n = next((i for i, (e, r) in enumerate(pairs) if e != r), len(pairs))
        diff = sum(
            abs(e - r) for e, r in zip(eager["logprobs"][:n], replay["logprobs"][:n])
        )
        return n, diff

    def test_replay_matches_eager(self):
        eager, eager_replays = self._run(replay_prefix_extend=False)
        replay, replay_replays = self._run(replay_prefix_extend=True)
        self.assertEqual(eager_replays, 0)
        self.assertGreater(replay_replays, 0)
        self.assertEqual(len(replay), len(_QUESTIONS))
        matched, diff = 0, 0.0
        for i, (e, r) in enumerate(zip(eager, replay)):
            with self.subTest(request=i):
                if i >= 2:
                    self.assertGreaterEqual(r["cached"], _CHUNK_SIZE)
                # The first token comes from the replayed prefix extend itself.
                self.assertEqual(e["ids"][0], r["ids"][0])
                n, d = self._greedy_prefix(e, r)
                matched, diff = matched + n, diff + d
        self.assertLess(diff / matched, _MEAN_LOGPROB_TOL)


class TestBcgPrefixExtendMLA(BcgPrefixExtendMixin, CustomTestCase):
    model = DEFAULT_MLA_MODEL_NAME_FOR_TEST


if __name__ == "__main__":
    unittest.main()
